//! `packs/ferrous` — the house pack — executing end to end on a real device
//! under full validation, over a synthetic frame built to exercise the
//! things this pack actually does.
//!
//! Modelled on `pack_exec.rs` (the reference pack's harness) and sharing its
//! conventions: reversed-Z depth, the placeholder camera, goldens pinned to
//! the container's lavapipe. What differs is the fixture. The reference
//! pack's two flat plateaus are enough to prove a fog march runs, but they
//! have almost no silhouettes, so an SSAO pass would score a near-uniform
//! frame against them and a golden would pin nothing. This fixture instead
//! carries:
//!
//! * a sky region at the reversed-Z clear value (which the composite must
//!   keep occlusion off, and the depth plateau on which a naive derivative
//!   normal yields `normalize(0,0,0)` = NaN),
//! * a receding ground ramp, so linearised depth varies smoothly,
//! * a solid block standing against the sky and seated on the ground, giving
//!   a hard silhouette and a concave crease for the AO to find,
//! * a one-pixel-column comb, which is exactly the alpha-test cutout
//!   discontinuity that makes foliage stipple under unguarded derivative
//!   normals,
//! * a bright disc and cloud band in the sky, the highlights the bloom chain
//!   picks up.
//!
//! Since Minecraft 26.3 the pack's geometry stage lights, shadows, draws the
//! sky and tonemaps before this chain ever runs, so `composite` is a
//! finishing pass: AO and bloom in linear light over a finished frame, a
//! vignette and a dither, and nothing keyed on the sun.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ash::vk;
use ferridian_contract::{Mat4, mat4_transform};
use ferridian_engine::exec::{ExecutionPlan, IntermediateFormat, MipView, Scale, plan_execution};
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{
    RgbaImage, TestGpu, create_target, read_back, require_gpu, update_texture, upload_texture,
};
use ferridian_vk_rt::{CameraUniforms, OutputTarget, PackExecutor};

const SIZE: u32 = 128;
/// Screen row where the ground begins; everything above is sky.
const HORIZON: u32 = 64;

fn ferrous_pack_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs/ferrous")
}

/// Reversed-Z depth codes, matching Minecraft 26.2's real Vulkan backend and
/// `pack_exec.rs`'s convention: 1.0 (code 255) at the near plane, 0.0 (code
/// 0) at the far plane *and* at the empty-sky clear.
///
/// Under the placeholder camera (near 0.05, far 512) the hyperbola puts all
/// the interesting view-space range in small codes: code 8 linearises to
/// ~1.59 view units and code 71 to ~0.18. A smooth *full-range* u8 ramp
/// cannot be used here — it collapses the whole far field into a handful of
/// quantisation steps, which is why `pack_exec.rs` uses flat plateaus.
///
/// This fixture needs something plateaus cannot give it. Ambient occlusion
/// only exists where surfaces meet at an angle, and a frame made of
/// fronto-parallel plateaus has no such corner anywhere — every boundary is
/// a hard depth discontinuity, which AO is supposed to reject, not darken.
/// So the ground is a genuine ramp, and it is stepped **one code per row**:
/// strictly monotonic, no repeats. That matters. When two adjacent rows share
/// a code the vertical difference vector lies in the view plane, the
/// reconstructed normal snaps to face the camera, and the frame bands into
/// visible horizontal stripes — an artifact of the 8-bit fixture, not of the
/// shader, but one that would be baked into the golden all the same.
const SKY_CODE: u8 = 0;
const GROUND_NEAREST_CODE: u8 = 8;

/// The block and the comb are seated *on* the floor: each one's code equals
/// the ground code at its own bottom row, so the two surfaces meet at equal
/// depth instead of floating. That join is the concave crease the SSAO pass
/// is there to find — without it the fixture would contain no occlusion at
/// all and the AO golden would pin a blank mask.
const BLOCK_BOTTOM: u32 = 80;
const COMB_BOTTOM: u32 = 72;

fn ground_code(y: u32) -> u8 {
    // One code per row, nearer toward the bottom of the frame.
    GROUND_NEAREST_CODE + (y - HORIZON) as u8
}

/// True inside the solid block standing against the sky.
fn in_block(x: u32, y: u32) -> bool {
    (20..52).contains(&x) && (44..BLOCK_BOTTOM).contains(&y)
}

/// True inside the cutout comb: alternating single-pixel columns, the
/// screen-space shape alpha-tested foliage actually produces in a depth
/// buffer.
fn in_comb(x: u32, y: u32) -> bool {
    (78..110).contains(&x) && (40..COMB_BOTTOM).contains(&y) && x.is_multiple_of(2)
}

/// Centre and radius of the near-white disc in the fixture's sky.
const DISC_CENTRE: (f32, f32) = (96.0, 20.0);
const DISC_RADIUS: f32 = 7.0;

fn disc_distance(x: u32, y: u32) -> f32 {
    let dx = x as f32 - DISC_CENTRE.0;
    let dy = y as f32 - DISC_CENTRE.1;
    (dx * dx + dy * dy).sqrt()
}

/// True inside the near-white disc in the sky — the fixture's sun.
fn in_disc(x: u32, y: u32) -> bool {
    disc_distance(x, y) < DISC_RADIUS
}

/// Mean within-row standard deviation of luma across the cutout comb.
///
/// Row by row, not over the comb as a whole. Every comb pixel carries the
/// same depth code, so every comb pixel in a given row shares a surface, a
/// true normal *and* an identical local neighbourhood — alternating columns,
/// same distance to the floor join — so any spread inside one row is
/// reconstruction incoherence and nothing else. Between rows the spread is
/// legitimate: the comb is seated on the ground at its bottom, so ambient
/// occlusion genuinely deepens toward the floor, and a whole-comb standard
/// deviation would score that real gradient as if it were noise. (It does:
/// measured over the whole comb this number goes *up* across the fix, from
/// 5.99 to 6.34, purely because the pass stopped rejecting the comb outright
/// and started resolving the occlusion gradient it was built to find.)
fn comb_within_row_luma_stddev(image: &RgbaImage) -> f64 {
    let mut row_stddevs = Vec::new();
    for y in 0..image.height {
        let mut values = Vec::new();
        for x in 0..image.width {
            if !in_comb(x, y) {
                continue;
            }
            let offset = ((y * image.width + x) * 4) as usize;
            values.push(
                (image.pixels[offset] as f64
                    + image.pixels[offset + 1] as f64
                    + image.pixels[offset + 2] as f64)
                    / 3.0,
            );
        }
        if values.len() < 2 {
            continue;
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        row_stddevs.push(variance.sqrt());
    }
    row_stddevs.iter().sum::<f64>() / row_stddevs.len() as f64
}

fn synthetic_game_depth() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let code = if in_comb(x, y) {
                ground_code(COMB_BOTTOM - 1)
            } else if in_block(x, y) {
                ground_code(BLOCK_BOTTOM - 1)
            } else if y >= HORIZON {
                ground_code(y)
            } else {
                SKY_CODE
            };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[code, code, code, 255]);
        }
    }
    image
}

/// A stand-in for what the layer actually taps: the already-lit,
/// already-tonemapped frame, gamma-encoded. Pale ground, a flat pale sky, a
/// bright cloud band and a near-white disc — the last two above the bloom
/// threshold, everything else below or inside its knee.
fn synthetic_game_color() -> RgbaImage {
    game_color_fixture(true)
}

/// True inside the bright cloud band in the fixture's sky.
fn in_cloud(x: u32, y: u32) -> bool {
    (18..30).contains(&y) && (8..60).contains(&x)
}

/// [`synthetic_game_color`] with or without its two highlights. Without them
/// the disc and the cloud band are plain sky like the rest, so the two
/// variants differ only in what the bloom chain has to pick up.
fn game_color_fixture(highlights: bool) -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let rgb: [u8; 3] = if in_comb(x, y) {
                [104, 132, 92]
            } else if in_block(x, y) {
                [148, 120, 92]
            } else if y >= HORIZON {
                // Pale ground, very slightly warmer toward the camera.
                let warm = (y - HORIZON) as u16 / 8;
                [(196 + warm) as u8, 194, 190]
            } else {
                // Pale sky with a bright cloud band and a bright disc — the
                // highlights the bloom chain exists for.
                let disc = highlights && in_disc(x, y);
                let cloud = highlights && in_cloud(x, y);
                if disc {
                    [255, 252, 236]
                } else if cloud {
                    [224, 226, 230]
                } else {
                    [168, 182, 201]
                }
            };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 3].copy_from_slice(&rgb);
            image.pixels[offset + 3] = 255;
        }
    }
    image
}

/// Mean perceived brightness over a rectangle.
fn mean_luma_rect(image: &RgbaImage, xs: std::ops::Range<u32>, ys: std::ops::Range<u32>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0u64;
    for y in ys {
        for x in xs.clone() {
            let offset = ((y * image.width + x) * 4) as usize;
            let r = image.pixels[offset] as f64;
            let g = image.pixels[offset + 1] as f64;
            let b = image.pixels[offset + 2] as f64;
            sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            count += 1;
        }
    }
    sum / count as f64
}

/// The pack's runtime dials as the tests turn them: `composite.slang`'s
/// push-constant block (the four finishing-pass dials, in the order its
/// `Settings` struct declares them), `aa_strength`, the one constant
/// both anti-aliasing passes (`aa_fxaa`, `aa_temporal`) read, and
/// `camera.slang`'s five lens dials and its eye-in-water distortion, again
/// in its struct's order.
#[derive(Debug, Clone, Copy)]
struct PackSettings {
    ao_intensity: f32,
    bloom_intensity: f32,
    shaft_intensity: f32,
    exposure_adapt: f32,
    grade_strength: f32,
    grade: u32,
    aa_strength: f32,
    motion_blur: f32,
    dof_strength: f32,
    chromatic_aberration: f32,
    lens_flare: f32,
    sharpen: f32,
    underwater_distortion: f32,
}

impl PackSettings {
    /// `pack.toml`'s declared defaults.
    const DEFAULT: PackSettings = PackSettings {
        ao_intensity: 0.8,
        bloom_intensity: 0.55,
        shaft_intensity: 0.35,
        exposure_adapt: 1.0,
        grade_strength: 1.0,
        grade: 0,
        aa_strength: 1.0,
        motion_blur: 0.0,
        dof_strength: 0.0,
        chromatic_aberration: 0.0,
        lens_flare: 0.0,
        sharpen: 0.0,
        underwater_distortion: 1.0,
    };

    /// Every dial off: what is left is the vignette and the dither.
    const NEUTRAL: PackSettings = PackSettings {
        ao_intensity: 0.0,
        bloom_intensity: 0.0,
        shaft_intensity: 0.0,
        exposure_adapt: 0.0,
        grade_strength: 1.0,
        grade: 0,
        aa_strength: 0.0,
        motion_blur: 0.0,
        dof_strength: 0.0,
        chromatic_aberration: 0.0,
        lens_flare: 0.0,
        sharpen: 0.0,
        underwater_distortion: 0.0,
    };

    /// The composite's own dials at their defaults with the anti-aliasing
    /// resolve off, for claims about the composite alone: with it on, FXAA
    /// moves the edges of the fixture's disc and cloud band, and a comparison
    /// against a render with it off would charge that to the composite.
    const COMPOSITE_ONLY: PackSettings = PackSettings {
        aa_strength: 0.0,
        ..PackSettings::DEFAULT
    };

    /// Anti-aliasing at full strength, everything else off: the composite is
    /// then the identity bar its vignette and dither, so what reaches the
    /// screen is the anti-aliasing resolve's own output.
    const AA_ONLY: PackSettings = PackSettings {
        aa_strength: PackSettings::DEFAULT.aa_strength,
        ..PackSettings::NEUTRAL
    };

    /// Light shafts at their default strength, everything else off.
    const SHAFTS_ONLY: PackSettings = PackSettings {
        shaft_intensity: PackSettings::DEFAULT.shaft_intensity,
        ..PackSettings::NEUTRAL
    };

    /// Eye adaptation fully on, everything else off.
    const EXPOSURE_ONLY: PackSettings = PackSettings {
        exposure_adapt: PackSettings::DEFAULT.exposure_adapt,
        ..PackSettings::NEUTRAL
    };

    /// `composite`'s push-constant bytes.
    fn composite_bytes(self) -> Vec<u8> {
        [
            self.ao_intensity,
            self.bloom_intensity,
            self.shaft_intensity,
            self.exposure_adapt,
            self.grade_strength,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .chain(self.grade.to_le_bytes())
        .collect()
    }

    /// `aa_fxaa`'s and `aa_temporal`'s push-constant bytes: each declares
    /// `aa_strength` alone.
    fn aa_bytes(self) -> Vec<u8> {
        self.aa_strength.to_le_bytes().to_vec()
    }

    /// `camera`'s push-constant bytes.
    fn camera_bytes(self) -> Vec<u8> {
        [
            self.motion_blur,
            self.dof_strength,
            self.chromatic_aberration,
            self.lens_flare,
            self.sharpen,
            self.underwater_distortion,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
    }

    /// Writes these dials over the baked push-constant bytes of every pass
    /// they reach — exactly where the manifest's defaults land — after
    /// checking each pass's bytes really are the defaults in this struct's
    /// layout, so a reordered or retyped `Settings` struct fails here rather
    /// than silently swapping which knob a test turned.
    fn apply(self, plan: &mut ExecutionPlan) {
        let mut reached = Vec::new();
        for pass in &mut plan.passes {
            let (default, wanted) = match pass.name.as_str() {
                "composite" => (
                    PackSettings::DEFAULT.composite_bytes(),
                    self.composite_bytes(),
                ),
                "aa_fxaa" | "aa_temporal" => (PackSettings::DEFAULT.aa_bytes(), self.aa_bytes()),
                "camera" => (PackSettings::DEFAULT.camera_bytes(), self.camera_bytes()),
                _ => continue,
            };
            let block = pass
                .push_constants
                .as_mut()
                .unwrap_or_else(|| panic!("{} carries a push-constant block", pass.name));
            assert_eq!(
                block.bytes, default,
                "{}'s baked push constants must be pack.toml's defaults in \
                 PackSettings' order",
                pass.name
            );
            block.bytes = wanted;
            reached.push(pass.name.clone());
        }
        assert_eq!(reached.len(), 4, "settings reached {reached:?}");
    }
}

/// Renders the ferrous pack once over caller-supplied images with the
/// placeholder camera and the pack's default settings. The standard
/// fixture is built to exercise the whole pack at once, which makes it the
/// wrong instrument for isolating one pass: every quantity it reports is a
/// sum of occlusion, bloom and the vignette. A test that wants to attribute
/// a difference to a single term needs a frame in which every other term is
/// constant by construction.
fn render_ferrous_over(
    game_color_image: &RgbaImage,
    game_depth_image: &RgbaImage,
    label: &str,
) -> RgbaImage {
    render_ferrous_with(
        game_color_image,
        game_depth_image,
        &CameraUniforms::placeholder(),
        PackSettings::DEFAULT,
        label,
    )
}

/// As [`render_ferrous_over`], but with the whole [`CameraUniforms`] block
/// caller-supplied. This is what a test needs to vary `time_seconds`, the
/// matrices or the camera position directly.
fn render_ferrous_with_camera(
    game_color_image: &RgbaImage,
    game_depth_image: &RgbaImage,
    camera: &CameraUniforms,
    label: &str,
) -> RgbaImage {
    render_ferrous_with(
        game_color_image,
        game_depth_image,
        camera,
        PackSettings::DEFAULT,
        label,
    )
}

/// One frame's worth of what the layer hands the pack: the game's two images
/// and the camera block published for that frame.
#[derive(Clone, Copy)]
struct Frame<'a> {
    color: &'a RgbaImage,
    depth: &'a RgbaImage,
    camera: CameraUniforms,
}

/// The single-frame renderer behind every helper above: caller-supplied
/// images, camera and settings, through a fresh executor.
fn render_ferrous_with(
    game_color_image: &RgbaImage,
    game_depth_image: &RgbaImage,
    camera: &CameraUniforms,
    settings: PackSettings,
    label: &str,
) -> RgbaImage {
    render_ferrous_sequence(
        &[(game_color_image, *camera)],
        game_depth_image,
        settings,
        label,
    )
    .pop()
    .expect("one frame rendered")
}

/// As [`render_ferrous_with`], but several frames through ONE executor, so
/// every `history` resource carries over from frame to frame: each entry's
/// `game_color` is uploaded and its camera block published before that
/// frame executes, and every frame is read back. The depth image is the
/// same for every frame.
fn render_ferrous_sequence(
    frames: &[(&RgbaImage, CameraUniforms)],
    game_depth_image: &RgbaImage,
    settings: PackSettings,
    label: &str,
) -> Vec<RgbaImage> {
    let frames: Vec<Frame> = frames
        .iter()
        .map(|(color, camera)| Frame {
            color,
            depth: game_depth_image,
            camera: *camera,
        })
        .collect();
    render_ferrous_frames(&frames, settings, label)
}

/// As [`render_ferrous_sequence`], with the depth image per frame too.
fn render_ferrous_frames(frames: &[Frame], settings: PackSettings, label: &str) -> Vec<RgbaImage> {
    render_ferrous_runs(&[frames], settings, label)
        .pop()
        .expect("one run rendered")
}

/// The game stores its frame bottom row first: its viewport is not flipped
/// and its projection is OpenGL-handed, so framebuffer row 0 is NDC y = -1,
/// the bottom of the view (checked in game; see `view_position` in
/// `packs/ferrous/shaders/common.slang`). Every fixture, region predicate
/// and golden in this file is authored the way a person reads an image, top
/// row first, so [`render_ferrous_runs`] hands the pack each image with its
/// rows reversed and reverses what it reads back. A fixture's sky at small
/// `y` is then the top of the view, as it reads.
fn rows_reversed(image: &RgbaImage) -> RgbaImage {
    let row = (image.width * 4) as usize;
    let pixels = image
        .pixels
        .chunks_exact(row)
        .rev()
        .flatten()
        .copied()
        .collect();
    RgbaImage {
        width: image.width,
        height: image.height,
        pixels,
    }
}

/// `camera` as the game publishes it for a frame stored bottom row first:
/// the jitter's `y` counts toward increasing `uv.y`, which is up the view,
/// while the fixtures (top row first) count it down.
fn stored_camera(camera: &CameraUniforms) -> CameraUniforms {
    let mut camera = *camera;
    camera.jitter[1] = -camera.jitter[1];
    camera
}

/// The one renderer behind every helper above. Each run is a sequence of
/// frames through its own, freshly built executor, so history carries over
/// within a run and never between runs; the pack is compiled once for all
/// of them. A run of one frame is therefore the pack with no history at all.
/// Validation is asserted silent before the images are handed back, so no
/// caller can accidentally golden a frame produced alongside validation
/// errors.
///
/// `settings` is written over the baked push-constant bytes of every pass
/// it reaches (see [`PackSettings::apply`]).
fn render_ferrous_runs(
    runs: &[&[Frame]],
    settings: PackSettings,
    label: &str,
) -> Vec<Vec<RgbaImage>> {
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&ferrous_pack_dir(), &compiler).expect("ferrous pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-ferrous-{label}-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let mut plan = plan_execution(&pack).expect("ferrous wires by name");
    settings.apply(&mut plan);

    let first = &runs[0][0];
    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &rows_reversed(first.color));
    let mut game_depth = upload_texture(runtime, &rows_reversed(first.depth));
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let external_inputs = BTreeMap::from([
        ("game_color".to_owned(), game_color.view),
        ("game_depth".to_owned(), game_depth.view),
    ]);
    let output = OutputTarget {
        view: target.view,
        format: vk::Format::R8G8B8A8_UNORM,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };

    let mut results = Vec::with_capacity(runs.len());
    let (mut uploaded_color, mut uploaded_depth) = (first.color, first.depth);
    for frames in runs {
        let mut executor = PackExecutor::new(
            &ctx,
            &plan,
            &pack.modules,
            vk::Extent2D {
                width: SIZE,
                height: SIZE,
            },
            &external_inputs,
            &BTreeMap::new(),
            &stored_camera(&frames[0].camera),
            &output,
        )
        .expect("plan instantiates on the device");

        let mut images = Vec::with_capacity(frames.len());
        for (index, frame) in frames.iter().enumerate() {
            if !std::ptr::eq(frame.color, uploaded_color) {
                update_texture(runtime, &game_color, &rows_reversed(frame.color));
                uploaded_color = frame.color;
            }
            if !std::ptr::eq(frame.depth, uploaded_depth) {
                update_texture(runtime, &game_depth, &rows_reversed(frame.depth));
                uploaded_depth = frame.depth;
            }
            if index > 0 {
                // SAFETY: execute() and read_back() both fence-wait, so
                // nothing in flight reads the camera buffer.
                unsafe { executor.update_camera(&stored_camera(&frame.camera)) }
                    .expect("camera updates");
            }
            executor.execute(&ctx).expect("ferrous executes");
            images.push(rows_reversed(&read_back(runtime, target.image, SIZE, SIZE)));
        }
        // SAFETY: execute() fence-waits and read_back fence-waits its own
        // submission, so nothing in flight references this executor.
        unsafe { executor.destroy(gpu.device()) };
        results.push(images);
    }

    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    std::fs::remove_dir_all(&out).ok();
    results
}

/// Non-finite values are a live hazard, not a hypothetical one: intermediates
/// are `R16G16B16A16_SFLOAT` and carry NaN/Inf without complaint, and the
/// reference pack renders a real Minecraft sky pure black because
/// `normalize(cross(ddy(p), ddx(p)))` over a constant-depth sky plateau is
/// `normalize(0,0,0)`. By the time a frame has been resolved to
/// `R8G8B8A8_UNORM` the NaN is gone — it has already become black — so the
/// canary has to be the black itself.
///
/// This pack's composite cannot produce a zero pixel over a fixture with no
/// black in it: occlusion removes at most `ao_intensity` (0.8) of a pixel's
/// light, the vignette at most 18%, and the dither is symmetric about zero.
/// A pure-black pixel therefore means a NaN reached the attachment.
#[track_caller]
fn assert_no_black_pixels(image: &RgbaImage, label: &str) {
    let black = image
        .pixels
        .chunks_exact(4)
        .filter(|px| px[0] == 0 && px[1] == 0 && px[2] == 0)
        .count();
    assert_eq!(
        black, 0,
        "{label}: {black} pure-black pixels — a NaN reached the f16 attachment"
    );
}

#[test]
fn ferrous_pack_executes_end_to_end_on_a_real_device() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&ferrous_pack_dir(), &compiler).expect("ferrous pack compiles");
    let out = std::env::temp_dir().join(format!("ferridian-pack-ferrous-{}", std::process::id()));
    write_artifact(&artifact, &out).expect("write artifact");

    // Loaded exactly as the watcher would load it: untrusted artifact bytes.
    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("ferrous wires by name");

    // Declaration order in the manifest is documentation; this is the real
    // schedule, derived by the engine from the resource edges. Both chains
    // have to come out strictly ordered — the AO filter across then down
    // after the spiral that feeds it, and the bloom pyramid's six levels
    // down then five back up, every level after the one it reads (each is
    // its own resource name, so this is the ordinary dependency sort, not
    // anything mip-specific) — and the swapchain writer strictly last.
    // `ao_temporal_depth` only needs `game_depth`, available from the very
    // start of the frame like `ssao`, so it schedules right alongside it,
    // ahead of the AO blur chain; `ao_temporal` needs `ao_blurred`, so it
    // schedules right after `ao_blur_v`, before the (independent) bloom
    // chain, which reads `game_color` directly. The light shafts' two passes
    // need only the game's images, and `exposure` needs only the bottom of
    // the bloom pyramid and its own history, so all three land between the
    // bloom chain and the composite that reads them. The anti-aliasing pair
    // needs only the game's images and its own history, `aa_temporal` after
    // the `aa_fxaa` it reads, and both before the composite that reads the
    // result in place of `game_color`. The camera pass reads only the
    // composite's finished frame (and the depth), so it is strictly last.
    assert_eq!(
        plan.passes
            .iter()
            .map(|pass| pass.name.as_str())
            .collect::<Vec<_>>(),
        vec![
            "ssao",
            "ao_temporal_depth",
            "ao_blur_h",
            "ao_blur_v",
            "ao_temporal",
            "bloom_prefilter",
            "bloom_down1",
            "bloom_down2",
            "bloom_down3",
            "bloom_down4",
            "bloom_down5",
            "bloom_up4",
            "bloom_up3",
            "bloom_up2",
            "bloom_up1",
            "bloom_up0",
            "shaft_mask",
            "shafts",
            "exposure",
            "aa_fxaa",
            "aa_temporal",
            "composite",
            "camera"
        ],
        "the swapchain writer is scheduled last, after all of its producers"
    );
    assert_eq!(
        plan.external_inputs
            .iter()
            .map(|resource| resource.0.as_str())
            .collect::<Vec<_>>(),
        vec!["game_color", "game_depth"],
        "prev_ao_history/prev_ao_depth_history/prev_exposure/prev_aa_history are \
         history reads, not external (game-tapped) inputs, so they must not appear \
         here"
    );
    assert_eq!(
        plan.intermediates
            .iter()
            .map(|decl| decl.resource.0.as_str())
            .collect::<Vec<_>>(),
        vec![
            "ao_mask",
            "ao_depth_history",
            "ao_blurred_h",
            "ao_blurred",
            "ao_history",
            "bloom_down",
            "bloom",
            "shaft_mask",
            "shafts",
            "exposure",
            "aa_fxaa",
            "aa_history",
            "composited"
        ],
        "each bloom chain is one intermediate, however many passes write its \
         levels"
    );
    // Every intermediate's declared scale and format, wired from the real
    // manifest onto the real plan. This is a plan-level check — it would
    // catch a manifest regression (a dropped `scale`/`format` line, a typo
    // in the format name) but NOT an executor that parses these correctly
    // and then ignores them when actually creating images; that risk is
    // covered separately, on a real device, by
    // `ferrous_scale_and_format_declarations_reach_the_executor` below.
    assert_eq!(
        plan.intermediates
            .iter()
            .map(|decl| (decl.resource.0.as_str(), decl.scale, decl.format))
            .collect::<Vec<_>>(),
        vec![
            ("ao_mask", Scale::Half, IntermediateFormat::R8Unorm),
            (
                "ao_depth_history",
                Scale::Half,
                IntermediateFormat::R16Float
            ),
            ("ao_blurred_h", Scale::Half, IntermediateFormat::R8Unorm),
            ("ao_blurred", Scale::Half, IntermediateFormat::R8Unorm),
            ("ao_history", Scale::Half, IntermediateFormat::R16Float),
            ("bloom_down", Scale::Half, IntermediateFormat::Rgba16Float),
            ("bloom", Scale::Half, IntermediateFormat::Rgba16Float),
            ("shaft_mask", Scale::Quarter, IntermediateFormat::R8Unorm),
            ("shafts", Scale::Half, IntermediateFormat::R16Float),
            ("exposure", Scale::Quarter, IntermediateFormat::Rgba16Float),
            ("aa_fxaa", Scale::Full, IntermediateFormat::Rgba16Float),
            ("aa_history", Scale::Full, IntermediateFormat::Rgba16Float),
            ("composited", Scale::Full, IntermediateFormat::Rgba16Float),
        ],
        "the anti-aliasing pair is full resolution (an edge resolve at any \
         lower one is a blur) and rgba16f (FXAA's shifts land between 8-bit \
         codes, the accumulator needs the precision and its alpha carries a \
         linear depth); \
         the whole AO chain runs at half scale (the composite upsamples it, \
         guided by depth); ao_mask/ao_blurred_h/ao_blurred are single-channel 0..1 \
         masks narrowed to r8_unorm; ao_depth_history/ao_history carry a \
         linear-depth measurement and an accumulator respectively, both \
         r16_float rather than r8_unorm (the first would clamp uselessly, the \
         second is guarding against banding a converged accumulator can \
         reveal); bloom_down/bloom run at half scale, and neither carries a \
         narrowed format (bloom needs the rgba16f headroom above 1.0 the \
         composite's additive glow reads back); the shaft mask is a quarter-res \
         0..1 mask, the shafts a half-res smooth scalar; exposure keeps the \
         default rgba16f because its history carries two channels; the \
         composited frame the camera pass reads is full resolution and rgba16f, \
         so the composite's dither survives to the swapchain"
    );
    // The two bloom chains' depths, and which pass renders which level of
    // which chain. Proven to reach image creation by
    // `ferrous_scale_and_format_declarations_reach_the_executor` below.
    assert_eq!(
        plan.intermediates
            .iter()
            .filter(|decl| decl.mip_levels > 1)
            .map(|decl| (decl.resource.0.as_str(), decl.mip_levels))
            .collect::<Vec<_>>(),
        vec![("bloom_down", 6), ("bloom", 5)]
    );
    assert_eq!(
        plan.passes
            .iter()
            .filter(|pass| pass.name.starts_with("bloom"))
            .map(|pass| (
                pass.name.as_str(),
                pass.outputs[0].0.as_str(),
                pass.output_mip_level
            ))
            .collect::<Vec<_>>(),
        vec![
            ("bloom_prefilter", "bloom_down", 0),
            ("bloom_down1", "bloom_down", 1),
            ("bloom_down2", "bloom_down", 2),
            ("bloom_down3", "bloom_down", 3),
            ("bloom_down4", "bloom_down", 4),
            ("bloom_down5", "bloom_down", 5),
            ("bloom_up4", "bloom", 4),
            ("bloom_up3", "bloom", 3),
            ("bloom_up2", "bloom", 2),
            ("bloom_up1", "bloom", 1),
            ("bloom_up0", "bloom", 0),
        ]
    );
    // And which level each of them *reads*. The goldens cannot pin this: at
    // the fixture's 128x128 the deepest levels are a handful of texels, and
    // rewiring `bloom_down3` to downsample level 1 instead of level 2 moves
    // the composite by about one LSB at most, inside the golden tolerance.
    // So a miswired pyramid would ship silently without this.
    assert_eq!(
        plan.passes
            .iter()
            .filter(|pass| pass.name.starts_with("bloom"))
            .map(|pass| (
                pass.name.as_str(),
                pass.bindings
                    .iter()
                    .map(|b| (b.resource.0.as_str(), b.mip))
                    .collect::<Vec<_>>()
            ))
            .collect::<Vec<_>>(),
        vec![
            ("bloom_prefilter", vec![("game_color", MipView::Level(0))]),
            ("bloom_down1", vec![("bloom_down", MipView::Level(0))]),
            ("bloom_down2", vec![("bloom_down", MipView::Level(1))]),
            ("bloom_down3", vec![("bloom_down", MipView::Level(2))]),
            ("bloom_down4", vec![("bloom_down", MipView::Level(3))]),
            ("bloom_down5", vec![("bloom_down", MipView::Level(4))]),
            (
                "bloom_up4",
                vec![
                    ("bloom_down", MipView::Level(4)),
                    ("bloom_down", MipView::Level(5))
                ]
            ),
            (
                "bloom_up3",
                vec![
                    ("bloom_down", MipView::Level(3)),
                    ("bloom", MipView::Level(4))
                ]
            ),
            (
                "bloom_up2",
                vec![
                    ("bloom_down", MipView::Level(2)),
                    ("bloom", MipView::Level(3))
                ]
            ),
            (
                "bloom_up1",
                vec![
                    ("bloom_down", MipView::Level(1)),
                    ("bloom", MipView::Level(2))
                ]
            ),
            (
                "bloom_up0",
                vec![
                    ("bloom_down", MipView::Level(0)),
                    ("bloom", MipView::Level(1))
                ]
            ),
        ]
    );
    // What the new passes read, and through which view. `exposure` meters
    // the smallest level of the downsample chain (whose alpha carries the
    // frame's luminance) and reads its own previous value; the composite
    // reads the shafts and the exposure alongside everything it read before.
    // A miswired meter (level 4, or the upsample chain, whose alpha nothing
    // writes) would still produce *an* exposure, so this is pinned here.
    // The anti-aliasing pair: FXAA reads the game's frame, the temporal pass
    // reads FXAA's output, the depth (for reprojection and disocclusion) and
    // its own previous result (the history read, flagged `true`), and the
    // composite reads that result where it used to read `game_color`. A
    // composite still reading `game_color` would render, and pass most
    // pixel checks, with the whole resolve thrown away.
    assert_eq!(
        plan.passes
            .iter()
            .filter(|pass| [
                "shaft_mask",
                "shafts",
                "exposure",
                "aa_fxaa",
                "aa_temporal",
                "composite",
                "camera"
            ]
            .contains(&pass.name.as_str()))
            .map(|pass| (
                pass.name.as_str(),
                pass.bindings
                    .iter()
                    .map(|b| (b.resource.0.as_str(), b.mip, b.history))
                    .collect::<Vec<_>>()
            ))
            .collect::<Vec<_>>(),
        vec![
            (
                "shaft_mask",
                vec![
                    ("game_color", MipView::Level(0), false),
                    ("game_depth", MipView::Level(0), false)
                ]
            ),
            ("shafts", vec![("shaft_mask", MipView::Level(0), false)]),
            (
                "exposure",
                vec![
                    ("bloom_down", MipView::Level(5), false),
                    ("exposure", MipView::Level(0), true)
                ]
            ),
            ("aa_fxaa", vec![("game_color", MipView::Level(0), false)]),
            (
                "aa_temporal",
                vec![
                    ("aa_fxaa", MipView::Level(0), false),
                    ("game_depth", MipView::Level(0), false),
                    ("aa_history", MipView::Level(0), true)
                ]
            ),
            (
                "composite",
                vec![
                    ("aa_history", MipView::Level(0), false),
                    ("game_depth", MipView::Level(0), false),
                    ("ao_history", MipView::Level(0), false),
                    ("bloom", MipView::Level(0), false),
                    ("shafts", MipView::Level(0), false),
                    ("exposure", MipView::Level(0), false),
                    ("ao_depth_history", MipView::Level(0), false)
                ]
            ),
            (
                "camera",
                vec![
                    ("composited", MipView::Level(0), false),
                    ("game_depth", MipView::Level(0), false)
                ]
            ),
        ]
    );
    // The passes that read the contract block bind it; the ones that do not
    // must NOT, because slangc strips an unused declaration and a stripped
    // binding the engine still expected would be a load failure. The bloom
    // pyramid is pure image processing and must stay unbound. The light
    // shafts' passes and the composite bind it for the sun's direction and
    // elevation (the composite only for the shafts' tint; its sky gate is
    // still a raw-depth test), and `exposure` for `time_seconds`, which sets
    // its adaptation rate. `ssao` binds it for the projection's
    // focal term and `time_seconds`. The AO filter is not: its edge weight
    // compares the half-resolution linear depth `ao_temporal_depth` already
    // wrote, so it needs no near or far plane of its own.
    // `ao_temporal_depth` binds it for `linearize_depth`;
    // `ao_temporal` binds it for that AND for `reproject_to_previous_frame`'s
    // matrices. `aa_temporal` binds it for the same reprojection (and its
    // sky-ray variant) and for `linearize_depth`, which writes the depth tag
    // its next frame's disocclusion test reads, and for `jitter`. `aa_fxaa`
    // binds it for `jitter` alone: a jittered frame skips FXAA (the
    // temporal resolve is the anti-aliasing then). `camera` binds it for the motion
    // blur's reprojection, the depth of field's `linearize_depth` and field
    // of view, and the lens flare's light direction.
    // If a future edit changes any of these answers, that is a
    // deliberate change and this assertion should be the thing that says so.
    assert_eq!(
        plan.passes
            .iter()
            .map(|pass| (pass.name.as_str(), pass.camera_binding))
            .collect::<Vec<_>>(),
        vec![
            ("ssao", Some(7)),
            ("ao_temporal_depth", Some(7)),
            ("ao_blur_h", None),
            ("ao_blur_v", None),
            ("ao_temporal", Some(7)),
            ("bloom_prefilter", None),
            ("bloom_down1", None),
            ("bloom_down2", None),
            ("bloom_down3", None),
            ("bloom_down4", None),
            ("bloom_down5", None),
            ("bloom_up4", None),
            ("bloom_up3", None),
            ("bloom_up2", None),
            ("bloom_up1", None),
            ("bloom_up0", None),
            ("shaft_mask", Some(7)),
            ("shafts", Some(7)),
            ("exposure", Some(7)),
            ("aa_fxaa", Some(7)),
            ("aa_temporal", Some(7)),
            ("composite", Some(7)),
            ("camera", Some(7)),
        ]
    );
    // Which passes carry a push-constant block, and with what bytes: the
    // manifest's seven `[[constant]]` defaults. `ao_radius`/`ao_strength`
    // steer the spiral, and
    // `ao_intensity`/`bloom_intensity`/`shaft_intensity`/`exposure_adapt` are
    // the composite's four dials, then its colour grade (`grade_strength`
    // 1.0, `grade` 0: Neutral, off). `aa_strength` is the one constant two
    // passes share: both halves of the anti-aliasing resolve read it, and
    // both must carry the same default. These are the ones `PackSettings`
    // overrides in the tests below. The shaft and exposure passes take none:
    // their strengths are applied where they are composited. `camera`'s five
    // lens dials all default to 0: every camera effect is opt-in.
    let f32s =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    assert_eq!(
        plan.passes
            .iter()
            .filter_map(|pass| pass
                .push_constants
                .as_ref()
                .map(|pc| (pass.name.as_str(), pc.bytes.clone())))
            .collect::<Vec<_>>(),
        vec![
            ("ssao", f32s(&[0.25, 1.35])),
            ("aa_fxaa", f32s(&[1.0])),
            ("aa_temporal", f32s(&[1.0])),
            (
                "composite",
                [
                    f32s(&[0.8, 0.55, 0.35, 1.0, 1.0]),
                    0u32.to_le_bytes().to_vec()
                ]
                .concat()
            ),
            ("camera", f32s(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0])),
        ]
    );

    // Synchronization validation on: this is the one place the whole real
    // pack, eleven bloom passes writing and reading single levels of two
    // chains among the AO and history passes, is checked for hazards rather
    // than just for pixels. Proven live: with the graphics exit dependency
    // stripped of its memory dependency, this test fails with
    // SYNC-HAZARD-READ-AFTER-WRITE on the next pass's sampled read. The
    // other ferrous tests leave it off for speed.
    let mut gpu = TestGpu::with_sync_validation();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &rows_reversed(&synthetic_game_color()));
    let mut game_depth = upload_texture(runtime, &rows_reversed(&synthetic_game_depth()));
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );

    let ctx = runtime.exec_context();
    let external_inputs = BTreeMap::from([
        ("game_color".to_owned(), game_color.view),
        ("game_depth".to_owned(), game_depth.view),
    ]);
    let output = OutputTarget {
        view: target.view,
        format: vk::Format::R8G8B8A8_UNORM,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    let mut executor = PackExecutor::new(
        &ctx,
        &plan,
        &pack.modules,
        vk::Extent2D {
            width: SIZE,
            height: SIZE,
        },
        &external_inputs,
        &BTreeMap::new(),
        &sun_on_disc_camera(),
        &output,
    )
    .expect("plan instantiates on the device");

    executor.execute(&ctx).expect("ferrous executes");
    let first = rows_reversed(&read_back(runtime, target.image, SIZE, SIZE));
    if let Some(dir) = std::env::var_os("FERRIDIAN_EXEC_DUMP") {
        first
            .write_png(&Path::new(&dir).join("pack_ferrous_output.png"))
            .expect("dump output");
    }

    // An executor is a per-reload object, not a per-frame one: the same
    // pipelines must replay deterministically. The per-pixel hash this pack
    // uses for its output dither is a function of the pixel coordinate
    // alone, never of `time_seconds`, precisely so this holds. The second
    // frame is also the first with anti-aliasing history: a still camera
    // over a still frame must resolve to the current frame exactly
    // (`aa_temporal.slang`'s snap), not drift a code away from it.
    executor.execute(&ctx).expect("ferrous re-executes");
    let second = rows_reversed(&read_back(runtime, target.image, SIZE, SIZE));
    assert_eq!(first, second, "two executions produce identical frames");

    assert!(
        first.pixels.chunks_exact(4).all(|px| px[3] == 255),
        "alpha must be 1.0 across the frame"
    );
    assert_no_black_pixels(&first, "day");

    // Time of day belongs to the geometry stage: it lights the world, draws
    // the sky and tonemaps before `game_color` reaches this chain, and the
    // composite applies no palette or ambient floor keyed on the sun. The one
    // thing in this chain that does read the sun is the light shafts, and
    // only while the light is in view. So with the sun behind the camera, at
    // the horizon at dusk, or with the moon straight overhead (90 degrees off
    // the view axis), the frame must be the same to the last byte: a grade
    // that started reading `sun_direction` again would double up on the look
    // the geometry stage already chose. (This is also why the pack has one
    // golden rather than one per time of day.)
    let unlit_cameras = [
        ("sun behind", CameraUniforms::placeholder()),
        (
            "dusk",
            CameraUniforms {
                sun_direction: [1.0, 0.0, 0.0],
                sun_view_direction: [1.0, 0.0, 0.0],
                ..CameraUniforms::placeholder()
            },
        ),
        (
            "night",
            CameraUniforms {
                sun_direction: [0.0, -1.0, 0.0],
                sun_view_direction: [0.0, -1.0, 0.0],
                ..CameraUniforms::placeholder()
            },
        ),
    ];
    let mut unlit: Option<RgbaImage> = None;
    for (when, camera) in unlit_cameras {
        // SAFETY: execute() fence-waits and read_back fence-waits its own
        // submission, so nothing in flight is reading the buffer.
        unsafe { executor.update_camera(&stored_camera(&camera)) }.expect("camera updates");
        executor.execute(&ctx).expect("ferrous executes");
        let frame = rows_reversed(&read_back(runtime, target.image, SIZE, SIZE));
        assert_no_black_pixels(&frame, when);
        match &unlit {
            None => unlit = Some(frame),
            Some(reference) => assert_eq!(
                reference, &frame,
                "with no light in view the post chain must not depend on the sun: \
                 the {when} frame differs from the sun-behind frame"
            ),
        }
    }
    let unlit = unlit.expect("rendered");
    // And with the sun on screen the shafts are there, and they only add.
    assert_ne!(first, unlit, "the sun on screen must throw light shafts");
    let darkened = first
        .pixels
        .iter()
        .zip(&unlit.pixels)
        .filter(|(lit, dark)| (**lit as i32) < (**dark as i32) - 1)
        .count();
    assert_eq!(darkened, 0, "light shafts may only add light");

    // The comb is the one-pixel-sliver case, and the reason this pack needed
    // the same fix the reference pack did. Its columns are one pixel wide, so
    // a comb pixel's immediate horizontal neighbours are both off-surface and
    // no widening of the search can change that — the surface really is one
    // pixel across. What the widened search does find is the *next* comb
    // column two texels out, which shares the comb's depth exactly and is a
    // genuine in-plane tangent. Before it, every comb pixel was rejected and
    // returned unoccluded, so the pass was blind to precisely the geometry
    // this fixture exists to give it. Resolving the comb's real occlusion
    // also exposes it to the spiral's own sampling noise — `ao_mask` is a
    // twelve-tap spiral rotated by a per-pixel hash — which is what the
    // cross-bilateral `ao_blur_h`/`ao_blur_v` pair exists to remove.
    //
    // This statistic is read off the final composite, so it measures the AO
    // filter's residual *plus* any structure the bloom has across the comb's
    // 32 columns. Measured on the pinned lavapipe with the finishing-pass
    // composite (AO and bloom in linear light, no second tonemap): 0.49 as
    // shipped, 0.24 with bloom switched off, and 0.91 with
    // `ao_blur_h`/`ao_blur_v` bypassed (returning their centre tap). The
    // bound sits between the shipped value and the bypassed one, with
    // headroom for lavapipe's rounding either side, so an unwired, weakened
    // or bypassed AO filter fails it. (Under the old pack's sky repaint and
    // filmic grade the shipped and bypassed values were 0.74 and 1.74.)
    // Read off the sun-behind frame, so the light shafts streaming down
    // through the comb from the disc above it are not part of the statistic.
    let comb_stddev = comb_within_row_luma_stddev(&unlit);
    eprintln!("DIAGNOSTIC ferrous comb within-row luma stddev: {comb_stddev:.2}");
    assert!(
        comb_stddev < 0.65,
        "comb pixels in one row share a surface, a normal and a neighbourhood, \
         so their spread is bounded by what the AO filter leaves of the \
         spiral's per-pixel noise plus the bloom's own structure across the \
         comb (measured 0.49 as shipped, 0.24 with bloom off, 0.91 with the \
         AO filter bypassed); got {comb_stddev:.2}"
    );

    // The assertions above are necessary but not sufficient — pin the exact
    // frame so any unintended shift in any pass fails the build rather than
    // a reviewer's eyeball. The sun sits on the fixture's disc, so the light
    // shafts are in the golden too.
    ferridian_testkit::assert_matches_golden("ferrous_composite_day", &first);

    // SAFETY: execute() fence-waits, and the readback submissions above were
    // fence-waited by read_back — no work references these objects.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    std::fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------------
// The composite as a finishing pass
// ---------------------------------------------------------------------------
// `game_color` arrives lit, shadowed, sky-drawn and tonemapped, so the
// composite's whole job is to add what screen space is good at and otherwise
// keep its hands off. Each claim below is isolated by turning the composite's
// own two dials (`ao_intensity`, `bloom_intensity`) on and off over the same
// fixture: every other pass runs identically in all four renders, so any
// difference between two of them is the one term that changed.

/// The composite's vignette radius at pixel `(x, y)` of a square frame —
/// `composite.slang`'s own formula at aspect 1.
fn vignette_radius(x: u32, y: u32) -> f32 {
    let u = (x as f32 + 0.5) / SIZE as f32 - 0.5;
    let v = (y as f32 + 0.5) / SIZE as f32 - 0.5;
    (u * u + v * v).sqrt() / (0.5 * 2.0f32.sqrt())
}

/// `VIGNETTE_START` from `composite.slang`: inside this radius the vignette
/// is exactly 1.0.
const VIGNETTE_START: f32 = 0.6;

fn is_sky_pixel(depth: &RgbaImage, x: u32, y: u32) -> bool {
    depth.pixels[((y * depth.width + x) * 4) as usize] == SKY_CODE
}

fn channel(image: &RgbaImage, x: u32, y: u32, c: usize) -> i32 {
    image.pixels[((y * image.width + x) * 4) as usize + c] as i32
}

/// Mean of `luma(a) - luma(b)` over the pixels `select` accepts.
fn mean_luma_gain(a: &RgbaImage, b: &RgbaImage, select: impl Fn(u32, u32) -> bool) -> f64 {
    let mut sum = 0.0;
    let mut count = 0u32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            if select(x, y) {
                sum += luma_at(a, x, y) - luma_at(b, x, y);
                count += 1;
            }
        }
    }
    assert!(count > 0, "empty selection");
    sum / count as f64
}

#[test]
fn ferrous_composite_is_a_finishing_pass() {
    require_gpu!();
    let color = synthetic_game_color();
    let depth = synthetic_game_depth();
    let camera = CameraUniforms::placeholder();
    let render = |settings: PackSettings, label: &str| {
        let image = render_ferrous_with(&color, &depth, &camera, settings, label);
        assert_no_black_pixels(&image, label);
        image
    };
    // The neutral render alone puts the sun on screen, on the fixture's disc:
    // every dial at 0 must mean the identity even with a light in view for
    // the shafts to find. The renders it is compared against below keep the
    // sun behind the camera; at `shaft_intensity` 0 that is no difference.
    let neutral = render_ferrous_with(
        &color,
        &depth,
        &sun_on_disc_camera(),
        PackSettings::NEUTRAL,
        "finish-neutral",
    );
    assert_no_black_pixels(&neutral, "finish-neutral");
    let ao_only = render(
        PackSettings {
            bloom_intensity: 0.0,
            ..PackSettings::COMPOSITE_ONLY
        },
        "finish-ao",
    );
    let bloom_only = render(
        PackSettings {
            ao_intensity: 0.0,
            ..PackSettings::COMPOSITE_ONLY
        },
        "finish-bloom",
    );
    let full = render(PackSettings::COMPOSITE_ONLY, "finish-full");

    // --- With every dial off, the composite is the identity ---------------
    // ...apart from the vignette and the dither. Inside `VIGNETTE_START` the
    // vignette is exactly 1.0, so what is left is the gamma round trip and a
    // +-half-quantum dither: no pixel may move by more than one code. A
    // second tonemap, an exposure that ignored `exposure_adapt`, shafts that
    // ignored `shaft_intensity` or a saturation push would all fail this.
    let mut worst_centre = 0;
    let mut worst_ratio = f64::INFINITY;
    for y in 0..SIZE {
        for x in 0..SIZE {
            for c in 0..3 {
                let input = channel(&color, x, y, c);
                let output = channel(&neutral, x, y, c);
                if vignette_radius(x, y) < VIGNETTE_START {
                    worst_centre = worst_centre.max((output - input).abs());
                } else {
                    assert!(
                        output <= input + 1,
                        "the vignette may only darken: ({x}, {y}) channel {c} went \
                         {input} -> {output}"
                    );
                    worst_ratio = worst_ratio.min(output as f64 / input as f64);
                }
            }
        }
    }
    eprintln!(
        "DIAGNOSTIC ferrous finishing pass, neutral: worst centre delta {worst_centre}, \
         darkest vignette ratio {worst_ratio:.3}"
    );
    assert!(
        worst_centre <= 1,
        "with every dial off the composite must pass the frame centre through \
         to within the dither (worst channel delta {worst_centre})"
    );
    // 18% in linear light at the very corner is 0.82^(1/2.2) = 0.914 on
    // screen; a quantum of slack for rounding on top.
    assert!(
        worst_ratio > 0.905 && worst_ratio < 0.95,
        "the vignette must darken the corners, and only lightly (darkest \
         output/input ratio {worst_ratio:.3})"
    );

    // --- AO darkens creases, never the sky ---------------------------------
    // Sky pixels must come out byte-identical with AO on and off. Two things
    // guarantee it — the AO filter writes exactly 1.0 on sky
    // (`ao_blur.slang`), and the composite's own `sky_mask` gate — and this
    // checks the end result, so it fails only if both go (removing the gate
    // alone was tried and passes). Over geometry, occlusion can only remove
    // light.
    let mut sky_moved = 0;
    let mut brightened = 0;
    for y in 0..SIZE {
        for x in 0..SIZE {
            for c in 0..3 {
                let without = channel(&neutral, x, y, c);
                let with = channel(&ao_only, x, y, c);
                if is_sky_pixel(&depth, x, y) && with != without {
                    sky_moved += 1;
                }
                if with > without + 1 {
                    brightened += 1;
                }
            }
        }
    }
    assert_eq!(sky_moved, 0, "AO must not touch a single sky pixel");
    assert_eq!(brightened, 0, "AO may only darken");

    // The crease where the block stands on the ground — the block's bottom
    // rows and the ground row in front of them — against a stretch of open
    // ground with nothing standing on it. Measured on the pinned lavapipe:
    // 11.8 luma in the crease, 0.1 on the open ground.
    let crease =
        |x: u32, y: u32| (22..50).contains(&x) && (BLOCK_BOTTOM - 4..BLOCK_BOTTOM + 1).contains(&y);
    let open_ground = |x: u32, y: u32| (2..14).contains(&x) && (100..116).contains(&y);
    let crease_darkening = mean_luma_gain(&neutral, &ao_only, crease);
    let open_darkening = mean_luma_gain(&neutral, &ao_only, open_ground);
    eprintln!(
        "DIAGNOSTIC ferrous finishing pass, AO: crease darkened {crease_darkening:.2}, \
         open ground {open_darkening:.2}"
    );
    assert!(
        crease_darkening > 8.0,
        "AO must visibly darken the crease where the block meets the ground \
         (darkened by {crease_darkening:.2} luma)"
    );
    assert!(
        open_darkening < crease_darkening * 0.25,
        "AO must leave open, flat ground nearly alone compared with the crease \
         (open {open_darkening:.2} vs crease {crease_darkening:.2})"
    );

    // --- Bloom brightens around bright pixels ------------------------------
    let darkened = bloom_only
        .pixels
        .iter()
        .zip(&neutral.pixels)
        .filter(|(with, without)| (**with as i32) < (**without as i32) - 1)
        .count();
    assert_eq!(darkened, 0, "bloom may only add light");

    // Where the light comes from: the same bloom-only render over a frame
    // whose disc and cloud band are plain sky. Every pixel outside those two
    // features has identical colour, depth and vignette in both, so the
    // difference there is exactly the glow the highlights spread. Measured
    // on the pinned lavapipe: +2.4 luma in a ring around the disc, +2.5 in
    // the strip above the cloud, +0.1 on ground 70+ pixels away. (The
    // pale sky and ground themselves sit in the threshold's knee and glow a
    // little on their own; that is identical in both renders.)
    let plain = render_ferrous_with(
        &game_color_fixture(false),
        &depth,
        &camera,
        PackSettings {
            ao_intensity: 0.0,
            ..PackSettings::COMPOSITE_ONLY
        },
        "finish-bloom-plain",
    );
    let off_highlight = |x: u32, y: u32| !in_disc(x, y) && !in_cloud(x, y);
    // A ring of sky just outside the disc, clear of the cloud band's rows.
    let disc_halo = |x: u32, y: u32| {
        let d = disc_distance(x, y);
        d > DISC_RADIUS + 1.0 && d < DISC_RADIUS + 5.0 && !(18..30).contains(&y)
    };
    // The strip of sky just above the cloud band.
    let cloud_halo = |x: u32, y: u32| (12..56).contains(&x) && (12..17).contains(&y);
    // Ground far from both: the bottom quarter of the frame.
    let far = |x: u32, y: u32| (16..112).contains(&x) && (100..124).contains(&y);
    let disc_glow = mean_luma_gain(&bloom_only, &plain, |x, y| {
        disc_halo(x, y) && off_highlight(x, y)
    });
    let cloud_glow = mean_luma_gain(&bloom_only, &plain, cloud_halo);
    let far_glow = mean_luma_gain(&bloom_only, &plain, far);
    eprintln!(
        "DIAGNOSTIC ferrous finishing pass, bloom from the highlights: around the disc \
         +{disc_glow:.2}, above the cloud +{cloud_glow:.2}, far ground +{far_glow:.2}"
    );
    assert!(
        disc_glow > 1.5 && cloud_glow > 1.5,
        "bloom must brighten the sky around the bright disc and the cloud band \
         (disc +{disc_glow:.2}, cloud +{cloud_glow:.2} luma)"
    );
    assert!(
        far_glow < 0.5,
        "bloom must stay local to the highlights rather than lift the whole frame \
         (far ground +{far_glow:.2} vs disc +{disc_glow:.2}, cloud +{cloud_glow:.2})"
    );

    // --- And together: the sky stays close to what the game drew -----------
    // Everything on, inside the vignette-free centre and clear of the
    // highlights and their halos: nothing but a little bloom on top of the
    // game's own sky, which already sits in the threshold's knee. Measured
    // at 4 codes on the pinned lavapipe; the old pack's sky repaint moved
    // the same pixels by over 30.
    let mut worst_sky = 0;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let clear = is_sky_pixel(&depth, x, y)
                && vignette_radius(x, y) < VIGNETTE_START
                && disc_distance(x, y) > DISC_RADIUS + 12.0
                && !(4..44).contains(&y);
            if !clear {
                continue;
            }
            for c in 0..3 {
                let delta = (channel(&full, x, y, c) - channel(&color, x, y, c)).abs();
                worst_sky = worst_sky.max(delta);
            }
        }
    }
    eprintln!("DIAGNOSTIC ferrous finishing pass, full: worst plain-sky delta {worst_sky}");
    assert!(
        worst_sky <= 5,
        "with everything on, plain sky away from any highlight must stay close to \
         the game's own sky (worst channel delta {worst_sky})"
    );
}

// ---------------------------------------------------------------------------
// Light shafts
// ---------------------------------------------------------------------------
// `shaft_mask` + `shafts`: a radial blur of open, bright sky toward the light's
// projected screen position. Each claim is isolated the same way the
// finishing-pass claims above are: the same fixture rendered with every dial
// off and with only `shaft_intensity` on, so the difference is the shafts
// and nothing else.

/// The placeholder camera's view-space direction through the centre of
/// fixture pixel `(x, y)`: the inverse of `project_direction_to_uv` in
/// `common.slang`, built from the same `perspective_reversed_z` parameters
/// `CameraUniforms::placeholder` uses (70 degree vertical fov, 16:9).
fn view_direction_through_pixel(x: f32, y: f32) -> [f32; 3] {
    let f = 1.0 / (70.0f32.to_radians() * 0.5).tan();
    let sx = f / (16.0 / 9.0);
    let sy = f;
    let ndc_x = (x + 0.5) / SIZE as f32 * 2.0 - 1.0;
    let ndc_y = 1.0 - (y + 0.5) / SIZE as f32 * 2.0;
    let v = [ndc_x / sx, ndc_y / sy, -1.0];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

fn negate(v: [f32; 3]) -> [f32; 3] {
    [-v[0], -v[1], -v[2]]
}

/// The placeholder camera with the sun sitting exactly on the fixture's
/// bright disc, about 22 degrees above the horizon. The view matrix is the
/// identity, so the world and view directions are the same vector.
fn sun_on_disc_camera() -> CameraUniforms {
    let sun = view_direction_through_pixel(DISC_CENTRE.0, DISC_CENTRE.1);
    CameraUniforms {
        sun_direction: sun,
        sun_view_direction: sun,
        ..CameraUniforms::placeholder()
    }
}

/// [`synthetic_game_depth`] with a large slab of near geometry standing in
/// front of the whole upper-right sky, sun included. `game_color` is left as
/// it is, so the disc still *looks* bright: only the depth says something
/// covers it, which is the occlusion the mask has to respect.
fn depth_with_sun_covered() -> RgbaImage {
    let mut image = synthetic_game_depth();
    for y in 0..HORIZON {
        for x in 40..SIZE {
            let code = ground_code(BLOCK_BOTTOM - 1);
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 3].copy_from_slice(&[code, code, code]);
        }
    }
    image
}

/// Sky near the sun and the ground straight below it: where the shafts
/// should be. The disc itself is excluded: it is already near white.
fn sun_side(x: u32, y: u32) -> bool {
    (64..128).contains(&x) && y < 96 && disc_distance(x, y) > DISC_RADIUS + 1.0
}

/// The opposite corner of the frame from the sun: open ground, far away.
fn far_side(x: u32, y: u32) -> bool {
    x < 40 && (88..128).contains(&y)
}

#[test]
fn ferrous_light_shafts_come_from_the_sun_and_are_occluded() {
    require_gpu!();
    let color = synthetic_game_color();
    let depth = synthetic_game_depth();
    let camera = sun_on_disc_camera();
    let render = |depth: &RgbaImage, settings: PackSettings, label: &str| {
        let image = render_ferrous_with(&color, depth, &camera, settings, label);
        assert_no_black_pixels(&image, label);
        image
    };
    let neutral = render(&depth, PackSettings::NEUTRAL, "shafts-neutral");
    let shafts = render(&depth, PackSettings::SHAFTS_ONLY, "shafts-open");

    // Shafts are light: they add, everywhere.
    let darkened = shafts
        .pixels
        .iter()
        .zip(&neutral.pixels)
        .filter(|(with, without)| (**with as i32) < (**without as i32) - 1)
        .count();
    assert_eq!(darkened, 0, "light shafts may only add light");

    // Concentrated on the sun's side of the frame, nothing on the far side.
    let near_gain = mean_luma_gain(&shafts, &neutral, sun_side);
    let far_gain = mean_luma_gain(&shafts, &neutral, far_side);
    eprintln!("DIAGNOSTIC ferrous light shafts: sun side +{near_gain:.2}, far side +{far_gain:.2}");
    assert!(
        near_gain > 3.0,
        "the sun on screen must throw visible shafts around it (sun side +{near_gain:.2} luma)"
    );
    assert!(
        far_gain < near_gain * 0.15,
        "shafts must come from the sun, not lift the whole frame (far side \
         +{far_gain:.2} vs sun side +{near_gain:.2})"
    );

    // A pixel's shafts come from the sky between it and the sun, so the
    // brightest gain sits right beside the disc and falls off with distance.
    let ring = |lo: f32, hi: f32| {
        move |x: u32, y: u32| {
            let d = disc_distance(x, y);
            d > lo && d < hi
        }
    };
    let close = mean_luma_gain(
        &shafts,
        &neutral,
        ring(DISC_RADIUS + 1.0, DISC_RADIUS + 8.0),
    );
    let farther = mean_luma_gain(&shafts, &neutral, ring(40.0, 56.0));
    eprintln!(
        "DIAGNOSTIC ferrous light shafts: beside the disc +{close:.2}, 40-56 px out +{farther:.2}"
    );
    assert!(
        close > farther,
        "shafts must be strongest near the sun (beside +{close:.2}, farther out +{farther:.2})"
    );

    // Cover the sun with geometry. The colour image is unchanged, so the
    // disc is still bright; only depth says it is hidden. The shafts must go
    // with it — brightness alone must never make a shaft.
    let covered_depth = depth_with_sun_covered();
    let covered_neutral = render(
        &covered_depth,
        PackSettings::NEUTRAL,
        "shafts-covered-neutral",
    );
    let covered = render(&covered_depth, PackSettings::SHAFTS_ONLY, "shafts-covered");
    let covered_gain = mean_luma_gain(&covered, &covered_neutral, sun_side);
    eprintln!(
        "DIAGNOSTIC ferrous light shafts: sun side open +{near_gain:.2}, covered +{covered_gain:.2}"
    );
    assert!(
        covered_gain < near_gain * 0.15,
        "geometry in front of the sun must block its shafts (covered +{covered_gain:.2} vs \
         open +{near_gain:.2})"
    );
}

#[test]
fn ferrous_light_shafts_follow_the_light_and_fade_out_of_view() {
    require_gpu!();
    let color = synthetic_game_color();
    let depth = synthetic_game_depth();
    let on_disc = view_direction_through_pixel(DISC_CENTRE.0, DISC_CENTRE.1);
    let render = |camera: &CameraUniforms, settings: PackSettings, label: &str| {
        let image = render_ferrous_with(&color, &depth, camera, settings, label);
        assert_no_black_pixels(&image, label);
        image
    };
    // Every dial off: the frame no light can change.
    let neutral = render(
        &CameraUniforms::placeholder(),
        PackSettings::NEUTRAL,
        "shafts-follow-neutral",
    );

    // Sun behind the camera, high in the sky: nothing, to the byte.
    let behind = render(
        &CameraUniforms {
            sun_direction: on_disc,
            sun_view_direction: negate(on_disc),
            ..CameraUniforms::placeholder()
        },
        PackSettings::SHAFTS_ONLY,
        "shafts-behind",
    );
    assert_eq!(
        behind, neutral,
        "with the sun behind the camera the shafts must be exactly zero"
    );

    // Sun below the horizon: it is night, so the light is the moon, which
    // is opposite the sun and so behind the camera here. Nothing either,
    // though the sun's own direction points straight at the disc.
    let set = render(
        &CameraUniforms {
            sun_direction: [on_disc[0], -on_disc[1], on_disc[2]],
            sun_view_direction: on_disc,
            ..CameraUniforms::placeholder()
        },
        PackSettings::SHAFTS_ONLY,
        "shafts-set",
    );
    assert_eq!(
        set, neutral,
        "a sun below the horizon must throw no shafts, wherever it projects"
    );

    // The moon on the disc: shafts, but weaker than the sun's.
    let sun = render(
        &sun_on_disc_camera(),
        PackSettings::SHAFTS_ONLY,
        "shafts-sun",
    );
    let moon = render(
        &CameraUniforms {
            sun_direction: negate(on_disc),
            sun_view_direction: negate(on_disc),
            ..CameraUniforms::placeholder()
        },
        PackSettings::SHAFTS_ONLY,
        "shafts-moon",
    );
    let sun_gain = mean_luma_gain(&sun, &neutral, sun_side);
    let moon_gain = mean_luma_gain(&moon, &neutral, sun_side);
    eprintln!("DIAGNOSTIC ferrous light shafts: sun +{sun_gain:.2}, moon +{moon_gain:.2}");
    assert!(
        moon_gain > 0.5 && moon_gain < sun_gain * 0.6,
        "the moon must throw shafts of its own, clearly weaker than the sun's \
         (moon +{moon_gain:.2}, sun +{sun_gain:.2})"
    );

    // The same sun mirrored to the left of the frame: the shafts move with it.
    let mirrored = render(
        &CameraUniforms {
            sun_direction: [-on_disc[0], on_disc[1], on_disc[2]],
            sun_view_direction: [-on_disc[0], on_disc[1], on_disc[2]],
            ..CameraUniforms::placeholder()
        },
        PackSettings::SHAFTS_ONLY,
        "shafts-mirrored",
    );
    let left = |x: u32, y: u32| x < 64 && y < 96;
    let right = |x: u32, y: u32| x >= 64 && y < 96;
    let (sun_left, sun_right) = (
        mean_luma_gain(&sun, &neutral, left),
        mean_luma_gain(&sun, &neutral, right),
    );
    let (mirror_left, mirror_right) = (
        mean_luma_gain(&mirrored, &neutral, left),
        mean_luma_gain(&mirrored, &neutral, right),
    );
    eprintln!(
        "DIAGNOSTIC ferrous light shafts, left/right: sun on the right +{sun_left:.2}/+{sun_right:.2}, \
         mirrored +{mirror_left:.2}/+{mirror_right:.2}"
    );
    assert!(
        sun_right > sun_left * 2.0 && mirror_left > mirror_right * 2.0,
        "the shafts must sit on the sun's side of the frame (sun on the right: \
         +{sun_left:.2} left, +{sun_right:.2} right; mirrored: +{mirror_left:.2} left, \
         +{mirror_right:.2} right)"
    );

    // Swinging the sun from on screen to well off it fades the shafts out
    // smoothly rather than cutting them. The disc sits about 33 degrees right
    // of centre and the frame's half-width is about 51, so the sun is still
    // inside the frame after the 8 and 16 degree swings (full strength: the
    // shafts barely change), just outside it after 24 (part way through the
    // off-screen fade), and long gone at 100 (exactly nothing). Over the
    // fixture without its disc and cloud band, so that what the shafts are
    // made of does not change as the sun moves; only where it sits does.
    let plain = game_color_fixture(false);
    let plain_neutral = render_ferrous_with(
        &plain,
        &depth,
        &CameraUniforms::placeholder(),
        PackSettings::NEUTRAL,
        "shafts-swing-neutral",
    );
    let mut gains = Vec::new();
    for (index, swing_degrees) in [0.0f32, 8.0, 16.0, 24.0, 100.0].into_iter().enumerate() {
        let (s, c) = swing_degrees.to_radians().sin_cos();
        // Rotate the on-disc direction about the view's Y axis, away from
        // the frame centre (toward +X, the disc's side).
        let dir = [
            c * on_disc[0] - s * on_disc[2],
            on_disc[1],
            s * on_disc[0] + c * on_disc[2],
        ];
        let frame = render_ferrous_with(
            &plain,
            &depth,
            &CameraUniforms {
                sun_direction: dir,
                sun_view_direction: dir,
                ..CameraUniforms::placeholder()
            },
            PackSettings::SHAFTS_ONLY,
            &format!("shafts-swing-{index}"),
        );
        if swing_degrees >= 100.0 {
            assert_eq!(
                frame, plain_neutral,
                "a sun 100 degrees off to the side throws nothing"
            );
        }
        let gain = mean_luma_gain(&frame, &plain_neutral, |_, y| y < 96);
        eprintln!("DIAGNOSTIC ferrous light shafts, swung {swing_degrees} degrees: +{gain:.3}");
        gains.push(gain);
    }
    let on_screen = gains[0];
    assert!(
        gains[1..3]
            .iter()
            .all(|gain| (gain - on_screen).abs() < on_screen * 0.1),
        "while the sun stays in frame its shafts must hold their strength (gains {gains:.3?})"
    );
    assert!(
        gains[3] > on_screen * 0.2 && gains[3] < on_screen * 0.8,
        "a sun just past the frame edge must be part way through its fade, neither \
         cut off nor still at full strength (gains {gains:.3?})"
    );
}

// ---------------------------------------------------------------------------
// Eye adaptation
// ---------------------------------------------------------------------------
// `exposure` meters the frame through the bloom pyramid's alpha and eases a
// clamped exposure toward a target; the composite applies it. Uniform frames
// make the claims exact: with nothing but one grey everywhere, the metered
// luminance is that grey, and every other term is constant.

/// A uniform `game_color` of one grey code, with a centred `patch` square of
/// another (`None`: no patch).
fn uniform_game_color(code: u8, patch: Option<(u8, u32)>) -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let value = match patch {
                Some((patch_code, half))
                    if (SIZE / 2 - half..SIZE / 2 + half).contains(&x)
                        && (SIZE / 2 - half..SIZE / 2 + half).contains(&y) =>
                {
                    patch_code
                }
                _ => code,
            };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    image
}

/// Mean ratio of linear-light luminance, `a / b`, over the vignette-free
/// centre, excluding a centred square of half-width `exclude`. The display
/// codes are decoded with the composite's own 2.2.
fn linear_gain(a: &RgbaImage, b: &RgbaImage, exclude: u32) -> f64 {
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    let lo = SIZE / 2 - exclude;
    let hi = SIZE / 2 + exclude;
    for y in 0..SIZE {
        for x in 0..SIZE {
            if vignette_radius(x, y) >= VIGNETTE_START
                || ((lo..hi).contains(&x) && (lo..hi).contains(&y))
            {
                continue;
            }
            sum_a += (luma_at(a, x, y) / 255.0).powf(2.2);
            sum_b += (luma_at(b, x, y) / 255.0).powf(2.2);
        }
    }
    sum_a / sum_b
}

#[test]
fn ferrous_eye_adaptation_is_mild_and_two_sided() {
    require_gpu!();
    let depth = synthetic_game_depth();
    let camera = CameraUniforms::placeholder();
    let pair = |color: &RgbaImage, label: &str| {
        let off = render_ferrous_with(color, &depth, &camera, PackSettings::NEUTRAL, label);
        let on = render_ferrous_with(
            color,
            &depth,
            &camera,
            PackSettings::EXPOSURE_ONLY,
            &format!("{label}-adapted"),
        );
        assert_no_black_pixels(&on, label);
        (off, on)
    };

    // A cave: everything dark. Brightened, up to the clamp and no further.
    let (dark_off, dark_on) = pair(&uniform_game_color(30, None), "exposure-dark");
    let dark_gain = linear_gain(&dark_on, &dark_off, 0);
    // A snowfield: everything bright. Darkened, down to the clamp.
    let (bright_off, bright_on) = pair(&uniform_game_color(245, None), "exposure-bright");
    let bright_gain = linear_gain(&bright_on, &bright_off, 0);
    // Ordinary daylight: a mid grey, and the standard fixture's pale day.
    let (mid_off, mid_on) = pair(&uniform_game_color(150, None), "exposure-mid");
    let (day_off, day_on) = pair(&synthetic_game_color(), "exposure-day");
    eprintln!(
        "DIAGNOSTIC ferrous eye adaptation, linear gain: dark {dark_gain:.3}, \
         bright {bright_gain:.3}"
    );
    assert!(
        dark_gain > 1.35 && dark_gain < 1.56,
        "a dark frame must brighten, mildly: toward, and not past, the 1.5x clamp \
         (linear gain {dark_gain:.3})"
    );
    assert!(
        bright_gain < 0.88 && bright_gain > 0.76,
        "a bright frame must darken, mildly: toward, and not past, the 0.8x clamp \
         (linear gain {bright_gain:.3})"
    );
    assert_eq!(
        mid_on, mid_off,
        "a mid-grey frame is ordinary daylight and must be left exactly alone"
    );
    assert_eq!(
        day_on, day_off,
        "the standard pale-day fixture is ordinary daylight and must be left exactly alone"
    );

    // Highlights do not blow out: a bright patch in a dark frame. The frame
    // still meters as dark and its surround brightens by the full gain, but
    // the shoulder hands the patch only a sliver of it (the shoulder is
    // exactly 1.0 at white), so it stays well short of clipping. A plain
    // multiply would put this patch's linear value at 1.5 x 0.84 = 1.26,
    // over white.
    let (torch_off, torch_on) = pair(&uniform_game_color(30, Some((235, 8))), "exposure-torch");
    let surround_gain = linear_gain(&torch_on, &torch_off, 10);
    let mut patch_on = 0.0;
    let mut patch_off = 0.0;
    let mut brightest = 0;
    for y in SIZE / 2 - 6..SIZE / 2 + 6 {
        for x in SIZE / 2 - 6..SIZE / 2 + 6 {
            patch_on += (luma_at(&torch_on, x, y) / 255.0).powf(2.2);
            patch_off += (luma_at(&torch_off, x, y) / 255.0).powf(2.2);
            for c in 0..3 {
                brightest = brightest.max(channel(&torch_on, x, y, c));
            }
        }
    }
    let patch_gain = patch_on / patch_off;
    eprintln!(
        "DIAGNOSTIC ferrous eye adaptation, bright patch in a dark frame: surround gain \
         {surround_gain:.3}, patch gain {patch_gain:.3}, brightest patch code {brightest}"
    );
    assert!(
        surround_gain > 1.3,
        "the dark surround must still brighten (linear gain {surround_gain:.3})"
    );
    assert!(
        patch_gain < 1.1 && brightest < 250,
        "a highlight in a dark frame must not be pushed toward clipping (patch linear \
         gain {patch_gain:.3}, brightest code {brightest})"
    );
}

#[test]
fn ferrous_eye_adaptation_eases_in_over_time() {
    require_gpu!();
    let depth = synthetic_game_depth();
    let dark = uniform_game_color(30, None);
    let bright = uniform_game_color(245, None);
    let at = |seconds: f32| CameraUniforms {
        time_seconds: seconds,
        ..CameraUniforms::placeholder()
    };
    let settings = PackSettings::EXPOSURE_ONLY;

    // What the dark frame looks like fully adapted: a fresh executor snaps to
    // its target on its first frame.
    let dark_settled = render_ferrous_with(&dark, &depth, &at(0.0), settings, "ease-settled");

    // Adapted to a bright frame (0.8x), then a cut to a dark one (target
    // 1.5x) one 60 Hz frame later: the exposure has barely moved, so the
    // dark frame comes out at nearly 0.8/1.5 of its settled brightness. The
    // dark direction is the one measured because it is free of the shoulder:
    // a dark frame's luminance is far below where the shoulder bends, so its
    // linear brightness is the exposure itself. Then time stands still for a
    // frame (a paused game): nothing moves at all. Then ten seconds in
    // quarter-second steps (the longest step the ease takes at once): settled.
    let one_frame = 10.0 + 1.0 / 60.0;
    let mut frames: Vec<(&RgbaImage, CameraUniforms)> = vec![
        (&bright, at(10.0)),
        (&dark, at(one_frame)),
        (&dark, at(one_frame)),
    ];
    for step in 1..=40 {
        frames.push((&dark, at(one_frame + step as f32 * 0.25)));
    }
    let images = render_ferrous_sequence(&frames, &depth, settings, "ease");
    let first_dark = &images[1];
    let paused = &images[2];
    let halfway = &images[3 + 3];
    let settled = images.last().expect("frames rendered");

    let lag = linear_gain(first_dark, &dark_settled, 0);
    let one_second = linear_gain(halfway, &dark_settled, 0);
    eprintln!(
        "DIAGNOSTIC ferrous eye adaptation, cut from bright to dark: {lag:.3}x the settled \
         exposure one frame later, {one_second:.3}x after a second"
    );
    assert!(
        lag < 0.6,
        "one frame after a cut from bright to dark the exposure must still be near the \
         bright frame's (got {lag:.3}x the settled dark exposure, 0.8/1.5 = 0.53 is no \
         movement at all)"
    );
    assert!(
        one_second > lag + 0.1 && one_second < 0.95,
        "a second later the exposure must be on its way, but not there yet ({one_second:.3}x)"
    );
    assert_eq!(
        paused, first_dark,
        "with no time elapsed the exposure must not move"
    );
    let mut worst = 0;
    for (a, b) in settled.pixels.iter().zip(&dark_settled.pixels) {
        worst = worst.max((*a as i32 - *b as i32).abs());
    }
    assert!(
        worst <= 1,
        "after ten seconds the exposure must have settled where a fresh start puts it \
         (worst channel delta {worst})"
    );
}

// ---------------------------------------------------------------------------
// The AO blur's edge preservation
// ---------------------------------------------------------------------------
// The comb assertion above pins that the blur *smooths*. Smoothing is the easy
// half: a constant-weight Gaussian would score it just as well, and better.
// The claim the cross-bilateral kernel actually makes is that it smooths
// **without bleeding occlusion across a silhouette**, and nothing in the
// standard fixture can separate those two — every boundary in it is also a
// change of material, a change of bloom and a change of vignette radius, so
// any luma difference across one has several plausible authors.
//
// So this pair of frames is built to have exactly one. Both use a flat,
// uniform `game_color`, so the bloom, the vignette and the composite's
// brightness-keyed AO strength are pixel-identical between them by
// construction. Neither contains a sky pixel, so `composite`'s `sky_mask`
// gate is inert. The two frames differ in one respect: one has a vertical
// depth step down the middle of the screen, the other is a single flat
// plane.
//
// Everything left of the step is at the same depth in both frames, and it is
// the NEAR side, so the far half cannot occlude it — `ssao.slang` drops a tap
// whose offset points away from the surface normal, and every tap across the
// step points backwards. The near half's own occlusion is therefore identical
// in the two frames before the blur runs. Any difference the blur leaves
// behind is the far half's occlusion having crossed the step, which is the one
// thing the depth weight exists to forbid.

/// Reversed-Z codes for the step fixture. Higher code is nearer. Chosen so the
/// two surfaces sit ~0.08 view units apart under the placeholder camera: close
/// enough that the AO spiral's range falloff (`AO_RADIUS`, 0.25 view units)
/// finds strong occlusion on the far side, and comfortably beyond
/// `ao_edge_limit` at that depth (~0.043), so the step is unambiguously an edge
/// to both the AO pass and its filter.
const STEP_NEAR_CODE: u8 = 40;
const STEP_FAR_CODE: u8 = 32;
/// First column of the far half.
const STEP_X: u32 = 64;
/// `AO_BLUR_RADIUS` from `packs/ferrous/shaders/ao_blur.slang`. There is no way
/// for a test to read a shader constant, so this is a copy; it is used only to
/// size the measured strips, and if it drifts from the shader the effect is a
/// less well-aimed measurement, not a wrong one.
const AO_BLUR_REACH: u32 = 3;

/// Flat mid-grey. Not a feature in sight: the point of this fixture is that
/// `game_color` contributes the same constant to both frames, so it cannot
/// author any difference between them.
fn flat_game_color() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for px in image.pixels.chunks_exact_mut(4) {
        px.copy_from_slice(&[160, 160, 160, 255]);
    }
    image
}

/// One plane if `with_step` is false; two planes meeting at a hard vertical
/// silhouette down column [`STEP_X`] if it is true. No sky anywhere — every
/// code is far above `SKY_DEPTH_EPS` — so `composite`'s sky gate is inert and
/// cannot contribute a difference either.
fn step_game_depth(with_step: bool) -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let code = if with_step && x >= STEP_X {
                STEP_FAR_CODE
            } else {
                STEP_NEAR_CODE
            };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[code, code, code, 255]);
        }
    }
    image
}

#[test]
fn ferrous_ao_blur_does_not_bleed_across_a_silhouette() {
    require_gpu!();

    let color = flat_game_color();
    let stepped = render_ferrous_over(&color, &step_game_depth(true), "ao-edge-step");
    let flat = render_ferrous_over(&color, &step_game_depth(false), "ao-edge-flat");

    // Rows well inside the frame, so no strip reads bloom or vignette
    // behaviour peculiar to a border.
    let rows = 32..SIZE - 32;
    // Four columns either side of the step: the blur's radius exactly, so this
    // is the whole region a same-radius Gaussian could contaminate.
    let near_strip = STEP_X - AO_BLUR_REACH..STEP_X;
    let far_strip = STEP_X..STEP_X + AO_BLUR_REACH;

    let near_stepped = mean_luma_rect(&stepped, near_strip.clone(), rows.clone());
    let near_flat = mean_luma_rect(&flat, near_strip, rows.clone());
    let far_stepped = mean_luma_rect(&stepped, far_strip.clone(), rows.clone());
    let far_flat = mean_luma_rect(&flat, far_strip, rows);

    // The far side's real occlusion, in luma. This is the signal the near side
    // must receive none of, and asserting on it first keeps the test from
    // passing vacuously: if the fixture ever stopped generating AO, the leak
    // would trivially be zero and the real assertion would be worthless.
    let far_darkening = far_flat - far_stepped;
    // The near side's leak, in the same units and over an equally wide strip.
    let near_leak = near_flat - near_stepped;

    eprintln!(
        "DIAGNOSTIC ao-blur edge: far strip {far_flat:.2} -> {far_stepped:.2} \
         (occlusion {far_darkening:.2}); near strip {near_flat:.2} -> \
         {near_stepped:.2} (leak {near_leak:.2})"
    );

    assert!(
        far_darkening > 8.0,
        "the fixture must actually occlude the far side of the step, or this \
         test proves nothing (far strip {far_flat:.2} flat vs {far_stepped:.2} \
         stepped)"
    );

    // The real claim. Expressed as a fraction of the far side's own occlusion
    // rather than as an absolute, so it stays meaningful if the AO constants
    // are ever retuned: what is asserted is that essentially none of that
    // occlusion crossed the step, not that some absolute luma held.
    //
    // A constant-weight blur of this radius puts roughly a seventh of the far
    // side's occlusion onto the near column adjacent to the step, and a
    // smaller share on each column behind it — well over a tenth of
    // `far_darkening` averaged across the strip, an order of magnitude past
    // this bound. Replace `ao_blur.slang`'s depth weight with 1.0 and this is
    // the assertion that fails.
    let leak_fraction = near_leak.abs() / far_darkening;
    assert!(
        leak_fraction < 0.01,
        "AO must not cross a depth step: the near side of the silhouette is at \
         identical depth in both frames and cannot be occluded by the far half, \
         so its luma must not move (leak {near_leak:.2} luma, {:.1}% of the far \
         side's {far_darkening:.2} of real occlusion)",
        leak_fraction * 100.0
    );
}

// ---------------------------------------------------------------------------
// Scale and format actually reaching the executor, for this pack specifically
// ---------------------------------------------------------------------------
// `pack_scale.rs` and `pack_format.rs` prove the *mechanism* end to end on
// small fixture packs built for exactly that purpose. Neither one runs
// `packs/ferrous`, so neither would notice if a future edit to this pack's
// own `pack.toml` dropped a `scale`/`format` line, or if `PackExecutor`
// somehow special-cased ferrous's own resource names. The plan-level
// assertion earlier in this file (in
// `ferrous_pack_executes_end_to_end_on_a_real_device`) proves the manifest
// parses and wires the declarations onto the plan; it says nothing about
// whether `PackExecutor::build` actually acts on them, because
// `plan_execution` never touches a device. This test closes that gap by
// asking a real, built `PackExecutor` for the real bytes it created ferrous's
// own named resources at, through `PackExecutor::intermediate_image_info` —
// added for exactly this — rather than inferring it indirectly from pixels.
#[test]
fn ferrous_scale_and_format_declarations_reach_the_executor() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&ferrous_pack_dir(), &compiler).expect("ferrous pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-ferrous-scale-format-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("ferrous wires by name");

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &rows_reversed(&synthetic_game_color()));
    let mut game_depth = upload_texture(runtime, &rows_reversed(&synthetic_game_depth()));
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let external_inputs = BTreeMap::from([
        ("game_color".to_owned(), game_color.view),
        ("game_depth".to_owned(), game_depth.view),
    ]);
    let output = OutputTarget {
        view: target.view,
        format: vk::Format::R8G8B8A8_UNORM,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    let executor = PackExecutor::new(
        &ctx,
        &plan,
        &pack.modules,
        vk::Extent2D {
            width: SIZE,
            height: SIZE,
        },
        &external_inputs,
        &BTreeMap::new(),
        &CameraUniforms::placeholder(),
        &output,
    )
    .expect("plan instantiates on the device");

    // Half of 128 is exact, so there is no div_ceil rounding to account for
    // here — `Scale::scale_dim`'s own rounding rule is unit-tested directly
    // in `pack-format`, this test only needs a size where half-scale's
    // answer is unambiguous.
    let full = vk::Extent2D {
        width: SIZE,
        height: SIZE,
    };
    let half = vk::Extent2D {
        width: SIZE / 2,
        height: SIZE / 2,
    };
    let quarter = vk::Extent2D {
        width: SIZE / 4,
        height: SIZE / 4,
    };
    const RGBA16F: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
    const R16F: vk::Format = vk::Format::R16_SFLOAT;
    const R8: vk::Format = vk::Format::R8_UNORM;

    // If the executor ignored `scale = "half"` on the AO chain, the two bloom
    // chains and the shafts, or `scale = "quarter"` on the shaft mask, those would come
    // back `(full, ...)` instead — an ignored `scale` ALWAYS degenerates to
    // the frame's own extent, per `scale_extent`'s default-`Full` behaviour,
    // so this is not a fragile a priori guess at what "ignored" would look
    // like. If the executor ignored `format = "r8_unorm"` on the four mask
    // resources or `format = "r16_float"` on the shafts, every one of these
    // would come back `RGBA16F` — the executor's own manifest-default format.
    //
    // `ao_depth_history`, `ao_history`, `exposure` and `aa_history` are deliberately NOT in
    // this list: `intermediate_image_info` only searches `PackExecutor`'s
    // `self.intermediates`, and a `history`-flagged resource is built into
    // `self.history` instead (two physical images, cleared on creation —
    // see `PackExecutor::build`'s own branch on `resource.history`), so
    // `intermediate_image_info` correctly returns `None` for either name.
    // Their `scale`/`format` declarations are proven to reach the *plan*
    // correctly by `ferrous_pack_executes_end_to_end_on_a_real_device`'s own
    // assertion above; nothing in `PackExecutor` yet exposes a history
    // resource's real device extent/format the way this method does for a
    // plain intermediate, and adding that accessor is out of scope here.
    let cases: &[(&str, vk::Extent2D, vk::Format)] = &[
        ("ao_mask", half, R8),
        ("ao_blurred_h", half, R8),
        ("ao_blurred", half, R8),
        ("bloom_down", half, RGBA16F),
        ("bloom", half, RGBA16F),
        ("shaft_mask", quarter, R8),
        ("shafts", half, R16F),
        ("aa_fxaa", full, RGBA16F),
    ];
    for (name, expected_extent, expected_format) in cases {
        let (extent, format) = executor
            .intermediate_image_info(name)
            .unwrap_or_else(|| panic!("executor has no intermediate named {name:?}"));
        assert_eq!(
            extent, *expected_extent,
            "{name}: executor created this resource at the wrong extent \
             (frame is {full:?}, half-scale is {half:?})"
        );
        assert_eq!(
            format, *expected_format,
            "{name}: executor created this resource with the wrong format"
        );
    }

    // The bloom chains really were created with their declared depth: one
    // image each, carrying every level, and no image for any level name.
    assert_eq!(executor.intermediate_mip_levels("bloom_down"), Some(6));
    assert_eq!(executor.intermediate_mip_levels("bloom"), Some(5));
    assert_eq!(executor.intermediate_mip_levels("bloom_down_mip1"), None);
    assert_eq!(executor.intermediate_mip_levels("ao_mask"), Some(1));

    let mut executor = executor;
    // SAFETY: nothing was executed, so no in-flight work references these
    // objects — building the executor is enough to prove image creation;
    // running the schedule is proven by every other test in this file.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    std::fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------------
// Temporal AO: the point of this whole change
// ---------------------------------------------------------------------------
// Everything above proves the pack still runs and still behaves per-frame.
// Neither test below existed before this change, and neither is optional:
// a history mechanism that is merely *read* (rather than proven to help) is
// unfalsifiable — the same code would pass with `HISTORY_WEIGHT` at 0.0 — and
// a temporal filter that is never proven to *reject* is a silent smearing
// hazard the moment anything in frame changes. This pair closes both gaps on
// a real device: one measures noise before versus after several frames of
// accumulation, the other manufactures a real disocclusion (an object
// leaving, plus a small real camera yaw) and checks the newly-revealed
// surface does not carry the thing that used to occlude it.

/// Rotation about world Y (row-major, matching [`Mat4`] and
/// [`raycast_rotation_x`]'s own convention) — used only to give the disocclusion test below a real,
/// small camera turn between its warm-up and its cut frame, so that test
/// exercises `reproject_to_previous_frame`'s uv shift and not only its depth
/// comparison.
fn rotation_y(radians: f32) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        c, 0.0, s, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        -s, 0.0, c, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

/// As [`synthetic_game_depth`], but with the block's footprint reverted to
/// the ground ramp it stands on — the block has walked off and the ground
/// behind it, previously hidden, is what the camera now sees there. The comb
/// is untouched; this fixture is only about the block, which
/// `synthetic_game_depth`'s own doc notes is *seated* on the ground (its
/// bottom row's code equals the ground's code at that row), so its footprint
/// disappearing is a clean "surface removed, ground revealed" disocclusion
/// rather than a floating object vanishing into thin air.
fn synthetic_game_depth_without_block() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let code = if in_comb(x, y) {
                ground_code(COMB_BOTTOM - 1)
            } else if y >= HORIZON {
                ground_code(y)
            } else {
                SKY_CODE
            };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[code, code, code, 255]);
        }
    }
    image
}

/// All screen coordinates the comb fixture predicate accepts.
///
/// `comb_within_row_luma_stddev` (above) turned out to be the wrong
/// instrument for this test: it measures *spatial* spread across a row at
/// one instant, which a first pass at this test assumed was dominated by
/// the spiral's per-pixel sampling noise. A diagnostic comparison (fresh,
/// zero-history single frames at very different `time_seconds` against a
/// persistent executor's blended output — kept in this function's own doc
/// history, not in the tree) showed that assumption was wrong: two
/// independent single-frame estimates at very different rotations differ by
/// only 1-2/255 at a given comb pixel, while the *within-row* spread runs
/// several times larger — meaning most of what that metric measures is a
/// deterministic, per-column reconstruction bias tied to the comb's own
/// alternating-column geometry, not frame-to-frame sampling noise. A bias
/// that is identical every frame is exactly what an EMA over time cannot
/// remove, no matter how many frames or how well it is implemented — so a
/// test built on that metric was measuring the wrong thing, not reporting a
/// real negative result.
///
/// This collects the same pixels for a genuinely *temporal* measurement
/// instead (see `mean_temporal_stddev`): how much one fixed pixel's own
/// value moves across independent frames, which is precisely the quantity a
/// low-pass temporal filter is mathematically guaranteed to shrink whenever
/// it is actually being applied.
fn comb_pixels() -> Vec<(u32, u32)> {
    let mut pixels = Vec::new();
    for y in 0..SIZE {
        for x in 0..SIZE {
            if in_comb(x, y) {
                pixels.push((x, y));
            }
        }
    }
    pixels
}

fn luma_at(image: &RgbaImage, x: u32, y: u32) -> f64 {
    let offset = ((y * image.width + x) * 4) as usize;
    let r = image.pixels[offset] as f64;
    let g = image.pixels[offset + 1] as f64;
    let b = image.pixels[offset + 2] as f64;
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Mean, over `pixels`, of each pixel's own standard deviation across
/// `samples` — one image per point in a time series (e.g. one render per
/// distinct `time_seconds`), all at the *same* pixel grid. A temporal noise
/// measurement: how much does this one pixel's value move over the series,
/// averaged over many pixels so one unlucky/lucky pixel cannot decide the
/// result.
fn mean_temporal_stddev(samples: &[RgbaImage], pixels: &[(u32, u32)]) -> f64 {
    let mut total = 0.0;
    for &(x, y) in pixels {
        let values: Vec<f64> = samples.iter().map(|image| luma_at(image, x, y)).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        total += variance.sqrt();
    }
    total / pixels.len() as f64
}

/// Does several frames of accumulation actually reduce noise in the AO
/// estimate, measured, not asserted by construction?
///
/// A test that only proved history was *read* — sample this frame, blend in
/// whatever `prev_ao_history` holds, done — would pass at `HISTORY_WEIGHT =
/// 0.0` just as well as at 0.9: reading a value and immediately discarding it
/// is still "reading" it. The only way to tell the difference is to measure
/// the thing accumulation is supposed to buy: less noise for the same
/// per-frame sample budget, and specifically *temporal* noise (how much one
/// pixel's own value moves from frame to frame) — see `comb_pixels`'s doc
/// comment for why an earlier version of this test measured *spatial*
/// spread instead and drew the wrong conclusion from it.
///
/// Two series over the same comb pixels, at the same twenty-four
/// `time_seconds` values (so `ssao.slang`'s per-frame rotation — see
/// `hash_pixel_frame` — visits the same twenty-four draws in both):
///
///   * `raw`: one independent, freshly built executor per sample, each
///     executed exactly once. `ao_temporal.slang`'s "no history yet" branch
///     (see its own doc comment) is taken on every single sample, so this
///     is `ssao`/`ao_blur`'s own per-frame estimate with nothing carried
///     over between samples — accumulation entirely switched off.
///   * `accumulated`: one persistent executor, warmed up forty frames past
///     `HISTORY_WEIGHT = 0.9`'s effective window (`(1+w)/(1-w) ≈ 19`
///     frames) so the transient from a cold start is gone, then sampled
///     once per frame for the same twenty-four `time_seconds` values while
///     still running (the regime a real frame loop actually sits in, not a
///     one-off snapshot).
///
/// The camera never moves across the whole test (only `time_seconds`
/// changes), so every frame's reprojection is the identity mapping onto
/// itself: `reproject_to_previous_frame` always lands back on the same
/// pixel at the same depth, `ao_temporal.slang`'s disocclusion check always
/// accepts, and nothing here exercises rejection — that is the other test's
/// job.
#[test]
fn ferrous_ao_temporal_accumulation_reduces_noise() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&ferrous_pack_dir(), &compiler).expect("ferrous pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-ferrous-ao-temporal-noise-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("ferrous wires by name");

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &rows_reversed(&synthetic_game_color()));
    let mut game_depth = upload_texture(runtime, &rows_reversed(&synthetic_game_depth()));
    let ctx = runtime.exec_context();
    let external_inputs = BTreeMap::from([
        ("game_color".to_owned(), game_color.view),
        ("game_depth".to_owned(), game_depth.view),
    ]);
    let extent = vk::Extent2D {
        width: SIZE,
        height: SIZE,
    };
    let pixels = comb_pixels();
    const TIME_STEPS: u32 = 24;
    let time_seconds_at = |i: u32| i as f32 * 0.6;

    // `raw`: a fresh executor (and a fresh target image) per sample, torn
    // down immediately after its one and only `execute()` — the only way to
    // guarantee `ao_temporal.slang` sees zero history on every single one of
    // these, rather than accumulating between them the way the persistent
    // executor below deliberately does.
    let mut raw_target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let raw_output = OutputTarget {
        view: raw_target.view,
        format: vk::Format::R8G8B8A8_UNORM,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    let mut raw_samples = Vec::with_capacity(TIME_STEPS as usize);
    for i in 0..TIME_STEPS {
        let camera = CameraUniforms {
            time_seconds: time_seconds_at(i),
            ..CameraUniforms::placeholder()
        };
        let mut raw_executor = PackExecutor::new(
            &ctx,
            &plan,
            &pack.modules,
            extent,
            &external_inputs,
            &BTreeMap::new(),
            &camera,
            &raw_output,
        )
        .expect("plan instantiates on the device");
        raw_executor.execute(&ctx).expect("raw sample executes");
        raw_samples.push(rows_reversed(&read_back(
            runtime,
            raw_target.image,
            SIZE,
            SIZE,
        )));
        // SAFETY: execute() fence-waits and the read_back above was itself
        // fence-waited, so nothing in flight references this executor.
        unsafe { raw_executor.destroy(gpu.device()) };
    }
    let raw_stddev = mean_temporal_stddev(&raw_samples, &pixels);

    // `accumulated`: one persistent executor. Warm-up frames are not
    // sampled (only the effective window matters, not their own values);
    // the twenty-four measured frames that follow reuse the exact same
    // `time_seconds` sequence as `raw` above, continuing to vary so this
    // stays the live, still-running regime rather than a frozen snapshot.
    let mut accumulated_target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let accumulated_output = OutputTarget {
        view: accumulated_target.view,
        format: vk::Format::R8G8B8A8_UNORM,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    let mut camera = CameraUniforms::placeholder();
    let mut accumulated_executor = PackExecutor::new(
        &ctx,
        &plan,
        &pack.modules,
        extent,
        &external_inputs,
        &BTreeMap::new(),
        &camera,
        &accumulated_output,
    )
    .expect("plan instantiates on the device");
    const WARMUP_FRAMES: u32 = 40;
    for i in 0..WARMUP_FRAMES {
        camera.time_seconds = i as f32 * 0.6;
        // SAFETY: execute() fence-waits; no read_back is outstanding.
        unsafe {
            accumulated_executor
                .update_camera(&camera)
                .expect("camera updates");
        }
        accumulated_executor
            .execute(&ctx)
            .expect("warm-up frame executes");
    }
    let mut accumulated_samples = Vec::with_capacity(TIME_STEPS as usize);
    for i in 0..TIME_STEPS {
        camera.time_seconds = time_seconds_at(i);
        // SAFETY: execute() fence-waits and every read_back below is itself
        // fence-waited before the next update_camera call.
        unsafe {
            accumulated_executor
                .update_camera(&camera)
                .expect("camera updates");
        }
        accumulated_executor
            .execute(&ctx)
            .expect("measured frame executes");
        accumulated_samples.push(rows_reversed(&read_back(
            runtime,
            accumulated_target.image,
            SIZE,
            SIZE,
        )));
    }
    let accumulated_stddev = mean_temporal_stddev(&accumulated_samples, &pixels);

    eprintln!(
        "DIAGNOSTIC ao-temporal noise (temporal, per-pixel): raw {raw_stddev:.3}, \
         accumulated {accumulated_stddev:.3} (ratio {:.3})",
        accumulated_stddev / raw_stddev
    );

    // The fixture must actually be noisy to begin with, or a reduction
    // proves nothing. `AO_SAMPLES` was halved (12 -> 6) specifically because
    // accumulation was going to pay for it; if this ever reads near zero,
    // the fixture stopped exercising the spiral's per-frame rotation at all.
    assert!(
        raw_stddev > 0.15,
        "independent, unaccumulated frames must show real frame-to-frame \
         sampling noise on the comb for a reduction to mean anything (got \
         {raw_stddev:.3})"
    );

    // The actual claim: temporal accumulation must measurably reduce
    // frame-to-frame noise at a fixed pixel versus no accumulation at all —
    // not merely equal it, which is what a no-op/zero-weight history read
    // would score.
    assert!(
        accumulated_stddev < raw_stddev * 0.6,
        "temporal accumulation must measurably reduce frame-to-frame comb \
         noise versus independent, unaccumulated frames (raw {raw_stddev:.3}, \
         accumulated {accumulated_stddev:.3}); a test that only proved \
         history was read rather than that it helps would pass even with no \
         real reduction here"
    );

    // SAFETY: execute() fence-waits and every read_back above was itself
    // fence-waited; nothing in flight references these objects.
    unsafe { accumulated_executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    raw_target.destroy(gpu.device());
    accumulated_target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    std::fs::remove_dir_all(&out).ok();
}

/// Does the temporal filter actually reject stale history on a disocclusion,
/// or does it smear the old occlusion across the surface that replaced it?
///
/// Built as: warm a persistent executor up on a scene *with* the block for a
/// few frames (converging `ao_history` on the block's real, seated-on-the-
/// ground occlusion), then in one cut simultaneously (a) overwrite
/// `game_depth`'s bytes in place — `update_texture`, not a new executor, so
/// the history this test is checking survives the cut — with the block's
/// footprint reverted to open ground, and (b) turn the camera a few degrees
/// (`update_camera`, with `previous_view_projection_matrix` left at its
/// default, which is exactly *this* test's own pre-cut camera's
/// view-projection product — i.e. an honest "last frame was the warm-up
/// camera" rather than a fabricated one). If rejection works, the newly
/// revealed ground must render like a scene that was NEVER occluded there —
/// matching a fresh, historyless control render of the identical post-cut
/// state — rather than like the block's old occlusion smeared onto it.
#[test]
fn ferrous_ao_temporal_rejects_history_on_disocclusion() {
    require_gpu!();

    // `game_color` is one flat image throughout, so bloom, the vignette and
    // the composite's brightness-keyed AO strength are fixed, and nothing in
    // the chain reads the sun: the one thing that can possibly move the
    // measured region's luma across every frame in this test is AO.
    //
    // A few degrees is enough to give `reproject_to_previous_frame` a real,
    // non-identity uv shift to get right, while comfortably keeping the
    // measured region's reprojected uv inside the frame (the block sits at
    // x 20..52 of 128, well clear of either screen edge under a shift this
    // small).
    let cam1 = CameraUniforms::placeholder();
    let cam2 = CameraUniforms {
        view_matrix: rotation_y(3.0f32.to_radians()),
        ..cam1
    };

    let color = flat_game_color();
    let depth_with_block = synthetic_game_depth();
    let depth_without_block = synthetic_game_depth_without_block();

    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&ferrous_pack_dir(), &compiler).expect("ferrous pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-ferrous-ao-temporal-disocclusion-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("ferrous wires by name");

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &rows_reversed(&color));
    let mut game_depth = upload_texture(runtime, &rows_reversed(&depth_with_block));
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let external_inputs = BTreeMap::from([
        ("game_color".to_owned(), game_color.view),
        ("game_depth".to_owned(), game_depth.view),
    ]);
    let output = OutputTarget {
        view: target.view,
        format: vk::Format::R8G8B8A8_UNORM,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    let mut executor = PackExecutor::new(
        &ctx,
        &plan,
        &pack.modules,
        vk::Extent2D {
            width: SIZE,
            height: SIZE,
        },
        &external_inputs,
        &BTreeMap::new(),
        &cam1,
        &output,
    )
    .expect("plan instantiates on the device");

    // Warm up on the block-present scene. `time_seconds` never changes here
    // (stays at the placeholder's 0.0), so `current_ao` is bit-identical
    // every warm-up frame and the EMA converges immediately
    // (`lerp(x, x, w) == x` exactly) rather than needing many frames — this
    // loop only needs enough iterations to prove the converged value is
    // stable, not to average anything out.
    executor.execute(&ctx).expect("warm-up frame 1 executes");
    executor.execute(&ctx).expect("warm-up frame 2 executes");
    executor.execute(&ctx).expect("warm-up frame 3 executes");
    let warm = rows_reversed(&read_back(runtime, target.image, SIZE, SIZE));

    // The cut: the block's footprint is gone from `game_depth` and the
    // camera has turned, in the same instant `ao_history`/`ao_depth_history`
    // still hold the block's occlusion from the frame just rendered.
    update_texture(runtime, &game_depth, &rows_reversed(&depth_without_block));
    // SAFETY: execute() fence-waits and the read_back above was itself
    // fence-waited, so nothing in flight reads the uniform buffer or samples
    // `game_depth`.
    unsafe {
        executor.update_camera(&cam2).expect("camera updates");
    }
    executor.execute(&ctx).expect("cut frame executes");
    let cut = rows_reversed(&read_back(runtime, target.image, SIZE, SIZE));

    // The control: a brand-new executor, zero-cleared history, rendering the
    // identical post-cut state (open ground, turned camera). Its
    // `prev_ao_depth_history` reads back the engine's own zero sentinel, so
    // `ao_temporal.slang` degrades to exactly this frame's own estimate with
    // no history involved at all — the "as if this pixel had never been
    // occluded" ground truth the cut frame is being checked against.
    let control =
        render_ferrous_with_camera(&color, &depth_without_block, &cam2, "disocclusion-control");

    // Deliberately NOT the block's full footprint (x 20..52, y 44..80): the
    // block is *seated* on the ground (its code equals `ground_code` at its
    // own bottom row, by construction — see `synthetic_game_depth`'s doc),
    // so rows near `BLOCK_BOTTOM` in the post-cut ground ramp land within a
    // code or two of the block's own stashed depth, inside `ao_edge_limit`'s
    // tolerance — the rejection heuristic correctly (not buggily) treats
    // those rows as "close enough to be the same surface" and keeps some
    // history there, same as it would for any genuine near-tangent surface
    // graze. That is a real, deliberately generous property of one shared
    // edge test, not a defect this measurement should be diluted by. Rows
    // 64..76 sit in the part of the post-cut ramp whose code differs from
    // the block's own by several codes — comfortably past `ao_edge_limit`
    // at every one of them — and x 26..46 stays clear of both side edges of
    // the block by more than the ~6px this test's 3-degree yaw can shift a
    // reprojected sample, so neither dimension of this rectangle can
    // accidentally sample past the boundary into ambiguous territory.
    let block_x = 26..46;
    let base_rows = 64..76;
    let warm_luma = mean_luma_rect(&warm, block_x.clone(), base_rows.clone());
    let cut_luma = mean_luma_rect(&cut, block_x.clone(), base_rows.clone());
    let control_luma = mean_luma_rect(&control, block_x, base_rows);

    let warm_vs_control = (warm_luma - control_luma).abs();
    let cut_vs_control = (cut_luma - control_luma).abs();

    eprintln!(
        "DIAGNOSTIC ao-temporal disocclusion: warm (block present) {warm_luma:.2}, \
         cut (block removed, history stale) {cut_luma:.2}, control (block \
         removed, no history) {control_luma:.2} — |warm-control| \
         {warm_vs_control:.2}, |cut-control| {cut_vs_control:.2}"
    );

    // The fixture must actually distinguish "block present" from "block
    // absent" at this region, or the main assertion below would pass
    // vacuously — a broken rejection could not smear a difference that was
    // never there to begin with. Measured 3.98 with the AO chain at full
    // resolution and 2.93 at half (the crease at the block's foot resolves a
    // little softer there); against a cut frame that sits 0.00 from the
    // control, either is a signal no rejection failure could hide in.
    assert!(
        warm_vs_control > 2.0,
        "the block's seated-on-the-ground occlusion must measurably darken \
         this region relative to the open ground it stands in front of, or \
         this test cannot tell a working reject from a broken one (|warm - \
         control| {warm_vs_control:.2})"
    );

    // The real claim: after the cut, this region must read like the control
    // — like a surface with no occlusion history at all — not like the
    // block's stale occlusion smeared onto it. A blend that failed to reject
    // would read partway between `warm_luma` and `control_luma`, at
    // `HISTORY_WEIGHT = 0.9` sitting far closer to `warm_luma`.
    assert!(
        cut_vs_control < warm_vs_control * 0.25,
        "a disocclusion must reject stale history rather than blend it: the \
         newly-revealed ground must render close to the historyless control, \
         not partway back toward the block's old occlusion (|warm - control| \
         {warm_vs_control:.2}, |cut - control| {cut_vs_control:.2})"
    );

    // SAFETY: execute() fence-waits and every read_back above was itself
    // fence-waited; nothing in flight references these objects.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    std::fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------------
// Camera translation: does the pack actually KEEP its history now?
// ---------------------------------------------------------------------------
// `pack_camera_reprojection.rs` proves `reproject_to_previous_frame` lands on
// the right surface when the camera moves, measured against an analytic
// scene. It stops one step short of the thing that matters to this pack:
// whether `ao_temporal.slang`, given a correct reprojection, actually keeps
// and uses the history it fetched. That branch is short, but "the mechanism
// is merely read" is the exact failure the two tests above this one were
// written to close, and it applies here too.
//
// The two fixtures above cannot answer it. Both hold the camera still (or
// turn it on the spot) while `game_depth` stays a hand-authored image, which
// is fine for rotation — a rotating camera sees the same surfaces — but is
// physically incoherent the moment the camera *translates*: the depth buffer
// would have to change and does not. A test built on that would be measuring
// a scene that cannot exist.
//
// So this one ray-casts its fixture from an analytic world instead, once per
// camera pose, and every frame's `game_depth` is the view from where the
// camera actually is.

/// Ray-cast fixture geometry: the ground plane `y = 0` plus a handful of
/// boxes standing on it.
///
/// Boxes, rather than the smooth ramp the fixture at the top of this file
/// uses, because `ao_radius` is 0.25 blocks — this pack's AO is a *contact*
/// term, and a smooth surface barely occludes itself at that scale. A box
/// silhouette does, along every edge, which is where both the AO signal and
/// its per-frame sampling noise live. Several boxes at several distances so
/// that signal is spread over the frame rather than concentrated where one
/// unlucky region could decide the result.
const BOXES: [([f32; 3], [f32; 3]); 6] = [
    ([-1.6, 0.0, -3.2], [-0.6, 1.0, -2.2]),
    ([0.7, 0.0, -4.1], [2.1, 1.6, -2.7]),
    ([-3.4, 0.0, -6.0], [-1.9, 1.2, -4.5]),
    ([1.4, 0.0, -7.2], [2.9, 2.2, -5.7]),
    ([-1.1, 0.0, -9.4], [0.4, 1.8, -7.9]),
    ([2.6, 0.0, -11.5], [4.4, 2.6, -9.7]),
];

const RAYCAST_NEAR: f32 = 1.0;
const RAYCAST_FAR: f32 = 40.0;
const RAYCAST_FOVY_DEGREES: f32 = 70.0;
/// Height and downward pitch chosen together so no ray escapes to the sky:
/// half of a 70-degree vertical fov is 35, so a 45-degree pitch leaves the
/// top row 10 degrees below the horizon, reaching the ground about 17 blocks
/// out — comfortably inside `RAYCAST_FAR`. A sky pixel would be no disaster
/// (`ao_temporal.slang` returns early on one) but it would be dead weight in
/// a whole-frame statistic, so there are none.
const RAYCAST_CAMERA_HEIGHT: f32 = 3.0;
const RAYCAST_PITCH_DEGREES: f32 = 45.0;

/// Row-major rotation about X. Positive pitches the **view ray** down, since
/// this is the world -> view rotation and it is the transpose that carries
/// view-space `-Z` onto the ground.
fn raycast_rotation_x(radians: f32) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, c, -s, 0.0, //
        0.0, s, c, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn transpose4(m: &Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[c * 4 + r];
        }
    }
    out
}

/// Nearest hit of the ray `origin + t * direction` against the fixture
/// world, as a `t`. `None` when the ray escapes — which this fixture's pose
/// is arranged never to allow (see `RAYCAST_PITCH_DEGREES`).
fn raycast_world(origin: [f32; 3], direction: [f32; 3]) -> Option<f32> {
    let mut best: Option<f32> = None;
    let mut keep = |t: f32| {
        if t > 1e-4 && best.is_none_or(|b| t < b) {
            best = Some(t);
        }
    };

    // The ground plane.
    if direction[1] < 0.0 {
        keep(-origin[1] / direction[1]);
    }

    // The boxes, by the slab method.
    for (lo, hi) in BOXES {
        let (mut enter, mut exit) = (f32::NEG_INFINITY, f32::INFINITY);
        let mut missed = false;
        for axis in 0..3 {
            if direction[axis].abs() < 1e-8 {
                if origin[axis] < lo[axis] || origin[axis] > hi[axis] {
                    missed = true;
                    break;
                }
                continue;
            }
            let inv = 1.0 / direction[axis];
            let (mut t0, mut t1) = (
                (lo[axis] - origin[axis]) * inv,
                (hi[axis] - origin[axis]) * inv,
            );
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            enter = enter.max(t0);
            exit = exit.min(t1);
        }
        if !missed && enter <= exit && exit > 0.0 {
            keep(if enter > 0.0 { enter } else { exit });
        }
    }
    best
}

/// The fixture world as this camera sees it, encoded the way Minecraft's
/// Vulkan backend hands `game_depth` over: reversed-Z, 8-bit.
///
/// The 8 bits are the fixture's real precision ceiling and are left in place
/// deliberately — this is the resolution the pack gets in the game, and a
/// test of whether the pack's own reject threshold trips wants the pack's
/// own inputs. (`pack_camera_reprojection.rs` needs float precision to
/// resolve the reprojection itself, and gets it by not using a texture at
/// all; that is a different question.)
fn raycast_game_depth(position: [f32; 3], rotation: &Mat4) -> RgbaImage {
    let inverse_projection = ferridian_contract::perspective_reversed_z_inverse(
        RAYCAST_FOVY_DEGREES.to_radians(),
        1.0,
        RAYCAST_NEAR,
        RAYCAST_FAR,
    );
    let inverse_rotation = transpose4(rotation);
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let uv = (
                (x as f32 + 0.5) / SIZE as f32,
                (y as f32 + 0.5) / SIZE as f32,
            );
            // Authored top row first, like every fixture here, so row `y`
            // is NDC y = +1 at the top. Stored bottom row first by the
            // harness (`rows_reversed`), that is exactly `view_position`'s
            // own `ndc = uv * 2 - 1` (`packs/ferrous/shaders/common.slang`).
            let ndc = (uv.0 * 2.0 - 1.0, (1.0 - uv.1) * 2.0 - 1.0);
            let unprojected = mat4_transform(&inverse_projection, [ndc.0, ndc.1, 0.0, 1.0]);
            let view_ray = [
                unprojected[0] / unprojected[3],
                unprojected[1] / unprojected[3],
                unprojected[2] / unprojected[3],
            ];
            let world = mat4_transform(
                &inverse_rotation,
                [view_ray[0], view_ray[1], view_ray[2], 0.0],
            );
            let code = match raycast_world(position, [world[0], world[1], world[2]]) {
                // `t` parameterises the ray whose far-plane point is at
                // t = 1, so the linear forward distance is `-t * view_ray.z`
                // — the inverse of what `raycast_game_depth`'s consumers
                // linearize back out.
                Some(t) => {
                    let view_z = -t * view_ray[2];
                    let d = (RAYCAST_NEAR * RAYCAST_FAR / view_z - RAYCAST_NEAR)
                        / (RAYCAST_FAR - RAYCAST_NEAR);
                    (d.clamp(0.0, 1.0) * 255.0).round() as u8
                }
                None => 0,
            };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[code, code, code, 255]);
        }
    }
    image
}

fn raycast_camera(
    position: [f32; 3],
    previous_position: [f32; 3],
    time_seconds: f32,
) -> CameraUniforms {
    let rotation = raycast_rotation_x(RAYCAST_PITCH_DEGREES.to_radians());
    let projection_matrix = ferridian_contract::perspective_reversed_z(
        RAYCAST_FOVY_DEGREES.to_radians(),
        1.0,
        RAYCAST_NEAR,
        RAYCAST_FAR,
    );
    // `game_color` is flat and nothing in the chain reads the sun, so AO is
    // the only thing that can move the measured luma; the placeholder's sun
    // is as good as any.
    CameraUniforms {
        time_seconds,
        near_plane: RAYCAST_NEAR,
        far_plane: RAYCAST_FAR,
        view_matrix: rotation,
        projection_matrix,
        inverse_projection_matrix: ferridian_contract::perspective_reversed_z_inverse(
            RAYCAST_FOVY_DEGREES.to_radians(),
            1.0,
            RAYCAST_NEAR,
            RAYCAST_FAR,
        ),
        // The camera never turns in this test — the whole point is to
        // isolate translation, which the previous view-projection cannot
        // carry and the previous position now can.
        previous_view_projection_matrix: ferridian_contract::mat4_mul(
            &projection_matrix,
            &rotation,
        ),
        camera_world_position: position,
        previous_camera_world_position: previous_position,
        ..CameraUniforms::placeholder()
    }
}

/// Fraction of pixels where the two frames differ at all, in any channel.
///
/// Against a historyless control this is a **retention count, not a
/// retention magnitude**, and the distinction is the whole reason it exists.
/// `ao_temporal.slang` that rejects a pixel returns `current_ao` unchanged,
/// so a rejected pixel is bit-identical to the control; a pixel that keeps
/// its history blends 0.9 of a different value in and almost always lands on
/// a different 8-bit code. Counting pixels therefore reads the branch the
/// shader took, and cannot be inflated by history that merely happens to
/// differ by a lot — which is exactly what a mean absolute difference does
/// read, and why one is not used here.
fn differing_fraction_of_pixels(a: &RgbaImage, b: &RgbaImage) -> f64 {
    let mut differing = 0u64;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let offset = ((y * SIZE + x) * 4) as usize;
            if a.pixels[offset..offset + 3] != b.pixels[offset..offset + 3] {
                differing += 1;
            }
        }
    }
    differing as f64 / (SIZE * SIZE) as f64
}

/// Warm `ao_history` up at `warm_position` until the EMA has converged,
/// then in one frame move the camera to `cut_position`, hand the executor
/// the view from there, and return what the pack renders.
///
/// `previous_position_told` is the A/B switch. Told truthfully, the pack
/// gets the contract's real `previous_camera_world_position`. Told
/// `cut_position` instead, `reproject_to_previous_frame`'s translation term
/// is zero and it computes exactly what the pre-change, rotation-only
/// shader computed — so the two calls differ in one published float3 and
/// nothing else, including the fixture, the frame count and the time series.
///
/// `time_seconds` is held fixed through the warm-up and then jumped on the
/// cut frame. That is deliberate and it is what gives this test something to
/// see: with the time fixed, `lerp(x, x, w) == x` converges `ao_history`
/// exactly onto one frame's estimate rather than onto a long-run average, so
/// after the jump the history and this frame's own estimate are two
/// *independent* draws of `ssao.slang`'s rotated spiral. Whether the pack
/// keeps the history or throws it away therefore moves the output by the
/// full 0.9 of their difference, instead of by the much smaller gap between
/// one draw and the mean of many.
fn ferrous_after_camera_move(
    warm_position: [f32; 3],
    cut_position: [f32; 3],
    previous_position_told: bool,
    label: &str,
) -> RgbaImage {
    const WARM_TIME: f32 = 0.0;
    const CUT_TIME: f32 = 11.7;
    const WARMUP_FRAMES: u32 = 40;

    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&ferrous_pack_dir(), &compiler).expect("ferrous pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-ferrous-{label}-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");
    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("ferrous wires by name");

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let color = flat_game_color();
    let rotation = raycast_rotation_x(RAYCAST_PITCH_DEGREES.to_radians());
    let warm_depth = raycast_game_depth(warm_position, &rotation);
    let cut_depth = raycast_game_depth(cut_position, &rotation);

    let mut game_color = upload_texture(runtime, &rows_reversed(&color));
    let mut game_depth = upload_texture(runtime, &rows_reversed(&warm_depth));
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let external_inputs = BTreeMap::from([
        ("game_color".to_owned(), game_color.view),
        ("game_depth".to_owned(), game_depth.view),
    ]);
    let output = OutputTarget {
        view: target.view,
        format: vk::Format::R8G8B8A8_UNORM,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    // The warm-up camera has not moved for as long as it has existed, so its
    // own previous position is its current one.
    let warm_camera = raycast_camera(warm_position, warm_position, WARM_TIME);
    let mut executor = PackExecutor::new(
        &ctx,
        &plan,
        &pack.modules,
        vk::Extent2D {
            width: SIZE,
            height: SIZE,
        },
        &external_inputs,
        &BTreeMap::new(),
        &warm_camera,
        &output,
    )
    .expect("plan instantiates on the device");
    for _ in 0..WARMUP_FRAMES {
        executor.execute(&ctx).expect("warm-up frame executes");
    }

    // The cut: one frame in which the camera has moved, the view from the
    // new position replaces the old one, and the spiral rotates to a fresh
    // draw. `update_texture`, not a new executor, so the history this test
    // is about survives the cut.
    update_texture(runtime, &game_depth, &rows_reversed(&cut_depth));
    let cut_camera = raycast_camera(
        cut_position,
        if previous_position_told {
            warm_position
        } else {
            cut_position
        },
        CUT_TIME,
    );
    // SAFETY: execute() fence-waits, and no read_back is outstanding, so
    // nothing in flight reads the uniform buffer or samples `game_depth`.
    unsafe {
        executor.update_camera(&cut_camera).expect("camera updates");
    }
    executor.execute(&ctx).expect("cut frame executes");
    let image = rows_reversed(&read_back(runtime, target.image, SIZE, SIZE));

    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission; nothing in flight references these objects.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();
    std::fs::remove_dir_all(&out).ok();
    image
}

/// The historyless ground truth for `ferrous_after_camera_move`: the
/// identical post-cut state rendered by a brand-new executor, whose
/// `prev_ao_depth_history` reads back the engine's zero sentinel, so
/// `ao_temporal.slang` degrades to exactly this frame's own estimate with no
/// history involved at all.
///
/// Distance from this image is therefore literally "how much history the
/// pack used": zero if every pixel rejected, `0.9 * |history - current|` if
/// every pixel kept.
fn ferrous_without_history(position: [f32; 3], label: &str) -> RgbaImage {
    let rotation = raycast_rotation_x(RAYCAST_PITCH_DEGREES.to_radians());
    let depth = raycast_game_depth(position, &rotation);
    let camera = raycast_camera(position, position, 11.7);
    render_ferrous_with_camera(&flat_game_color(), &depth, &camera, label)
}

/// Does the pack actually keep its accumulated AO across a camera that has
/// *moved*, instead of throwing it away every frame the player walks?
///
/// `pack_camera_reprojection.rs` proves `reproject_to_previous_frame` lands
/// on the right surface to within 1e-5 blocks when the camera translates.
/// This asks the question one layer up, where it is `ao_temporal.slang`'s to
/// answer: given that landing, does the pack's own reject let the history
/// through?
///
/// # The measurement
///
/// A rejected pixel returns `current_ao` untouched, so it comes out
/// **bit-identical** to a historyless render of the same frame. A pixel that
/// keeps its history blends 0.9 of a different value in and lands on a
/// different 8-bit code. So the fraction of pixels differing from a
/// historyless control reads which branch the shader took, pixel by pixel —
/// a retention *count*.
///
/// It is deliberately a count and not a mean difference. The first version
/// of this test measured the magnitude, and that number is worse than
/// useless here: correctly reprojected history comes from the same surface
/// seen from a *different viewpoint*, and screen-space AO is view-dependent
/// enough that the value there genuinely differs (measured at about 2 luma
/// over this 0.8-block move — larger than the per-frame sampling noise). A
/// magnitude metric reads that view-dependence, not the reject, and ranks
/// the working reprojection as "further from the converged answer" for
/// doing its job. Counting pixels is immune to it.
///
/// # What is and is not being claimed
///
/// The two moved halves differ in exactly one published `float3` and nothing
/// else — same fixture, same warm-up, same frame count, same time series —
/// so the swing between them is attributable to that field. Withholding it
/// reproduces the pre-change shader exactly, because the term it adds is the
/// difference of the two positions.
///
/// The caveat, stated rather than buried: a kept pixel whose history happens
/// to round to the same 8-bit code as `current_ao` is counted as rejected.
/// That undercounts retention in every column alike, which is why the
/// stationary row is here — it is what this metric reads when rejection is
/// certainly not happening, and it lands *below* the moved-and-published
/// row rather than above it, for the view-dependence reason above. Treat the
/// published-versus-withheld gap as the result; the stationary number is
/// scale, not a target.
#[test]
fn ferrous_ao_temporal_keeps_history_across_a_translating_camera() {
    require_gpu!();

    let warm_position = [0.0, RAYCAST_CAMERA_HEIGHT, 0.0];
    // 0.8 blocks, mostly forward. Forward is the component
    // `previous_view_projection_matrix` is blind to in the way that bites:
    // it moves every surface in *depth*, and depth is what
    // `ao_temporal.slang`'s reject compares. At this fixture's 3-to-14 block
    // depths `ao_edge_limit` (`0.04 * z + 0.03`) runs 0.15 to 0.6 blocks, so
    // an uncorrected reprojection's depth error — which
    // `pack_camera_reprojection.rs` measures as the translation itself —
    // clears the tolerance over much of the frame.
    const TRANSLATION: f32 = 0.8;
    let direction = [0.3f32, 0.0, -0.954];
    let moved_position = [
        warm_position[0] + direction[0] * TRANSLATION,
        warm_position[1] + direction[1] * TRANSLATION,
        warm_position[2] + direction[2] * TRANSLATION,
    ];

    let told = ferrous_after_camera_move(warm_position, moved_position, true, "translate-told");
    let withheld =
        ferrous_after_camera_move(warm_position, moved_position, false, "translate-withheld");
    let still = ferrous_after_camera_move(warm_position, warm_position, true, "translate-still");

    let moved_control = ferrous_without_history(moved_position, "translate-moved-control");
    let still_control = ferrous_without_history(warm_position, "translate-still-control");

    let still_kept = differing_fraction_of_pixels(&still, &still_control);
    let told_kept = differing_fraction_of_pixels(&told, &moved_control);
    let withheld_kept = differing_fraction_of_pixels(&withheld, &moved_control);

    eprintln!(
        "DIAGNOSTIC ao-temporal translation, history retention (fraction of pixels differing \
         from a historyless render of the same frame, i.e. that kept history): stationary \
         {:.1}%, moved with previous position published {:.1}%, moved with it withheld {:.1}%",
        still_kept * 100.0,
        told_kept * 100.0,
        withheld_kept * 100.0
    );

    // The fixture must have live accumulation in it at all. If a stationary
    // camera — where reprojection is the identity and nothing can reject —
    // showed little retention, this metric would be reading 8-bit rounding
    // rather than the shader's branch, and every number beside it would be
    // noise.
    assert!(
        still_kept > 0.35,
        "a stationary camera must retain history across most of the frame, or this metric is \
         not reading the reject branch at all (stationary retention {:.1}%)",
        still_kept * 100.0
    );

    // And the old behaviour must actually lose history on this fixture,
    // or there is nothing here for the published position to recover and
    // the claim below would pass for free.
    assert!(
        withheld_kept < still_kept,
        "with the previous camera position withheld, a translating camera must lose history \
         it would have kept standing still — otherwise this fixture's translation is too \
         small to trip `ao_edge_limit` and the claim below is untested (withheld {:.1}%, \
         stationary {:.1}%)",
        withheld_kept * 100.0,
        still_kept * 100.0
    );

    // The claim: publishing where the camera was lets the pack keep
    // materially more of what it accumulated.
    assert!(
        told_kept > withheld_kept * 1.4,
        "publishing the previous camera position must let `ao_temporal.slang` keep materially \
         more history across a translating camera than withholding it does ({:.1}% versus \
         {:.1}%); these two frames differ in that one float3 and nothing else, so a result \
         this close would mean the shader is not using it",
        told_kept * 100.0,
        withheld_kept * 100.0
    );
}

// ---------------------------------------------------------------------------
// Anti-aliasing: FXAA, then a temporal resolve
// ---------------------------------------------------------------------------
// `aa_fxaa` + `aa_temporal` (see their shader headers). The game rasterises
// without jitter, so the claims here are the ones such a resolve can make:
//
// * a still frame's staircase is smoothed (FXAA's job), measured as less
//   gradient energy *along* near-horizontal edges and a smaller error
//   against a supersampled render of the same scene;
// * under a sub-pixel camera drift — where the shimmer lives — the
//   temporal pass cuts the frame-to-frame crawl well below what FXAA alone
//   leaves, because the moving camera's own rasterisation is the jitter;
// * a still frame converges to exactly the history-free frame and stays
//   there, bit for bit;
// * after a whole-pixel camera step the history lands exactly on this
//   frame's edges (registration, including the anti-aliased edge pixels);
// * history is rejected where a moving object uncovers the scene (depth),
//   and clipped where something changes without changing depth (colour);
// * `aa_strength = 0` passes the frame through with no history at all.
//
// Every render here runs with the composite's own dials at zero
// (`PackSettings::AA_ONLY` / `NEUTRAL`), so what reaches the screen is the
// resolve's output, plus the vignette and the dither — which are identical
// in every render being compared, and inside the vignette-free centre the
// vignette is exactly 1.

/// The wire scene's surface: one plane facing the camera, so a camera
/// translation scrolls all of it by the same, exactly known, sub-pixel
/// amount, and camera reprojection is exact for it.
const WIRE_CODE: u8 = 24;
const WIRE_SKY: [u8; 3] = [168, 182, 201];
const WIRE_DARK: [u8; 3] = [38, 46, 30];
const LEAF: [u8; 3] = [52, 92, 40];

/// `common.slang`'s `linearize_depth`, for a fixture depth code.
fn linear_depth_of_code(code: u8) -> f32 {
    let camera = CameraUniforms::placeholder();
    let (near, far) = (camera.near_plane, camera.far_plane);
    let d = code as f32 / 255.0;
    near * far / (near + d * (far - near))
}

/// Pixels the wire plane scrolls per world unit of camera translation, per
/// axis: the placeholder projection (70 degree vertical fov, 16:9) puts a
/// view-space `x` at NDC `sx * x / depth`, and one NDC unit is half the
/// frame.
fn wire_pixels_per_unit() -> (f32, f32) {
    let depth = linear_depth_of_code(WIRE_CODE);
    let f = 1.0 / (70.0f32.to_radians() * 0.5).tan();
    let sx = f / (16.0 / 9.0);
    (
        sx / depth * SIZE as f32 * 0.5,
        f / depth * SIZE as f32 * 0.5,
    )
}

/// The placeholder camera, translated so the wire plane is scrolled by
/// `shift` pixels (pixel `p` sees the scene at `p + 0.5 + shift`), having
/// been at `previous` last frame. Rotation is untouched, so
/// `previous_view_projection_matrix` stays the projection.
fn wire_camera(shift: (f32, f32), previous: (f32, f32)) -> CameraUniforms {
    let (kx, ky) = wire_pixels_per_unit();
    // Screen x grows with world x, screen y (rows) shrinks with world y.
    let position = |s: (f32, f32)| [s.0 / kx, -s.1 / ky, 0.0];
    CameraUniforms {
        camera_world_position: position(shift),
        previous_camera_world_position: position(previous),
        ..CameraUniforms::placeholder()
    }
}

/// Which wire-scene feature, if any, covers scene point `(x, y)`, in pixels
/// of the unshifted frame. Everything not covered is sky. Three thin wires
/// (0.6 to 0.9 pixels wide: thin enough that point sampling breaks them into
/// dashes that crawl) at shallow and steep slopes, and a leaf: a large dark
/// region whose top is a long, shallow, slanted edge — the staircase.
fn wire_scene(x: f32, y: f32) -> Option<[u8; 3]> {
    let wire_a = (y - (40.0 + 0.12 * (x - 64.0))).abs() < 0.4 && (24.0..104.0).contains(&x);
    let wire_b = (y - (54.0 - 0.06 * (x - 64.0))).abs() < 0.3 && (24.0..104.0).contains(&x);
    let wire_c = (x - (46.0 + 0.09 * (y - 64.0))).abs() < 0.45 && (62.0..100.0).contains(&y);
    let leaf = y > 78.0 + 0.2 * (x - 64.0) && y < 100.0 && (60.0..104.0).contains(&x);
    if wire_a || wire_b || wire_c {
        Some(WIRE_DARK)
    } else if leaf {
        Some(LEAF)
    } else {
        None
    }
}

/// True near one of the wire scene's near-horizontal edges (wires A and B,
/// and the leaf's slanted top), where a staircase shows up as gradient
/// *along* the edge — horizontal differences.
fn near_shallow_edge(x: f32, y: f32) -> bool {
    let wire_a = (y - (40.0 + 0.12 * (x - 64.0))).abs() < 2.5 && (26.0..102.0).contains(&x);
    let wire_b = (y - (54.0 - 0.06 * (x - 64.0))).abs() < 2.5 && (26.0..102.0).contains(&x);
    let leaf_top = (y - (78.0 + 0.2 * (x - 64.0))).abs() < 2.5 && (62.0..102.0).contains(&x);
    wire_a || wire_b || leaf_top
}

/// The wire scene as the game would rasterise it scrolled by `shift`: one
/// point sample at each pixel centre, colour and reversed-Z depth (the plane
/// where a feature is hit, the sky clear elsewhere).
fn wire_frame(shift: (f32, f32)) -> (RgbaImage, RgbaImage) {
    let mut color = RgbaImage::new(SIZE, SIZE);
    let mut depth = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let hit = wire_scene(x as f32 + 0.5 + shift.0, y as f32 + 0.5 + shift.1);
            let rgb = hit.unwrap_or(WIRE_SKY);
            let code = if hit.is_some() { WIRE_CODE } else { SKY_CODE };
            let offset = ((y * SIZE + x) * 4) as usize;
            color.pixels[offset..offset + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            depth.pixels[offset..offset + 4].copy_from_slice(&[code, code, code, 255]);
        }
    }
    (color, depth)
}

/// The same frame supersampled: the mean of an 8x8 grid of samples per
/// pixel, the coverage-weighted colour an ideal anti-aliaser would produce.
/// Averaged in display (gamma) space, the space `game_color` arrives in and
/// both resolve passes work in, so the comparison measures aliasing and not
/// a choice of blending space.
fn wire_frame_supersampled(shift: (f32, f32)) -> RgbaImage {
    const GRID: u32 = 8;
    let mut color = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let mut sum = [0.0f32; 3];
            for j in 0..GRID {
                for i in 0..GRID {
                    let sx = x as f32 + (i as f32 + 0.5) / GRID as f32 + shift.0;
                    let sy = y as f32 + (j as f32 + 0.5) / GRID as f32 + shift.1;
                    let rgb = wire_scene(sx, sy).unwrap_or(WIRE_SKY);
                    for (total, value) in sum.iter_mut().zip(rgb) {
                        *total += value as f32;
                    }
                }
            }
            let offset = ((y * SIZE + x) * 4) as usize;
            for (out, total) in color.pixels[offset..offset + 3].iter_mut().zip(sum) {
                *out = (total / (GRID * GRID) as f32).round() as u8;
            }
            color.pixels[offset + 3] = 255;
        }
    }
    color
}

/// Pixels within one pixel of any non-sky pixel of any of `references`
/// (supersampled frames), inside the vignette-free centre: where the scene's
/// edges actually are over the frames being measured.
fn wire_region(references: &[RgbaImage]) -> Vec<(u32, u32)> {
    let sky = |image: &RgbaImage, x: u32, y: u32| {
        (0..3).all(|c| channel(image, x, y, c) == WIRE_SKY[c] as i32)
    };
    let mut region = Vec::new();
    for y in 1..SIZE - 1 {
        for x in 1..SIZE - 1 {
            if vignette_radius(x, y) >= VIGNETTE_START {
                continue;
            }
            let near_feature = references.iter().any(|image| {
                (y - 1..=y + 1).any(|ny| (x - 1..=x + 1).any(|nx| !sky(image, nx, ny)))
            });
            if near_feature {
                region.push((x, y));
            }
        }
    }
    region
}

/// Mean absolute luma difference between `a` and `b` over `pixels`.
fn mean_abs_luma_error(a: &RgbaImage, b: &RgbaImage, pixels: &[(u32, u32)]) -> f64 {
    pixels
        .iter()
        .map(|&(x, y)| (luma_at(a, x, y) - luma_at(b, x, y)).abs())
        .sum::<f64>()
        / pixels.len() as f64
}

/// Crawl: how far each pixel's frame-to-frame change departs from the
/// supersampled reference's own frame-to-frame change, averaged over
/// `pixels` and over every consecutive pair of frames. The camera's motion
/// legitimately changes pixels near an edge, a little each frame; the
/// reference changes exactly that much. A point-sampled thin wire instead
/// pops whole pixels on and off — the shimmer — and every pop counts here
/// at its full size.
fn crawl(outputs: &[RgbaImage], references: &[RgbaImage], pixels: &[(u32, u32)]) -> f64 {
    let mut total = 0.0;
    for t in 1..outputs.len() {
        for &(x, y) in pixels {
            let moved = luma_at(&outputs[t], x, y) - luma_at(&outputs[t - 1], x, y);
            let should = luma_at(&references[t], x, y) - luma_at(&references[t - 1], x, y);
            total += (moved - should).abs();
        }
    }
    total / ((outputs.len() - 1) * pixels.len()) as f64
}

/// Sum of squared horizontal luma differences over `select`ed pixels: the
/// gradient energy *along* a near-horizontal edge. A point-sampled shallow
/// edge is a staircase, and each riser is a full-contrast horizontal step;
/// an anti-aliased one ramps across several pixels instead.
fn horizontal_gradient_energy(image: &RgbaImage, select: impl Fn(u32, u32) -> bool) -> f64 {
    let mut energy = 0.0;
    for y in 0..SIZE {
        for x in 0..SIZE - 1 {
            if select(x, y) {
                energy += (luma_at(image, x + 1, y) - luma_at(image, x, y)).powi(2);
            }
        }
    }
    energy
}

#[test]
fn ferrous_aa_smooths_a_still_aliased_edge() {
    require_gpu!();
    let shift = (0.0, 0.0);
    let (color, depth) = wire_frame(shift);
    let supersampled = wire_frame_supersampled(shift);
    let camera = wire_camera(shift, shift);
    let aliased_frame = [Frame {
        color: &color,
        depth: &depth,
        camera,
    }];
    let reference_frame = [Frame {
        color: &supersampled,
        ..aliased_frame[0]
    }];
    // A first frame, so no history: this is FXAA's contribution alone, which
    // is all a still frame can get (see `aa_fxaa.slang`).
    let mut off = render_ferrous_runs(
        &[&aliased_frame, &reference_frame],
        PackSettings::NEUTRAL,
        "aa-still-off",
    );
    let reference = off.pop().expect("reference").pop().expect("frame");
    let aliased = off.pop().expect("aliased").pop().expect("frame");
    let resolved = render_ferrous_with(&color, &depth, &camera, PackSettings::AA_ONLY, "aa-still");
    assert_no_black_pixels(&resolved, "aa-still");

    let shallow = |x: u32, y: u32| {
        vignette_radius(x, y) < VIGNETTE_START && near_shallow_edge(x as f32 + 0.5, y as f32 + 0.5)
    };
    let aliased_energy = horizontal_gradient_energy(&aliased, shallow);
    let resolved_energy = horizontal_gradient_energy(&resolved, shallow);
    let reference_energy = horizontal_gradient_energy(&reference, shallow);
    let region = wire_region(std::slice::from_ref(&supersampled));
    let aliased_error = mean_abs_luma_error(&aliased, &reference, &region);
    let resolved_error = mean_abs_luma_error(&resolved, &reference, &region);
    eprintln!(
        "DIAGNOSTIC ferrous AA, still frame: gradient energy along shallow edges \
         {aliased_energy:.0} aliased -> {resolved_energy:.0} resolved \
         ({reference_energy:.0} supersampled); mean error vs supersampled \
         {aliased_error:.2} -> {resolved_error:.2} luma over {} edge pixels",
        region.len()
    );
    assert!(
        resolved_energy < aliased_energy * 0.5,
        "FXAA must take the staircase out of a still shallow edge: gradient energy \
         along it {aliased_energy:.0} aliased, {resolved_energy:.0} resolved"
    );
    // FXAA reconstructs coverage from a single point sample per pixel, so it
    // only gets part of the way to the supersampled frame; what this guards
    // is that the smoothing is not a blur that moves the frame further away.
    assert!(
        resolved_error < aliased_error,
        "and the result must be closer to the supersampled scene, not just blurrier: \
         mean error {aliased_error:.2} aliased, {resolved_error:.2} resolved"
    );
}

#[test]
fn ferrous_aa_reduces_crawl_under_sub_pixel_camera_motion() {
    require_gpu!();
    // A slow, steady drift, a fraction of a pixel per frame on both axes and
    // at an awkward ratio, so successive frames sample the scene at
    // sub-pixel offsets that never repeat: the walking-past-a-tree case.
    const FRAMES: usize = 32;
    const WARM_UP: usize = 16;
    let shift_at = |t: usize| (0.29 * t as f32, 0.17 * t as f32);
    let frames: Vec<(RgbaImage, RgbaImage)> =
        (0..FRAMES).map(|t| wire_frame(shift_at(t))).collect();
    let supersampled: Vec<RgbaImage> = (0..FRAMES)
        .map(|t| wire_frame_supersampled(shift_at(t)))
        .collect();
    let camera_at = |t: usize| wire_camera(shift_at(t), shift_at(t.saturating_sub(1)));
    let aliased_frames: Vec<Frame> = frames
        .iter()
        .enumerate()
        .map(|(t, (color, depth))| Frame {
            color,
            depth,
            camera: camera_at(t),
        })
        .collect();
    let reference_frames: Vec<Frame> = supersampled
        .iter()
        .zip(&frames)
        .enumerate()
        .map(|(t, (color, (_, depth)))| Frame {
            color,
            depth,
            camera: camera_at(t),
        })
        .collect();

    // Off, and the supersampled reference through the same composite.
    let mut off = render_ferrous_runs(
        &[&aliased_frames, &reference_frames],
        PackSettings::NEUTRAL,
        "aa-crawl-off",
    );
    let reference = off.pop().expect("reference");
    let aliased = off.pop().expect("aliased");
    // FXAA alone: every frame a run of its own, so no history ever. Then the
    // whole resolve: one run, history carried frame to frame.
    let mut single_runs: Vec<&[Frame]> = aliased_frames.chunks(1).collect();
    single_runs.push(&aliased_frames);
    let mut on = render_ferrous_runs(&single_runs, PackSettings::AA_ONLY, "aa-crawl-on");
    let temporal = on.pop().expect("temporal run");
    let fxaa: Vec<RgbaImage> = on
        .into_iter()
        .map(|mut run| run.pop().expect("frame"))
        .collect();
    for (t, image) in temporal.iter().enumerate() {
        assert_no_black_pixels(image, &format!("aa-crawl frame {t}"));
    }

    let window = WARM_UP..FRAMES;
    let region = wire_region(&supersampled[window.clone()]);
    let crawl_of =
        |images: &[RgbaImage]| crawl(&images[window.clone()], &reference[window.clone()], &region);
    let error_of = |images: &[RgbaImage]| {
        window
            .clone()
            .map(|t| mean_abs_luma_error(&images[t], &reference[t], &region))
            .sum::<f64>()
            / window.len() as f64
    };
    let (aliased_crawl, fxaa_crawl, temporal_crawl) =
        (crawl_of(&aliased), crawl_of(&fxaa), crawl_of(&temporal));
    let (aliased_error, fxaa_error, temporal_error) =
        (error_of(&aliased), error_of(&fxaa), error_of(&temporal));
    // What the crawl metric gives an output that stops updating altogether:
    // it only measures change against the reference's change, so a frozen
    // frame scores the reference's own motion. Reported so the temporal
    // number can be read against it; the error assertion below is what rules
    // a frozen or lagging result out.
    let frozen_crawl = crawl_of(&vec![reference[WARM_UP].clone(); FRAMES]);
    eprintln!(
        "DIAGNOSTIC ferrous AA under a sub-pixel drift ({} edge pixels, frames \
         {WARM_UP}..{FRAMES}): crawl {aliased_crawl:.2} aliased, {fxaa_crawl:.2} FXAA \
         alone, {temporal_crawl:.2} FXAA + temporal ({frozen_crawl:.2} for a frozen \
         frame); mean error vs supersampled {aliased_error:.2} / {fxaa_error:.2} / \
         {temporal_error:.2} luma",
        region.len()
    );
    assert!(
        temporal_crawl < aliased_crawl * 0.6,
        "the resolve must cut the frame-to-frame crawl of thin wires and a shallow \
         edge under camera motion well below the aliased frames' (crawl \
         {aliased_crawl:.2} aliased, {temporal_crawl:.2} resolved)"
    );
    assert!(
        temporal_crawl < fxaa_crawl * 0.85,
        "and the temporal half must earn its pass: FXAA alone is a per-frame filter \
         and crawls with the aliasing it is fed (crawl {fxaa_crawl:.2} FXAA alone, \
         {temporal_crawl:.2} with the temporal resolve)"
    );
    // Not "closer than FXAA alone": without jitter the history is reset
    // wherever rasterisation misses a sub-pixel wire (indistinguishable from
    // a disocclusion), and the resampling softens straight edges a little,
    // so the temporal result trades some per-frame accuracy for stability.
    // It must not trade it for drift: a lagging or frozen history would sit
    // further from the moving scene than the raw frames do. And it must not
    // let the resampling blur compound: with the full history weight at every
    // offset the resolve sat at 0.96 of the aliased error; trusting history
    // less at fractional offsets (`MOTION_HISTORY_CUT`) brings it to 0.85.
    assert!(
        temporal_error < aliased_error * 0.9,
        "the stabilised result must track the moving scene, sitting clearly closer \
         to the supersampled frames than the aliased ones do (mean error \
         {aliased_error:.2} aliased, {fxaa_error:.2} FXAA, {temporal_error:.2} resolved)"
    );
}

#[test]
fn ferrous_aa_converges_on_a_still_frame_and_stays_there() {
    require_gpu!();
    // One frame at one sub-pixel position, then the camera settles half a
    // pixel over and holds still. The first settled frame inherits the
    // previous position's samples through reprojection; with nothing moving
    // after that, every later frame should walk the history back to the
    // settled frame's own resolve and then sit on it exactly.
    const SETTLED: usize = 64;
    let (start, settle) = ((0.0, 0.0), (0.5, 0.35));
    let (start_color, start_depth) = wire_frame(start);
    let (color, depth) = wire_frame(settle);
    let mut frames = vec![Frame {
        color: &start_color,
        depth: &start_depth,
        camera: wire_camera(start, start),
    }];
    frames.push(Frame {
        color: &color,
        depth: &depth,
        camera: wire_camera(settle, start),
    });
    for _ in 1..SETTLED {
        frames.push(Frame {
            color: &color,
            depth: &depth,
            camera: wire_camera(settle, settle),
        });
    }
    let mut runs = render_ferrous_runs(
        &[&frames, &frames[1..2]],
        PackSettings::AA_ONLY,
        "aa-converge",
    );
    let fresh = runs.pop().expect("history-free run").pop().expect("frame");
    let settled = runs.pop().expect("sequence");

    let differing = |image: &RgbaImage| {
        image
            .pixels
            .iter()
            .zip(&fresh.pixels)
            .filter(|(a, b)| a != b)
            .count()
    };
    let first_settled = differing(&settled[1]);
    let exact_from = (1..settled.len())
        .find(|&t| settled[t..].iter().all(|image| differing(image) == 0))
        .unwrap_or(settled.len());
    let worst_last = settled[settled.len() - 8..]
        .iter()
        .flat_map(|image| image.pixels.iter().zip(&fresh.pixels))
        .map(|(a, b)| (*a as i32 - *b as i32).abs())
        .max()
        .unwrap_or(0);
    eprintln!(
        "DIAGNOSTIC ferrous AA settling: first settled frame differs from the \
         history-free resolve in {first_settled} channels; exact from frame \
         {exact_from} of {}; worst channel delta over the last 8 frames {worst_last}",
        settled.len() - 1
    );
    assert!(
        first_settled > 100,
        "the first settled frame must carry the previous position's history \
         (only {first_settled} channels differ from a history-free resolve) — \
         otherwise this test is not exercising convergence at all"
    );
    assert!(
        exact_from <= 48,
        "a still frame must converge to its own history-free resolve exactly, and \
         stay there (exact only from frame {exact_from} of {}, worst channel delta \
         over the last 8 frames {worst_last})",
        settled.len() - 1
    );
}

/// A deterministic per-pixel hash, `0..=255`.
fn pixel_hash(x: u32, y: u32) -> u8 {
    let mut h = x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xff) as u8
}

/// A busy wall at `wall_code` (a per-pixel grey between 40 and 220, the
/// local variance foliage behind a mob actually has), with a `size`-pixel
/// square of `object` at `object_code` whose left edge is at `left`.
fn wall_with_object(
    left: u32,
    size: u32,
    busy: bool,
    wall: [u8; 3],
    object: [u8; 3],
    wall_code: u8,
    object_code: u8,
) -> (RgbaImage, RgbaImage) {
    let mut color = RgbaImage::new(SIZE, SIZE);
    let mut depth = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let inside = (left..left + size).contains(&x) && (50..50 + size).contains(&y);
            let rgb = if inside {
                object
            } else if busy {
                let v = 40 + (pixel_hash(x, y) as u32 * 180 / 255) as u8;
                [v, v, v]
            } else {
                wall
            };
            let code = if inside { object_code } else { wall_code };
            let offset = ((y * SIZE + x) * 4) as usize;
            color.pixels[offset..offset + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            depth.pixels[offset..offset + 4].copy_from_slice(&[code, code, code, 255]);
        }
    }
    (color, depth)
}

/// Renders `scenes` as one still-camera sequence and each one again as a
/// history-free single frame, and measures, at every frame after the first,
/// how far the sequence sits from the history-free frame over the pixels the
/// object covered last frame and no longer covers — where a ghost would be.
/// `margin` leaves out pixels within that many pixels of where the object is
/// now. Returns (mean, worst) absolute luma gap, and the mean luma gap a full
/// ghost (the object's own colour) would show there. `jittered` tags frame
/// `t` with the shim's `halton_jitter(t)`, as the shim would (the scenes
/// themselves stay on the pixel grid, so this exercises the resolve's
/// jittered guards rather than its convergence).
fn trail_gap(
    scenes: &[(RgbaImage, RgbaImage)],
    lefts: &[u32],
    size: u32,
    object: [u8; 3],
    margin: u32,
    jittered: bool,
    label: &str,
) -> (f64, f64, f64) {
    let frames: Vec<Frame> = scenes
        .iter()
        .enumerate()
        .map(|(t, (color, depth))| Frame {
            color,
            depth,
            camera: CameraUniforms {
                jitter: if jittered {
                    [halton_jitter(t).0, halton_jitter(t).1]
                } else {
                    [0.0, 0.0]
                },
                ..CameraUniforms::placeholder()
            },
        })
        .collect();
    let mut runs: Vec<&[Frame]> = frames.chunks(1).collect();
    runs.push(&frames);
    let mut rendered = render_ferrous_runs(&runs, PackSettings::AA_ONLY, label);
    let sequence = rendered.pop().expect("sequence");
    let fresh: Vec<RgbaImage> = rendered
        .into_iter()
        .map(|mut run| run.pop().expect("frame"))
        .collect();
    let object_luma =
        0.2126 * object[0] as f64 + 0.7152 * object[1] as f64 + 0.0722 * object[2] as f64;

    let (mut sum, mut worst, mut ghost, mut count) = (0.0, 0.0f64, 0.0, 0usize);
    for t in 1..scenes.len() {
        let covered = |x: u32, y: u32, left: u32, pad: u32| {
            (left.saturating_sub(pad)..left + size + pad).contains(&x)
                && ((50 - pad)..50 + size + pad).contains(&y)
        };
        for y in 0..SIZE {
            for x in 0..SIZE {
                if !covered(x, y, lefts[t - 1], 0) || covered(x, y, lefts[t], margin) {
                    continue;
                }
                let gap = (luma_at(&sequence[t], x, y) - luma_at(&fresh[t], x, y)).abs();
                sum += gap;
                worst = worst.max(gap);
                ghost += (object_luma - luma_at(&fresh[t], x, y)).abs();
                count += 1;
            }
        }
    }
    assert!(count > 0, "{label}: empty trail");
    (sum / count as f64, worst, ghost / count as f64)
}

#[test]
fn ferrous_aa_rejects_history_a_moving_object_leaves_behind() {
    require_gpu!();
    // A mob walking across busy foliage, with no motion vectors: a grey
    // square, nearer than the wall, stepping four pixels right per frame.
    // The pixels it has just uncovered hold wall now and held the mob last
    // frame. Their neighbourhood is busy wall, with a spread wide enough to
    // contain the mob's grey, so the colour clip alone would let the mob's
    // history through there — only the depth test can reject it.
    const SIZE_PX: u32 = 20;
    let grey = [128, 128, 128];
    let lefts: Vec<u32> = (0..6).map(|t| 30 + 4 * t).collect();
    let scenes: Vec<(RgbaImage, RgbaImage)> = lefts
        .iter()
        .map(|&left| wall_with_object(left, SIZE_PX, true, [0; 3], grey, 12, 40))
        .collect();
    let (mean, worst, ghost) =
        trail_gap(&scenes, &lefts, SIZE_PX, grey, 0, false, "aa-disocclusion");
    eprintln!(
        "DIAGNOSTIC ferrous AA disocclusion: uncovered wall sits {mean:.2} luma (worst \
         {worst:.2}) from a history-free resolve; a full ghost would be {ghost:.2}"
    );
    assert!(
        mean < 0.5 && worst < 3.0,
        "wall uncovered by a moving object must not carry the object's history: \
         {mean:.2} luma mean (worst {worst:.2}) from a history-free resolve, where a \
         full ghost would be {ghost:.2}"
    );
}

#[test]
fn ferrous_aa_clips_history_when_something_moves_at_the_same_depth() {
    require_gpu!();
    // Something bright sliding over a plain dark wall with no depth change
    // at all — an item frame's contents, a sign, a texture animating, or a
    // mob far enough away that its depth is the wall's to within the
    // tolerance. Depth admits every pixel's history, so whatever keeps the
    // trail clean is the colour clip.
    const SIZE_PX: u32 = 16;
    let bright = [230, 220, 200];
    let lefts: Vec<u32> = (0..6).map(|t| 30 + 4 * t).collect();
    let scenes: Vec<(RgbaImage, RgbaImage)> = lefts
        .iter()
        .map(|&left| wall_with_object(left, SIZE_PX, false, [60, 62, 58], bright, 12, 12))
        .collect();
    // One pixel clear of the object's current position: right against it,
    // the clip box legitimately contains the object's colour.
    let (mean, worst, ghost) = trail_gap(&scenes, &lefts, SIZE_PX, bright, 1, false, "aa-clip");
    eprintln!(
        "DIAGNOSTIC ferrous AA same-depth motion: the trail sits {mean:.2} luma (worst \
         {worst:.2}) from a history-free resolve; a full ghost would be {ghost:.2}"
    );
    assert!(
        mean < 0.5 && worst < 3.0,
        "a bright object moving at the wall's own depth must not leave a trail: \
         {mean:.2} luma mean (worst {worst:.2}) from a history-free resolve, where a \
         full ghost would be {ghost:.2}"
    );
}

#[test]
fn ferrous_aa_strength_zero_is_a_pass_through() {
    require_gpu!();
    // The drifting wire scene again, with `aa_strength` at 0: every frame
    // must be exactly what a history-free render of it is (nothing carried
    // over, though the passes still run and still keep their history), and,
    // with every other dial off too, the game's frame to within the dither.
    const FRAMES: usize = 6;
    let shift_at = |t: usize| (0.29 * t as f32, 0.17 * t as f32);
    let scenes: Vec<(RgbaImage, RgbaImage)> =
        (0..FRAMES).map(|t| wire_frame(shift_at(t))).collect();
    let frames: Vec<Frame> = scenes
        .iter()
        .enumerate()
        .map(|(t, (color, depth))| Frame {
            color,
            depth,
            camera: wire_camera(shift_at(t), shift_at(t.saturating_sub(1))),
        })
        .collect();
    let mut runs: Vec<&[Frame]> = frames.chunks(1).collect();
    runs.push(&frames);
    let mut off = render_ferrous_runs(&runs, PackSettings::NEUTRAL, "aa-off");
    let sequence = off.pop().expect("sequence");
    let on = render_ferrous_runs(&[&frames], PackSettings::AA_ONLY, "aa-off-on")
        .pop()
        .expect("sequence");

    let mut worst = 0;
    let mut resolved_moved = 0;
    for t in 0..FRAMES {
        let fresh = &off[t][0];
        assert_eq!(
            &sequence[t], fresh,
            "frame {t}: with aa_strength 0 no history may reach the screen"
        );
        for y in 0..SIZE {
            for x in 0..SIZE {
                for c in 0..3 {
                    let input = channel(&scenes[t].0, x, y, c);
                    if vignette_radius(x, y) < VIGNETTE_START {
                        worst = worst.max((channel(&sequence[t], x, y, c) - input).abs());
                    }
                    if (channel(&on[t], x, y, c) - channel(&sequence[t], x, y, c)).abs() > 2 {
                        resolved_moved += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "DIAGNOSTIC ferrous AA off: worst centre delta from game_color {worst}; \
         {resolved_moved} channels move by more than 2 codes with it on"
    );
    assert!(
        worst <= 1,
        "with aa_strength 0 (and every other dial off) the frame must pass through \
         to within the dither (worst channel delta {worst})"
    );
    assert!(
        resolved_moved > 500,
        "and at full strength the same frames must actually change along their \
         edges ({resolved_moved} channels moved), or this proves nothing"
    );
}

#[test]
fn ferrous_aa_history_lines_up_under_a_whole_pixel_camera_step() {
    require_gpu!();
    // The camera steps exactly two pixels right and one down (for the wire
    // plane). The second frame is then the first, shifted by whole pixels:
    // last frame's resolve, reprojected, holds exactly what this frame's
    // FXAA produces, so a correctly registered history changes nothing and
    // the second frame must match its own history-free resolve. This is the
    // registration check the sub-pixel tests cannot make on their own. It is
    // what catches reprojecting an edge pixel by its own depth: the sky
    // pixels FXAA darkened beside a wire would fetch last frame's plain sky
    // from the same screen position (sky does not move under translation)
    // instead of last frame's darkened edge two pixels over (measured 0.95
    // luma off), and a mis-signed camera translation (1.82).
    let (start, step) = ((0.0, 0.0), (2.0, 1.0));
    let (start_color, start_depth) = wire_frame(start);
    let (color, depth) = wire_frame(step);
    let frames = [
        Frame {
            color: &start_color,
            depth: &start_depth,
            camera: wire_camera(start, start),
        },
        Frame {
            color: &color,
            depth: &depth,
            camera: wire_camera(step, start),
        },
    ];
    let mut runs = render_ferrous_runs(
        &[&frames, &frames[1..2]],
        PackSettings::AA_ONLY,
        "aa-registration",
    );
    let fresh = runs.pop().expect("history-free run").pop().expect("frame");
    let stepped = runs.pop().expect("sequence").pop().expect("frame");
    let region = wire_region(std::slice::from_ref(&wire_frame_supersampled(step)));
    let gap = mean_abs_luma_error(&stepped, &fresh, &region);
    eprintln!(
        "DIAGNOSTIC ferrous AA whole-pixel step: the stepped frame sits {gap:.2} luma \
         from its history-free resolve over {} edge pixels",
        region.len()
    );
    assert!(
        gap < 0.4,
        "after a whole-pixel camera step the reprojected history must land exactly on \
         this frame's edges ({gap:.2} luma mean from the history-free resolve)"
    );
}

/// The camera pass's five lens effects are opt-in, and each does what its
/// dial says once turned on. Every one defaults to 0, where the pass must be
/// an exact copy of the composite's output: that half is held by
/// `ferrous_composite_is_a_finishing_pass` (identity to within a code with
/// every dial off) and by the goldens, blessed before the pass existed. Here,
/// each effect against the same frame with it off:
///
/// - chromatic aberration fringes the disc's edges and leaves the centre of
///   the frame, where its offset is zero, exactly alone;
/// - sharpen raises contrast across the comb's edges and nowhere else;
/// - depth of field focused on the ground at the centre blurs the far sky's
///   disc edge and leaves the in-focus ground alone;
/// - the lens flare adds light only with the sun in view, and none with it
///   behind the camera;
/// - motion blur smears the frame when the camera moved and changes nothing
///   at all when it did not.
#[test]
fn ferrous_camera_effects_are_opt_in_and_each_does_its_job() {
    require_gpu!();
    let color = synthetic_game_color();
    let depth = synthetic_game_depth();
    let camera = CameraUniforms::placeholder();
    let base = PackSettings::COMPOSITE_ONLY;
    let off = render_ferrous_with(&color, &depth, &camera, base, "camera-off");
    let changed = |image: &RgbaImage| differing_fraction_of_pixels(image, &off);

    // Chromatic aberration.
    let ca = render_ferrous_with(
        &color,
        &depth,
        &camera,
        PackSettings {
            chromatic_aberration: 4.0,
            ..base
        },
        "camera-ca",
    );
    let ca_changed = changed(&ca);
    let centre = SIZE / 2;
    assert!(
        ca_changed > 0.01,
        "chromatic aberration must fringe edges ({ca_changed:.4} of pixels changed)"
    );
    for c in 0..3 {
        assert_eq!(
            channel(&ca, centre, centre, c),
            channel(&off, centre, centre, c),
            "chromatic aberration has no offset at the frame's centre"
        );
    }
    // Green is never offset.
    let green_moved = (0..SIZE)
        .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
        .filter(|&(x, y)| channel(&ca, x, y, 1) != channel(&off, x, y, 1))
        .count();
    assert_eq!(
        green_moved, 0,
        "chromatic aberration shifts red and blue only"
    );

    // Sharpen: local contrast across the block's vertical edges grows.
    let sharp = render_ferrous_with(
        &color,
        &depth,
        &camera,
        PackSettings {
            sharpen: 4.0,
            ..base
        },
        "camera-sharpen",
    );
    let sharp_changed = changed(&sharp);
    assert!(
        sharp_changed > 0.005 && sharp_changed < 0.5,
        "sharpen must touch edges and leave flat areas alone ({sharp_changed:.4} changed)"
    );
    let contrast = |image: &RgbaImage| {
        let mut sum = 0.0;
        for y in 0..SIZE {
            for x in 1..SIZE {
                sum += (luma_at(image, x, y) - luma_at(image, x - 1, y)).abs();
            }
        }
        sum
    };
    assert!(
        contrast(&sharp) > contrast(&off),
        "sharpen must raise local contrast ({:.1} vs {:.1})",
        contrast(&sharp),
        contrast(&off)
    );

    // Depth of field: focus on the near ground at the frame's centre; the
    // sky (at the far plane) is out of focus and its disc edge softens. The
    // autofocus tap at uv (0.5, 0.5) lands on the corner of four texels,
    // and the fixture's horizon runs right through it, so the 2x2 around
    // the centre is made ground: which texel the sampler's tie-break picks
    // must not decide what is in focus. (Only the focus distance changes;
    // every assertion below looks well away from those four texels.)
    let mut focus_depth = depth.clone();
    for y in SIZE / 2 - 1..=SIZE / 2 {
        for x in SIZE / 2 - 1..=SIZE / 2 {
            let code = ground_code(HORIZON);
            let offset = ((y * SIZE + x) * 4) as usize;
            focus_depth.pixels[offset..offset + 3].copy_from_slice(&[code, code, code]);
        }
    }
    let dof = render_ferrous_with(
        &color,
        &focus_depth,
        &camera,
        PackSettings {
            dof_strength: 4.0,
            ..base
        },
        "camera-dof",
    );
    let sky_changed = (0..HORIZON - 4)
        .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
        .filter(|&(x, y)| (0..3).any(|c| channel(&dof, x, y, c) != channel(&off, x, y, c)))
        .count();
    assert!(
        sky_changed > 50,
        "depth of field must blur the out-of-focus sky ({sky_changed} sky pixels changed)"
    );
    let disc_edge = |image: &RgbaImage| {
        let (cx, cy) = DISC_CENTRE;
        let inside = luma_at(image, (cx + DISC_RADIUS - 1.5) as u32, cy as u32);
        let outside = luma_at(image, (cx + DISC_RADIUS + 1.5) as u32, cy as u32);
        inside - outside
    };
    assert!(
        disc_edge(&dof) < disc_edge(&off),
        "the out-of-focus disc's edge must soften ({:.1} vs {:.1})",
        disc_edge(&dof),
        disc_edge(&off)
    );

    // Lens flare: light added with the sun in view, none with it behind.
    let flare_settings = PackSettings {
        lens_flare: 2.0,
        ..base
    };
    let sun = sun_on_disc_camera();
    let sun_off = render_ferrous_with(&color, &depth, &sun, base, "camera-sun-off");
    let sun_flare = render_ferrous_with(&color, &depth, &sun, flare_settings, "camera-sun-flare");
    let gain = mean_luma_gain(&sun_flare, &sun_off, |_, _| true);
    assert!(
        gain > 0.2,
        "a lens flare toward an unblocked sun must add light ({gain:.3} mean luma)"
    );
    let behind = render_ferrous_with(
        &color,
        &depth,
        &camera,
        flare_settings,
        "camera-flare-behind",
    );
    assert_eq!(
        changed(&behind),
        0.0,
        "no flare with the sun behind the camera"
    );

    // Motion blur, over the raycast ground so every pixel has a real depth
    // to reproject: a still camera blurs nothing, a moved one smears.
    let position = [0.0, RAYCAST_CAMERA_HEIGHT, 0.0];
    let moved_from = [0.0, RAYCAST_CAMERA_HEIGHT, 1.5];
    let rotation = raycast_rotation_x(RAYCAST_PITCH_DEGREES.to_radians());
    let ground_depth = raycast_game_depth(position, &rotation);
    let blur = PackSettings {
        motion_blur: 2.0,
        ..base
    };
    let still = raycast_camera(position, position, 0.0);
    let moved = raycast_camera(position, moved_from, 0.0);
    let still_off = render_ferrous_with(&color, &ground_depth, &still, base, "camera-still-off");
    let still_on = render_ferrous_with(&color, &ground_depth, &still, blur, "camera-still-blur");
    assert_eq!(
        differing_fraction_of_pixels(&still_on, &still_off),
        0.0,
        "motion blur must do nothing while the camera is still"
    );
    let moved_off = render_ferrous_with(&color, &ground_depth, &moved, base, "camera-moved-off");
    let moved_on = render_ferrous_with(&color, &ground_depth, &moved, blur, "camera-moved-blur");
    let smeared = differing_fraction_of_pixels(&moved_on, &moved_off);
    assert!(
        smeared > 0.01,
        "motion blur must smear the frame after the camera moved ({smeared:.4} changed)"
    );
    eprintln!(
        "DIAGNOSTIC ferrous camera effects: ca {ca_changed:.4}, sharpen {sharp_changed:.4}, \
         dof sky {sky_changed}, flare gain {gain:.3}, motion {smeared:.4}"
    );
}

/// The view through water, lava and powder snow (`camera.slang`'s
/// `medium_distort` and `frost`, keyed on the contract's `eye_in_water`):
///
/// - in air the dial does nothing at all, so the pack's look and goldens
///   above the surface are untouched by its default of 1;
/// - under water the frame wobbles: edges move, and move differently a
///   moment later (the ripple drifts with `time_seconds`);
/// - at 0 the dial switches it off: under water then renders exactly as in
///   air;
/// - in lava the shimmer is larger than under water;
/// - in powder snow the frame frosts from its edges: the corners change
///   and the centre, where the frost is zero, does not.
#[test]
fn ferrous_eye_in_water_distorts_the_view_only_when_submerged() {
    use ferridian_contract::eye_in_water::{AIR, LAVA, POWDER_SNOW, WATER};
    require_gpu!();
    let color = synthetic_game_color();
    let depth = synthetic_game_depth();
    let on = PackSettings {
        underwater_distortion: 2.0,
        ..PackSettings::COMPOSITE_ONLY
    };
    let off = PackSettings {
        underwater_distortion: 0.0,
        ..on
    };
    let eye = |medium: f32, time_seconds: f32| CameraUniforms {
        eye_in_water: medium,
        time_seconds,
        ..CameraUniforms::placeholder()
    };

    let air_off = render_ferrous_with(&color, &depth, &eye(AIR, 1.0), off, "eye-air-off");
    let air_on = render_ferrous_with(&color, &depth, &eye(AIR, 1.0), on, "eye-air-on");
    assert_eq!(
        differing_fraction_of_pixels(&air_on, &air_off),
        0.0,
        "in air the underwater distortion must change nothing"
    );

    let water_off = render_ferrous_with(&color, &depth, &eye(WATER, 1.0), off, "eye-water-off");
    assert_eq!(
        differing_fraction_of_pixels(&water_off, &air_off),
        0.0,
        "with the dial at 0, under water renders exactly as in air"
    );
    let water = render_ferrous_with(&color, &depth, &eye(WATER, 1.0), on, "eye-water");
    let wobble = differing_fraction_of_pixels(&water, &air_off);
    assert!(
        wobble > 0.02,
        "under water the view must wobble ({wobble:.4} of pixels changed)"
    );
    let later = render_ferrous_with(&color, &depth, &eye(WATER, 1.7), on, "eye-water-later");
    let drift = differing_fraction_of_pixels(&later, &water);
    assert!(
        drift > 0.02,
        "the ripple must drift with time ({drift:.4} of pixels differ 0.7 s later)"
    );

    let all: Vec<(u32, u32)> = (0..SIZE)
        .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
        .collect();
    let lava = render_ferrous_with(&color, &depth, &eye(LAVA, 1.0), on, "eye-lava");
    let water_shift = mean_abs_luma_error(&water, &air_off, &all);
    let lava_shift = mean_abs_luma_error(&lava, &air_off, &all);
    assert!(
        lava_shift > water_shift * 1.5,
        "lava's heat shimmer must be larger than water's ripple \
         ({lava_shift:.3} vs {water_shift:.3} mean luma)"
    );

    let snow = render_ferrous_with(&color, &depth, &eye(POWDER_SNOW, 1.0), on, "eye-snow");
    let corner_change = (4..20)
        .flat_map(|y| (4..20).map(move |x| (x, y)))
        .filter(|&(x, y)| (0..3).any(|c| channel(&snow, x, y, c) != channel(&air_off, x, y, c)))
        .count();
    assert!(
        corner_change > 100,
        "powder snow must frost the frame's corners ({corner_change} of 256 corner pixels changed)"
    );
    let centre = SIZE / 2;
    for c in 0..3 {
        assert_eq!(
            channel(&snow, centre, centre, c),
            channel(&air_off, centre, centre, c),
            "powder snow leaves the centre of the frame clear"
        );
    }
    eprintln!(
        "DIAGNOSTIC ferrous eye in water: water {wobble:.4} changed ({water_shift:.3} luma), \
         drift {drift:.4}, lava {lava_shift:.3} luma, snow corners {corner_change}/256"
    );
}

// ---------------------------------------------------------------------------
// Sub-pixel jitter
// ---------------------------------------------------------------------------

/// The shim's jitter for frame `index`: the Halton (2, 3) sequence's first
/// eight points, centred on the pixel (`FrameState.JITTER` in the shim is
/// the same eight).
fn halton_jitter(index: usize) -> (f32, f32) {
    let halton = |mut i: usize, base: usize| {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while i > 0 {
            f /= base as f32;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    };
    let i = index % 8 + 1;
    (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

/// Mean absolute frame-to-frame luma change over `pixels`, across
/// `images`: how much a still frame flickers.
fn flicker(images: &[RgbaImage], pixels: &[(u32, u32)]) -> f64 {
    let mut total = 0.0;
    for t in 1..images.len() {
        for &(x, y) in pixels {
            total += (luma_at(&images[t], x, y) - luma_at(&images[t - 1], x, y)).abs();
        }
    }
    total / ((images.len() - 1) * pixels.len()) as f64
}

#[test]
fn ferrous_aa_converges_a_jittered_still_frame_toward_supersampled() {
    require_gpu!();
    // A still camera whose projection the shim jitters: frame t samples the
    // wire scene at each pixel centre minus `halton_jitter(t)`, and says so
    // in `camera.jitter`. The temporal resolve then sees a different point
    // inside every pixel each frame and, averaging them, should converge
    // on the supersampled frame: thin wires whole, the leaf's staircase
    // gone. Without jitter a still frame can only ever get FXAA's guess.
    const FRAMES: usize = 48;
    const MEASURED: usize = 16;
    let scenes: Vec<(RgbaImage, RgbaImage)> = (0..FRAMES)
        .map(|t| {
            let j = halton_jitter(t);
            wire_frame((-j.0, -j.1))
        })
        .collect();
    let still = wire_camera((0.0, 0.0), (0.0, 0.0));
    let jittered: Vec<Frame> = scenes
        .iter()
        .enumerate()
        .map(|(t, (color, depth))| Frame {
            color,
            depth,
            camera: CameraUniforms {
                jitter: [halton_jitter(t).0, halton_jitter(t).1],
                ..still
            },
        })
        .collect();
    let (color, depth) = wire_frame((0.0, 0.0));
    let unjittered = vec![
        Frame {
            color: &color,
            depth: &depth,
            camera: still,
        };
        FRAMES
    ];
    let supersampled = wire_frame_supersampled((0.0, 0.0));
    let reference_frame = [Frame {
        color: &supersampled,
        ..unjittered[0]
    }];

    let reference = render_ferrous_runs(&[&reference_frame], PackSettings::NEUTRAL, "jitter-ref")
        .pop()
        .expect("reference")
        .pop()
        .expect("frame");
    let mut on = render_ferrous_runs(&[&unjittered, &jittered], PackSettings::AA_ONLY, "jitter");
    let jittered_out = on.pop().expect("jittered run");
    let still_out = on.pop().expect("unjittered run");
    for (t, image) in jittered_out.iter().enumerate() {
        assert_no_black_pixels(image, &format!("jitter frame {t}"));
    }

    let window = FRAMES - MEASURED..FRAMES;
    let region = wire_region(std::slice::from_ref(&supersampled));
    let error_of = |images: &[RgbaImage]| {
        window
            .clone()
            .map(|t| mean_abs_luma_error(&images[t], &reference, &region))
            .sum::<f64>()
            / window.len() as f64
    };
    let still_error = error_of(&still_out);
    let jittered_error = error_of(&jittered_out);
    let still_flicker = flicker(&still_out[window.clone()], &region);
    let jittered_flicker = flicker(&jittered_out[window.clone()], &region);
    // What the raw jittered frames themselves flicker by: the shimmer a
    // jitter without a resolve would put on screen.
    let raw: Vec<RgbaImage> = scenes[window.clone()]
        .iter()
        .map(|(c, _)| c.clone())
        .collect();
    let raw_flicker = flicker(&raw, &region);
    let shallow = |x: u32, y: u32| {
        vignette_radius(x, y) < VIGNETTE_START && near_shallow_edge(x as f32 + 0.5, y as f32 + 0.5)
    };
    let still_energy = horizontal_gradient_energy(&still_out[FRAMES - 1], shallow);
    let jittered_energy = horizontal_gradient_energy(&jittered_out[FRAMES - 1], shallow);
    let reference_energy = horizontal_gradient_energy(&reference, shallow);
    eprintln!(
        "DIAGNOSTIC ferrous jittered AA, still camera ({} edge pixels, last {MEASURED} of \
         {FRAMES} frames): mean error vs supersampled {still_error:.2} unjittered -> \
         {jittered_error:.2} jittered luma; flicker {still_flicker:.3} unjittered, \
         {jittered_flicker:.3} jittered ({raw_flicker:.2} raw jittered frames); gradient \
         energy along shallow edges {still_energy:.0} -> {jittered_energy:.0} \
         ({reference_energy:.0} supersampled)",
        region.len()
    );
    assert!(
        jittered_error < still_error * 0.6,
        "a jittered still frame must converge well past what FXAA alone gets: mean \
         error vs supersampled {still_error:.2} unjittered, {jittered_error:.2} jittered"
    );
    assert!(
        jittered_flicker < raw_flicker * 0.25,
        "and the resolve must hide the jitter, not show it: flicker {jittered_flicker:.3} \
         resolved, {raw_flicker:.2} in the raw jittered frames"
    );
    assert!(
        (jittered_energy - reference_energy).abs() < (still_energy - reference_energy).abs(),
        "and the shallow edges' staircase must end up closer to the supersampled \
         frame's ramp (gradient energy {still_energy:.0} unjittered, \
         {jittered_energy:.0} jittered, {reference_energy:.0} supersampled)"
    );
}

#[test]
fn ferrous_aa_does_not_ghost_while_jittered() {
    require_gpu!();
    // The two ghosting cases above, with the shim jittering: the resolve's
    // jittered depth guard is lenient (a silhouette pixel may match anything
    // its neighbourhood holds) and its colour clip wider, so check that a
    // moving object still leaves no trail. One pixel of margin in both: right
    // beside the object the neighbourhood legitimately holds it.
    const SIZE_PX: u32 = 20;
    let grey = [128, 128, 128];
    let lefts: Vec<u32> = (0..6).map(|t| 30 + 4 * t).collect();
    let busy: Vec<(RgbaImage, RgbaImage)> = lefts
        .iter()
        .map(|&left| wall_with_object(left, SIZE_PX, true, [0; 3], grey, 12, 40))
        .collect();
    let (d_mean, d_worst, d_ghost) = trail_gap(
        &busy,
        &lefts,
        SIZE_PX,
        grey,
        1,
        true,
        "aa-jitter-disocclusion",
    );
    let bright = [230, 220, 200];
    let plain: Vec<(RgbaImage, RgbaImage)> = lefts
        .iter()
        .map(|&left| wall_with_object(left, 16, false, [60, 62, 58], bright, 12, 12))
        .collect();
    let (c_mean, c_worst, c_ghost) =
        trail_gap(&plain, &lefts, 16, bright, 1, true, "aa-jitter-clip");
    eprintln!(
        "DIAGNOSTIC ferrous AA jittered trails: disocclusion {d_mean:.2} luma (worst \
         {d_worst:.2}, full ghost {d_ghost:.2}); same depth {c_mean:.2} (worst {c_worst:.2}, \
         full ghost {c_ghost:.2})"
    );
    assert!(
        d_mean < 0.5 && d_worst < 3.0,
        "jittered, wall uncovered by a moving object must not carry its history: \
         {d_mean:.2} luma mean (worst {d_worst:.2}), a full ghost {d_ghost:.2}"
    );
    assert!(
        c_mean < 0.5 && c_worst < 3.0,
        "jittered, an object moving at the wall's depth must not leave a trail: \
         {c_mean:.2} luma mean (worst {c_worst:.2}), a full ghost {c_ghost:.2}"
    );
}

#[test]
fn ferrous_aa_jitter_is_inert_when_zero() {
    require_gpu!();
    // `camera.jitter` at zero (the shim not jittering) must leave the resolve
    // exactly as it was: the drifting wire scene, with the placeholder's zero
    // and with an explicit one, frame for frame.
    const FRAMES: usize = 6;
    let shift_at = |t: usize| (0.29 * t as f32, 0.17 * t as f32);
    let scenes: Vec<(RgbaImage, RgbaImage)> =
        (0..FRAMES).map(|t| wire_frame(shift_at(t))).collect();
    let frames: Vec<Frame> = scenes
        .iter()
        .enumerate()
        .map(|(t, (color, depth))| Frame {
            color,
            depth,
            camera: wire_camera(shift_at(t), shift_at(t.saturating_sub(1))),
        })
        .collect();
    let zero: Vec<Frame> = frames
        .iter()
        .map(|frame| Frame {
            camera: CameraUniforms {
                jitter: [0.0, -0.0],
                ..frame.camera
            },
            ..*frame
        })
        .collect();
    let mut runs = render_ferrous_runs(&[&frames, &zero], PackSettings::AA_ONLY, "jitter-zero");
    let b = runs.pop().expect("zero run");
    let a = runs.pop().expect("default run");
    assert!(a == b, "a zero jitter must be the unjittered resolve");
}

// ---------------------------------------------------------------------------
// Colour grading
// ---------------------------------------------------------------------------

/// A hue sweep across the frame and a value ramp down it, at moderate
/// saturation: something of every colour at every brightness for a grade to
/// act on. All sky, so nothing depth-driven runs.
fn grade_fixture() -> (RgbaImage, RgbaImage) {
    let mut color = RgbaImage::new(SIZE, SIZE);
    let depth = uniform_game_color(SKY_CODE, None);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let hue = x as f32 / SIZE as f32 * 6.0;
            let value = 0.08 + 0.88 * y as f32 / (SIZE - 1) as f32;
            let saturation = 0.55;
            let channel_of = |shift: f32| {
                let k = (hue + shift) % 6.0;
                let ramp = k.min(4.0 - k).clamp(0.0, 1.0);
                value * (1.0 - saturation * ramp)
            };
            let rgb = [channel_of(5.0), channel_of(3.0), channel_of(1.0)];
            let offset = ((y * SIZE + x) * 4) as usize;
            for (c, value) in rgb.iter().enumerate() {
                color.pixels[offset + c] = (value * 255.0).round() as u8;
            }
            color.pixels[offset + 3] = 255;
        }
    }
    (color, depth)
}

/// Means over the vignette-free centre: red minus blue (warmth), the
/// channel spread (saturation) and the darkest tenth's luma (black level).
fn grade_stats(image: &RgbaImage) -> (f64, f64, f64) {
    let (mut warmth, mut spread, mut count) = (0.0, 0.0, 0.0);
    let mut lumas = Vec::new();
    for y in 0..SIZE {
        for x in 0..SIZE {
            if vignette_radius(x, y) >= VIGNETTE_START {
                continue;
            }
            let c = |i| channel(image, x, y, i) as f64;
            warmth += c(0) - c(2);
            spread += c(0).max(c(1)).max(c(2)) - c(0).min(c(1)).min(c(2));
            lumas.push(luma_at(image, x, y));
            count += 1.0;
        }
    }
    lumas.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let darkest = &lumas[..lumas.len() / 10];
    (
        warmth / count,
        spread / count,
        darkest.iter().sum::<f64>() / darkest.len() as f64,
    )
}

#[test]
fn ferrous_colour_grades_are_presets_and_neutral_is_off() {
    require_gpu!();
    let (color, depth) = grade_fixture();
    let camera = CameraUniforms::placeholder();
    let render = |grade: u32, grade_strength: f32, label: &str| {
        render_ferrous_with(
            &color,
            &depth,
            &camera,
            PackSettings {
                grade,
                grade_strength,
                ..PackSettings::NEUTRAL
            },
            label,
        )
    };
    let neutral = render(0, 1.0, "grade-neutral");
    let warm = render(1, 1.0, "grade-warm");
    let warm_half = render(1, 0.5, "grade-warm-half");
    let warm_off = render(1, 0.0, "grade-warm-off");
    let cool = render(2, 1.0, "grade-cool");
    let film = render(3, 1.0, "grade-film");
    let vivid = render(4, 1.0, "grade-vivid");
    let out_of_range = render(9, 1.0, "grade-out-of-range");

    assert!(neutral == warm_off, "strength 0 must be no grade at all");
    assert!(
        neutral == out_of_range,
        "an unknown preset must be no grade"
    );
    let (n_warmth, n_spread, n_black) = grade_stats(&neutral);
    let (w_warmth, _, _) = grade_stats(&warm);
    let (h_warmth, _, _) = grade_stats(&warm_half);
    let (c_warmth, _, _) = grade_stats(&cool);
    let (_, f_spread, f_black) = grade_stats(&film);
    let (_, v_spread, _) = grade_stats(&vivid);
    eprintln!(
        "DIAGNOSTIC ferrous grades: warmth (R-B) {n_warmth:.1} neutral, {w_warmth:.1} warm \
         ({h_warmth:.1} at half), {c_warmth:.1} cool; spread {n_spread:.1} neutral, \
         {f_spread:.1} film, {v_spread:.1} vivid; black level {n_black:.1} neutral, \
         {f_black:.1} film"
    );
    assert!(w_warmth > n_warmth + 8.0, "Warm must warm the frame");
    assert!(
        h_warmth > n_warmth + 2.0 && h_warmth < w_warmth - 2.0,
        "half strength must sit between neutral and the full grade"
    );
    assert!(c_warmth < n_warmth - 6.0, "Cool must cool the frame");
    // The darkest tenth of the fixture is a dark grey, not black, where the
    // lift is a little over two codes (measured 2.5).
    assert!(f_black > n_black + 1.5, "Film must lift the blacks");
    assert!(f_spread < n_spread * 0.95, "Film must soften the colour");
    assert!(v_spread > n_spread * 1.15, "Vivid must saturate the frame");
}
