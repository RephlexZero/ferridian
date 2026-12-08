//! M4 seam end to end: the real reference pack — compiled by the pinned
//! slangc, loaded as an untrusted artifact, wired by name (binding ↔
//! resource), instantiated as images/descriptors/pipelines — *executes* on a
//! real device: four scheduled passes over synthetic game inputs, pixels out,
//! validation silent. No seam is mocked.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ash::vk;
use ferridian_engine::exec::{StagePlan, plan_execution};
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{
    RgbaImage, TestGpu, create_target, read_back, require_gpu, upload_texture,
};
use ferridian_vk_rt::{CameraUniforms, OutputTarget, PackExecutor};

const SIZE: u32 = 128;

fn reference_pack_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs/reference")
}

/// Two-tone albedo: warm left half, cool right half.
fn synthetic_game_color() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let offset = ((y * SIZE + x) * 4) as usize;
            let rgb: [u8; 3] = if x < SIZE / 2 {
                [200, 140, 80]
            } else {
                [80, 120, 200]
            };
            image.pixels[offset..offset + 3].copy_from_slice(&rgb);
            image.pixels[offset + 3] = 255;
        }
    }
    image
}

/// Depth plateaus: near geometry in the top half, far-but-real geometry in
/// the bottom half. Hardware depth is hyperbolic — under the placeholder
/// camera (NEAR 0.05, FAR 512) an 8-bit ramp collapses almost the whole far
/// field into a handful of quantization steps, so a smooth u8 ramp cannot
/// exercise the fog march. Two plateaus can: ~0.07 view units vs ~12.4.
///
/// Reversed-Z, matching Minecraft 26.2's real Vulkan backend (README
/// follow-ups): hardware depth is 1.0 at the near plane and 0.0 at the far
/// plane/empty-sky clear. The far plateau here is code 1, *not* 0: raw code
/// 0 is the reversed-Z clear value — this pack's sky sentinel (`is_sky_depth`
/// in common.slang) — and code 1 is the closest a real, drawn surface can
/// get to the far plane without being physically indistinguishable from "no
/// surface was drawn here" at all. That distinction didn't matter before the
/// sky fixes landed (both codes marched the same way); now that sky pixels
/// get a different, sky-aware treatment, conflating "very far real geometry"
/// with "the empty clear value" would silently stop this fixture from
/// testing what it says it tests. `reference_pack_sky_and_discontinuity` in
/// this file exercises the true sky case with a dedicated fixture instead.
fn synthetic_game_depth() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        let depth = if y < SIZE / 2 { 178 } else { 1 };
        for x in 0..SIZE {
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[depth, depth, depth, 255]);
        }
    }
    image
}

fn mean_luma(image: &RgbaImage, rows: std::ops::Range<u32>) -> f64 {
    let mut sum = 0u64;
    let mut count = 0u64;
    for y in rows {
        for x in 0..image.width {
            let offset = ((y * image.width + x) * 4) as usize;
            sum += image.pixels[offset] as u64
                + image.pixels[offset + 1] as u64
                + image.pixels[offset + 2] as u64;
            count += 3;
        }
    }
    sum as f64 / count as f64
}

#[test]
fn reference_pack_executes_end_to_end_on_a_real_device() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&reference_pack_dir(), &compiler).expect("reference pack compiles");
    let out = std::env::temp_dir().join(format!("ferridian-pack-exec-{}", std::process::id()));
    write_artifact(&artifact, &out).expect("write artifact");

    // Loaded exactly as the watcher would load it: untrusted artifact bytes.
    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("reference pack wires by name");
    assert_eq!(plan.passes.len(), 4);
    assert_eq!(
        plan.passes.last().map(|pass| pass.name.as_str()),
        Some("composite"),
        "the swapchain writer is scheduled last"
    );
    assert_eq!(
        plan.external_inputs
            .iter()
            .map(|resource| resource.0.as_str())
            .collect::<Vec<_>>(),
        vec!["game_color", "game_depth"]
    );
    assert_eq!(
        plan.intermediates
            .iter()
            .map(|decl| decl.resource.0.as_str())
            .collect::<Vec<_>>(),
        vec!["shadow_mask", "lit", "fog"]
    );
    // Camera-consuming passes wire the contract block; composite never
    // references it, and slangc strips the unused declaration.
    assert_eq!(
        plan.passes
            .iter()
            .map(|pass| (pass.name.as_str(), pass.camera_binding))
            .collect::<Vec<_>>(),
        vec![
            ("shadows", Some(7)),
            ("deferred", Some(7)),
            ("volumetric", Some(7)),
            ("composite", None),
        ]
    );
    // Volumetric is the pack's first compute pass: dispatched over the
    // frame, writing `fog` as a storage image instead of an attachment.
    assert_eq!(
        plan.passes[2].stage,
        StagePlan::Compute {
            entry: "cs_main".to_owned(),
            workgroup_size: [8, 8, 1],
        }
    );
    assert_eq!(plan.passes[2].output_binding, Some(2));

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &synthetic_game_color());
    let mut game_depth = upload_texture(runtime, &synthetic_game_depth());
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
        &CameraUniforms::placeholder(),
        &output,
    )
    .expect("plan instantiates on the device");

    executor.execute(&ctx).expect("pack executes");
    let first = read_back(runtime, target.image, SIZE, SIZE);
    if let Some(dir) = std::env::var_os("FERRIDIAN_EXEC_DUMP") {
        first
            .write_png(&Path::new(&dir).join("pack_exec_output.png"))
            .expect("dump output");
    }
    // An executor is a per-reload object, not a per-frame one: the same
    // pipelines must replay deterministically.
    executor.execute(&ctx).expect("pack re-executes");
    let second = read_back(runtime, target.image, SIZE, SIZE);
    assert_eq!(first, second, "two executions produce identical frames");

    // The camera block is live, not baked: pull the far plane in from 512 to
    // 1 view unit and the far plateau's fog march collapses to almost
    // nothing — the fog-attenuated bottom half must brighten back toward its
    // un-fogged albedo. (The sun direction would be a poor probe here: the
    // fixture's plateaus face the camera, so the deferred sun term is
    // already zero.) 1.0, not 8.0: the far plateau sits at depth code 1 now,
    // not the sky clear value 0 (see `synthetic_game_depth`), so it's a
    // partially- rather than fully-saturated fog march at the placeholder's
    // far=512 (~22% attenuated, not ~100%) and needs a smaller pulled-in far
    // plane to still swing the far half's luma by a wide, robust margin.
    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission, so nothing in flight is reading the buffer.
    unsafe {
        executor
            .update_camera(&CameraUniforms {
                far_plane: 1.0,
                ..CameraUniforms::placeholder()
            })
            .expect("camera updates");
    }
    executor
        .execute(&ctx)
        .expect("pack executes with a short far plane");
    let short_range = read_back(runtime, target.image, SIZE, SIZE);
    let foggy_far = mean_luma(&first, SIZE / 2..SIZE);
    let short_far = mean_luma(&short_range, SIZE / 2..SIZE);
    assert!(
        (foggy_far - short_far).abs() > 25.0,
        "a 1-unit far plane must collapse the fog march \
         (far half {foggy_far:.1} vs {short_far:.1})"
    );

    // And restoring the placeholder restores the exact frame.
    // SAFETY: as above — the sunless execution was fence-waited.
    unsafe {
        executor
            .update_camera(&CameraUniforms::placeholder())
            .expect("camera restores");
    }
    executor.execute(&ctx).expect("pack re-executes restored");
    let restored = read_back(runtime, target.image, SIZE, SIZE);
    assert_eq!(
        first, restored,
        "restoring the camera reproduces the frame exactly"
    );

    // Frames in flight: the game records its next frame before the GPU has
    // run the last one, so a host write of the camera block would reach a
    // frame recorded before it. `record_camera_update` writes in-stream
    // instead: record the short-range frame, then a placeholder frame, and
    // only then submit them, in order. Each must draw with its own camera.
    let short_camera = CameraUniforms {
        far_plane: 1.0,
        ..CameraUniforms::placeholder()
    };
    let device = runtime.device();
    let mut in_flight = Vec::new();
    // SAFETY: both buffers are recorded against live executor objects and
    // submitted one at a time with a fence wait before each read-back; the
    // pool and fence are destroyed after the last wait.
    unsafe {
        let pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(runtime.queue_family_index()),
                None,
            )
            .expect("create command pool");
        let buffers = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2),
            )
            .expect("allocate command buffers");
        for (&command_buffer, camera) in buffers
            .iter()
            .zip([short_camera, CameraUniforms::placeholder()])
        {
            device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .expect("begin command buffer");
            executor.record_camera_update(device, command_buffer, &camera);
            executor.record(device, command_buffer);
            device
                .end_command_buffer(command_buffer)
                .expect("end command buffer");
        }
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("create fence");
        for command_buffer in &buffers {
            let submit =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(command_buffer));
            device
                .queue_submit(runtime.queue(), &[submit], fence)
                .expect("submit");
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .expect("wait for frame");
            device.reset_fences(&[fence]).expect("reset fence");
            in_flight.push(read_back(runtime, target.image, SIZE, SIZE));
        }
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
    }
    assert_eq!(
        in_flight[0], short_range,
        "a frame recorded before the next one keeps the camera it was recorded with"
    );
    assert_eq!(
        in_flight[1], first,
        "the frame recorded after it draws with its own camera"
    );

    // The composite writes alpha = 1 everywhere; anything else means a pass
    // didn't cover the frame.
    assert!(
        first.pixels.chunks_exact(4).all(|px| px[3] == 255),
        "alpha must be 1.0 across the frame"
    );
    // The albedo split must survive lighting where geometry is near (the
    // top half — the fogged bottom half converges to the sun color).
    let (mut left, mut right) = (0u64, 0u64);
    for y in 0..SIZE / 2 {
        for x in 0..SIZE {
            let offset = ((y * SIZE + x) * 4) as usize;
            let red = first.pixels[offset] as u64;
            if x < SIZE / 2 {
                left += red;
            } else {
                right += red;
            }
        }
    }
    assert!(
        left > right,
        "warm half should stay redder than cool half (left {left} vs right {right})"
    );
    // The far plateau must come back fog-dominated: transmittance ~0 kills
    // the albedo and inscattered sunlight takes over, so the two plateaus
    // can't resemble each other.
    let near = mean_luma(&first, 0..8);
    let far = mean_luma(&first, SIZE - 8..SIZE);
    assert!(
        (far - near).abs() > 25.0,
        "volumetric fog should separate near ({near:.1}) from far ({far:.1}) plateaus"
    );

    // The pixel checks above are necessary but not sufficient — pin the
    // exact frame so any unintended shift in any of the four passes fails
    // the build, not just a code reviewer's eyeball.
    ferridian_testkit::assert_matches_golden("reference_pack_composite", &first);

    // SAFETY: execute() fence-waits, and the readback submissions above were
    // fence-waited by read_back — no work references these objects.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    std::fs::remove_dir_all(&out).ok();
}

/// Renders the reference pack once against the synthetic fixture with the
/// placeholder camera except for `sun_direction`, and returns the composite.
/// Parameterised (rather than copy-pasting the harness above) for the
/// sun-elevation goldens below: those only need one frame out, not the
/// determinism/live-camera-update machinery the main test exercises.
///
/// `label` only needs to be unique enough to avoid temp-dir collisions with
/// concurrent tests in the same process.
fn render_reference_pack_with_sun(sun_direction: [f32; 3], label: &str) -> RgbaImage {
    render_reference_pack(sun_direction, &synthetic_game_depth(), label)
}

/// As above, but with the depth fixture as a parameter — lets a caller swap
/// in a fixture with a genuine sky region (raw depth 0) instead of
/// `synthetic_game_depth`'s far-but-real plateau (code 1).
fn render_reference_pack(sun_direction: [f32; 3], depth: &RgbaImage, label: &str) -> RgbaImage {
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&reference_pack_dir(), &compiler).expect("reference pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-exec-{label}-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("reference pack wires by name");

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &synthetic_game_color());
    let mut game_depth = upload_texture(runtime, depth);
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
    let camera = CameraUniforms {
        sun_direction,
        ..CameraUniforms::placeholder()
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
        &camera,
        &output,
    )
    .expect("plan instantiates on the device");

    executor.execute(&ctx).expect("pack executes");
    let image = read_back(runtime, target.image, SIZE, SIZE);

    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission, so nothing in flight references these objects.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    std::fs::remove_dir_all(&out).ok();
    image
}

/// The composite golden above pins one sun elevation: full day. Without a
/// second sample the entire `sky_ambient` function (common.slang) — the
/// night floor, the cool tint, the day/night crossover — can be broken,
/// inverted, or deleted outright and every golden in the suite still
/// passes, since daylight is designed to reproduce the pre-`sky_ambient`
/// constant exactly (see the README follow-up this pack landed with).
///
/// Sun pointing straight down (`[0, -1, 0]`) is deep night (`sun_direction.y
/// == -1`, `sky_ambient`'s `day` and `horizon` terms both saturate to 0, so
/// this pins the neutral `SKY_AMBIENT_NIGHT` value exactly) and, with zero
/// x/z, the screen-space shadow march in shadows.slang stays purely
/// horizontal across this fixture's flat plateaus — no incidental occluder
/// crossing to muddy the frame with an unrelated shadow artifact.
#[test]
fn reference_pack_night_ambient_is_pinned() {
    require_gpu!();
    let image = render_reference_pack_with_sun([0.0, -1.0, 0.0], "night");
    ferridian_testkit::assert_matches_golden("reference_pack_composite_night", &image);
}

/// The fiddliest part of `sky_ambient` is the day/night crossover: two
/// smoothstep bands overlapping right at the horizon, adding a warm boost
/// on top of whichever of day/night dominates there. Sun direction `[1, 0,
/// 0]` sits exactly at that elevation (`sun_direction.y == 0`), and — like
/// the night case above — has no z component, so the shadow march again
/// stays horizontal and artifact-free.
#[test]
fn reference_pack_dusk_ambient_is_pinned() {
    require_gpu!();
    let image = render_reference_pack_with_sun([1.0, 0.0, 0.0], "dusk");
    ferridian_testkit::assert_matches_golden("reference_pack_composite_dusk", &image);
}

/// Depth plateaus: near geometry in the top half, genuine sky (the
/// reversed-Z clear value, no surface at all) in the bottom half — the two
/// README-follow-up bugs' actual trigger shape, which `synthetic_game_depth`
/// deliberately stopped producing once its far plateau moved to depth code 1
/// (see its doc comment). This is what regresses if either fix is reverted.
fn synthetic_game_depth_with_sky() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        let depth = if y < SIZE / 2 { 178 } else { 0 };
        for x in 0..SIZE {
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[depth, depth, depth, 255]);
        }
    }
    image
}

/// Regression coverage for both README follow-ups at once, on the shape
/// that actually triggers them: a true sky region (bottom half, raw depth
/// 0) sitting right next to a depth discontinuity (the plateau boundary at
/// the frame's mid-height) — plus a sun elevation (`y = -0.8`) inside the
/// self-occlusion band `crates/testkit/tests/pack_exec.rs`'s diagnostics
/// found in `shadows.slang`, which the goldens never previously covered
/// (`reference_pack_night_ambient_is_pinned` uses `y = -1`, exactly outside
/// the band — see the comment on `is_sky_depth`'s callers).
///
/// Before both fixes: the sky half saturates to the fog's flat inscatter
/// colour (`volumetric.slang`) and, at this sun elevation, additionally
/// self-occludes to black (`shadows.slang`) — and the boundary row's
/// `ddx`/`ddy`-derived normal is undefined across the sky/geometry depth
/// discontinuity (`deferred.slang`). After: the sky half reads as its own
/// lit colour (no fog contamination, no false shadow), and the boundary row
/// is close in brightness to the interior of each plateau instead of an
/// outlier.
#[test]
fn reference_pack_sky_and_discontinuity_is_pinned() {
    require_gpu!();
    let depth = synthetic_game_depth_with_sky();
    let image = render_reference_pack([0.6, -0.8, 0.0], &depth, "sky_and_discontinuity");

    // No pixel may be exact (0,0,0): that is precisely the self-occlusion +
    // fog-saturation signature the live harness showed before these fixes.
    let mut black_pixels = 0usize;
    for px in image.pixels.chunks_exact(4) {
        if px[0] == 0 && px[1] == 0 && px[2] == 0 {
            black_pixels += 1;
        }
    }
    assert_eq!(
        black_pixels, 0,
        "no pixel should read exact black: the sky must not self-occlude or fog-saturate to it"
    );

    // The boundary row (where geometry meets sky) must not be a dark outlier
    // next to the sky's own interior rows — that contrast is the black
    // speckle a garbage discontinuity normal produces.
    let boundary = mean_luma(&image, SIZE / 2 - 1..SIZE / 2 + 1);
    let sky_interior = mean_luma(&image, SIZE - 8..SIZE);
    assert!(
        (boundary - sky_interior).abs() < 40.0,
        "the geometry/sky boundary row should be close in brightness to the sky's own interior \
         (boundary {boundary:.1} vs sky interior {sky_interior:.1}), not a dark outlier"
    );

    ferridian_testkit::assert_matches_golden("reference_pack_sky_and_discontinuity", &image);
}

/// DIAGNOSTIC (temporary): reproduce the README's "flat sky" bug directly to
/// find out whether the real live-game symptom (reported exactly (0,0,0)
/// black, not the beige the follow-up predicted) is fog-transmittance
/// saturation, shadow-march self-occlusion on a flat plateau, a degenerate
/// `normalize(cross(0,0))` in the derivative-normal reconstruction, or some
/// combination. A full-frame constant depth at the reversed-Z clear value
/// (0) with no discontinuity anywhere in the frame isolates the "no edge,
/// uniform sky" case from the alpha-test-edge case, so any non-finite value
/// reaching the attachment here can only come from the constant-plateau
/// path, not from a derivative crossing a real edge.
///
/// Parameterised over sun direction: the live screenshot's lighting
/// condition (time of day, hence sun elevation) isn't known from the pixels
/// alone, and `shadows.slang`'s march has a `rise = sun_direction.y *
/// THICKNESS` term that behaves very differently at low/negative elevation.
fn diagnostic_sky_pixel(
    sun_direction: [f32; 3],
    far_plane: f32,
    depth_code: u8,
    sky_rgb: [u8; 3],
    label: &str,
) -> [u8; 4] {
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&reference_pack_dir(), &compiler).expect("reference pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-exec-diag-sky-{label}-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("reference pack wires by name");

    let mut sky_color = RgbaImage::new(SIZE, SIZE);
    for px in sky_color.pixels.chunks_exact_mut(4) {
        px[..3].copy_from_slice(&sky_rgb);
        px[3] = 255;
    }
    let mut sky_depth = RgbaImage::new(SIZE, SIZE);
    for px in sky_depth.pixels.chunks_exact_mut(4) {
        px.copy_from_slice(&[depth_code, depth_code, depth_code, 255]);
    }

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &sky_color);
    let mut game_depth = upload_texture(runtime, &sky_depth);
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
    let camera = CameraUniforms {
        sun_direction,
        far_plane,
        ..CameraUniforms::placeholder()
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
        &camera,
        &output,
    )
    .expect("plan instantiates on the device");

    executor.execute(&ctx).expect("pack executes");
    let image = read_back(runtime, target.image, SIZE, SIZE);
    if let Some(dir) = std::env::var_os("FERRIDIAN_EXEC_DUMP") {
        image
            .write_png(&Path::new(&dir).join(format!("diagnostic_sky_{label}.png")))
            .expect("dump output");
    }

    let center = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    let px: [u8; 4] = image.pixels[center..center + 4].try_into().unwrap();
    let corner: [u8; 4] = image.pixels[0..4].try_into().unwrap();
    eprintln!(
        "DIAGNOSTIC [{label}] sun={sun_direction:?} far={far_plane} depth_code={depth_code} \
         full-frame sky: center={px:?} corner={corner:?}"
    );
    assert_eq!(
        px, corner,
        "a genuinely uniform frame must read back uniform"
    );

    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();
    std::fs::remove_dir_all(&out).ok();
    px
}

#[test]
fn diagnostic_full_frame_sky_pixel_values() {
    require_gpu!();
    const SKY_BLUE: [u8; 3] = [135, 206, 235];
    let overhead = diagnostic_sky_pixel([0.355, 0.913, 0.203], 512.0, 0, SKY_BLUE, "overhead");
    let dusk = diagnostic_sky_pixel([1.0, 0.0, 0.0], 512.0, 0, SKY_BLUE, "dusk");
    let night = diagnostic_sky_pixel([0.0, -1.0, 0.0], 512.0, 0, SKY_BLUE, "night");
    let near_night_a = diagnostic_sky_pixel([0.6, -0.8, 0.0], 512.0, 0, SKY_BLUE, "near_night_a");
    let near_night_b = diagnostic_sky_pixel([0.6, -0.5, 0.0], 512.0, 0, SKY_BLUE, "near_night_b");
    let near_night_c = diagnostic_sky_pixel([0.6, -0.95, 0.0], 512.0, 0, SKY_BLUE, "near_night_c");
    let low_positive = diagnostic_sky_pixel([0.9, 0.1, 0.0], 512.0, 0, SKY_BLUE, "low_positive");
    eprintln!(
        "DIAGNOSTIC summary: overhead={overhead:?} dusk={dusk:?} night={night:?} \
         near_night_a={near_night_a:?} near_night_b={near_night_b:?} \
         near_night_c={near_night_c:?} low_positive={low_positive:?}"
    );
}

/// DIAGNOSTIC (temporary): the coordinator's exact live-frame camera values
/// (`ci/run-live-client.sh`, harness log: `sun=(-0.807557, 0.58978957, 0.0)
/// near=0.05 far=640.0`), not a synthetic sun angle — the negative-elevation
/// band above requires `sun.y < 0`, and this live sun is at `y = +0.59`
/// (daytime), so it should NOT hit that band. Sweeps every possible raw
/// `game_depth` byte to find out whether *any* depth value at this exact
/// camera state produces the exact black the live screenshot shows, which
/// would mean the mechanism isn't sky-depth-interpretation at all.
#[test]
fn diagnostic_live_camera_exact_values() {
    require_gpu!();
    const LIVE_SUN: [f32; 3] = [-0.807557, 0.58978957, 0.0];
    const LIVE_FAR: f32 = 640.0;

    const SKY_BLUE: [u8; 3] = [135, 206, 235];
    let clear = diagnostic_sky_pixel(LIVE_SUN, LIVE_FAR, 0, SKY_BLUE, "live_clear");
    eprintln!("DIAGNOSTIC live-exact, clear-value depth (0): {clear:?}");

    // `shadows.slang`'s occlusion test reduces (for a texture with a single
    // uniform raw depth code everywhere) to a condition on `sun_direction.y`
    // alone: with origin and sample sharing the same code, `sampleZ ==
    // origin.z` exactly regardless of what that code linearizes to, so
    // `expectedZ - sampleZ` collapses to `-rise*i`, independent of z. A
    // sparse sweep is therefore exactly as informative as an exhaustive one
    // for this particular mechanism — included at this stride mainly to
    // demonstrate that fact empirically rather than only by derivation, and
    // to catch anything in the fog/lighting path that *does* depend on the
    // actual z value.
    let mut any_black = None;
    for code in (0u8..=255).step_by(17) {
        let px = diagnostic_sky_pixel(
            LIVE_SUN,
            LIVE_FAR,
            code,
            SKY_BLUE,
            &format!("live_sweep_{code}"),
        );
        if px[0] == 0 && px[1] == 0 && px[2] == 0 {
            any_black = Some((code, px));
            break;
        }
    }
    match any_black {
        Some((code, px)) => eprintln!(
            "DIAGNOSTIC live-exact sweep: depth_code={code} reproduces exact black {px:?}"
        ),
        None => eprintln!(
            "DIAGNOSTIC live-exact sweep: NO raw depth byte in [0,255] produced exact black \
             at sun={LIVE_SUN:?} far={LIVE_FAR} — the bug (if reproducible at all this way) is \
             not a depth-interpretation issue at this camera state"
        ),
    }
}

/// DIAGNOSTIC (temporary): a different hypothesis for the live black sky,
/// prompted by `diagnostic_live_camera_exact_values` finding no reproducing
/// depth value at the live sun/far — the deferred pass relights every pixel
/// as `albedo * (ambient + sun)`, a *multiplicative* model that assumes
/// `albedo` is a reflectance. That's backwards for sky: vanilla Minecraft's
/// own sky is self-illuminating, not a lit surface, and much of the upper
/// sky away from the horizon gradient can legitimately be very dark or
/// exactly (0,0,0) in `game_color` already (the framebuffer clear / void
/// beyond the horizon dome mesh) — nothing to do with this pack's fog or
/// shadow math. If that's what the real frame is feeding in, multiplying a
/// zero albedo by any ambient/sun term still yields exactly zero, with or
/// without the fog/shadow fixes.
#[test]
fn diagnostic_black_vanilla_sky_color_survives_the_fixes() {
    require_gpu!();
    const LIVE_SUN: [f32; 3] = [-0.807557, 0.58978957, 0.0];
    const LIVE_FAR: f32 = 640.0;
    let black_sky = diagnostic_sky_pixel(LIVE_SUN, LIVE_FAR, 0, [0, 0, 0], "black_vanilla_sky");
    eprintln!(
        "DIAGNOSTIC black-vanilla-sky-color (game_color already (0,0,0), clear-value depth, \
         live sun/far): {black_sky:?}"
    );
}

/// A deterministic stand-in for alpha-tested foliage: small (4-pixel)
/// blocks of near ("leaf") or far ("whatever's behind it") depth, assigned
/// by a fixed hash rather than smooth plateaus — so a `ddx`/`ddy`-derivative
/// quad regularly straddles a depth edge, the exact shape the README's
/// black-speckle bug needs and the smooth two-plateau fixture above cannot
/// produce (its only edge is one straight horizontal line). Neither depth
/// code is the sky sentinel (0): this isolates `reconstruct_normal`'s
/// discontinuity guard from the separate sky bail-outs, on the coordinator's
/// request for a fixture that measures the guard on its own.
/// Per-pixel (not per-block) hash: a hardware derivative is computed over a
/// 2x2-pixel quad aligned to even screen coordinates, so any mask with a
/// block size that's a multiple of 2 has its every edge sitting exactly on
/// a quad boundary — no quad ever straddles it, `ddx`/`ddy` never sees the
/// jump, and the naive normal never breaks. (First cut of this fixture used
/// 4-pixel blocks and measured *zero* isolated-dark pixels either way,
/// guarded or not — not because the guard made no difference, but because
/// the fixture never exercised the bug. Per-pixel noise guarantees most
/// quads contain both depths, which is also a closer match to how fine,
/// far-away alpha-tested foliage actually looks on screen.)
fn is_leaf(x: u32, y: u32) -> bool {
    let hash = x
        .wrapping_mul(2_654_435_761)
        .wrapping_add(y.wrapping_mul(40_503));
    (hash >> 16) % 5 < 3
}

fn foliage_edge_depth() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let depth: u8 = if is_leaf(x, y) { 200 } else { 60 };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[depth, depth, depth, 255]);
        }
    }
    image
}

fn foliage_edge_color() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let rgb: [u8; 3] = if is_leaf(x, y) {
                [60, 140, 40]
            } else {
                [135, 206, 235]
            };
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 3].copy_from_slice(&rgb);
            image.pixels[offset + 3] = 255;
        }
    }
    image
}

/// Standard deviation of luma across every `is_leaf` pixel. Every leaf pixel
/// sits at the *same* depth code, i.e. the same fronto-parallel plane the
/// two-plateau fixture already established gives one well-defined normal —
/// so a correct reconstruction should light every leaf pixel almost
/// identically, and this should be small. A reconstruction contaminated by
/// a neighbour on the wrong side of the depth edge picks a different, wrong
/// normal per pixel depending on which neighbours it happened to sample,
/// which shows up here as a large standard deviation.
///
/// This replaced a first attempt that counted pixels darker than *all four*
/// neighbours (the metric used against the live screenshot): on this
/// fixture's dense per-pixel noise, wrongly-lit pixels cluster next to other
/// wrongly-lit pixels, so "isolated" undercounts almost to zero — measured
/// 0 for both the guarded and unguarded shader, which would have wrongly
/// read as "the guard made no difference and neither version has a
/// problem." Standard deviation over same-material pixels doesn't have that
/// blind spot: it flags incoherent lighting whether or not the bad pixels
/// happen to touch each other.
fn leaf_luma_stddev(image: &RgbaImage) -> f64 {
    let luma = |x: u32, y: u32| -> f64 {
        let offset = ((y * image.width + x) * 4) as usize;
        (image.pixels[offset] as f64
            + image.pixels[offset + 1] as f64
            + image.pixels[offset + 2] as f64)
            / 3.0
    };
    let mut values = Vec::new();
    for y in 0..image.height {
        for x in 0..image.width {
            if is_leaf(x, y) {
                values.push(luma(x, y));
            }
        }
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
    variance.sqrt()
}

/// Renders the reference pack over `foliage_edge_depth`/`foliage_edge_color`
/// and returns (image, leaf-luma stddev). A positive, mid-elevation sun well
/// outside `shadows.slang`'s self-occlusion band keeps this focused on
/// `reconstruct_normal` alone, not the sky bail-outs (there is no sky pixel
/// in this fixture at all).
fn render_foliage_edge(label: &str) -> (RgbaImage, f64) {
    let image = render_over(
        label,
        &foliage_edge_color(),
        &foliage_edge_depth(),
        &CameraUniforms {
            sun_direction: [0.355, 0.913, 0.203],
            ..CameraUniforms::placeholder()
        },
    );
    let stddev = leaf_luma_stddev(&image);
    eprintln!("DIAGNOSTIC [{label}] foliage-edge leaf-luma stddev: {stddev:.2}");
    (image, stddev)
}

/// Run the whole reference pack over an arbitrary colour/depth pair and hand
/// back the composited frame. Shared by every cutout fixture in this file so
/// they differ only in their inputs.
fn render_over(
    label: &str,
    color_image: &RgbaImage,
    depth_image: &RgbaImage,
    camera: &CameraUniforms,
) -> RgbaImage {
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let artifact = compile_pack(&reference_pack_dir(), &compiler).expect("reference pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-pack-exec-foliage-{label}-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("reference pack wires by name");

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, color_image);
    let mut game_depth = upload_texture(runtime, depth_image);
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
        camera,
        &output,
    )
    .expect("plan instantiates on the device");

    executor.execute(&ctx).expect("pack executes");
    let image = read_back(runtime, target.image, SIZE, SIZE);
    if let Some(dir) = std::env::var_os("FERRIDIAN_EXEC_DUMP") {
        image
            .write_png(&Path::new(&dir).join(format!("foliage_edge_{label}.png")))
            .expect("dump output");
    }

    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();
    std::fs::remove_dir_all(&out).ok();
    image
}

/// The decisive, deterministic version of the foliage claim: render the same
/// alpha-test-edge-shaped fixture, same camera, same everything, and check
/// that the discontinuity-guarded `reconstruct_normal` actually produces
/// measurably more coherent per-pixel lighting than the naive
/// `normalize(cross(ddy(position), ddx(position)))` it replaced. This can't
/// be settled by a live screenshot (different capture, different in-game
/// clock, confounded by the sky fix) — only by holding everything but the
/// shader fixed.
///
/// Measured on this fixture (container run, `ferridian-mesa:harness`): the
/// naive `ddx`/`ddy` normal scores a leaf-luma standard deviation of 10.33,
/// the first discontinuity guard 5.63, and the widened per-axis guard 0.00.
///
/// The middle number is worth keeping in view, because of *where* it lived. A
/// CPU replay of that first guard showed it rejecting 41.25% of leaf pixels
/// while the 58.75% it did reconstruct came out at a standard deviation of
/// exactly 0.000 — all 5.63 of the residual was the rejected population, and
/// four fifths of it was not the seam against their neighbours but variation
/// *within* the rejected pixels, painted there by a `normalize(-centerPos)`
/// fallback that swings through ninety degrees across the frame. Widening the
/// search and failing one axis at a time takes the rejected population to
/// zero on this fixture, which takes the whole number with it.
///
/// This fixture's leaf plane is fronto-parallel, though, so the constant
/// view-axis fallback that replaced the view ray happens to *be* its ground
/// truth, and a 0.00 here cannot distinguish a correct fallback from a lucky
/// constant. `tilted_foliage_reconstructs_coherently_within_a_row` below is
/// the fixture that can.
#[test]
fn foliage_edge_leaf_luma_stddev_is_pinned() {
    require_gpu!();
    let (image, stddev) = render_foliage_edge("guarded");
    assert!(
        stddev < 1.0,
        "the widened per-axis guard leaves no rejected pixels on this fixture, so leaf \
         lighting must be coherent (naive measured 10.33, the first guard 5.63, this one \
         0.00); got {stddev:.2}"
    );
    ferridian_testkit::assert_matches_golden("reference_pack_foliage_edge", &image);
}

/// The same per-pixel cutout mask, but over a leaf plane that *recedes down
/// the screen* instead of facing the camera — so its true normal tilts, and
/// differs row to row.
///
/// This exists to falsify the fallback, not to flatter it. On the
/// fronto-parallel comb above, a fallback that returns the constant view axis
/// scores perfectly because the view axis is the right answer there; that
/// fixture cannot tell a principled fallback from a convenient constant. Here
/// it can, because a constant normal is demonstrably wrong on a tilted plane.
///
/// Measured within a row, not over the whole comb: every leaf pixel in one
/// row shares a depth code and therefore one true normal, so spread inside a
/// row is reconstruction incoherence, while the legitimate top-to-bottom
/// lighting ramp lives between rows and must not be scored as noise.
/// Container runs: 4.207 under the first guard, 1.387 under this one.
///
/// The 1.387 that remains is the *fixture's* eight-bit depth texture, not the
/// shader. The "plane" is really a staircase, and sweeping the ramp from ten
/// codes across the frame to a hundred shows rows whose code matches both
/// neighbours scoring exactly 0.000 every time while rows where the code steps
/// score 1.88 to 2.32, with the overall figure tracking the proportion of
/// stepping rows. A real depth buffer has no treads and no risers: on a smooth
/// ramp a three-texel tangent reads three times the rise over three times the
/// baseline and points exactly where a one-texel tangent does.
fn tilted_foliage_depth() -> RgbaImage {
    const TOP: i32 = 200;
    const BOTTOM: i32 = 100;
    const BACKDROP: i32 = 60;
    let mut image = RgbaImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        let leaf = TOP - (TOP - BOTTOM) * y as i32 / SIZE as i32;
        for x in 0..SIZE {
            let depth = if is_leaf(x, y) { leaf } else { BACKDROP } as u8;
            let offset = ((y * SIZE + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[depth, depth, depth, 255]);
        }
    }
    image
}

fn mean_within_row_leaf_stddev(image: &RgbaImage) -> f64 {
    let mut row_stddevs = Vec::new();
    for y in 0..image.height {
        let mut values = Vec::new();
        for x in 0..image.width {
            if !is_leaf(x, y) {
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

#[test]
fn tilted_foliage_reconstructs_coherently_within_a_row() {
    require_gpu!();
    let image = render_over(
        "tilted",
        &foliage_edge_color(),
        &tilted_foliage_depth(),
        &CameraUniforms {
            sun_direction: [0.355, 0.913, 0.203],
            ..CameraUniforms::placeholder()
        },
    );
    let within_row = mean_within_row_leaf_stddev(&image);
    eprintln!("DIAGNOSTIC tilted-foliage mean within-row leaf-luma stddev: {within_row:.3}");
    assert!(
        within_row < 2.0,
        "a tilted leaf plane must still reconstruct coherently across a row (the first \
         guard measured 4.207, this one 1.387, of which the remainder is the fixture's \
         8-bit depth quantisation); got {within_row:.3}"
    );
}
