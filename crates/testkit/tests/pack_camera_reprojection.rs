//! Is `reproject_to_previous_frame` actually exact for a *translating*
//! camera, now that the contract publishes
//! `CameraUniforms::previous_camera_world_position`?
//!
//! `pack_camera_matrices.rs` next door proves the camera block's matrices
//! survive the trip to the GPU. This file proves something the layout
//! cannot: that the reprojection built on top of them lands on the right
//! piece of the world when the camera has *moved* between frames, not just
//! turned. A test that only checked the new field arrives with the right
//! bytes in it would pass just as well if the shader ignored it.
//!
//! # The ground truth is a real scene, not the formula under test
//!
//! The fixture is an analytic world: **the infinite plane `y = 0`**, viewed
//! from a camera that is above it and pitched down far enough that every
//! pixel of the frame hits it. That plane is the independent referee. The
//! shader under test never learns it exists — it only ever sees a hardware
//! depth, this frame's matrices, and last frame's camera pose — while this
//! file can intersect any ray with it exactly.
//!
//! So for each measured pixel:
//!
//!   1. The shader reconstructs the surface point this frame's pixel is
//!      looking at, reprojects it with `reproject_to_previous_frame`, and
//!      reports where it landed (`uv`) and how far away it thinks that
//!      point was from last frame's camera (`expected_linear_depth`).
//!   2. This file takes the reported `uv`, casts *last* frame's camera ray
//!      through it, and intersects **the plane**. That gives the world
//!      point last frame's camera genuinely had at that pixel, and its
//!      genuine distance.
//!   3. The error is the distance, in world blocks, between the point the
//!      reprojection was supposed to find and the point it actually landed
//!      on. Exact reprojection makes it zero. Nothing in step 2 goes
//!      through the expression step 1 evaluates.
//!
//! That "distance between two points on a plane" is the headline number
//! because it is the one with physical meaning: it is how far off the
//! surface a history lookup reads, in blocks.
//!
//! # A/B, in one binary, against the code this replaces
//!
//! The pre-change shader was this shader with one term missing — it pushed
//! an offset measured from *this* frame's camera through last frame's
//! view-projection as if the camera had not moved. That is exactly what the
//! current shader computes when `previous_camera_world_position` equals
//! `camera_world_position`, because the term it adds is their difference.
//!
//! So every case below is rendered twice from the same fixture: once with
//! the previous position told truthfully, and once with it set to this
//! frame's position, which reproduces the old behaviour bit for bit. Both
//! numbers are asserted. A future edit that quietly drops the translation
//! term cannot pass this file, and neither could the code that was here
//! before it.
//!
//! # What this measured, including the part that was not what was expected
//!
//! Corrected reprojection lands within 1e-5 blocks of the right surface
//! point on every pixel of every case. Unpublished, the error is the camera
//! translation the old code ignored, near enough exactly: 0.33 blocks for a
//! 0.3-block step, 1.10 for 1.0, 4.39 for 4.0.
//!
//! The *consequence* of that error is not uniform across speed, and the
//! cases below are shaped to say so rather than to flatter the change.
//! `ao_temporal.slang` rejects history when expected and stored depth
//! disagree by more than `ao_edge_limit` (`0.04 * z + 0.03`, so roughly
//! half a block at this fixture's depths). At walking and boat speed the
//! old approximation's depth error stayed *under* that, so it did not
//! provoke a reject at all — it quietly read history from a pixel a third
//! of a block off the right one and blended it in. Only at elytra speed
//! does the error clear the tolerance, and then it does so everywhere at
//! once: 100% of in-frame pixels rejected on a scene where nothing moved
//! but the camera.
//!
//! So "the reject stops firing spuriously" is true, and worth 100 points of
//! percentage at speed, but it is not the whole of what the fix buys. The
//! rest is the sub-tolerance landing error at ordinary speeds, which no
//! reject was ever going to catch, and which is why the headline assertion
//! here is the world-space landing error and not the reject rate.
//!
//! One more number falls out and is worth reading: the fraction of the
//! frame whose reprojection leaves the frame rises with the correction
//! (2.6% at 0.3 blocks, 32% at 4.0) while the uncorrected half reports
//! exactly 0% at every speed. That is not a regression. A camera that moved
//! genuinely brings into view a band of world that was off-screen last
//! frame and has no history; the old code reported none of it because it
//! believed the camera had not moved.
//!
//! # The shader under test is the real one
//!
//! `common.slang` is **copied out of `packs/ferrous/shaders`** into the
//! fixture pack at test time rather than transcribed into a string literal
//! here. There is no second copy of `reproject_to_previous_frame` to drift
//! from the shipping one; if ferrous's own reprojection changes, this test
//! is measuring the changed one.
//!
//! The fixture pass declares no image inputs at all. It does not need any:
//! it synthesises the plane's hardware depth analytically in the shader, at
//! full float precision, so the measurement is never limited by what an
//! 8-bit `game_depth` fixture texture could have encoded. Output is read
//! back as `R32G32B32A32_SFLOAT` for the same reason.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use ash::vk;
use ferridian_contract::{
    CameraUniforms, Mat4, mat4_mul, perspective_reversed_z, perspective_reversed_z_inverse,
};
use ferridian_engine::exec::plan_execution;
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{TestGpu, create_target_with_format, read_back_f32, require_gpu};
use ferridian_vk_rt::{OutputTarget, PackExecutor};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 96;
const ASPECT: f32 = WIDTH as f32 / HEIGHT as f32;
const FOVY_DEGREES: f32 = 70.0;
/// Tight around the scene on purpose. Nothing here is quantized to 8 bits,
/// so this is not about depth precision — it is about keeping the reversed-Z
/// hyperbola's useful range over the plane, so a diagnostic depth printed
/// from this test is a number a human can sanity-check against the geometry.
const NEAR: f32 = 2.0;
const FAR: f32 = 60.0;

/// Camera height above the plane `y = 0`, in blocks.
const CAMERA_HEIGHT: f32 = 10.0;
/// Pitched down far enough that the top row of the frame still looks at the
/// ground: half of a 70-degree vertical fov is 35, so a 55-degree downward
/// pitch leaves the highest ray 20 degrees below the horizon. No pixel in
/// this fixture is sky, which is what lets every pixel be measured — and
/// the test asserts that pixel count rather than trusting the arithmetic.
///
/// Positive, not negative, because this is the **world -> view** rotation:
/// `transpose(rotation_x(+55 degrees))` is what carries the view-space
/// forward axis `-Z` down onto the ground. Getting this sign backwards
/// points the whole frame at the sky, where the plane is never hit.
const PITCH_DEGREES: f32 = 55.0;
/// Non-zero, and not a multiple of the pitch, so the view rotation is a
/// composed rotation rather than a symmetric one — same reasoning as
/// `pack_camera_matrices.rs`'s own fixture pose.
const YAW_DEGREES: f32 = 25.0;

/// Far from the origin, so the two published camera positions are large
/// float32s whose *difference* is small — the precision regime the
/// contract's `previous_camera_world_position` doc says consumers must
/// subtract in, exercised rather than assumed. At this magnitude a float32
/// has a spacing of about 0.06 blocks, so an implementation that
/// reconstructed an absolute world position and subtracted a camera
/// position *there* would show visible grain in the numbers below; forming
/// the difference first, as `reproject_to_previous_frame` does, does not.
const ORIGIN_OFFSET: [f32; 3] = [500_000.0, 0.0, -300_000.0];

const MANIFEST: &str = r#"
[pack]
name = "camera-reprojection-fixture"
version = "0.1.0"

[[pass]]
name = "reproject"
kind = "graphics"
shader = "shaders/reproject.slang"
outputs = ["swapchain"]
"#;

/// Reports what `reproject_to_previous_frame` did, for a surface this
/// shader places on the world plane `y = 0` itself.
///
/// Deriving the hardware depth here instead of sampling a fixture texture
/// is what keeps the measurement honest at float precision: the plane is
/// defined exactly, in the same place this file's Rust defines it, so any
/// error the test reports is the reprojection's and not a quantized
/// texture's.
///
/// `view_position(uv, 0.0)` is the far-plane point along this pixel's ray,
/// which is to say the ray direction in view space (this is
/// `world_view_ray_direction`'s own trick, minus the normalize — the
/// magnitude is wanted here). Rotating it by `transpose(view_matrix)` —
/// vector first, see `ferridian_contract::Mat4` — gives the world-space
/// ray, and one divide intersects it with the plane.
///
/// Output channels: reprojected `uv` in `xy`, the linear depth the
/// reprojection expects last frame's camera to have stored in `z`, and in
/// `w` this pack's *own* same-surface tolerance at that depth
/// (`ao_edge_limit`, the exact quantity `ao_temporal.slang` compares
/// against when it decides whether to keep history) — or `-1.0` when the
/// reprojection reports itself invalid. Reading the threshold back out of
/// the shader rather than restating the constant in Rust means this test
/// cannot disagree with the pack about where the reject line sits.
const REPROJECT: &str = r#"
#include "fullscreen.slang"
#include "common.slang"

static const float PLANE_Y = 0.0;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float3 view_ray = view_position(input.uv, 0.0);
    float3 world_ray = mul(float4(view_ray, 0.0), transpose(camera.view_matrix)).xyz;
    float t = (PLANE_Y - camera.camera_world_position.y) / world_ray.y;
    // Linear forward distance to the plane, then the reversed-Z hardware
    // depth that encodes it — the inverse of `linearize_depth` above.
    float view_z = -t * view_ray.z;
    float depth = (camera.near_plane * camera.far_plane / view_z - camera.near_plane)
        / (camera.far_plane - camera.near_plane);

    Reprojection reproj = reproject_to_previous_frame(input.uv, depth);
    float threshold = reproj.valid ? ao_edge_limit(reproj.expected_linear_depth) : -1.0;
    return float4(reproj.uv, reproj.expected_linear_depth, threshold);
}
"#;

/// Stages a fixture pack whose `common.slang` is **the real ferrous file**,
/// copied rather than re-typed, so this test can only ever measure the
/// reprojection the pack actually ships.
fn write_fixture_pack() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferridian-camera-reprojection-src-{}",
        std::process::id()
    ));
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture pack dir");
    fs::write(dir.join("pack.toml"), MANIFEST).expect("write manifest");
    let ferrous_shaders = ferrous_shader_dir();
    for shared in ["common.slang", "fullscreen.slang"] {
        fs::copy(ferrous_shaders.join(shared), shaders.join(shared))
            .unwrap_or_else(|e| panic!("copy ferrous {shared} into the fixture pack: {e}"));
    }
    fs::write(shaders.join("reproject.slang"), REPROJECT).expect("write reproject shader");
    dir
}

fn ferrous_shader_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../packs/ferrous/shaders")
}

/// Elementary rotation about Y (row-major, matching [`Mat4`]).
fn rotation_y(radians: f32) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        c, 0.0, s, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        -s, 0.0, c, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

/// Elementary rotation about X (row-major, matching [`Mat4`]).
fn rotation_x(radians: f32) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, c, -s, 0.0, //
        0.0, s, c, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn view_rotation(pitch_degrees: f32, yaw_degrees: f32) -> Mat4 {
    mat4_mul(
        &rotation_x(pitch_degrees.to_radians()),
        &rotation_y(yaw_degrees.to_radians()),
    )
}

/// A pixel's `(u, v)`, texel-centre aligned to what the fullscreen stage
/// interpolates for it — the fixture's target is `WIDTH`x`HEIGHT` and
/// nothing is sampled, so there is no filtering ambiguity to worry about.
fn pixel_uv(x: u32, y: u32) -> (f32, f32) {
    (
        (x as f32 + 0.5) / WIDTH as f32,
        (y as f32 + 0.5) / HEIGHT as f32,
    )
}

/// Row-major 4x4 times a column vector, **in f64**.
///
/// The referee below runs in double precision on purpose. It works with
/// absolute world coordinates in the hundreds of thousands (see
/// `ORIGIN_OFFSET`), where an f32 has a spacing of about 0.06 blocks —
/// enough on its own to swamp the sub-block errors this test needs to
/// resolve, and it would have been *this file's* noise, mistaken for the
/// shader's. The shader has no such problem: it never forms an absolute
/// world position at all, only small camera-relative offsets and the small
/// difference of the two published positions, which is precisely the
/// precision argument `previous_camera_world_position`'s contract doc makes.
///
/// The matrices and camera positions are still exactly the f32 values the
/// GPU was handed, widened. Only the arithmetic over them is wider.
fn transform_f64(m: &[f64; 16], v: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = (0..4).map(|c| m[r * 4 + c] * v[c]).sum();
    }
    out
}

fn widen(m: &Mat4) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for (slot, value) in out.iter_mut().zip(m.iter()) {
        *slot = *value as f64;
    }
    out
}

fn widen3(v: [f32; 3]) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

/// The world-space ray through `uv` for a camera with rotation `rotation`,
/// in the same units `view_position` produces (length scaled so the
/// far-plane point sits at parameter 1), plus that ray's view-space z.
/// Mirrors the shader's own two lines; this is fixture geometry, not the
/// thing under test.
fn world_ray(
    inverse_projection: &[f64; 16],
    rotation: &[f64; 16],
    uv: (f32, f32),
) -> ([f64; 3], f64) {
    // The game's uv -> ndc mapping, which `view_position` follows: uv and
    // NDC agree on both axes (the game stores its target bottom row first).
    // See that function's doc comment in `packs/ferrous/shaders/common.slang`.
    let ndc = (uv.0 as f64 * 2.0 - 1.0, uv.1 as f64 * 2.0 - 1.0);
    let unprojected = transform_f64(inverse_projection, [ndc.0, ndc.1, 0.0, 1.0]);
    let view_ray = [
        unprojected[0] / unprojected[3],
        unprojected[1] / unprojected[3],
        unprojected[2] / unprojected[3],
    ];
    // A view matrix is a pure rotation, so its inverse is its transpose.
    let mut rotated = [0.0f64; 3];
    for (r, slot) in rotated.iter_mut().enumerate() {
        *slot = (0..3).map(|c| rotation[c * 4 + r] * view_ray[c]).sum();
    }
    (rotated, view_ray[2])
}

/// Where the camera at `position`/`rotation` sees the plane `y = 0` through
/// `uv`, and how far away that is in linear forward distance.
///
/// `None` when the ray does not reach the plane in front of the camera —
/// impossible for this fixture's pose by construction (see
/// `PITCH_DEGREES`), and checked rather than assumed.
fn plane_hit(
    inverse_projection: &[f64; 16],
    rotation: &[f64; 16],
    position: [f64; 3],
    uv: (f32, f32),
) -> Option<([f64; 3], f64)> {
    let (ray, view_ray_z) = world_ray(inverse_projection, rotation, uv);
    if ray[1] >= 0.0 {
        return None;
    }
    let t = -position[1] / ray[1];
    // NaN-safe on purpose, and spelled as two positive tests because clippy
    // rejects the shader's own `!(t > 0.0)` idiom: `t <= 0.0` is false for a
    // NaN, so the finiteness check is what catches one.
    if t <= 0.0 || !t.is_finite() {
        return None;
    }
    let point = [
        position[0] + t * ray[0],
        position[1] + t * ray[1],
        position[2] + t * ray[2],
    ];
    Some((point, -t * view_ray_z))
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// What one A/B half measured, over every pixel of the frame.
struct Measured {
    /// Mean, in world blocks, of how far the reprojected lookup landed from
    /// the surface point it was supposed to land on. The headline: this is
    /// how far off the surface a history read lands.
    mean_world_error: f64,
    /// The worst pixel's version of the same.
    max_world_error: f64,
    /// Fraction of pixels whose reprojection left the frame entirely.
    ///
    /// These are **legitimate** rejects and are kept apart from the ones
    /// below for exactly that reason: a camera that moved really does bring
    /// into view a band of the world that was off-screen last frame, and
    /// there is genuinely no history for it. A correct reprojection has
    /// more of these than a broken one, not fewer, because it is honest
    /// about where the frame edge was.
    offscreen_fraction: f64,
    /// Fraction of pixels that *were* in frame but whose expected-versus-
    /// actual previous depth disagreement exceeds the pack's own
    /// `ao_edge_limit`.
    ///
    /// On this fixture every one of these is **spurious**: the scene did
    /// not change between the two frames, only the camera moved, so any
    /// history thrown away here is accumulation paid for and discarded for
    /// no reason. This is the quantity `ao_temporal.slang` actually
    /// branches on.
    spurious_reject_fraction: f64,
    /// Pixels that contributed to the numbers above.
    measured_pixels: usize,
}

/// One camera pose pair, rendered and scored.
///
/// `previous_position_told` is the A/B switch and the whole point of this
/// file: pass the real previous position for the current shader, or pass
/// the current position to reproduce exactly what the pre-change,
/// rotation-only shader computed (its missing term was the difference of
/// the two, which is then zero).
fn measure(
    gpu: &mut TestGpu,
    pack: &ferridian_engine::pack::LoadedPack,
    plan: &ferridian_engine::exec::ExecutionPlan,
    previous_rotation: Mat4,
    previous_position: [f32; 3],
    current_position: [f32; 3],
    previous_position_told: bool,
) -> Measured {
    let projection_matrix = perspective_reversed_z(FOVY_DEGREES.to_radians(), ASPECT, NEAR, FAR);
    let inverse_projection_matrix =
        perspective_reversed_z_inverse(FOVY_DEGREES.to_radians(), ASPECT, NEAR, FAR);
    let view_matrix = view_rotation(PITCH_DEGREES, YAW_DEGREES);

    let camera = CameraUniforms {
        sun_direction: [0.0, 1.0, 0.0],
        time_seconds: 0.0,
        near_plane: NEAR,
        far_plane: FAR,
        sun_view_direction: [0.0, 1.0, 0.0],
        view_matrix,
        projection_matrix,
        inverse_projection_matrix,
        previous_view_projection_matrix: mat4_mul(&projection_matrix, &previous_rotation),
        camera_world_position: current_position,
        previous_camera_world_position: if previous_position_told {
            previous_position
        } else {
            current_position
        },
        eye_in_water: 0.0,
        jitter: [0.0, 0.0],
    };

    let runtime = gpu.runtime();
    let mut target = create_target_with_format(
        runtime,
        WIDTH,
        HEIGHT,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let output = OutputTarget {
        view: target.view,
        format: vk::Format::R32G32B32A32_SFLOAT,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    let mut executor = PackExecutor::new(
        &ctx,
        plan,
        &pack.modules,
        vk::Extent2D {
            width: WIDTH,
            height: HEIGHT,
        },
        &BTreeMap::new(),
        &BTreeMap::new(),
        &camera,
        &output,
    )
    .expect("reprojection fixture instantiates on the device");
    executor.execute(&ctx).expect("reprojection frame executes");
    let frame = read_back_f32(runtime, target.image, WIDTH, HEIGHT);

    let inverse_projection_wide = widen(&inverse_projection_matrix);
    let view_wide = widen(&view_matrix);
    let previous_rotation_wide = widen(&previous_rotation);
    // The f32 values the GPU was actually handed, widened — not the
    // pre-rounding ideals, so this referee scores the shader against the
    // camera the shader really saw.
    let current_wide = widen3(camera.camera_world_position);
    let previous_wide = widen3(previous_position);

    let mut total_error = 0.0;
    let mut max_error: f64 = 0.0;
    let mut offscreen = 0usize;
    let mut spurious = 0usize;
    let mut measured = 0usize;
    // Pixels that produced a landing point on the plane, and so a world
    // error to average. Tracked separately from `measured` because an
    // off-screen reprojection has no "how far off" to contribute, and
    // averaging a zero in for it would flatter whichever half pushed more
    // pixels over the edge.
    let mut scored = 0usize;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let uv = pixel_uv(x, y);
            // Where this frame's camera is actually looking: the surface
            // point the reprojection is trying to find again.
            let Some((target_point, _)) =
                plane_hit(&inverse_projection_wide, &view_wide, current_wide, uv)
            else {
                continue;
            };
            let pixel = frame[(y * WIDTH + x) as usize];
            let (prev_uv, expected_depth, threshold) = ((pixel[0], pixel[1]), pixel[2], pixel[3]);
            if threshold < 0.0 {
                // The reprojection declared itself invalid — off the edge
                // of last frame's frame, or behind last frame's camera.
                // `ao_temporal.slang` falls back to this frame's own
                // estimate here, correctly: there is nothing to read.
                // No landing point, so no world error to score.
                offscreen += 1;
                measured += 1;
                continue;
            }
            // The referee: last frame's camera ray through the uv the
            // shader reported, intersected with the plane. Nothing in this
            // block consults the shader's own arithmetic.
            let Some((landed_point, actual_depth)) = plane_hit(
                &inverse_projection_wide,
                &previous_rotation_wide,
                previous_wide,
                prev_uv,
            ) else {
                // The reported uv is inside the frame but its ray misses
                // the plane — only reachable if the reprojection landed
                // somewhere the scene does not exist, which is itself a
                // failure. Scored as spurious so it cannot hide.
                spurious += 1;
                measured += 1;
                continue;
            };
            let error = distance(target_point, landed_point);
            total_error += error;
            max_error = max_error.max(error);
            scored += 1;
            if (actual_depth - expected_depth as f64).abs() > threshold as f64 {
                spurious += 1;
            }
            measured += 1;
        }
    }

    // SAFETY: execute() fence-waits and read_back_f32 fence-waits its own
    // submission, so nothing in flight references these objects.
    unsafe { executor.destroy(gpu.device()) };
    target.destroy(gpu.device());

    assert!(
        measured > 0,
        "the fixture produced no measurable pixels at all"
    );
    Measured {
        mean_world_error: if scored > 0 {
            total_error / scored as f64
        } else {
            f64::INFINITY
        },
        max_world_error: max_error,
        offscreen_fraction: offscreen as f64 / measured as f64,
        spurious_reject_fraction: spurious as f64 / measured as f64,
        measured_pixels: measured,
    }
}

/// How close to zero a corrected reprojection has to land, in world blocks.
///
/// The measured worst pixel across every case below is 1e-5 blocks, so this
/// is two orders of magnitude of headroom over what the arithmetic actually
/// does, and it still sits well under the smallest error the uncorrected
/// half scores.
///
/// Worth saying what this number is *not* limited by. The cameras sit at
/// world coordinates in the hundreds of thousands (see `ORIGIN_OFFSET`),
/// where a float32's own spacing is about 0.06 blocks — sixty times this
/// tolerance. The shader clears that bar because it never forms an absolute
/// world position at all: it works in small camera-relative offsets and in
/// the *difference* of the two published camera positions, which is exact
/// when both are multiples of the same coarse float32 quantum. That is the
/// precision argument
/// `CameraUniforms::previous_camera_world_position`'s doc makes, and this
/// constant is where it is tested rather than asserted — an implementation
/// that reconstructed an absolute world position and subtracted a camera
/// position out there would land around that 0.06, and fail here.
const MAX_CORRECTED_WORLD_ERROR: f64 = 0.001;

#[test]
fn reprojection_lands_on_the_right_surface_when_the_camera_translates() {
    require_gpu!();

    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = write_fixture_pack();
    let artifact = compile_pack(&src, &compiler).expect("reprojection fixture pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-camera-reprojection-out-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("reprojection fixture wires by name");

    let mut gpu = TestGpu::new();
    let view_matrix = view_rotation(PITCH_DEGREES, YAW_DEGREES);
    let current_position = [
        ORIGIN_OFFSET[0],
        ORIGIN_OFFSET[1] + CAMERA_HEIGHT,
        ORIGIN_OFFSET[2],
    ];

    // Four cases, in blocks of camera motion between the two frames. The
    // first three are pure translation with the camera's orientation
    // untouched — the case the old shader got exactly wrong and had no way
    // to notice. 0.3 is about one tick of a sprinting player; 1.0 is a
    // boat or a fast descent; 4.0 is elytra speed, and is here because the
    // error the old code made scaled with it and this is where it was
    // worst. The fourth turns the camera as well, to show the translation
    // term does not cost the rotation correction that already worked.
    //
    // The direction is deliberately not axis-aligned and not parallel to
    // the view: it has a forward component (which moves surfaces in
    // *depth*, the thing the reject checks) and a sideways one (which
    // moves them across the *screen*, the thing the uv lookup gets wrong).
    // A translation purely along one of those would leave half of what
    // this measures untested.
    let direction = {
        let raw = [0.62f32, -0.25, 0.74];
        let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
        [raw[0] / len, raw[1] / len, raw[2] / len]
    };
    //
    // The last column is how much of the frame the *uncorrected* half is
    // expected to throw history away on. It is zero for the two slower
    // cases, and that is a finding rather than an oversight — see this
    // file's module doc: under about a block of camera motion the old
    // approximation's depth error stayed inside `ao_edge_limit`, so it kept
    // history it had fetched from the wrong pixel instead of rejecting it.
    // The reject only storms once that error outgrows the tolerance, which
    // is what the two elytra rows pin down.
    let cases: [(&str, f32, Mat4, f64); 4] = [
        ("walk (0.3 blocks, no turn)", 0.3, view_matrix, 0.0),
        ("boat (1.0 blocks, no turn)", 1.0, view_matrix, 0.0),
        ("elytra (4.0 blocks, no turn)", 4.0, view_matrix, 0.5),
        (
            "elytra + turn (4.0 blocks, 6 degrees of yaw)",
            4.0,
            view_rotation(PITCH_DEGREES, YAW_DEGREES - 6.0),
            0.5,
        ),
    ];

    for (label, blocks, previous_rotation, min_uncorrected_reject) in cases {
        let previous_position = [
            current_position[0] - direction[0] * blocks,
            current_position[1] - direction[1] * blocks,
            current_position[2] - direction[2] * blocks,
        ];

        let corrected = measure(
            &mut gpu,
            &pack,
            &plan,
            previous_rotation,
            previous_position,
            current_position,
            true,
        );
        let uncorrected = measure(
            &mut gpu,
            &pack,
            &plan,
            previous_rotation,
            previous_position,
            current_position,
            false,
        );

        eprintln!(
            "DIAGNOSTIC reprojection [{label}] over {} px: \
             corrected mean {:.5} blocks (max {:.5}, offscreen {:.1}%, spurious reject \
             {:.1}%) | previous-position-unpublished mean {:.5} blocks (max {:.5}, \
             offscreen {:.1}%, spurious reject {:.1}%)",
            corrected.measured_pixels,
            corrected.mean_world_error,
            corrected.max_world_error,
            corrected.offscreen_fraction * 100.0,
            corrected.spurious_reject_fraction * 100.0,
            uncorrected.mean_world_error,
            uncorrected.max_world_error,
            uncorrected.offscreen_fraction * 100.0,
            uncorrected.spurious_reject_fraction * 100.0,
        );

        assert_eq!(
            corrected.measured_pixels,
            (WIDTH * HEIGHT) as usize,
            "[{label}] every pixel of this fixture must look at the plane — if some do not, \
             the pose has drifted off the geometry this test was built around and every \
             number below it is averaged over a smaller, unknown region"
        );

        // The fixture must actually be able to show the effect. If the old
        // behaviour were already accurate here there would be nothing for
        // the new field to fix, and the assertion after this one would pass
        // for free. The error a rotation-only reprojection makes is the
        // camera translation it ignored, so this scales with the case.
        assert!(
            uncorrected.mean_world_error > blocks as f64 * 0.5,
            "[{label}] with the previous camera position unpublished, reprojection must land \
             materially off the surface — otherwise this fixture cannot tell a working \
             translation correction from a missing one (mean error {:.5} blocks over a \
             {blocks}-block camera move)",
            uncorrected.mean_world_error
        );

        // The claim.
        assert!(
            corrected.mean_world_error < MAX_CORRECTED_WORLD_ERROR,
            "[{label}] with the previous camera position published, reprojection must land on \
             the surface point it was aiming at (mean error {:.5} blocks, limit \
             {MAX_CORRECTED_WORLD_ERROR}); the same fixture, same frame, with only that one \
             field held back scores {:.5} — so this is measuring the correction and not the \
             fixture",
            corrected.mean_world_error,
            uncorrected.mean_world_error
        );
        assert!(
            corrected.max_world_error < MAX_CORRECTED_WORLD_ERROR,
            "[{label}] no single pixel may land off-surface either — a mean that passes while \
             one corner of the frame is badly wrong is the shape a partially-correct transform \
             makes, and a mean is exactly what would hide it (max error {:.5} blocks, limit \
             {MAX_CORRECTED_WORLD_ERROR})",
            corrected.max_world_error
        );

        // And the consequence in the pack's own terms. `ao_temporal.slang`
        // throws history away when the depth it expects and the depth
        // actually stored disagree by more than `ao_edge_limit`. Nothing in
        // this scene moved, so every such reject is accumulation paid for
        // and then discarded.
        assert!(
            corrected.spurious_reject_fraction < 0.005,
            "[{label}] a camera moving through an unchanged scene must not trip the pack's \
             own same-surface test at all: {:.1}% of in-frame pixels would have their history \
             rejected for no reason",
            corrected.spurious_reject_fraction * 100.0
        );
        assert!(
            uncorrected.spurious_reject_fraction >= min_uncorrected_reject,
            "[{label}] this case exists to pin down the reject storm the old approximation \
             caused, and it did not happen: only {:.1}% of pixels rejected, under the {:.1}% \
             this case claims. Either `ao_edge_limit` moved or this case stopped being fast \
             enough to outgrow it — either way the assertion above it is no longer measuring \
             what its message says",
            uncorrected.spurious_reject_fraction * 100.0,
            min_uncorrected_reject * 100.0
        );
    }

    gpu.assert_no_validation_errors();
    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}
