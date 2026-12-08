//! GPU-proven test for the contract's new camera matrices
//! (`CameraUniforms::view_matrix`/`projection_matrix`/
//! `inverse_projection_matrix`/`camera_world_position`): a purpose-built
//! fixture pack reconstructs absolute world-space position from
//! `game_depth` alone, using exactly those fields, and this file computes
//! the same reconstruction independently on the CPU with
//! `ferridian_contract`'s own matrix helpers. The two must agree.
//!
//! This is deliberately not the reference pack (scope: this task does not
//! touch `packs/reference` or `packs/ferrous` — making the shipping packs
//! *use* the matrices is a follow-up) and deliberately not another
//! Rust-only unit test: `crates/contract`'s own tests already prove the
//! matrix math is internally consistent, but only a real `slangc` compile
//! plus a real GPU read of the uploaded std140 bytes can prove the
//! *encoding* survives — that the SPIR-V matrix layout slangc actually
//! emits, and what `mul()`/`transpose()` actually mean to it, agree with
//! what `crates/contract` assumes. A camera pose is chosen specifically so
//! this is sensitive to getting that wrong:
//!
//! - The view matrix is a composed pitch-then-yaw rotation, so it is not
//!   symmetric (`R != R^T`): reconstructing with the matrix's transpose
//!   instead of the matrix itself, or vice versa, moves the answer by tens
//!   of world units, not by rounding noise.
//! - The projection uses a 2:1 (non-square) aspect ratio, so swapping the
//!   x/y treatment (e.g. reading a transposed projection) skews results
//!   asymmetrically between the horizontal and vertical sample points
//!   rather than cancelling out.
//! - Depth varies smoothly with both screen axes, so a wrong near/far or
//!   sign convention shows up at every sample point, not just one.
//!
//! Compiled by the pinned slangc at test time, loaded as an untrusted
//! artifact, validation silent — the same rigor as every other pack-exec
//! test in this crate.
//!
//! **This test is the reason `mul(v, M)` — vector first — is the documented
//! calling convention on [`ferridian_contract::Mat4`], not `mul(M, v)`.**
//! The first version of this shader wrote the HLSL-idiomatic `mul(matrix,
//! vector)` and got a reproducible, wrong reconstruction: disassembling the
//! actual compiled SPIR-V (`spirv-dis`) showed slangc had emitted
//! `OpVectorTimesMatrix`, which computes `M^T * v`, not `OpMatrixTimesVector`
//! (`M * v`), for a `RowMajor`-decorated `ConstantBuffer` matrix. Swapping
//! the argument order to `mul(vector, matrix)` compiles to
//! `OpMatrixTimesVector` and reconstructs correctly — see `Mat4`'s doc for
//! the full account. Output is read back as `R32G32B32A32_SFLOAT` (via
//! [`ferridian_testkit::read_back_f32`]) specifically so this class of bug
//! shows up as an exact, analysable numeric mismatch rather than being
//! smeared across a handful of UNORM8 quantization steps.

use std::fs;
use std::path::PathBuf;

use ash::vk;
use ferridian_contract::{
    CameraUniforms, Mat4, mat4_mul, mat4_transform, perspective_reversed_z,
    perspective_reversed_z_inverse,
};
use ferridian_engine::exec::plan_execution;
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{
    RgbaImage, TestGpu, create_target_with_format, read_back_f32, require_gpu, upload_texture,
};
use ferridian_vk_rt::{OutputTarget, PackExecutor};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 96;
/// The projection's aspect ratio is independent of the render target's own
/// pixel dimensions (see the module doc for why the target itself is
/// square).
const PROJECTION_ASPECT: f32 = 2.0;
const NEAR: f32 = 1.0;
const FAR: f32 = 300.0;

// Output is read back at full float32 precision (see the module doc), so
// this only needs to absorb genuine floating-point rounding through two
// independent matrix multiplies on two different pieces of hardware/driver
// math (CPU vs GPU) — not any encode/quantize/decode round trip. A
// transposed or misindexed matrix moves the reconstructed position by tens
// of world units (see the module doc), many orders of magnitude past this.
const MAX_WORLD_DELTA: f32 = 1e-2;

const MANIFEST: &str = r#"
[pack]
name = "camera-matrices-fixture"
version = "0.1.0"

[[pass]]
name = "reconstruct"
kind = "graphics"
shader = "shaders/reconstruct.slang"
inputs = ["game_depth"]
outputs = ["swapchain"]
"#;

const FULLSCREEN: &str = r#"
struct VsOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vs_main(uint vertexId: SV_VertexID)
{
    VsOut output;
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    output.uv = uv;
    return output;
}
"#;

/// Reconstructs absolute world-space position from `game_depth` alone,
/// using `inverse_projection_matrix` to unproject NDC + hardware depth to
/// view space, `view_matrix`'s transpose (a pure rotation, so its inverse
/// *is* its transpose — `CameraUniforms::view_matrix`'s own doc) to rotate
/// that into camera-relative world space, and `camera_world_position` to
/// make it absolute. Mirrors `expected_world_pos` in this file's Rust
/// exactly; keep the two in sync.
///
/// Both `mul()` calls below take the vector *first* — `mul(v, M)`, not the
/// HLSL-idiomatic `mul(M, v)` — because `M` is `RowMajor`-decorated; see
/// `ferridian_contract::Mat4`'s doc for why `mul(M, v)` silently computes
/// `M^T * v` instead of `M * v` for these uniforms.
const RECONSTRUCT: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D game_depth;

struct Camera
{
    float3 sun_direction;
    float time_seconds;
    float near_plane;
    float far_plane;
    float3 sun_view_direction;
    float4x4 view_matrix;
    float4x4 projection_matrix;
    float4x4 inverse_projection_matrix;
    float4x4 previous_view_projection_matrix;
    float3 camera_world_position;
    float3 previous_camera_world_position;
};

[[vk::binding(1, 0)]]
ConstantBuffer<Camera> camera;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float rawDepth = game_depth.Sample(input.uv).r;
    float2 ndc = input.uv * 2.0 - 1.0;
    float4 clipish = float4(ndc, rawDepth, 1.0);
    float4 unprojected = mul(clipish, camera.inverse_projection_matrix);
    float3 viewPos = unprojected.xyz / unprojected.w;
    float3 worldRelative = mul(float4(viewPos, 1.0), transpose(camera.view_matrix)).xyz;
    float3 worldPos = worldRelative + camera.camera_world_position;
    return float4(worldPos, 1.0);
}
"#;

fn write_fixture_pack() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferridian-camera-matrices-src-{}",
        std::process::id()
    ));
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture pack dir");
    fs::write(dir.join("pack.toml"), MANIFEST).expect("write manifest");
    fs::write(shaders.join("fullscreen.slang"), FULLSCREEN).expect("write fullscreen stage");
    fs::write(shaders.join("reconstruct.slang"), RECONSTRUCT).expect("write reconstruct shader");
    dir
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

fn transpose(m: &Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[c * 4 + r];
        }
    }
    out
}

/// The same reconstruction `RECONSTRUCT`'s fragment shader performs,
/// computed independently on the CPU. `uv` and `raw_depth` must be exactly
/// what the shader will see for that pixel — see `pixel_uv`.
fn expected_world_pos(camera: &CameraUniforms, uv: (f32, f32), raw_depth: f32) -> [f32; 3] {
    let ndc = (uv.0 * 2.0 - 1.0, uv.1 * 2.0 - 1.0);
    let clipish = [ndc.0, ndc.1, raw_depth, 1.0];
    let unprojected = mat4_transform(&camera.inverse_projection_matrix, clipish);
    let view_pos4 = [
        unprojected[0] / unprojected[3],
        unprojected[1] / unprojected[3],
        unprojected[2] / unprojected[3],
        1.0,
    ];
    let view_transpose = transpose(&camera.view_matrix);
    let world_relative = mat4_transform(&view_transpose, view_pos4);
    [
        world_relative[0] + camera.camera_world_position[0],
        world_relative[1] + camera.camera_world_position[1],
        world_relative[2] + camera.camera_world_position[2],
    ]
}

/// A pixel's `(u, v)` in `[0, 1]`, texel-center-aligned to match exactly
/// what the fullscreen fragment shader interpolates for that pixel (see
/// `FULLSCREEN`): no filtering ambiguity, since both `game_depth` and the
/// output target share this pack's `WIDTH`x`HEIGHT` resolution 1:1.
fn pixel_uv(x: u32, y: u32) -> (f32, f32) {
    (
        (x as f32 + 0.5) / WIDTH as f32,
        (y as f32 + 0.5) / HEIGHT as f32,
    )
}

/// Raw hardware depth code at `(x, y)`: varies smoothly with both axes so
/// every sample point below exercises a distinct view-space distance, not
/// just a shared plateau. Reversed-Z compresses most of the near/far range
/// close to code 0 (see `crates/contract`'s `perspective_reversed_z` doc),
/// so codes stay low (3-43 of 255) to land view-space distances in the tens
/// of units — comparable to `camera_world_position`'s own magnitude, so a
/// wrong rotation or projection moves the reconstruction by a visible
/// fraction of the whole scene rather than by a distance too small for
/// `MAX_WORLD_DELTA` to notice.
fn synthetic_raw_depth(x: u32, y: u32) -> u8 {
    let fx = x as f32 / (WIDTH - 1) as f32;
    let fy = y as f32 / (HEIGHT - 1) as f32;
    (3.0 + 20.0 * fx + 20.0 * fy).round() as u8
}

fn synthetic_game_depth() -> RgbaImage {
    let mut image = RgbaImage::new(WIDTH, HEIGHT);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let code = synthetic_raw_depth(x, y);
            let offset = ((y * WIDTH + x) * 4) as usize;
            image.pixels[offset..offset + 4].copy_from_slice(&[code, code, code, 255]);
        }
    }
    image
}

fn fixture_camera() -> CameraUniforms {
    let fovy_radians = 70.0f32.to_radians();
    let aspect = PROJECTION_ASPECT;
    let projection_matrix = perspective_reversed_z(fovy_radians, aspect, NEAR, FAR);
    let inverse_projection_matrix = perspective_reversed_z_inverse(fovy_radians, aspect, NEAR, FAR);

    // Pitch-then-yaw: composed, this is not its own transpose, so a shader
    // that reads the matrix transposed (or applies it un-transposed where
    // this test's own reconstruction transposes it) recovers a visibly
    // different position rather than accidentally the right one. Values
    // themselves are arbitrary — the only requirement is "a real rotation
    // that isn't symmetric".
    let yaw = 25.0f32.to_radians();
    let pitch = 15.0f32.to_radians();
    let view_matrix = mat4_mul(&rotation_x(pitch), &rotation_y(yaw));

    let camera_world_position = [37.5, -12.25, 84.0];

    CameraUniforms {
        sun_direction: [0.0, 1.0, 0.0],
        time_seconds: 0.0,
        near_plane: NEAR,
        far_plane: FAR,
        sun_view_direction: [0.0, 1.0, 0.0],
        view_matrix,
        projection_matrix,
        inverse_projection_matrix,
        previous_view_projection_matrix: mat4_mul(&projection_matrix, &view_matrix),
        camera_world_position,
        previous_camera_world_position: camera_world_position,
        eye_in_water: 0.0,
        jitter: [0.0, 0.0],
    }
}

#[test]
fn reconstructs_world_position_from_depth_using_the_new_matrices() {
    require_gpu!();

    // Sanity-check the fixture's own rotation before trusting anything
    // downstream of it: R * R^T must be the identity, or this test would be
    // proving something about a broken fixture rather than the contract.
    let camera = fixture_camera();
    let identity_check = mat4_mul(&camera.view_matrix, &transpose(&camera.view_matrix));
    for r in 0..4 {
        for c in 0..4 {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!(
                (identity_check[r * 4 + c] - expected).abs() < 1e-4,
                "fixture view_matrix is not orthonormal at [{r}][{c}] = {}",
                identity_check[r * 4 + c]
            );
        }
    }

    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = write_fixture_pack();
    let artifact = compile_pack(&src, &compiler).expect("camera-matrices fixture pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-camera-matrices-out-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("camera-matrices pack wires by name");
    assert_eq!(
        plan.passes[0].camera_binding,
        Some(1),
        "the reconstruct pass must wire the contract camera block"
    );

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_depth = upload_texture(runtime, &synthetic_game_depth());
    let mut target = create_target_with_format(
        runtime,
        WIDTH,
        HEIGHT,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let external_inputs =
        std::collections::BTreeMap::from([("game_depth".to_owned(), game_depth.view)]);
    let output = OutputTarget {
        view: target.view,
        format: vk::Format::R32G32B32A32_SFLOAT,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
    let mut executor = PackExecutor::new(
        &ctx,
        &plan,
        &pack.modules,
        vk::Extent2D {
            width: WIDTH,
            height: HEIGHT,
        },
        &external_inputs,
        &std::collections::BTreeMap::new(),
        &camera,
        &output,
    )
    .expect("camera-matrices plan instantiates on the device");
    executor
        .execute(&ctx)
        .expect("camera-matrices pack executes");
    let frame = read_back_f32(runtime, target.image, WIDTH, HEIGHT);

    let sample_pixels = [
        (WIDTH / 2, HEIGHT / 2),
        (0, 0),
        (WIDTH - 1, 0),
        (0, HEIGHT - 1),
        (WIDTH - 1, HEIGHT - 1),
    ];

    for (x, y) in sample_pixels {
        let uv = pixel_uv(x, y);
        let raw_depth = synthetic_raw_depth(x, y) as f32 / 255.0;
        let expected = expected_world_pos(&camera, uv, raw_depth);
        let actual = frame[(y * WIDTH + x) as usize];
        for axis in 0..3 {
            let delta = (actual[axis] - expected[axis]).abs();
            assert!(
                delta <= MAX_WORLD_DELTA,
                "pixel ({x},{y}) axis {axis}: reconstructed world position {:?} does not \
                 match the CPU ground truth {expected:?} (delta {delta}, max {MAX_WORLD_DELTA}) — \
                 a transposed or misindexed matrix moves this by tens of world units, so this \
                 magnitude of mismatch means the contract's matrices, or the convention for \
                 consuming them, disagree between CPU and GPU",
                [actual[0], actual[1], actual[2]]
            );
        }
    }

    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission — no work references these objects.
    unsafe { executor.destroy(gpu.device()) };
    game_depth.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}
