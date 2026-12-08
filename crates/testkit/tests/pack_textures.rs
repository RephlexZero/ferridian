//! A pack's own texture assets end to end: real PNG files on disk, decoded by
//! `packc`, uploaded by the executor, and sampled on a real (software)
//! device.
//!
//! Three properties are proven here, each with a divergent-value assertion
//! (not just "didn't crash"):
//!   - the texture's actual per-texel content reaches the fragment shader's
//!     sampler, not a fallback or a misconnected binding;
//!   - `color_space = "srgb"` vs `"linear"` actually changes what a shader
//!     reads back for identical stored bytes (the hardware EOTF, proven by
//!     value, not just by config);
//!   - a malformed/corrupt texture file is rejected by the compiler with a
//!     typed error, not a panic.
//!
//! Every texture here is generated in-process (`RgbaImage::write_png`) —
//! never a binary asset copied from a shader pack.

use std::fs;
use std::path::PathBuf;

use ash::vk;
use ferridian_engine::exec::plan_execution;
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{CompileError, SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{RgbaImage, TestGpu, create_target, read_back, require_gpu};
use ferridian_vk_rt::{CameraUniforms, OutputTarget, PackExecutor};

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

fn write_shared_files(dir: &std::path::Path) {
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture shaders dir");
    fs::write(shaders.join("fullscreen.slang"), FULLSCREEN).expect("write fullscreen stage");
}

fn fresh_dir(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "ferridian-texture-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

// ---------------------------------------------------------------------
// 1. The texture's own content reaches the sampler.
// ---------------------------------------------------------------------

const PATTERN_MANIFEST: &str = r#"
[pack]
name = "pattern-fixture"
version = "0.1.0"

[[texture]]
name = "pattern"
file = "textures/pattern.png"
color_space = "linear"

[[pass]]
name = "show"
kind = "graphics"
shader = "shaders/show.slang"
inputs = ["pattern"]
outputs = ["swapchain"]
"#;

const SHOW: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D pattern;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    return pattern.Sample(input.uv);
}
"#;

/// A 2x2 texture with four texel-distinguishable, byte-exact colors (every
/// channel is 0 or 255, so UNORM normalize/denormalize round-trips exactly
/// regardless of hardware filtering precision).
fn four_color_2x2() -> RgbaImage {
    RgbaImage::from_pixels(
        2,
        2,
        vec![
            255, 0, 0, 255, // (0,0) red
            0, 255, 0, 255, // (1,0) green
            0, 0, 255, 255, // (0,1) blue
            255, 255, 0, 255, // (1,1) yellow
        ],
    )
}

#[test]
fn pack_texture_content_reaches_the_sampler() {
    require_gpu!();
    const SIZE: u32 = 2;

    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = fresh_dir("pattern-src");
    write_shared_files(&src);
    fs::write(src.join("pack.toml"), PATTERN_MANIFEST).expect("write manifest");
    fs::write(src.join("shaders/show.slang"), SHOW).expect("write shader");
    four_color_2x2()
        .write_png(&src.join("textures/pattern.png"))
        .expect("write fixture texture");

    let artifact = compile_pack(&src, &compiler).expect("pattern fixture pack compiles");
    let out = fresh_dir("pattern-out");
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("pattern pack wires");
    assert_eq!(
        plan.pack_textures.len(),
        1,
        "the sampled texture must show up in the plan"
    );

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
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
        &std::collections::BTreeMap::new(),
        &pack.textures,
        &CameraUniforms::placeholder(),
        &output,
    )
    .expect("pattern plan instantiates on the device");
    executor.execute(&ctx).expect("pattern pack executes");
    let frame = read_back(runtime, target.image, SIZE, SIZE);

    // A frame the same size as the source texture, sampled with the default
    // (nearest) filter, reproduces every texel exactly: not a black
    // fallback, not one texel repeated, not a transposed/flipped read.
    let expected = four_color_2x2();
    assert_eq!(
        frame.pixels, expected.pixels,
        "sampled output must reproduce the pack's own texture content exactly"
    );

    // SAFETY: execute() fence-waits before returning.
    unsafe { executor.destroy(gpu.device()) };
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------
// 2. sRGB vs linear actually differ.
// ---------------------------------------------------------------------

const SRGB_MANIFEST: &str = r#"
[pack]
name = "srgb-fixture"
version = "0.1.0"

[[texture]]
name = "raw_srgb"
file = "textures/gray.png"
color_space = "srgb"

[[texture]]
name = "raw_linear"
file = "textures/gray.png"
color_space = "linear"

[[pass]]
name = "compare"
kind = "graphics"
shader = "shaders/compare.slang"
inputs = ["raw_srgb", "raw_linear"]
outputs = ["swapchain"]
"#;

const COMPARE: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D raw_srgb;
[[vk::binding(1, 0)]]
Sampler2D raw_linear;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    return float4(raw_srgb.Sample(input.uv).r, raw_linear.Sample(input.uv).r, 0.0, 1.0);
}
"#;

/// A single stored byte value, mid-gray, used identically by both textures —
/// only the manifest's `color_space` tag differs between them.
const GRAY_BYTE: u8 = 128;

fn solid_1x1(value: u8) -> RgbaImage {
    RgbaImage::from_pixels(1, 1, vec![value, value, value, 255])
}

/// The Vulkan-spec sRGB EOTF (electro-optical transfer function): what an
/// `_SRGB`-tagged image's sampler applies to a normalized stored channel
/// before handing it to the shader as a linear value.
fn srgb_eotf(c: f64) -> f64 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
fn srgb_and_linear_textures_produce_different_sampled_values() {
    require_gpu!();
    const SIZE: u32 = 1;

    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = fresh_dir("srgb-src");
    write_shared_files(&src);
    fs::write(src.join("pack.toml"), SRGB_MANIFEST).expect("write manifest");
    fs::write(src.join("shaders/compare.slang"), COMPARE).expect("write shader");
    solid_1x1(GRAY_BYTE)
        .write_png(&src.join("textures/gray.png"))
        .expect("write fixture texture");

    let artifact = compile_pack(&src, &compiler).expect("srgb fixture pack compiles");
    let out = fresh_dir("srgb-out");
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    // Both textures decode to the identical stored byte — only the tag
    // differs. This pins the assumption the rest of the test depends on.
    assert_eq!(
        pack.textures["raw_srgb"].pixels,
        pack.textures["raw_linear"].pixels
    );

    let plan = plan_execution(&pack).expect("srgb pack wires");

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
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
        &std::collections::BTreeMap::new(),
        &pack.textures,
        &CameraUniforms::placeholder(),
        &output,
    )
    .expect("srgb plan instantiates on the device");
    executor.execute(&ctx).expect("srgb pack executes");
    let frame = read_back(runtime, target.image, SIZE, SIZE);
    let [r, g, _b, _a]: [u8; 4] = frame.pixels[0..4].try_into().expect("4-byte pixel");

    let normalized = f64::from(GRAY_BYTE) / 255.0;
    let expected_srgb_byte = (srgb_eotf(normalized) * 255.0).round() as i32;
    let expected_linear_byte = i32::from(GRAY_BYTE);

    // The load-bearing assertion: identical stored bytes, read through two
    // differently-tagged textures, must not land on the same value. A
    // hardware EOTF applied to mid-gray moves it by roughly 70 of 255 — the
    // 30-count margin below is comfortably inside that, so this fails if
    // `ColorSpace` stopped reaching the image format.
    assert!(
        (i32::from(g) - i32::from(r)).abs() > 30,
        "srgb (r={r}) and linear (g={g}) reads of the same bytes must diverge"
    );
    assert!(
        (i32::from(r) - expected_srgb_byte).abs() <= 3,
        "srgb-tagged read: expected ~{expected_srgb_byte}, got {r}"
    );
    assert!(
        (i32::from(g) - expected_linear_byte).abs() <= 1,
        "linear-tagged read: expected ~{expected_linear_byte}, got {g}"
    );

    // SAFETY: execute() fence-waits before returning.
    unsafe { executor.destroy(gpu.device()) };
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------
// 3. A malformed texture is rejected, not crashed on.
// ---------------------------------------------------------------------

const SOLID_MANIFEST: &str = r#"
[pack]
name = "broken-texture-fixture"
version = "0.1.0"

[[texture]]
name = "broken"
file = "textures/broken.png"
color_space = "linear"

[[pass]]
name = "solid"
kind = "graphics"
shader = "shaders/solid.slang"
outputs = ["swapchain"]
"#;

const SOLID: &str = r#"
#include "fullscreen.slang"

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;

#[test]
fn a_malformed_texture_file_is_rejected_without_crashing_the_compiler() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = fresh_dir("broken-src");
    write_shared_files(&src);
    fs::write(src.join("pack.toml"), SOLID_MANIFEST).expect("write manifest");
    fs::write(src.join("shaders/solid.slang"), SOLID).expect("write shader");
    // Not a PNG at all — the shape of a hostile or simply corrupted download,
    // not a subtly-wrong-but-parseable file.
    fs::create_dir_all(src.join("textures")).expect("create fixture textures dir");
    fs::write(
        src.join("textures/broken.png"),
        b"this is not a png file, just garbage bytes",
    )
    .expect("write corrupt texture");

    // Explicitly proving "rejected, not crashed": a panic here would unwind
    // through this boundary rather than come back as an `Err`.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_pack(&src, &compiler)
    }));
    let result = outcome.expect("decoding a corrupt texture must not panic");
    assert!(
        matches!(result, Err(CompileError::TextureDecode { .. })),
        "expected a typed texture-decode error, got: {result:?}"
    );

    fs::remove_dir_all(&src).ok();
}
