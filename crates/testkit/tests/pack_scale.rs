//! Per-pass resolution scaling end to end: a `scale = "half"` pass really
//! does create a smaller framebuffer, not just carry an unused manifest
//! field — and a full-res pass really does read that smaller image back
//! through a genuine bilinear resample, not a same-extent lookup.
//!
//! The fixture places a single lit texel in an 8x8 `game_color`, at exactly
//! the one source coordinate a *correctly* half-scaled 4x4 pass samples
//! (derived below). The half-res pass copies it through untouched; the
//! full-res composite pass samples that 4x4 image back at 8x8 with a
//! declared `linear` filter. Bilinear interpolation of a single hot texel
//! spreads it into a computable 4x4 neighbourhood of *non-binary* values —
//! numbers that only exist if the source image really was smaller than the
//! pass reading it. If the scale were silently ignored (the intermediate
//! created at the frame's own 8x8 extent instead), the pipeline degenerates
//! to a same-extent nearest-equivalent read (texel-center-aligned linear and
//! nearest agree, as the executor's own sampler doc notes) and the hot texel
//! reappears as a single exact 255 spike with everything else exactly 0 —
//! a completely different, and easily distinguished, image.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use ash::vk;
use ferridian_engine::exec::{Scale, plan_execution};
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{
    RgbaImage, TestGpu, create_target, read_back, require_gpu, upload_texture,
};
use ferridian_vk_rt::{CameraUniforms, OutputTarget, PackExecutor};

/// `game_color` and the swapchain are both `SIZE x SIZE`; the scaled pass's
/// own image is `SIZE/2 x SIZE/2`.
const SIZE: u32 = 8;

const MANIFEST: &str = r#"
[pack]
name = "scale-fixture"
version = "0.1.0"

[[pass]]
name = "downsample"
kind = "graphics"
shader = "shaders/downsample.slang"
inputs = ["game_color"]
outputs = ["half_res"]
scale = "half"

[[pass]]
name = "composite"
kind = "graphics"
shader = "shaders/composite.slang"
inputs = ["half_res"]
outputs = ["swapchain"]
filters = { half_res = "linear" }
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

/// Runs at the pass's own (scaled) extent — a fullscreen triangle always
/// covers whatever framebuffer it's rasterized into, so this pass's
/// fragments land at 4x4 texel centers if scaling worked, or 8x8 (identical
/// to the source) if it didn't. Either way the shader itself is a plain
/// same-size copy; the interesting difference is entirely in what extent the
/// executor built the framebuffer at.
const DOWNSAMPLE: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    return game_color.Sample(input.uv);
}
"#;

const COMPOSITE: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D half_res;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    return half_res.Sample(input.uv);
}
"#;

fn write_fixture_pack() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferridian-scale-src-{}", std::process::id()));
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture pack dir");
    fs::write(dir.join("pack.toml"), MANIFEST).expect("write manifest");
    fs::write(shaders.join("fullscreen.slang"), FULLSCREEN).expect("write fullscreen stage");
    fs::write(shaders.join("downsample.slang"), DOWNSAMPLE).expect("write downsample shader");
    fs::write(shaders.join("composite.slang"), COMPOSITE).expect("write composite shader");
    dir
}

/// Black everywhere except one white texel at `(3, 3)` — deliberately the
/// exact source coordinate `NEAREST` sampling from a *correctly* 4-wide
/// half-res pass lands on for target texel `(1, 1)`: with `u = (i+0.5)/4`
/// and Vulkan's unnormalized-nearest rule `index = floor(u * 8)`, `i=1`
/// gives `u*8 = 2*(1+0.5) = 3` exactly (an exact power-of-two computation,
/// no float rounding ambiguity). Every other half-res texel samples a
/// different (black) source coordinate.
fn single_hot_texel() -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for (index, pixel) in image.pixels.chunks_exact_mut(4).enumerate() {
        let x = (index as u32) % SIZE;
        let y = (index as u32) / SIZE;
        let value = if x == 3 && y == 3 { 255 } else { 0 };
        pixel.copy_from_slice(&[value, value, value, 255]);
    }
    image
}

/// The bilinear weight a texel at half-res index 1 (of 4) receives when
/// upsampled to a `SIZE`-wide target at output pixel `out`, address mode
/// `CLAMP_TO_EDGE`. Derived from Vulkan's linear addressing rule
/// `u' = u*width_src - 0.5`, `i0 = floor(u')`, `frac = u' - i0`: with
/// `width_src = HALF` and `u = (out+0.5)/SIZE`, `u' = (out-0.5)/2`. Nonzero
/// only for `out` in `1..=4` (the 2x-magnified footprint of one source
/// texel), matching the derivation in this file's module comment.
fn weight_for_index_1(out: u32) -> f32 {
    match out {
        1 => 0.25,
        2 => 0.75,
        3 => 0.75,
        4 => 0.25,
        _ => 0.0,
    }
}

#[test]
fn half_scale_pass_creates_a_genuinely_smaller_image() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = write_fixture_pack();
    let artifact = compile_pack(&src, &compiler).expect("scale fixture pack compiles");
    let out = std::env::temp_dir().join(format!("ferridian-scale-out-{}", std::process::id()));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("scale fixture pack wires");
    // Wiring carries the declared scale onto both the writing pass and the
    // resource it writes.
    assert_eq!(plan.passes[0].scale, Scale::Half);
    assert_eq!(plan.intermediates[0].scale, Scale::Half);
    // The swapchain writer never inherited it.
    assert_eq!(plan.passes[1].scale, Scale::Full);

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &single_hot_texel());
    let mut target = create_target(
        runtime,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let external_inputs = BTreeMap::from([("game_color".to_owned(), game_color.view)]);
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
    .expect("scale plan instantiates on the device");
    executor.execute(&ctx).expect("scale pack executes");
    let frame = read_back(runtime, target.image, SIZE, SIZE);

    for y in 0..SIZE {
        for x in 0..SIZE {
            let expected = (255.0 * weight_for_index_1(x) * weight_for_index_1(y)).round() as i16;
            let offset = ((y * SIZE + x) * 4) as usize;
            let r = frame.pixels[offset] as i16;
            assert!(
                (r - expected).abs() <= 1,
                "pixel ({x},{y}): expected ~{expected} (a genuine bilinear blend of a \
                 4x4 half-res image), got {r} — which is what an *unscaled* (8x8) \
                 intermediate would have produced instead (0 everywhere except an exact \
                 255 spike at (3,3))"
            );
        }
    }
    // The hot spot itself must not be a bare 0/255 spike — that would mean
    // the read landed on a same-extent (unscaled) texel-aligned sample.
    let center = ((3 * SIZE + 3) * 4) as usize;
    assert!(
        frame.pixels[center] > 10 && frame.pixels[center] < 250,
        "pixel (3,3) is {}, which is indistinguishable from an unscaled same-extent read",
        frame.pixels[center]
    );

    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission — no work references these objects.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}
