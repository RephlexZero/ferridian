//! Per-pass intermediate format choice end to end: a pass declaring
//! `format = "r8_unorm"` really does get an 8-bit-unorm target, not the
//! engine's rgba16f default with the manifest field silently ignored.
//!
//! The fixture writes a constant scene-referred value of `2.0` — a value
//! only a float format can carry — into a pass whose declared format is
//! `r8_unorm`. A UNORM color attachment clamps every fragment write to
//! `[0,1]` in fixed-function hardware before it ever reaches memory, so a
//! *correctly* r8_unorm-backed target stores `1.0`, while an (incorrectly)
//! rgba16f-backed one would store the true `2.0` unclamped. A second pass
//! halves whatever it reads back, so the two possibilities land on
//! distinctly different final pixels (~0.5 vs ~1.0) — this is the same
//! divergence-based proof `pack_filters.rs` uses for per-binding filters,
//! applied to per-pass format instead.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use ash::vk;
use ferridian_engine::exec::{IntermediateFormat, plan_execution};
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{TestGpu, create_target, read_back, require_gpu};
use ferridian_vk_rt::{CameraUniforms, OutputTarget, PackExecutor};

const SIZE: u32 = 4;

const MANIFEST: &str = r#"
[pack]
name = "format-fixture"
version = "0.1.0"

[[pass]]
name = "bright"
kind = "graphics"
shader = "shaders/bright.slang"
outputs = ["bright_mask"]
format = "r8_unorm"

[[pass]]
name = "readback"
kind = "graphics"
shader = "shaders/readback.slang"
inputs = ["bright_mask"]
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

/// A constant scene-referred value that exceeds what `[0,1]` formats can
/// represent — no sampled input needed, so this pass declares none.
const BRIGHT: &str = r#"
#include "fullscreen.slang"

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    return float4(2.0, 0.0, 0.0, 1.0);
}
"#;

/// Halves whatever it reads: `0.5` if `bright_mask` clamped to `1.0` (the
/// declared `r8_unorm` doing its job), `1.0` if it silently kept `2.0` (the
/// format ignored and defaulted to rgba16f).
const READBACK: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D bright_mask;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float v = bright_mask.Sample(input.uv).r * 0.5;
    return float4(v, v, v, 1.0);
}
"#;

fn write_fixture_pack() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferridian-format-src-{}", std::process::id()));
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture pack dir");
    fs::write(dir.join("pack.toml"), MANIFEST).expect("write manifest");
    fs::write(shaders.join("fullscreen.slang"), FULLSCREEN).expect("write fullscreen stage");
    fs::write(shaders.join("bright.slang"), BRIGHT).expect("write bright shader");
    fs::write(shaders.join("readback.slang"), READBACK).expect("write readback shader");
    dir
}

#[test]
fn r8_unorm_target_clamps_a_value_rgba16f_would_have_kept() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = write_fixture_pack();
    let artifact = compile_pack(&src, &compiler).expect("format fixture pack compiles");
    let out = std::env::temp_dir().join(format!("ferridian-format-out-{}", std::process::id()));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("format fixture pack wires");
    assert_eq!(plan.passes[0].format, IntermediateFormat::R8Unorm);
    assert_eq!(plan.intermediates[0].format, IntermediateFormat::R8Unorm);
    // The swapchain writer never inherited it.
    assert_eq!(plan.passes[1].format, IntermediateFormat::Rgba16Float);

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
        &BTreeMap::new(),
        &BTreeMap::new(),
        &CameraUniforms::placeholder(),
        &output,
    )
    .expect("format plan instantiates on the device");
    executor.execute(&ctx).expect("format pack executes");
    let frame = read_back(runtime, target.image, SIZE, SIZE);

    // ~128 (0.5 * 255) if r8_unorm clamped at the write, as declared;
    // ~255 (1.0 * 255, itself clamped only by the swapchain's own UNORM8) if
    // the format were ignored and `bright_mask` silently kept the true 2.0.
    // The two outcomes are 127 apart — nowhere near confusable.
    for pixel in frame.pixels.chunks_exact(4) {
        let r = pixel[0] as i16;
        assert!(
            (r - 128).abs() <= 2,
            "expected ~128 (a clamped-then-halved value, proving bright_mask is really \
             r8_unorm), got {r} — {} is what an ignored format (rgba16f default) would \
             have produced instead",
            255
        );
    }

    // SAFETY: execute() fence-waits and read_back fence-waits its own
    // submission — no work references these objects.
    unsafe { executor.destroy(gpu.device()) };
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}
