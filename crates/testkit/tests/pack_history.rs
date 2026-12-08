//! History (ping-pong) buffers end to end: a pack reading `prev_<name>`
//! actually gets *last frame's* value of `<name>`, not this frame's, not a
//! stale copy of whatever it last wrote, and not garbage on frame one.
//!
//! The fixture pack has two passes: `accumulate` writes `accum` (declared
//! `history`) as `prev_accum + INCREMENT`, and `present` samples this
//! frame's fresh `accum` straight to the swapchain so the test can read it
//! back with the existing `read_back` helper — nothing here needs access to
//! the executor's own (private) history images.
//!
//! Two properties, two tests:
//!
//! - Accumulation: after N frames the readback must be N * INCREMENT. This
//!   alone already rules out the executor quietly aliasing "previous" onto
//!   the same physical image it's about to overwrite (Vulkan wouldn't even
//!   allow sampling and attaching the *same* image within one render pass
//!   without a feedback-loop extension this codebase doesn't use, so a
//!   passing render here already means two distinct images exist) and it
//!   rules out `history_current` never flipping (that bug reads a
//!   permanently-zero "other" buffer forever, so the value would plateau at
//!   exactly one `INCREMENT` instead of growing).
//! - The flip itself: reading back after *every* frame (not just the last)
//!   must show strict, uniform growth — frame k's value is exactly k *
//!   INCREMENT, proving each frame's `prev_accum` read resolves to the
//!   *immediately preceding* frame's write, not some other frame's (a
//!   frame that read back the *same* image it just wrote, i.e. no flip at
//!   all, would double every value instead of adding once).
//!
//! Both run under the same Vulkan validation layers every other GPU test in
//! this crate runs under (`TestGpu::assert_no_validation_errors`) — a
//! missing or wrongly-scoped barrier around the ping-pong images is exactly
//! the kind of bug validation is positioned to catch, on top of what the
//! pixel values themselves prove.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use ash::vk;
use ferridian_engine::exec::plan_execution;
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{RgbaImage, TestGpu, create_target, read_back, require_gpu};
use ferridian_vk_rt::{CameraUniforms, OutputTarget, PackExecutor};

const SIZE: u32 = 2;

/// Added to `prev_accum` every frame. Small enough that a run of several
/// frames still stays well inside `[0, 1]` — the `present` pass's swapchain
/// target is UNORM8, so a value that overflowed would clip and silently
/// hide the exact bugs these tests are trying to catch.
const INCREMENT: f32 = 0.0625;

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

/// Reads last frame's `accum` and adds `INCREMENT`. The only input is the
/// history read — nothing else this fixture needs to prove depends on any
/// other binding.
const ACCUMULATE: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D prev_accum;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float4 prev = prev_accum.Sample(input.uv);
    return float4(prev.rgb + float3(0.0625, 0.0625, 0.0625), 1.0);
}
"#;

/// Plain passthrough onto the swapchain, so the test can read back this
/// frame's `accum` value without ever touching the executor's own (private)
/// history images.
const PRESENT: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D accum;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    return accum.Sample(input.uv);
}
"#;

const MANIFEST: &str = "[pack]\nname = \"history-fixture\"\nversion = \"0.1.0\"\n\n\
     [[pass]]\nname = \"accumulate\"\nkind = \"graphics\"\n\
     shader = \"shaders/accumulate.slang\"\n\
     inputs = [\"prev_accum\"]\noutputs = [\"accum\"]\nhistory = [\"accum\"]\n\n\
     [[pass]]\nname = \"present\"\nkind = \"graphics\"\nshader = \"shaders/present.slang\"\n\
     inputs = [\"accum\"]\noutputs = [\"swapchain\"]\n";

/// Write the fixture pack's source under a unique temp path (`tag` keeps
/// concurrent test runs from colliding).
fn write_fixture_pack(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferridian-history-src-{tag}-{}",
        std::process::id()
    ));
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture pack dir");
    fs::write(dir.join("pack.toml"), MANIFEST).expect("write manifest");
    fs::write(shaders.join("fullscreen.slang"), FULLSCREEN).expect("write fullscreen stage");
    fs::write(shaders.join("accumulate.slang"), ACCUMULATE).expect("write accumulate shader");
    fs::write(shaders.join("present.slang"), PRESENT).expect("write present shader");
    dir
}

/// The red channel of `pixels[0]` as a `[0, 255]` value — every pixel is
/// identical (the shader is spatially uniform), so the first is enough.
fn red(image: &RgbaImage) -> u8 {
    image.pixels[0]
}

#[test]
fn history_accumulates_over_multiple_frames() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = write_fixture_pack("accumulate");
    let artifact = compile_pack(&src, &compiler).expect("history fixture pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-history-out-accumulate-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("history pack wires");
    assert!(
        plan.intermediates
            .iter()
            .any(|resource| resource.history && resource.resource.0 == "accum"),
        "the plan must flag `accum` as a history resource"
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
        &BTreeMap::new(),
        &BTreeMap::new(),
        &CameraUniforms::placeholder(),
        &output,
    )
    .expect("history plan instantiates on the device");

    // Frame one: `prev_accum` reads the zero-cleared sentinel (nothing has
    // written it yet), so the output is exactly one `INCREMENT` — the
    // first-frame contract `HistoryBuffer`'s doc comment describes.
    executor
        .execute(&ctx)
        .expect("history pack executes frame 1");
    let frame1 = read_back(runtime, target.image, SIZE, SIZE);
    let predicted1 = (INCREMENT * 255.0).round() as i16;
    assert!(
        (red(&frame1) as i16 - predicted1).abs() <= 1,
        "frame 1 (reading the zero-cleared sentinel) should be ~{predicted1}, got {}",
        red(&frame1)
    );

    // Run to a larger frame count and check the final value: N * INCREMENT.
    // A history read that quietly aliased the same physical image it just
    // wrote (no real ping-pong) or a `history_current` that never flips
    // would each plateau after frame 1 instead of continuing to grow.
    const MORE_FRAMES: u32 = 7;
    for _ in 0..MORE_FRAMES {
        executor.execute(&ctx).expect("history pack executes");
    }
    let total_frames = 1 + MORE_FRAMES;
    let final_frame = read_back(runtime, target.image, SIZE, SIZE);
    let predicted_final = (total_frames as f32 * INCREMENT * 255.0).round().min(255.0) as i16;
    assert!(
        (red(&final_frame) as i16 - predicted_final).abs() <= 1,
        "after {total_frames} frames expected ~{predicted_final}, got {}",
        red(&final_frame)
    );

    // SAFETY: execute() and read_back both fence-wait their own
    // submissions — nothing references these objects any more.
    unsafe { executor.destroy(gpu.device()) };
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}

#[test]
fn history_ping_pong_buffers_are_genuinely_distinct() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = write_fixture_pack("flip");
    let artifact = compile_pack(&src, &compiler).expect("history fixture pack compiles");
    let out =
        std::env::temp_dir().join(format!("ferridian-history-out-flip-{}", std::process::id()));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("history pack wires");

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
    .expect("history plan instantiates on the device");

    // Read back after *every* frame, not just the last: this is the part
    // that actually distinguishes "ping-pong flips correctly" from "reads
    // and writes alias the same buffer" or "the flip runs backwards" — both
    // of those wrong shapes would fail to produce a *strictly linear*
    // per-frame sequence, even if (as with a stuck buffer) some later frame
    // happened to coincidentally match the right total.
    const FRAMES: u32 = 4;
    let mut values = Vec::with_capacity(FRAMES as usize);
    for _ in 0..FRAMES {
        executor.execute(&ctx).expect("history pack executes");
        let frame = read_back(runtime, target.image, SIZE, SIZE);
        values.push(red(&frame));
    }

    for (index, &value) in values.iter().enumerate() {
        let frame_number = index as u32 + 1;
        let predicted = (frame_number as f32 * INCREMENT * 255.0).round().min(255.0) as i16;
        assert!(
            (value as i16 - predicted).abs() <= 1,
            "frame {frame_number}: expected ~{predicted} ({frame_number} * INCREMENT), got \
             {value} (full sequence so far: {values:?})"
        );
    }
    // Strictly increasing, one step at a time: a broken flip (e.g. always
    // reading buffer parity 0, or never advancing `history_current`) would
    // instead repeat the same value forever after frame 1.
    for window in values.windows(2) {
        assert!(
            window[1] > window[0],
            "each frame must add exactly one more INCREMENT over the last: {values:?}"
        );
    }

    // SAFETY: as in the accumulation test above.
    unsafe { executor.destroy(gpu.device()) };
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}
