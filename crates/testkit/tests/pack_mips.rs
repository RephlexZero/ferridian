//! Mip chains end to end: one image with several levels, each level written
//! by its own pass at its own extent, and read back both one level at a
//! time and as a whole chain, under core *and* synchronization validation.
//!
//! The fixture is a four-level pyramid `pyr` over an odd-sized frame. Every
//! level-writing pass stamps each texel with `(level, x, y, depth)`, where
//! `x, y` are the texel's own coordinates in that level and `depth` is one
//! more than the `depth` of the texel it read from the level above (level 0
//! starts at 1). A level that read anything other than exactly texel
//! `(2x, 2y)` of exactly the level above poisons `depth` by adding 100 — so
//! `depth == k + 1` at level `k` is proof that every level in between was
//! written, in order, by the right pass, and read back through the right
//! view.
//!
//! Level 2 is written by a *compute* pass and the rest by graphics passes,
//! so both barrier paths are exercised on one image: a compute dispatch's
//! `GENERAL` transitions must touch its own level and nothing else.
//!
//! The composite draws two atlases of the whole pyramid, laid side by side
//! at the level sizes the views themselves report (`GetDimensions`): the
//! top through the whole-chain view (`pyr_mips`, `SampleLevel(uv, k)`), the
//! bottom through each level's own view. The expected frame is computed on
//! the CPU from Vulkan's level-size rule — `max(1, floor(dim >> k))`, which
//! for this frame differs from rounding up at every level — so an executor
//! that sized a level any other way, wrote the wrong level, or let a chain
//! read clamp to level 0, produces a visibly different frame.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use ash::vk;
use ferridian_engine::exec::{ExecutionPlan, MipView, Scale, plan_execution};
use ferridian_engine::pack::{LoadedPack, load_pack};
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{
    GpuImage, RgbaImage, TestGpu, create_target, read_back, require_gpu, upload_texture,
};
use ferridian_vk_rt::{CameraUniforms, ExecError, OutputTarget, PackExecutor};

/// The frame. Odd on purpose: `scale = "half"` rounds up to a 14x11 level
/// 0, and from there Vulkan's round-down gives 7x5, 3x2, 1x1 — where
/// rounding up would have given 7x6, 4x3, 2x2. Every level but the last is
/// a place a wrong rule shows.
const WIDTH: u32 = 27;
const HEIGHT: u32 = 22;
const LEVELS: u32 = 4;

/// Level sizes by Vulkan's rule, from the half-scaled level 0.
fn level_sizes() -> Vec<(u32, u32)> {
    let base = (WIDTH.div_ceil(2), HEIGHT.div_ceil(2));
    (0..LEVELS)
        .map(|k| ((base.0 >> k).max(1), (base.1 >> k).max(1)))
        .collect()
}

const MANIFEST: &str = r#"
[pack]
name = "mips-fixture"
version = "0.1.0"

[[pass]]
name = "level0"
kind = "graphics"
shader = "shaders/level0.slang"
inputs = ["game_color"]
outputs = ["pyr"]
scale = "half"
mips = { pyr = 4 }

[[pass]]
name = "level1"
kind = "graphics"
shader = "shaders/level1.slang"
inputs = ["pyr"]
outputs = ["pyr_mip1"]

[[pass]]
name = "level2"
kind = "compute"
shader = "shaders/level2.slang"
inputs = ["pyr_mip1"]
outputs = ["pyr_mip2"]

[[pass]]
name = "level3"
kind = "graphics"
shader = "shaders/level3.slang"
inputs = ["pyr_mip2"]
outputs = ["pyr_mip3"]

[[pass]]
name = "composite"
kind = "graphics"
shader = "shaders/composite.slang"
inputs = ["pyr_mips", "pyr", "pyr_mip1", "pyr_mip2", "pyr_mip3"]
outputs = ["swapchain"]
filters = { pyr_mips = "linear" }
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

/// The stamp every level writer applies: `(level, x, y, depth)` from the
/// texel it read at `(2x, 2y)` of the level above.
const STAMP: &str = r#"
float4 stamp(uint level, uint2 texel, float4 parent)
{
    bool exact = parent.r == float(level - 1)
        && parent.g == float(texel.x * 2)
        && parent.b == float(texel.y * 2);
    return float4(float(level), float(texel.x), float(texel.y),
                  parent.a + 1.0 + (exact ? 0.0 : 100.0));
}
"#;

const LEVEL0: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    uint2 texel = uint2(input.position.xy);
    // game_color is opaque white, so this starts the depth count at 1.
    return float4(0.0, float(texel.x), float(texel.y), game_color.Load(int3(0, 0, 0)).a);
}
"#;

fn graphics_level(level: u32, input: &str) -> String {
    format!(
        r#"
#include "fullscreen.slang"
#include "stamp.slang"

[[vk::binding(0, 0)]]
Sampler2D {input};

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{{
    uint2 texel = uint2(input.position.xy);
    return stamp({level}, texel, {input}.Load(int3(texel * 2, 0)));
}}
"#
    )
}

const LEVEL2: &str = r#"
#include "stamp.slang"

[[vk::binding(0, 0)]]
Sampler2D pyr_mip1;
[[vk::binding(1, 0)]]
[format("rgba16f")]
RWTexture2D<float4> pyr_mip2;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 tid: SV_DispatchThreadID)
{
    uint width, height;
    pyr_mip2.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;
    pyr_mip2[tid.xy] = stamp(2, tid.xy, pyr_mip1.Load(int3(tid.xy * 2, 0)));
}
"#;

/// Top half: the whole-chain view. Bottom half: each level's own view.
/// Levels sit left to right at the sizes the views report; everything else
/// is a sentinel carrying the chain's reported level count, except the last
/// column, which probes the chain sampler between levels 0 and 1.
const COMPOSITE: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D pyr_mips;
[[vk::binding(1, 0)]]
Sampler2D pyr;
[[vk::binding(2, 0)]]
Sampler2D pyr_mip1;
[[vk::binding(3, 0)]]
Sampler2D pyr_mip2;
[[vk::binding(4, 0)]]
Sampler2D pyr_mip3;

void level_size(uint k, out uint w, out uint h)
{
    if (k == 0) pyr.GetDimensions(w, h);
    else if (k == 1) pyr_mip1.GetDimensions(w, h);
    else if (k == 2) pyr_mip2.GetDimensions(w, h);
    else pyr_mip3.GetDimensions(w, h);
}

float4 level_load(uint k, int2 texel)
{
    if (k == 0) return pyr.Load(int3(texel, 0));
    if (k == 1) return pyr_mip1.Load(int3(texel, 0));
    if (k == 2) return pyr_mip2.Load(int3(texel, 0));
    return pyr_mip3.Load(int3(texel, 0));
}

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    uint2 p = uint2(input.position.xy);
    uint w0, h0, levels;
    pyr_mips.GetDimensions(0, w0, h0, levels);
    float4 sentinel = float4(250.0, float(levels), 0.0, 250.0) / 255.0;
    bool top = p.y < h0;
    uint ly = top ? p.y : p.y - h0;
    // Every level's size first, with a LOD that is the same in every
    // invocation: llvmpipe answers a size query whose LOD differs across
    // the lanes of one SIMD block with a single lane's answer, which would
    // make this layout wrong at the seams between levels for reasons that
    // have nothing to do with the executor.
    uint widths[4], heights[4];
    for (uint k = 0; k < 4; ++k)
    {
        uint n;
        if (top)
            pyr_mips.GetDimensions(k, widths[k], heights[k], n);
        else
            level_size(k, widths[k], heights[k]);
    }
    uint ox = 0;
    for (uint k = 0; k < min(levels, 4); ++k)
    {
        uint w = widths[k], h = heights[k];
        if (p.x >= ox && p.x < ox + w)
        {
            if (ly >= h)
                return sentinel;
            uint lx = p.x - ox;
            float4 texel = top
                ? pyr_mips.SampleLevel((float2(lx, ly) + 0.5) / float2(w, h), float(k))
                : level_load(k, int2(lx, ly));
            return texel / 255.0;
        }
        ox += w;
    }
    if (p.x == ox + 1)
    {
        // Halfway between levels 0 and 1 at the image's centre: a linear
        // chain sampler blends the two levels' bilinear centre values.
        float4 blend = pyr_mips.SampleLevel(float2(0.5, 0.5), 0.5);
        return float4(blend.r * 100.0, blend.g * 10.0, blend.b * 10.0, 255.0) / 255.0;
    }
    return sentinel;
}
"#;

/// A fixture pack directory, unique per test so tests in this binary can
/// run concurrently.
fn write_fixture_pack(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferridian-mips-{tag}-src-{}", std::process::id()));
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture pack dir");
    fs::write(dir.join("pack.toml"), MANIFEST).expect("write manifest");
    let files = [
        ("fullscreen.slang", FULLSCREEN.to_owned()),
        ("stamp.slang", STAMP.to_owned()),
        ("level0.slang", LEVEL0.to_owned()),
        ("level1.slang", graphics_level(1, "pyr")),
        ("level2.slang", LEVEL2.to_owned()),
        ("level3.slang", graphics_level(3, "pyr_mip2")),
        ("composite.slang", COMPOSITE.to_owned()),
    ];
    for (name, text) in files {
        fs::write(shaders.join(name), text).expect("write fixture shader");
    }
    dir
}

fn compile_fixture(tag: &str) -> (PathBuf, PathBuf, LoadedPack, ExecutionPlan) {
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let src = write_fixture_pack(tag);
    let artifact = compile_pack(&src, &compiler).expect("mips fixture pack compiles");
    let out = std::env::temp_dir().join(format!("ferridian-mips-{tag}-out-{}", std::process::id()));
    write_artifact(&artifact, &out).expect("write artifact");
    let pack = load_pack(&out, 1).expect("artifact loads");
    let plan = plan_execution(&pack).expect("mips fixture pack wires");
    (src, out, pack, plan)
}

fn cleanup(dirs: &[&Path]) {
    for dir in dirs {
        fs::remove_dir_all(dir).ok();
    }
}

fn opaque_white(width: u32, height: u32) -> RgbaImage {
    let mut image = RgbaImage::new(width, height);
    image.pixels.fill(255);
    image
}

const SENTINEL: [u8; 4] = [250, LEVELS as u8, 0, 250];
/// The probe column: `(r*100, g*10, b*10)` of a 50/50 blend between level
/// 0's and level 1's bilinear centre values. Level 0 is 14x11: its centre
/// falls between texels 6 and 7 horizontally (g = 6.5) and on texel 5
/// vertically (b = 5); level 1 is 7x5: centre on texel (3, 2). So r = 0.5,
/// g = 4.75, b = 3.5. A sampler whose mipmap mode is NEAREST would return
/// level 0 alone (0, 65, 50), as would one clamping the LOD to 0.
const PROBE: [f32; 4] = [50.0, 47.5, 35.0, 255.0];

/// The frame the composite should produce, from the level sizes alone.
fn expected_pixel(x: u32, y: u32) -> Expected {
    let sizes = level_sizes();
    let h0 = sizes[0].1;
    let ly = if y < h0 { y } else { y - h0 };
    let mut ox = 0;
    for (k, &(w, h)) in sizes.iter().enumerate() {
        if x >= ox && x < ox + w {
            if ly >= h {
                return Expected::Exact(SENTINEL);
            }
            return Expected::Exact([k as u8, (x - ox) as u8, ly as u8, k as u8 + 1]);
        }
        ox += w;
    }
    if x == ox + 1 {
        Expected::Near(PROBE)
    } else {
        Expected::Exact(SENTINEL)
    }
}

enum Expected {
    Exact([u8; 4]),
    Near([f32; 4]),
}

fn run_fixture(gpu: &mut TestGpu, pack: &LoadedPack, plan: &ExecutionPlan) -> RgbaImage {
    let runtime = gpu.runtime();
    let mut game_color: GpuImage = upload_texture(runtime, &opaque_white(WIDTH, HEIGHT));
    let mut target = create_target(
        runtime,
        WIDTH,
        HEIGHT,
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
        plan,
        &pack.modules,
        vk::Extent2D {
            width: WIDTH,
            height: HEIGHT,
        },
        &external_inputs,
        &BTreeMap::new(),
        &CameraUniforms::placeholder(),
        &output,
    )
    .expect("mips plan instantiates on the device");
    // The declaration reached image creation: one image, four levels, its
    // level 0 at the half-scaled extent.
    assert_eq!(executor.intermediate_mip_levels("pyr"), Some(LEVELS));
    assert_eq!(
        executor
            .intermediate_image_info("pyr")
            .map(|(extent, _)| extent),
        Some(vk::Extent2D {
            width: level_sizes()[0].0,
            height: level_sizes()[0].1,
        })
    );
    // No level got an image of its own.
    assert_eq!(executor.intermediate_mip_levels("pyr_mip1"), None);
    // Two frames: the second replays every level's barriers over an image
    // whose levels all already hold last frame's values, which is where a
    // transition naming the wrong level (or none) would first bite.
    executor
        .execute(&ctx)
        .expect("mips pack executes (frame 1)");
    executor
        .execute(&ctx)
        .expect("mips pack executes (frame 2)");
    let frame = read_back(runtime, target.image, WIDTH, HEIGHT);
    // SAFETY: execute() and read_back() fence-wait their own submissions.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    target.destroy(gpu.device());
    frame
}

#[test]
fn a_mip_chain_is_written_level_by_level_and_read_per_level_and_whole() {
    require_gpu!();
    let (src, out, pack, plan) = compile_fixture("chain");

    // The plan: one intermediate, carrying the level count; every level
    // writer targets it at its own level, with the chain's scale.
    assert_eq!(plan.intermediates.len(), 1);
    assert_eq!(plan.intermediates[0].resource.0, "pyr");
    assert_eq!(plan.intermediates[0].mip_levels, LEVELS);
    assert_eq!(
        plan.passes
            .iter()
            .map(|pass| (pass.name.as_str(), pass.output_mip_level, pass.scale))
            .collect::<Vec<_>>(),
        [
            ("level0", 0, Scale::Half),
            ("level1", 1, Scale::Half),
            ("level2", 2, Scale::Half),
            ("level3", 3, Scale::Half),
            ("composite", 0, Scale::Full),
        ]
    );
    assert_eq!(
        plan.passes[4]
            .bindings
            .iter()
            .map(|binding| (binding.resource.0.as_str(), binding.mip))
            .collect::<Vec<_>>(),
        [
            ("pyr", MipView::Chain),
            ("pyr", MipView::Level(0)),
            ("pyr", MipView::Level(1)),
            ("pyr", MipView::Level(2)),
            ("pyr", MipView::Level(3)),
        ]
    );

    let mut gpu = TestGpu::with_sync_validation();
    let frame = run_fixture(&mut gpu, &pack, &plan);

    let mut mismatches = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let offset = ((y * WIDTH + x) * 4) as usize;
            let got: [u8; 4] = frame.pixels[offset..offset + 4].try_into().unwrap();
            let ok = match expected_pixel(x, y) {
                Expected::Exact(want) => got == want,
                Expected::Near(want) => got
                    .iter()
                    .zip(want)
                    .all(|(&g, w)| (f32::from(g) - w).abs() <= 2.0),
            };
            if !ok {
                let want = match expected_pixel(x, y) {
                    Expected::Exact(want) => format!("{want:?}"),
                    Expected::Near(want) => format!("~{want:?}"),
                };
                mismatches.push(format!("({x},{y}): got {got:?}, want {want}"));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} of {} pixels differ from the pyramid Vulkan's level-size rule predicts \
         (first 20):\n{}",
        mismatches.len(),
        WIDTH * HEIGHT,
        mismatches[..mismatches.len().min(20)].join("\n")
    );
    gpu.assert_no_validation_errors();
    cleanup(&[&src, &out]);
}

/// A chain deeper than its level 0 can hold is caught before
/// `vkCreateImage` would reject it: at a 6x6 frame the half-scaled level 0
/// is 3x3, which has only two levels.
#[test]
fn a_chain_too_deep_for_the_frame_is_an_error_not_a_device_fault() {
    require_gpu!();
    let (src, out, pack, plan) = compile_fixture("deep");
    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &opaque_white(6, 6));
    let mut target = create_target(
        runtime,
        6,
        6,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let ctx = runtime.exec_context();
    let result = PackExecutor::new(
        &ctx,
        &plan,
        &pack.modules,
        vk::Extent2D {
            width: 6,
            height: 6,
        },
        &BTreeMap::from([("game_color".to_owned(), game_color.view)]),
        &BTreeMap::new(),
        &CameraUniforms::placeholder(),
        &OutputTarget {
            view: target.view,
            format: vk::Format::R8G8B8A8_UNORM,
            final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        },
    );
    match result {
        Err(ExecError::MipChainTooDeep {
            resource,
            levels,
            extent,
            max,
            needed,
        }) => {
            assert_eq!(resource, "pyr");
            assert_eq!(levels, LEVELS);
            assert_eq!((extent.width, extent.height), (3, 3));
            assert_eq!(max, 2);
            assert_eq!(needed, 8);
        }
        Err(other) => panic!("expected MipChainTooDeep, got {other}"),
        Ok(mut executor) => {
            // SAFETY: nothing was submitted.
            unsafe { executor.destroy(gpu.device()) };
            panic!("a 4-level chain over a 3x3 level 0 must not instantiate");
        }
    }
    game_color.destroy(gpu.device());
    target.destroy(gpu.device());
    // The executor tore down what it had built, and never asked the device
    // for an image it would have refused.
    gpu.assert_no_validation_errors();
    cleanup(&[&src, &out]);
}
