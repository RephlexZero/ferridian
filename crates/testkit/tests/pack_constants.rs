//! Pack-declared push-constant settings end to end.
//!
//! The fixture pack's one pass multiplies `game_color` by a declared `gain`
//! constant. Compiling the *same* shader against two manifests that differ
//! only in `gain`'s default and rendering both must scale the output by
//! exactly that ratio — following `pack_filters.rs`'s pattern of asserting
//! two channels *diverge* by a predicted amount, this fails just as hard if
//! `gain` silently defaulted to `0.0` (output would be black either way) as
//! it would if the constant never reached the shader at all (both runs would
//! render the *unscaled* input instead of scaling by their own default).
//!
//! Also proves the two rejections that need a real compiled artifact to
//! exercise (a shader's reflected push-constant type genuinely disagreeing
//! with the manifest, and a shader push-constant member the manifest never
//! declares) — the wiring logic itself is unit-tested against synthetic
//! SPIR-V in `ferridian_engine::exec`'s own test module, but this proves the
//! whole pipeline (manifest -> `slangc` -> reflection -> wiring) rejects a
//! real pack the same way. Manifest-only rejections that need no shader at
//! all (duplicate constant name, an out-of-range default) are already
//! exhaustively unit-tested in `ferridian_pack_format` against
//! `PackManifest::validate` directly — nothing here would add coverage
//! beyond re-running the same assertions through a slower path, so they're
//! not repeated in this GPU-gated file.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use ash::vk;
use ferridian_engine::exec::{ConstantType, WireError, plan_execution};
use ferridian_engine::pack::load_pack;
use ferridian_pack_compiler::{SlangCompiler, compile_pack, write_artifact};
use ferridian_testkit::{
    RgbaImage, TestGpu, create_target, read_back, require_gpu, upload_texture,
};
use ferridian_vk_rt::{CameraUniforms, OutputTarget, PackExecutor};

const SIZE: u32 = 2;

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

/// Scales `game_color` by a declared push-constant `gain` — the pack's
/// entire output is a direct function of that one constant.
const SCALE: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;

struct Settings
{
    float gain;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float4 color = game_color.Sample(input.uv);
    return float4(color.rgb * settings.gain, color.a);
}
"#;

/// A push-constant struct with an `int` member — used by the type-mismatch
/// rejection test, which declares `gain` as `f32` in the manifest.
const SCALE_WITH_INT_GAIN: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;

struct Settings
{
    int gain;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float4 color = game_color.Sample(input.uv);
    return float4(color.rgb * float(settings.gain), color.a);
}
"#;

/// A push-constant struct whose member is named `unknown_knob` — the
/// unknown-constant rejection test, against a manifest that never declares
/// that name.
const SCALE_WITH_UNKNOWN_MEMBER: &str = r#"
#include "fullscreen.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;

struct Settings
{
    float unknown_knob;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float4 color = game_color.Sample(input.uv);
    return float4(color.rgb * settings.unknown_knob, color.a);
}
"#;

fn manifest_text(constant_decl: &str) -> String {
    format!(
        "[pack]\nname = \"constants-fixture\"\nversion = \"0.1.0\"\n\n\
         {constant_decl}\n\
         [[pass]]\nname = \"scale\"\nkind = \"graphics\"\nshader = \"shaders/scale.slang\"\n\
         inputs = [\"game_color\"]\noutputs = [\"swapchain\"]\n"
    )
}

/// Write a fixture pack directory under a unique temp path (`tag` keeps
/// concurrent test runs from colliding).
fn write_fixture_pack(tag: &str, manifest: &str, shader: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferridian-constants-src-{tag}-{}",
        std::process::id()
    ));
    let shaders = dir.join("shaders");
    fs::create_dir_all(&shaders).expect("create fixture pack dir");
    fs::write(dir.join("pack.toml"), manifest).expect("write manifest");
    fs::write(shaders.join("fullscreen.slang"), FULLSCREEN).expect("write fullscreen stage");
    fs::write(shaders.join("scale.slang"), shader).expect("write scale shader");
    dir
}

/// Flat `(v, v, v, 255)` image — spatially uniform, so the pack's output is
/// purely a function of `gain`, nothing about sampling position.
fn flat(v: u8) -> RgbaImage {
    let mut image = RgbaImage::new(SIZE, SIZE);
    for pixel in image.pixels.chunks_exact_mut(4) {
        pixel.copy_from_slice(&[v, v, v, 255]);
    }
    image
}

/// Compile, load, and render the fixture pack whose manifest declares `gain`
/// with the given default, against a flat `input` texture. Returns the
/// rendered frame; tears down every GPU/filesystem resource itself.
fn render_with_gain(tag: &str, gain: f64, input: u8) -> RgbaImage {
    render_with_gain_then_override(tag, gain, input, None).0
}

/// [`render_with_gain`], then — when `live` is given — the options menu's
/// live path on the *same* executor: `ExecutionPlan::set_constant` with the
/// override encoded (and clamped) by the manifest's own declaration, then
/// `PackExecutor::refresh_push_constants`, and a second render. Nothing is
/// re-wired, recompiled or re-instantiated in between.
fn render_with_gain_then_override(
    tag: &str,
    gain: f64,
    input: u8,
    live: Option<f64>,
) -> (RgbaImage, Option<RgbaImage>) {
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    let manifest = manifest_text(&format!(
        "[[constant]]\nname = \"gain\"\ntype = \"f32\"\ndefault = {gain}\nmin = 0.0\nmax = 4.0\n"
    ));
    let src = write_fixture_pack(tag, &manifest, SCALE);
    let artifact = compile_pack(&src, &compiler).expect("constants fixture pack compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-constants-out-{tag}-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");

    let pack = load_pack(&out, 1).expect("artifact loads");
    let mut plan = plan_execution(&pack).expect("constants pack wires");
    let pc = plan.passes[0]
        .push_constants
        .as_ref()
        .expect("the pass's push-constant block wired");
    assert_eq!(
        pc.bytes,
        (gain as f32).to_le_bytes(),
        "the plan's baked push-constant bytes must be this manifest's default, \
         not some other value or all zero"
    );

    let mut gpu = TestGpu::new();
    let runtime = gpu.runtime();
    let mut game_color = upload_texture(runtime, &flat(input));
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
    .expect("constants plan instantiates on the device");
    executor.execute(&ctx).expect("constants pack executes");
    let frame = read_back(runtime, target.image, SIZE, SIZE);
    let overridden = live.map(|value| {
        let decl = &pack.manifest.constants[0];
        assert!(
            plan.set_constant(&decl.name, &decl.encode_override(&[value])),
            "the pass reads `gain`, so the override must land somewhere"
        );
        executor.refresh_push_constants(&plan);
        executor
            .execute(&ctx)
            .expect("constants pack executes again");
        read_back(runtime, target.image, SIZE, SIZE)
    });

    // SAFETY: execute() and read_back both fence-wait their own submissions —
    // nothing references these objects any more.
    unsafe { executor.destroy(gpu.device()) };
    game_color.destroy(gpu.device());
    target.destroy(gpu.device());
    gpu.assert_no_validation_errors();

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
    (frame, overridden)
}

#[test]
fn a_declared_constants_default_reaches_the_shader_and_scales_the_output() {
    require_gpu!();
    const INPUT: u8 = 160;
    let low = render_with_gain("low", 0.5, INPUT);
    let high = render_with_gain("high", 1.5, INPUT);

    // `color.rgb` after UNORM8 sampling is INPUT/255; the shader scales it by
    // `gain` and the fixed-function pipeline re-quantizes to UNORM8 on
    // write. Predicted, not just "different": low ≈ INPUT * 0.5, high ≈
    // INPUT * 1.5 — a constant that silently defaulted to 0.0 would render
    // black in both runs (equal, and wrong), and one that never reached the
    // shader at all would render both runs as the unscaled input (equal to
    // each other and to INPUT, not to either predicted value).
    let predicted_low = (INPUT as f32 * 0.5).round() as i16;
    let predicted_high = (INPUT as f32 * 1.5).round().min(255.0) as i16;
    assert_ne!(
        low.pixels[0], high.pixels[0],
        "two different manifest defaults must render two different outputs"
    );
    for (image, predicted) in [(&low, predicted_low), (&high, predicted_high)] {
        for channel in 0..3 {
            let value = image.pixels[channel] as i16;
            assert!(
                (value - predicted).abs() <= 1,
                "channel {channel}: expected ~{predicted}, got {value}"
            );
        }
        assert_eq!(image.pixels[3], 255, "alpha is untouched by gain");
    }
}

/// The in-game options menu's live path: a constant changed at runtime
/// reaches the shader on the next frame of the same executor, and an
/// override past the declared `max` is clamped to it rather than trusted.
#[test]
fn a_live_constant_override_reaches_the_shader_without_a_rebuild_and_is_clamped() {
    require_gpu!();
    const INPUT: u8 = 100;
    let (before, after) = render_with_gain_then_override("live", 0.5, INPUT, Some(2.0));
    let after = after.expect("rendered twice");
    let (_, clamped) = render_with_gain_then_override("clamp", 0.5, INPUT, Some(9.0));
    let clamped = clamped.expect("rendered twice");
    for (image, predicted) in [
        (&before, (INPUT as f32 * 0.5).round() as i16),
        (&after, (INPUT as f32 * 2.0).round() as i16),
        // max = 4.0: 100 * 4 saturates; 100 * 9 would too, so also check
        // the clamp at the plan level below.
        (&clamped, 255),
    ] {
        let value = image.pixels[0] as i16;
        assert!(
            (value - predicted).abs() <= 1,
            "expected ~{predicted}, got {value}"
        );
    }
    let decl = ferridian_pack_format_decl();
    assert_eq!(decl.encode_override(&[9.0]), 4.0f32.to_le_bytes());
}

fn ferridian_pack_format_decl() -> ferridian_engine::pack::ConstantDecl {
    let manifest = manifest_text(
        "[[constant]]\nname = \"gain\"\ntype = \"f32\"\ndefault = 0.5\nmin = 0.0\nmax = 4.0\n",
    );
    ferridian_pack_format::PackManifest::from_toml_str(&manifest)
        .expect("fixture manifest parses")
        .constants
        .remove(0)
}

#[test]
fn rejects_a_shaders_push_constant_member_whose_reflected_type_disagrees_with_the_manifest() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    // The manifest declares `gain` as `f32`; the shader's push-constant
    // struct declares it `int`.
    let manifest = manifest_text(
        "[[constant]]\nname = \"gain\"\ntype = \"f32\"\ndefault = 1.0\nmin = 0.0\nmax = 4.0\n",
    );
    let src = write_fixture_pack("type-mismatch", &manifest, SCALE_WITH_INT_GAIN);
    let artifact = compile_pack(&src, &compiler).expect("mistyped fixture still compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-constants-out-type-mismatch-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");
    let pack = load_pack(&out, 1).expect("artifact loads");

    assert_eq!(
        plan_execution(&pack),
        Err(WireError::ConstantTypeMismatch {
            pass: "scale".to_owned(),
            name: "gain".to_owned(),
            declared: ConstantType::F32,
            reflected: ConstantType::I32,
        })
    );

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}

#[test]
fn rejects_a_shaders_push_constant_member_the_manifest_never_declares() {
    require_gpu!();
    let compiler =
        SlangCompiler::from_environment().expect("GPU tests need slangc (FERRIDIAN_SLANGC)");
    // No `[[constant]]` at all — the shader's `unknown_knob` member names
    // nothing the pack declares.
    let manifest = manifest_text("");
    let src = write_fixture_pack("unknown-member", &manifest, SCALE_WITH_UNKNOWN_MEMBER);
    let artifact = compile_pack(&src, &compiler).expect("fixture still compiles");
    let out = std::env::temp_dir().join(format!(
        "ferridian-constants-out-unknown-member-{}",
        std::process::id()
    ));
    write_artifact(&artifact, &out).expect("write artifact");
    let pack = load_pack(&out, 1).expect("artifact loads");

    assert_eq!(
        plan_execution(&pack),
        Err(WireError::UnknownConstant {
            pass: "scale".to_owned(),
            name: "unknown_knob".to_owned(),
        })
    );

    fs::remove_dir_all(&src).ok();
    fs::remove_dir_all(&out).ok();
}
