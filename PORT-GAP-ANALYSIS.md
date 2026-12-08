# Port gap analysis: what porting an Iris/OptiFine pack to Ferridian actually costs

**Author:** engineering log, produced 2026-09-20. Scope: mechanics and cost of
porting a real third-party shader pack, not the licence survey (that's
`PORT-CANDIDATES.md`, a sibling doc) and not the engine's own capability
inventory (that's `docs/src/internals/pack-capabilities.md`). There will be
overlap between the three; this document's job is specifically "what does the
*work* look like, in hours, and where does it stop being possible at all."

Grounded in: `crates/pack-format/src/lib.rs`, `crates/pack-format/src/reflection.rs`,
`crates/engine/src/exec.rs`, `crates/engine/src/pack.rs`, `crates/vk-rt/src/exec.rs`,
`crates/vk-rt/src/compositor.rs`, `crates/vk-rt/src/tap.rs`, `crates/contract/src/lib.rs`,
`crates/pack-compiler/src/{lib,slang}.rs`, `packs/reference/`, `tools/packc/src/main.rs`,
and `docs/src/pack-authors/pack-format.md`, all read in full for this analysis. For the
Iris/OptiFine side I relied on the public Iris documentation (`shaders.properties`,
cited inline) and the OptiFine shader spec (`optifine/OptiFineDoc/doc/shaders.txt`),
never on memory of pack internals. `slangc` claims below were verified on this host,
not assumed — see §2.

Where I'm inferring rather than reading a fact off the code or a cited doc, I say so.

---

## 0. The one fact everything else follows from

Ferridian's layer does not touch the game's draw calls. It watches for one
classified render pass to *end* (`composite_trigger`, the world-final pass —
README: "translucent is not the last world content... acceptable, documented
on `composite_trigger`"), copies that pass's **finished, fully-lit** colour
attachment and its depth attachment into two tap images
(`crates/vk-rt/src/compositor.rs:77-83`, `source_for` matches only
`"game_color"` → `frame.color` and `"game_depth"` → `frame.depth`), and then
runs the pack as a stack of fullscreen triangles/compute dispatches over
those two images plus whatever intermediates the pack itself writes. That's
the entire input surface. `ferridian_pack_format::BUILTIN_RESOURCES` is
`["game_color", "game_depth", "swapchain"]` — three names, forever, until
someone adds a fourth builtin and a new tap.

Iris/OptiFine's model is the opposite: the pack's own vertex/fragment shaders
*are* the geometry pass. `gbuffers_terrain` runs once per terrain draw call,
with vertex attributes, per-block texture atlases, and the full uniform set,
and writes to a programmable set of G-buffer targets (`colortex0`..`colortex15`)
that later composite/deferred stages read back. The "deferred" part of
"deferred shading" is a pack-authored G-buffer, not a fixed one — Iris packs
routinely put albedo in colortex0, view-space normal in colortex1, material
ID + roughness in colortex2, lightmap coordinates in colortex3, and so on, all
populated per-draw-call.

Ferridian intercepts *after* that entire pipeline has already run and been
flattened into one shaded RGBA8 (or whatever format the game's swapchain
target is) image. There is no albedo-only buffer, no normal buffer, no
lightmap, no material ID, no per-block or per-entity identity — vanilla
Minecraft already baked lighting, texturing and blending into
`game_color` before Ferridian ever sees it. `packs/reference/shaders/deferred.slang`
is honest about this in its own header comment: normals are reconstructed
from **screen-space depth derivatives** ("exactly what a screen-space pass
can know without material taps... A true material G-buffer arrives with the
layer's render-target taps") — a stated *aspiration*, not a shipped
capability. As of this analysis there is no render-target-tap work in flight
beyond the two builtins above.

This is the load-bearing fact for the rest of the document: **anything an
Iris pack does inside a `gbuffers_*` or `shadow` program is, today, not
"harder to port" — it has no destination in Ferridian's model at all.**
Sections 1 and 5 work out exactly how much of a real pack that excludes and
what it would take to change.

---

## 1. Translation map

### `gbuffers_*` programs — no destination today

Iris's gbuffers programs (full list, [Iris docs — gbuffers reference](https://shaders.properties/current/reference/programs/gbuffers/)):
`gbuffers_basic`, `gbuffers_line`, `gbuffers_textured`, `gbuffers_textured_lit`,
`gbuffers_skybasic`, `gbuffers_skytextured`, `gbuffers_clouds`, `gbuffers_terrain`,
`gbuffers_damagedblock`, `gbuffers_block`, `gbuffers_beaconbeam`, `gbuffers_entities`,
`gbuffers_armor_glint`, `gbuffers_spidereyes`, `gbuffers_hand`, `gbuffers_weather`,
`gbuffers_water`, `gbuffers_hand_water`, plus Iris-exclusive splits
(`gbuffers_particles[_translucent]`, `gbuffers_block_translucent`,
`gbuffers_entities_translucent`, `gbuffers_terrain_{solid,cutout}`,
`gbuffers_lightning`) — each one a real vertex+fragment program that replaces
Minecraft's own shader for that geometry class and writes to a pack-chosen
G-buffer layout.

Ferridian's `crates/engine::exec::plan_with_reflections` (the wiring rules)
has no concept of "replace the shader for this geometry class." A pass either
samples `game_color`/`game_depth`/a pack-owned intermediate, or it doesn't
exist. Porting a `gbuffers_terrain` program means: throw away its vertex
shader and per-block logic entirely, and — if the composite chain
downstream of it actually needs what it produced (normals, material ID,
roughness, lightmap) — reconstruct an approximation from `game_depth`
derivatives and whatever gets bolted onto `game_color`, the same lossy
technique `packs/reference/shaders/deferred.slang` already uses. There is no
"contract work" tier here the way there is for uniforms (§1.5) — this isn't
a missing field, it's a missing seam. `crates/vk-layer`'s own design
principle (README/`overhaul.md` §3.1: "the layer cdylib stays boring... a
stable, Khronos-versioned ABI") is explicitly *not* a per-draw-call
interception strategy — Iris achieves gbuffers replacement by being a
Sodium/vanilla-renderer mixin mod with source-level access to every draw
call, which is the exact category of fragility (rebuilds needed on every
Minecraft renderer refactor) Ferridian's whole architecture bet is designed
to avoid. Closing this gap for real — matching arbitrary shaders to
arbitrary geometry classes — is not an incremental feature; it's close to a
second interception strategy layered on top of the first.

### `shadow` / `shadowcomp` — same wall, for the same reason

`shadow` is a gbuffers-style program: it re-rasterizes the visible geometry
from the light's point of view into a depth (+ optionally colour, for
coloured/translucent shadows) buffer, at a resolution the pack controls
(`shadowMapResolution`). `shadowcomp` programs are composite-style
post-processing passes that run over that shadow map (up to 99 of them,
[Iris docs — programs overview](https://shaders.properties/current/reference/programs/overview/)).

Ferridian has no shadow map, because producing one requires the same
per-draw-call geometry re-render `gbuffers_*` needs — the game's meshes have
to be drawn a second time, from a different projection, which is precisely
what the tap-only interception model cannot do (it only ever sees the
*result* of the one classified pass it hooks). `packs/reference`'s pass
named `"shadows"` (`packs/reference/shaders/shadows.slang`) is **not** an
Iris-style shadow map — it's a screen-space contact-shadow raymarch over
`game_depth`, the kind of effect an Iris pack would put in a `composite`
program, not its `shadow` program. The naming collision is worth flagging
explicitly because it's easy to misread the reference pack as proof this
gap is closed; it isn't. A real cascaded shadow map (which is what
`shadowLightPosition`-driven packs like Photon actually rely on for
directional light visibility, not screen-space proxies) has no path in the
current architecture.

### `composite*` / `deferred*` chains — the strongest fit, with real caveats

This is where the two models actually line up. Both are "N numbered
fullscreen (or compute, Iris-exclusive-`setup`/Ferridian-native) passes over
buffers," and Ferridian's `[[pass]]` array with `inputs`/`outputs` by name is
a reasonable expression of the same DAG `shaders.properties`'s
[ordering rules](https://shaders.properties/current/reference/shadersproperties/ordering/)
describe (`deferred1..99` run between opaque and translucent gbuffers,
`composite1..99` and `final` run after). Concretely, `packs/reference`'s
`shadows → deferred → volumetric → composite` chain (`packs/reference/pack.toml`)
is structurally exactly this shape — it's a deferred+composite chain missing
only the gbuffers stage before it.

The caveats that make "the chains map" not mean "the port is easy":

- **No `colortexN` free-for-all.** Iris composite/deferred programs get
  ambient access to *every* declared buffer (`colortex0`..`colortex15`,
  `depthtex0`..`depthtex2`, `shadowtex0`/`shadowtex1`, `shadowcolor0`/`1`) —
  a pack samples whatever it needs without declaring dependencies. Ferridian
  requires every `input`/`output` to be a named, single-writer resource
  declared in the manifest (`ManifestError::UnknownInput`,
  `WireError::UnboundInput` — `crates/pack-format/src/lib.rs:105`,
  `crates/engine/src/exec.rs:121`), and the shader's actual bindings must
  match the declared inputs exactly, both directions
  (`crates/engine/src/exec.rs:398-420`). This is *better* engineering (the
  README's whole thesis), but it means every implicit "oh, this composite
  pass also happens to peek at colortex4 from three passes back" dependency
  in the source pack has to be found and made explicit — you cannot
  mechanically transliterate the shader text without also reverse-engineering
  its real data-flow graph from usage, because Iris's own manifest doesn't
  make you declare it either.
- **No history / previous-frame buffers.** Iris exposes the *previous
  frame's* `colortexN` alongside the current one specifically for temporal
  techniques (TAA, temporal upscaling, temporal AO/reflections) — this is a
  named, load-bearing feature of the format, not a side effect. Ferridian's
  `ExecutionPlan`/`PassPlan` (`crates/engine/src/exec.rs:154-184`) has no
  notion of "last frame's version of this resource" at all; every
  intermediate is fresh-allocated per compositor build and every pass reads
  only what was written earlier in the *same* frame's schedule
  (`crates/vk-rt/src/exec.rs` records writers-before-readers within one
  `record_over` call). Photon's own advertised feature set
  (`overhaul.md` §6: "TAA/temporal upscaling... temporal upscaling already
  a feature") depends entirely on this primitive. It does not exist. This is
  arguably the second-hardest gap in the whole document, after gbuffers/shadow.
- **No per-resource format or render-scale control.** Every intermediate
  Ferridian's executor creates is hardcoded to one format,
  `vk::Format::R16G16B16A16_SFLOAT` (`crates/vk-rt/src/exec.rs:36`), at the
  frame's native extent (`crates/vk-rt/src/exec.rs`'s `PackExecutor` carries
  one `extent` for everything). Iris exposes per-buffer format
  (`colortex1Format = RGBA16F`) and per-buffer/per-program render scale
  (`size.buffer colortex1 = 0.5 0.5`, `scale.composite2 = 0.25`) — used
  constantly to run volumetrics or SSR at reduced resolution for
  performance. Porting anything performance-conscious (which, per
  `overhaul.md`, is exactly what makes Photon attractive) means either
  accepting full-res-everywhere costs the source pack deliberately avoided,
  or adding this to the manifest/executor first.
- **No configurable blend state.** `crates/vk-rt/src/exec.rs:857-863`
  hardcodes every colour attachment to `color_write_mask(RGBA)` with no
  blend enabled — opaque overwrite, always. Iris's `blend.<program> = srcFactor
  dstFactor [srcFactorAlpha dstFactorAlpha]` directive
  ([rendering reference](https://shaders.properties/current/reference/shadersproperties/rendering/))
  is routine for compositing translucent effects (fog inscatter-over-scene,
  bloom accumulation) additively rather than by sampling-and-adding in the
  shader (which is what `packs/reference/shaders/composite.slang` does
  instead — workable, but it's a workaround the source pack may not have
  been written to need).

### `final` — a clean, direct fit

Exactly one Iris `final` program, no suffixes, renders straight to the
screen. Exactly one Ferridian pass writes `swapchain`, and the wiring rules
enforce it's the *only* thing that pass writes
(`WireError::SwapchainWithOtherOutputs`, `crates/engine/src/exec.rs:74`) and
that nothing else reads it (`WireError::SwapchainRead`). This is a 1:1
concept match — the only Iris/Ferridian program pair that is.

### `shaders.properties` — mostly unmet surface

| `shaders.properties` feature | Ferridian today |
|---|---|
| Program enable/disable (`program.enabled`, conditional compilation via `#ifdef`) | No concept of disabling a pass at runtime or build-time variant selection. A pack is one fixed graph. |
| Buffer format (`colortex1Format`) | Hardcoded `R16G16B16A16_SFLOAT` for every intermediate (`crates/vk-rt/src/exec.rs:36`). Not declarable. |
| Render scale (`size.buffer`, `scale.compositeN`) | Not present — one extent for the whole executor. |
| Blend mode per program (`blend.<program>`) | Hardcoded opaque, no blend (`crates/vk-rt/src/exec.rs:857-863`). |
| Program ordering / `shadowcomp`/`prepare`/`begin` stages | Only one linear graph, derived from the manifest's own dependency edges (`crates/engine/src/pack.rs::graph_from_manifest`) — no distinct pipeline stages, and no `shadow`-adjacent stages at all (§1, above). |
| Custom textures/LUTs (`texture.*`, `customTexture.*`) — see next subsection | Not present. |
| `#define`-driven settings screen — see below | Not present. |

### The standard uniform set

Grounded against [Iris's uniform reference](https://github.com/IrisShaders/ShaderDoc/blob/master/uniforms.md)
and `crates/contract/src/lib.rs`'s `CameraUniforms`.

**Supplied today** (`CameraUniforms::STD140_FIELDS`, `crates/contract/src/lib.rs:115-122`,
six f32 scalars): a unit `sun_direction` (view-space, per the struct comment —
currently a placeholder constant everywhere except the one real-game session
described in the README, which polls the 26.2 "environment-attribute probe"),
`time_seconds`, `near_plane`, `far_plane`. That's the entirety of the wire
format. It maps loosely onto `sunPosition`/`shadowLightPosition` (direction
only — Iris's `shadowLightPosition` is a *position* vector of fixed length
100, not a unit direction, and doesn't distinguish sun-vs-moon, which real
packs branch on), `frameTimeCounter`, and `near`/`far`.

**Could be added with contract work** (inferred: mechanically similar to what
already exists, no new interception seam needed — either pure math from data
the layer already has, or the same "shim polls a game-side getter, publishes
over the generated `NativeBridge`" pattern `CameraPublisher` already
established for sun/time/clip-planes):
- `viewWidth`/`viewHeight`/`aspectRatio` — the layer already knows
  `frame.extent` (`crates/vk-rt/src/tap.rs::ResolvedFrame`) for every
  composited frame; this needs zero shim work, just a field on the wire.
- `cameraPosition`/`previousCameraPosition`, `worldTime`, `worldDay`,
  `moonPhase`, `rainStrength`/`wetness`, `eyeBrightness`/`isEyeInWater` — all
  per-frame, per-player game state, the same category as the sun angle
  `CameraPublisher` already polls at tick rate. Straightforward additions to
  the `CameraUniforms` field table and the shim's publisher, one field at a
  time.
- `gbufferModelView[Inverse]`/`gbufferProjection[Inverse]` and their `Prev`
  variants — real matrices instead of `common.slang`'s placeholder "unit-focal
  projection" (`view_position()`'s own comment: "the real projection arrives
  with the shim's matrices"). This is bigger than the scalar fields above —
  it needs the shim to read Minecraft's actual `Matrix4f`s off
  `RenderSystem`/the camera and a std140 mat4 encoder on both sides — but
  it's the same *kind* of work (shim capture + contract field), not a new
  seam.
- `frameCounter` — trivial, a counter the layer already implicitly has
  (frames composited).

**Architecturally unavailable without draw-call interception** (the layer
never sees them because the object they describe stops existing by the time
`game_color`/`game_depth` are captured): `entityId`, `blockEntityId`,
`entityColor` (dynamic, per-draw-call uniforms Iris injects fresh for each
`gbuffers_entities`/`gbuffers_block` invocation), `heldItemId[2]`,
`heldBlockLightValue[2]` (tied to the hand/held-item gbuffers pass, which
per §1 has no destination either). These aren't missing fields — there is no
frame at which Ferridian's interception model is even looking at the right
thing to read them from.

### Custom textures/LUTs

Iris supports four texture sources declared in `shaders.properties`
([custom textures reference](https://shaders.properties/current/reference/buffers/custom_textures/)):
pack-shipped PNG files (`texture.composite.colortex5 = textures/noise.png`),
game/resource-pack assets via a `minecraft:` prefix (including atlas
textures), and raw binary buffers with explicit format/dimensions — plus
per-texture `.mcmeta` filter/wrap control. This is a common pattern (blue-noise
dithering, LUTs for colour grading, precomputed BRDF tables).

Ferridian has **no asset-loading facility of any kind**. Confirmed by
grep across `crates/` and `tools/` for texture/PNG/LUT loading: nothing.
`crates/pack-compiler` compiles Slang to SPIR-V and writes `reflection.toml`;
it has no code path that reads or embeds an image file, and
`crates/vk-rt::PackExecutor` only ever creates the intermediates the pass
graph declares plus the two builtin taps — there is no mechanism to upload a
pack-shipped texture and bind it by name the way a sampled resource input is
bound today. Any pack leaning on a noise texture or a grading LUT (nearly all
of them do, at minimum for dithering) needs this built before the shaders
that reference it can even compile against real bindings — today the only
option is generating noise procedurally in-shader, which is a real technique
change, not a translation.

### `#define`-driven settings menus

Iris/OptiFine packs expose user-tunable options as C-preprocessor `#define`s
with an inline comment convention the game's own GUI parses: a value list in
square brackets becomes a dropdown, and non-boolean defines listed under the
`sliders` directive become sliders in the "Shader Pack Settings" screen
([Iris docs — shader settings](https://shaders.properties/current/reference/shadersproperties/shader_settings/)).
Real packs use this heavily — dozens of options is normal (`overhaul.md` §6
calls Photon's surface "moderate" and Complementary's "huge" by comparison,
which is itself an implicit acknowledgment of how central this mechanism is
to the ecosystem).

**Ferridian has no concept of pack settings at all.** This isn't an
oversight worth chasing down further — it's confirmed in the project's own
docs: `docs/src/pack-authors/pack-format.md:69`, verbatim: *"TODO: resource
formats/sizes, settings/options surface, capability requirements per
pass — designed during M3."* `PackManifest` (`crates/pack-format/src/lib.rs`)
has exactly three top-level tables (`pack`, `requirements`, `pass`) and none
of them carry anything resembling a user-facing option. A pack is one fixed
compiled artifact; there is no in-game settings screen on the shim side
either (nothing in `shim/` implements a GUI). Porting a pack's `#define`
surface means picking one hardcoded configuration per option and burning the
rest — or building a compile-time pack-variant system (closer to Slang
specialization constants than a runtime GUI) from nothing.

---

## 2. GLSL → Slang translation cost — verified, not assumed

Slang's own compiler supports GLSL as an *input* language directly:
`slangc -h language` on this host (2026.13) lists `glsl` alongside `hlsl`
and `slang` as a first-class `-lang` value, and `-o <path>` will infer both
target and *source* language from a `.frag`/`.vert`/`.comp`-style extension
without needing `-lang` spelled out at all. This is real, tested here, not
speculation:

```
$ slangc modernish.frag -target spirv -profile spirv_1_5 -o modernish.spv
# exit 0 — no -lang, no -stage; inferred from .frag
```

That is a genuinely useful shortcut for the *composite/deferred/final*
chain (§1) — those programs are already, in every real pack, ordinary GLSL
fragment (or, for `setup`, compute) shaders with no legacy fixed-function
dependencies, and slangc's GLSL frontend accepts modern in/out-style GLSL
(`#version 330`+, `in`/`out`, `uniform sampler2D`, no explicit
`layout(binding=)` required — slangc auto-assigns descriptor set 0 and a
binding number, verified by disassembling a compiled module:
`OpDecorate %colortex0 Binding 1` / `OpDecorate %colortex0 DescriptorSet 0`
came out of a shader that never wrote `layout(binding=...)` at all). Because
Ferridian's wiring is by **name**, not by slot number
(`crates/engine/src/exec.rs:317-320`, `reflected.name`), whatever binding
number slangc happens to auto-assign doesn't matter — this is one of the
few places the two models are quietly compatible by accident.

**It is also a trap, verified two ways:**

1. **Legacy GLSL syntax is a hard failure, not a degraded compile.**
   `#version 120`-style shaders using `varying`/`attribute` (the OpenGL 2.1
   fixed-pipeline-era syntax still common in older or compatibility-minded
   packs — `overhaul.md` §6 explicitly calls BSL/Complementary's lineage
   "legacy architecture") do not compile at all:
   ```
   error[E20001]: unexpected token
     --> legacy.frag:3:14
   3 | varying vec2 texcoord;
     |              ^^^^^^^^ unexpected identifier, expected ';'
   ```
   `slangc`'s GLSL frontend expects post-1.30-style `in`/`out` interface
   qualifiers; it does not implement the old varying-linking model at all.
   This means the *viability* of the "feed slangc raw GLSL" shortcut is not
   a property of Ferridian or Slang — it's a property of which era of GLSL
   the specific source pack was written in. This is a real, mechanical
   reason `overhaul.md`'s own preference for Photon ("the most modern
   mainstream codebase") over BSL/Complementary matters for engineering
   cost, not just aesthetics or licensing.
2. **Dead-code elimination silently drops unused bindings**, which is
   dangerous specifically *because* Ferridian's wiring is strict about it.
   A GLSL shader that samples a uniform but never uses the result in a value
   that reaches an output gets that uniform optimized out of the compiled
   module entirely — verified: adding an unused `depthtex0` sample whose
   result feeds only a dead local variable produced a module with `colortex0`
   reflected but no trace of `depthtex0` at all. `crates/engine::exec`'s
   `WireError::UnboundInput` (a declared manifest input the shader never
   binds) will then hard-fail the pack at build/load time — which is
   *better* than Iris silently reading garbage, but it means every ported
   shader needs its actual (post-DCE) binding set checked against its
   manifest declaration, not just its source text. This is exactly the shape
   of bug the README already documents biting the reference pack for real
   (the "lying success metric"/"unbound `game_color`" incident) — it will
   recur constantly during a port unless each file is verified against its
   compiled reflection, not just eyeballed.

There's a third, structural mismatch that isn't about GLSL syntax at all:
Iris packs ship **separate files per stage** (`composite1.vsh`,
`composite1.fsh`) — the file *is* the stage. Ferridian's manifest
(`PassDecl.shader: String`, `crates/pack-format/src/lib.rs:85`) takes exactly
one shader path per pass and expects both a vertex and a fragment
`[shader(...)]`-attributed entry point to be discoverable inside that one
compilation unit (`crates/pack-compiler::compile_pack`'s discovery compile
reflects the *whole* file for both stages). GLSL has no
`[shader("vertex")]`-equivalent attribute, so a literal `.vsh`+`.fsh` pair
can't just be concatenated and dropped in — each pass either needs the
manifest schema extended to take two shader paths (a small, real change), or
every ported pass needs a thin Slang (not GLSL) wrapper file that
`#include`s or forwards to the two GLSL bodies with explicit
`[shader(...)]` entry points added by hand. Either way this is a per-pass,
mechanical-but-manual step layered on top of the syntax-porting work above,
not something `slangc -lang glsl` resolves for you.

**Net read:** for the composite/deferred/final subset of a modern
(Photon-class) pack, GLSL ingestion is a real, verified shortcut that
removes most of the line-by-line HLSL-style rewriting Slang would otherwise
demand — but it is not "drop the files in and go." Every file still needs:
the stage-per-file→stage-per-manifest-entry restructuring above, a manual
audit of its actual (post-DCE) bindings against the declared resource DAG
(§1), and — because none of the uniforms beyond four scalars exist yet
(§1.5) — a hand rewrite of anything touching `gbufferModelView`,
`cameraPosition`, or any of the dozens of other standard uniforms until the
contract grows them. For anything written against `#version 120`-era syntax,
there is no shortcut at all; it's a full manual rewrite, same as porting to
Slang from scratch.

---

## 3. Worked micro-example: the reference pack's shadow term

Take `packs/reference/shaders/shadows.slang` in full — a screen-space
contact-shadow raymarch, the smallest self-contained effect in the pack.
It reads one input (`game_depth`), the camera block, and writes one output
(`shadow_mask`), consumed by both `deferred.slang` and `volumetric.slang`
downstream.

**As it exists in Ferridian** (`packs/reference/pack.toml`):

```toml
[[pass]]
name = "shadows"
kind = "graphics"
shader = "shaders/shadows.slang"
inputs = ["game_depth"]
outputs = ["shadow_mask"]
```

```hlsl
// packs/reference/shaders/shadows.slang (excerpt)
[[vk::binding(0, 0)]]
Sampler2D game_depth;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float3 origin = view_position(input.uv, game_depth.Sample(input.uv).r);
    float2 stepUv = normalize(float2(camera.sun_direction.x, -camera.sun_direction.z) + 1e-4)
        * (MARCH_LENGTH / float(MARCH_STEPS));
    float rise = camera.sun_direction.y * THICKNESS;
    float visibility = 1.0;
    for (uint i = 1; i <= MARCH_STEPS; ++i) {
        float2 uv = input.uv + stepUv * float(i);
        if (any(uv < 0.0) || any(uv > 1.0)) break;
        float sampleZ = linearize_depth(game_depth.Sample(uv).r);
        float expectedZ = origin.z - rise * float(i);
        if (sampleZ < expectedZ - 0.02 && expectedZ - sampleZ < THICKNESS) {
            visibility = 0.0;
            break;
        }
    }
    return float4(visibility.xxx, 1.0);
}
```

**What the equivalent looks like on the Iris side** (illustrative — not
copied from any third-party pack, written from the public format docs cited
in §1 plus this file's own logic): this effect belongs in a `composite`
program, *not* `shadow` — it's a screen-space proxy exactly like Ferridian's,
so the naming actually lines up for once. It would be `composite1.fsh`
(paired with a boilerplate passthrough `composite1.vsh`), declared implicitly
by file presence rather than a manifest entry, reading `depthtex0` and
`shadowLightPosition` (not a synthetic unit-vector "sun_direction" — a real
position vector of length 100, in view space) directly as ambient global
uniforms with no declared dependency edge at all, and writing to whichever
`colortexN` slot the pack's `deferred1.fsh` has been separately told (by
convention, not by a checked graph) to read as its shadow term:

```glsl
#version 330
// composite1.fsh — no explicit inputs/outputs list anywhere;
// depthtex0 and shadowLightPosition are simply always in scope.
in vec2 texcoord;
out vec4 shadowTerm;

uniform sampler2D depthtex0;
uniform vec3 shadowLightPosition;   // length 100, not a unit vector
uniform mat4 gbufferProjectionInverse;
uniform mat4 gbufferModelViewInverse;

const int MARCH_STEPS = 12;
const float MARCH_LENGTH = 0.08;
const float THICKNESS = 0.5;

vec3 viewPositionFromDepth(vec2 uv, float depth) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    vec4 view = gbufferProjectionInverse * clip;
    return view.xyz / view.w;
}

void main() {
    vec3 sunDir = normalize(shadowLightPosition);
    vec3 origin = viewPositionFromDepth(texcoord, texture(depthtex0, texcoord).r);
    vec2 stepUv = normalize(vec2(sunDir.x, -sunDir.z) + 1e-4) * (MARCH_LENGTH / float(MARCH_STEPS));
    float rise = sunDir.y * THICKNESS;
    float visibility = 1.0;
    for (int i = 1; i <= MARCH_STEPS; ++i) {
        vec2 uv = texcoord + stepUv * float(i);
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
        float sampleZ = viewPositionFromDepth(uv, texture(depthtex0, uv).r).z;
        float expectedZ = origin.z - rise * float(i);
        if (sampleZ < expectedZ - 0.02 && expectedZ - sampleZ < THICKNESS) {
            visibility = 0.0;
            break;
        }
    }
    shadowTerm = vec4(vec3(visibility), 1.0);
}
```

Concretely, going from the GLSL shape to the Ferridian shape requires: (a)
renaming `depthtex0`→`game_depth`, adding the manifest `inputs`/`outputs`
entry the GLSL side never needed, (b) replacing `shadowLightPosition` (a
length-100 view-space position) with `camera.sun_direction` (a unit vector) —
not a rename, a semantic change, since Ferridian's camera block doesn't carry
the real projection matrices yet so `linearize_depth`/`view_position` use a
placeholder unit-focal projection instead of `gbufferProjectionInverse`
(again, not equivalent — real perspective vs. an approximation), (c) turning
the implicit "whichever `colortexN` the next pass happens to read" contract
into an explicit named resource (`shadow_mask`) both ends agree on, which is
strictly more correct but is exactly the "reverse-engineer the real
data-flow graph from usage" work §1 warns about, and (d) wrapping the GLSL
body in a Slang `[shader("fragment")]` entry point per the file-per-stage
note in §2 (this specific example is graphics/fragment-only on both sides,
so no vertex-shader translation is needed here, but real composite passes'
paired `.vsh` files are usually trivial passthroughs and cheap either way).
None of that is line-for-line mechanical, but none of it is a research
problem either — it's the kind of per-file, 1-3 hour job §4 sizes below.

---

## 4. Cost estimate

Sized in the `overhaul.md` idiom (phase, not ticket). All figures are engineer-hours,
single contributor, and assume the phase-1 prerequisites land before phase 2
starts (they're a hard dependency, not parallelizable with per-shader work
that needs them).

| Phase | Scope | Estimate | Confidence |
|---|---|---|---|
| **0. Permission / legal gate** | Not engineering — the actual blocking step per `overhaul.md` M4 ("permission email to sixthsurge is the next human action") | 1 email + unknown wait | N/A, but gates everything below |
| **1. Engine prerequisites** (must land before *any* faithful composite/deferred/final translation, regardless of which pack) | Per-resource format + render-scale in the manifest/executor (breaks the current one-hardcoded-format assumption, `crates/vk-rt/src/exec.rs:36`); a history/previous-frame resource kind in `ExecutionPlan`/`PackExecutor` (new resource lifetime model — double-buffered intermediates, new wiring rules); per-pass blend-mode declaration + pipeline creation; extending `CameraUniforms` with the "contract work" tier of §1.5 (matrices, world/weather scalars, viewport) on both the Rust and shim/JNI sides, each needing a re-bless of goldens | **160–280h** (4–7 weeks) | Medium — each item individually resembles work already done once (M3's executor-v1 items each took a comparable slice of a milestone); history buffers are the riskiest because they change resource lifetime assumptions the executor doesn't have today |
| **1b. Asset pipeline** (needed by nearly every real pack for noise/LUTs) | PNG/binary texture loading in `pack-compiler`, upload + descriptor binding in `vk-rt`, a manifest section to declare them | **40–70h** | Medium-high |
| **1c. Pack settings surface** | At minimum, compile-time pack variants (Slang specialization or manifest-level `#define`-equivalent flags resolved by `packc`); a real in-game settings *screen* is a separate, larger, mostly-Java-side feature not scoped here | **60–100h** for build-time variants only | Low — this is genuinely undesigned (`pack-format.md`'s own TODO), so the estimate is for "pick *a* design and ship it," not a known quantity |
| **2. Per-shader translation** (composite/deferred/final subset only — gbuffers/shadow excluded, §1) | For a Photon-class pack: realistically 8–15 portable files after excluding everything gbuffers/shadow-dependent (fog, volumetrics, bloom, tonemap, any temporal step once phase 1 lands). Each file: GLSL-via-slangc attempt, manual DCE/binding audit (§2), explicit resource-graph reconstruction (§1), uniform substitution against whatever the contract now has vs. still lacks, golden-image verification | **3–8h/file** → **25–120h** total | Medium — wide range because "how much of Photon's actual look survives without gbuffers/shadows/history" is not knowable until phase 1 is real and someone tries |
| **3. What doesn't fit in an estimate at all** | `gbuffers_*`/`shadow` faithful replacement (§1) | **Not a number — architecturally excluded**, see below | — |

**Rolled up:** roughly **285–570 engineer-hours (7–14 weeks solo)** just to
reach "a composite/deferred/final chain inspired by the source pack's
post-processing, running over screen-space data, with a plausible but
categorically different lighting response" — and that number *excludes* the
part of Photon (or any comparable pack) that makes it look like Photon:
per-material shading, real shadow-driven visibility, and G-buffer-based
techniques like SSR. `overhaul.md`'s own M3→M4 budget (+16wk → +24wk, an
8-week window) covers roughly the phase-1 prerequisite work alone at this
estimate's low end, with none of the actual per-shader porting or the
gbuffers-shaped hole accounted for.

**What would make a port fail outright vs. merely take longer:**

- *Take longer:* legacy `#version 120` syntax anywhere in the portable
  subset (full manual rewrite instead of the GLSL shortcut, §2); a wider or
  narrower "portable file count" than guessed in phase 2; the settings
  surface needing more than build-time variants because the pack's options
  genuinely change pass topology (adding/removing whole passes), not just
  constants.
- *Fail outright, with the current architecture:* any pack whose actual
  visual identity depends on real shadow maps or per-material G-buffer
  separation for more than a minority of its look — which, per the
  candidates `overhaul.md` §6 lists (Photon: "coloured lighting, SSR";
  Complementary/BSL: full deferred G-buffer pipelines), is arguably *all of
  them*, since "coloured lighting" specifically needs a light-color signal
  that can't be reconstructed from a flattened, already-lit `game_color`.
  This isn't a translation-cost problem to budget around — it's the §0 wall.
  The only way past it is building draw-call-level interception, which is a
  different project with its own risk profile (version churn on every
  Minecraft renderer refactor is exactly what the Vulkan-layer bet in
  `overhaul.md` §3.1 was chosen to avoid).

---

## 5. Recommendation: clean-room, not a faithful port — v1

**Build our own pack, informed by public technique knowledge and by what
`packs/reference` already proves out, rather than porting Photon or any
other existing Iris pack.** `overhaul.md` §6 already names this as the
fallback ("a clean-room 'Photon-class' feature-set pack of our own (no
licence risk, more work, still valuable)"); this analysis is the case for
treating it as the primary plan for v1, not the fallback, on cost-and-fit
grounds specifically, independent of the licence question `PORT-CANDIDATES.md`
covers.

Why:

1. **The gap isn't translation effort, it's a missing seam.** Everything
   that makes a ported pack "faithful" rather than "loosely inspired" —
   per-material shading, real shadows, coloured lighting, SSR — lives inside
   `gbuffers_*`/`shadow`, and those have no destination in the tap-only
   interception model (§0, §1). A "port" of Photon that respects the
   engine's actual current capabilities would necessarily *not* look like
   Photon; it would look like `packs/reference` with more composite passes.
   At that point calling it a "port" is doing the source pack's reputation
   and Photon's author no favours — it's a different pack that happens to
   read some of the same shader source for inspiration on the parts that do
   translate (fog, volumetrics, tonemapping). Building that pack honestly,
   as our own, from the start, produces the same artifact with none of the
   legal ambiguity about how much of a "port" a screen-space reimplementation
   with a different lighting model actually is.
2. **A clean-room pack is scoped to what the engine can actually do, so it
   exercises the real architecture instead of fighting it.** `packs/reference`
   already demonstrates the intended path: grow the pack's ambitions in step
   with the engine's real primitives (MRT landed, compute passes landed,
   filters landed — each one lands *with* an engine capability, not ahead of
   it). A from-scratch pack targeting the same visual bar as Photon can
   follow the identical discipline: build the composite/deferred chain the
   tap model actually supports well (volumetrics, fog, tonemapping, and,
   once phase 1's history buffers land, temporal upscaling) and treat
   per-material effects as a stretch goal gated on the engine actually
   growing draw-call interception later — which is an honest M5+ conversation,
   not a v1 blocker.
3. **The permission dependency is a hard, unpredictable external gate on the
   port path and zero risk on the clean-room path.** `overhaul.md`'s own M4
   milestone is stuck at "not started — permission email to sixthsurge is
   the next human action," months (by the doc's own dating) after the
   decision was made. A clean-room pack has no such gate; work starts today.
4. **Cost is genuinely comparable, once phase 1's prerequisites (§4) are
   priced in.** The "more work" `overhaul.md` §6 attributes to clean-room
   is mostly phase-1 engine work (§4) — and that work is needed *regardless*
   of whether the shaders on top of it are a port or original, because a
   ported Photon composite chain can't use history buffers, per-resource
   formats, or the extra uniforms either until phase 1 exists. The
   *marginal* extra cost of clean-room over port, once phase 1 is shared, is
   mostly phase 2's per-shader translation labour (§4: ~25–120h) — replaced
   by original-authoring labour of a similar order, minus the GLSL-porting
   overhead (§2's DCE audits, syntax-era gambling, file-per-stage
   restructuring) and minus every hour that would otherwise go to
   reverse-engineering a source pack's implicit data-flow graph (§1's
   "colortexN free-for-all" problem) instead of just declaring the one you
   meant.

**What would change this recommendation:** if `gbuffers_*`/`shadow`-level
interception becomes a real, funded engine initiative (an actual second
seam, sized and risk-assessed on its own terms — not a drive-by), a faithful
port of a modern, well-structured pack like Photon becomes a much stronger
proposition, because at that point the source pack's real architecture
*would* have a destination. Until then, porting spends the licence-risk and
translation-labour budget on a pack whose defining features the current
architecture cannot faithfully reproduce.

---

## Cross-references

- `overhaul.md` §3.2 (pack format decision), §6 (v1 pack decision, licence
  table, clean-room fallback), §7 (M3/M4 milestones cited above for budget
  comparison).
- `README.md`'s M2/M3 status narrative — source for the tap-only
  interception facts in §0 and the reversed-Z/lighting-honesty history that
  motivates treating `packs/reference`'s current lighting as a stated
  placeholder, not a finished technique.
- `docs/src/pack-authors/pack-format.md` — the manifest's own TODO list,
  directly confirming the settings/formats/capability gaps in §1.
- `PORT-CANDIDATES.md` (sibling doc, licensing survey) and
  `docs/src/internals/pack-capabilities.md` (sibling doc, engine capability
  audit) — expect overlap with §1 and §0 respectively; not reconciled here
  by design.
