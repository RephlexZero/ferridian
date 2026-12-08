# Tier 3, with evidence: tap the game, or rasterize our own

`QUALITY-ROADMAP.md` §2 names two routes out of being a post-processor and
refuses to pick one "without evidence." This is that evidence: a real trace
of Minecraft 26.2's Vulkan frame captured through the layer's own
interception code, `javap` against the client jar's Blaze3D classes, and a
line-by-line read of what the layer and executor currently do and don't
intercept. Nothing here is a guess dressed up as a finding — every claim
below says whether it was **verified** (something ran and produced the
number) or **inferred** (reasoned from verified facts, not directly
observed), and cites the file:line or the exact command behind it.

Four things happened to get this evidence that are worth being upfront about,
since they're not part of the normal edit-and-test loop:

1. A throwaway trace probe was added to `ferridian_cmd_begin_rendering`
   (`crates/vk-layer/src/lib.rs`) that logged `VkRenderingInfo`'s
   `color_attachment_count`/`has_depth_attachment`/`view_mask`/`layer_count`
   per pass — the existing trace line only ever resolves and logs the
   *first* color attachment (see §1.2), so it structurally cannot answer "how
   many attachments does this pass declare." The probe was built, run once
   against the real `Ferridian` PrismLauncher instance on this host
   (`--launch Ferridian`, ~10 minutes of real singleplayer including a fresh
   "New World" load), and reverted immediately after capturing the log —
   `git diff` on `crates/vk-layer/src/lib.rs` is clean. No engine code
   changed as a result of this investigation.
2. The client jar (`minecraft-26.2-client.jar`) was inspected with `javap`
   (plain and `-c` for bytecode disassembly of a few small static
   initializers) to learn Blaze3D's public API surface, and two shipped
   asset files — `assets/minecraft/shaders/core/terrain.{vsh,fsh}`, plain
   GLSL text Mojang ships in the jar — were read locally to learn the
   terrain shader's input/output signature. Per the repo's standing rule,
   none of that source is reproduced here; findings are stated in my own
   words as an observed API/attribute inventory (names, types, presence or
   absence of a normal attribute), never as pasted GLSL or decompiled method
   bodies.
3. §3.6's geometry-capture probe, unlike item 1, was **kept** rather than
   reverted — it is committed at `crates/vk-layer/src/geometry_probe.rs`,
   off unless `FERRIDIAN_GEOMETRY_PROBE` is set, and it renders nothing. It
   produced §3.1/§3.5/§3.6's live numbers over two runs of
   `ci/run-live-client.sh`'s container. The five-phase world interaction that
   drove those runs (stand still, change a block, walk, teleport, stand
   still) *was* throwaway: a copy of the harness under `target/`, with the
   committed `ci/run-live-client.sh` untouched.
4. §2.3's 3a prototype is **kept**:
   - `tools/mc-terrain-patch/` holds the patch and the compile, which runs
     the game's own classes in a JVM against the local client jar;
   - `crates/testkit/tests/mc_terrain_patch.rs` holds the render and the
     measurements.

   It reads Mojang's terrain GLSL out of the jar at run time and patches
   it in memory. Everything it writes, including the patched source kept
   for debugging, goes under the gitignored `target/`. The committed files
   contain only our patch text and the short declaration and anchor lines
   it splices against.

   The pipeline state it restates comes from `javap -c` on these classes,
   with no decompiler involved:
   - `VulkanRenderPipeline`, `VulkanRenderPass` and `Projection`;
   - `RenderSystem`'s quad index buffer;
   - `LevelRenderer` and `ChunkSectionsToRender`;
   - `GlslCompiler` and `IntermediaryShaderModule`.

   No vk-layer code changed.

## 1. How 26.2 actually renders the world (verified, real trace)

### 1.1 Dynamic rendering, not classic render passes

The layer already intercepts both paths identically
(`crates/vk-layer/src/lib.rs:295-312`: `vkCreateRenderPass`,
`vkCreateRenderPass2{,KHR}`, `vkCmdBeginRenderPass{,2,2KHR}`, and
`vkCmdBeginRendering{,KHR}` all resolve to a classified `ActivePass`). A real
~3.5-minute play session captured with `ferridian_vk_layer=trace`
(`target/prism/game.log`, 1,582,401 `"pass ended"` lines) shows **every
single one** with `dynamic=true`. Zero `vkCmdBeginRenderPass` classifications
were logged (`grep -c "render pass begun"` matches the dynamic-rendering
begin count exactly). **Verified**: 26.2's Vulkan backend renders everything
the layer sees — terrain, entities, translucent, sky, GUI — through
`VK_KHR_dynamic_rendering`. Classic render passes are dead code paths for
this game version specifically (they may still matter for other Vulkan
titles this GLOBAL layer also loads into, which is why the interception
stayed dual-path).

### 1.2 Terrain declares exactly one color attachment — so does everything else

The probe (§ above) recorded `VkRenderingInfo::color_attachment_count` for
every `vkCmdBeginRendering` in a second, fresh ~10-minute session. Result,
aggregated by `(kind, label)`:

| Pass | color_attachment_count | has_depth | Samples |
|---|---|---|---|
| `terrain` / "Section layers for opaque" | **1** | true | 1,595 |
| `translucent` / "Section layers for translucent" | **1** | true | 1,595 |
| `sky` / "Sky sun", "Sky moon" | **1** | true | 1,595 / 1,594 |
| `entities` / "Immediate draw with minecraft:pipeline/entity_cutout" | **1** | true | 12,007 |
| `unknown` / "Clouds", "Blit render target", GUI blur chain, particles | **1** | true | 1,586-1,765 |
| `unknown` / "Animate minecraft:textures/atlas/\*" (texture upkeep) | **1** | **false** | 121-1,205 |

Every one of the 37 distinct `(kind, label)` shapes observed — the full set
the game exercised in this session — declared **exactly one** color
attachment. This is a full real-trace sweep, not a sampled guess: there is
no pass anywhere in this session, world or GUI, with `color_attachment_count
> 1`. **Verified**, not inferred — this directly answers the roadmap's "how
many colour attachments does the terrain pass declare" with a number, not a
guess.

**But this is a content choice, not an engine ceiling — verified via
`javap`.** `com.mojang.blaze3d.systems.RenderPassDescriptor` (the class a
Blaze3D render pass is actually declared through) models
`colorAttachments` as `java.util.List<RenderPassDescriptor$Attachment<...>>`
— an open list, built by calling `withColorAttachment(...)` once per
attachment — and `com.mojang.blaze3d.pipeline.ColorTargetState` carries a
public constant `MAX_COLOR_TARGETS = 8`. `RenderPipeline` itself stores
`ColorTargetState[] colorTargetStates` (plural, array-typed) and its
`Builder` exposes `withColorTargetState(int, ColorTargetState)` for an
arbitrary slot. So Blaze3D's own abstraction is already MRT-capable up to 8
targets; the terrain code path simply calls the single-attachment form once.
Confirmed by reading the actual pipeline construction: `RenderPipelines`'
`TERRAIN_SNIPPET` (`javap -c` on `net.minecraft.client.renderer
.RenderPipelines`, its static initializer around offset 160-173) is built on
top of a `GENERIC_BLOCKS_SNIPPET` that calls
`RenderPipeline.Builder.withVertexBinding(0, DefaultVertexFormat.BLOCK)`
and sets `PrimitiveTopology.QUADS` — one vertex binding, one (inherited,
single) color target. Adding a second output is something Mojang could do
without touching the Blaze3D API at all — which matters directly for the
fragility question in §2.4.

### 1.3 The layer's own tap only ever looks at attachment zero anyway

Even setting aside what the game does, `resolve_dynamic_rendering_frame`
(`crates/vk-layer/src/lib.rs:591-615`) takes
`color_attachments.first()` (line 606) unconditionally. If the terrain pass
grew a second color attachment tomorrow with zero other changes, the
layer's existing tap plumbing would still only ever see attachment 0 — there
is no per-index resolution, no `ResolvedFrame` field for a second color
image. This is current, verified code, cited directly — not a hypothetical.

## 2. Route 3a: tap the game's own rendering

### 2.1 What the layer is already positioned to do

- **Classify and observe passes**: fully built. `PassObserver`
  (`crates/engine/src/frame.rs`), `GamePassKind`'s 10 variants
  (`crates/contract/src/lib.rs:20-47`), `composite_trigger`
  (`crates/engine/src/frame.rs:107-109`). Live-verified per-frame counts
  exist for `Sky`/`Terrain`/`Entities`/`Translucent`/`Gui`.
- **Resolve a pass's attachments without walking a framebuffer**: built for
  dynamic rendering specifically — `resolve_dynamic_rendering_frame`
  reads straight from `VkRenderingInfo` at begin time
  (`crates/vk-layer/src/lib.rs:591-615`), which matters because §1.1
  established the game never uses the framebuffer-indirected classic path.
- **Patch image creation** at a narrow, checked scope: `vkCreateImage`
  already forces `TRANSFER_SRC` onto attachment-usage images after checking
  `vkGetPhysicalDeviceImageFormatProperties` supports it
  (per README). This is the one piece of "rewrite what the game asked for,
  narrowly and checked" muscle that already exists and works on a real game.

### 2.2 What would be entirely new machinery

Verified by grep across `crates/vk-layer/src/*.rs` for every function this
would need:

| Needed | Exists today? | Evidence |
|---|---|---|
| See a pipeline get created (`vkCreateGraphicsPipelines`) | **No** | Not in the dispatch table (`crates/vk-layer/src/lib.rs:218-312` lists every intercepted function; no `GraphicsPipelines` entry) |
| See a shader module get created for the game (`vkCreateShaderModule`) | **No** | Only use of `ShaderModuleCreateInfo` anywhere in the crate is the layer's own embedded overlay (`crates/vk-layer/src/overlay.rs:146,155`) — unrelated to the game's shaders |
| Rewrite `VkPipelineRenderingCreateInfo` / add a `VkAttachmentDescription` | **No** | Follows from the above — nothing intercepts pipeline creation at all, so there's nothing to rewrite yet |
| Edit a compiled SPIR-V module (add an output variable + store) | **No** | `crates/pack-format/src/reflection.rs` parses SPIR-V by hand, deliberately *not* using `rspirv`'s own decoder/builder beyond enum names, because "`rspirv` 0.12's decoder *panics* on several malformed-input cases" (comment, `reflection.rs:7-16`) — this is read-only reflection tooling, and it exists because the maintainers didn't trust the one SPIR-V-writing library already in the dependency tree. There is no code anywhere in the workspace that edits and re-emits a SPIR-V module |
| Match a rewritten attachment list at `vkCmdBeginRendering` record time | Partially — the classify/resolve path exists (§2.1), but it resolves what the game declares; it doesn't inject an attachment the game didn't declare | New wiring, but on top of infrastructure that already exists |
| Patch a *second* shader module (vertex) and keep its output interface consistent with the fragment module's input | **No** | Same underlying gap as the two rows above (no shader-creation hook, no SPIR-V write support) — but doubled in scope for this specific case. §2.3 shows the only structurally-reachable geometric normal needs a varying added to carry position from vertex to fragment, which means patching *two* SPIR-V modules per pipeline instead of one, and keeping their interface locations (`layout(location = N)`) in sync between them. The albedo/lighting/material signals in §2.3 don't need this — they only touch the fragment module — so this row is specific to the normal-recovery path, not a blanket requirement for the whole route |

*Refined by §2.3's prototype (measured).* The last row's "keep their
interface locations in sync" turns out to apply only to an edit made after
compilation. When a patch edits the GLSL text, Blaze3D's own `rebind()`
matches fragment inputs to vertex outputs by *name*. Declaration order
then makes no difference, and the prototype's varying linked either way.
The SPIR-V a layer would see at `vkCreateShaderModule` comes after that
rebind, so its locations are already fixed. A layer-side edit would still
have to choose consistent new locations in both modules. The prototype
also found a constraint the table above did not anticipate. Blaze3D
numbers fragment *outputs* by the order `main()` first writes them, so a
new output must be stored after `fragColor`'s store, or it takes the game's
only colour attachment. None of the six rows' existence verdicts change.

So: five of six required pieces (pipeline-creation interception,
game-shader-creation interception, SPIR-V write support, and the doubled
two-module case the geometric-normal signal specifically needs) are **not
started at all**, and one (attachment resolution at record time) is
genuinely already-built infrastructure this route could reuse. This is not
"mostly there, needs glue" — it's "the classification and tap-copy half
exists; the inject-into-the-game's-own-pipeline half does not exist in any
form," and the richest signal available (§2.3) needs the largest slice of
that missing half.

### 2.3 What the data in scope could actually yield

*Revision note: an earlier draft of this section concluded that a patched
terrain fragment shader has "no per-fragment geometric information at all"
in scope, and that Minecraft's mesher "discards" face direction outright.
Both statements are wrong as written, caught on review by an independent
`javap` run that matched the vertex-format and shader-interface findings
exactly: `Position` *is* in the vertex stream, a geometric
normal is a derivative of position, and "baked into `Color`" is not the same
claim as "discarded." This section is corrected below — verified facts are
unchanged from the original pass, but the conclusion drawn from them was too
strong and has been replaced with a per-signal breakdown.*

**Verified, unchanged**: `javap -c` on
`com.mojang.blaze3d.vertex.DefaultVertexFormat`'s static initializer (a
small, fully-decodable bytecode listing — not decompiled source,
disassembled JVM instructions) shows `BLOCK`'s builder chain adds exactly
four named attributes — `Position`, `Color`, `UV0`, `UV2` — with no `Normal`
attribute anywhere in that chain, even though the same class *does* build a
`Normal`-carrying format two chains later (`ENTITY`, using `RGBA8_SNORM`)
and exposes a `NORMAL_SEMANTIC_NAME` constant. `RenderPipelines`' terrain
snippet binds `DefaultVertexFormat.BLOCK` at slot 0 (§1.2), confirming
*terrain specifically* is the one without normals, not a class-wide
limitation.

**Verified, unchanged**: reading `assets/minecraft/shaders/core/terrain.
{vsh,fsh}` locally (Mojang's own GLSL, not reproduced here) confirms the
vertex shader's `in` declarations are exactly `Position`/`Color`/`UV0`/`UV2`
— matching `BLOCK` field for field — and it passes exactly four varyings to
the fragment shader: two fog-distance scalars, a lightmap-modulated vertex
colour (`vertexColor`), and one texture coordinate (`texCoord0`). The
fragment shader also has `Sampler0` (the block atlas) in scope and declares
one output. **Corrected statement of what this means**: the fragment shader
does not currently *receive* a normal or a position varying — everything it
has, right now, is fog distance, an already-lit vertex colour, a texture
coordinate, and the atlas sampler. That is a narrower statement than "no
geometric information at all," because position is exactly the value the
vertex shader computes to produce `gl_Position`, and nothing stops a patched
vertex shader from also writing it out as a varying — it isn't in scope for
the fragment shader *today*, but it is one small, mechanical VS edit away
from being in scope, unlike a true authored normal.

**Corrected statement on the mesher**: Minecraft's terrain mesher computes
per-quad facing at mesh-build time and **bakes it into `Color`** as a
per-face shading multiplier (confounded together with block tint and baked
ambient occlusion) — it does not discard that direction, it encodes it
lossily into a value that *is* still in scope. "Baked and confounded" and
"gone" are different claims, and the distinction matters for what follows.

**What 3a can and cannot yield, per signal** — none of the five rows below
have been prototyped; each is an *inferred* structural argument from the
verified shader interface above and from ordinary GLSL/SPIR-V semantics, not
a running result. *(That was true when this table was written, and the
table is kept exactly as it was argued. The prototype has since been run.
Its measured results, row by row, are at the end of this section under
"Prototype, run". Where they disagree with the argument above, the measurement wins,
and the disagreement is stated rather than edited out.)*

| Signal | Reachable via 3a? | Basis (inferred, not prototyped) |
|---|---|---|
| Albedo separated from lighting | **Yes, directly** | The fragment shader already computes a raw atlas sample and multiplies it by `vertexColor` as two separate in-scope values before combining them (verified interface, above). A patched fragment shader can write the raw sample to one output attachment and `vertexColor` to another, with no vertex-shader change at all |
| Lighting term (baked light + AO) | **Yes** | `vertexColor` already *is* this value (verified in scope) — same single-fragment-shader patch as albedo, just the other output |
| Material proxy | **Yes, with caveats** | `texCoord0` identifies the sampled atlas tile (verified in scope) — usable as a coarse material discriminator. But it's a UV coordinate into a shared atlas, not a stable material ID: mapping tile regions to material classes is extra work outside this shader, and coordinates near a tile boundary are ambiguous under filtering |
| Geometric face normal (per-primitive) | **Yes, with two caveats** | Needs patching **both** shaders (not just the fragment module, unlike the three rows above): add a varying carrying view- or world-space position — the vertex shader already computes this to produce `gl_Position`, it just isn't currently forwarded — then compute `normalize(cross(dFdx(p), dFdy(p)))` in the fragment shader. This is a true, exact geometric normal *within* a primitive (a screen-space derivative is the real analytic tangent there) — strictly better than `ferrous`'s current depth-difference reconstruction, which has no such guarantee and needs a cutout-edge guard for exactly this reason. It degrades in the roughly one-pixel-wide band where a `dFdx`/`dFdy` 2×2 quad straddles two primitives (a block edge, a UV seam) — a real, named limitation, but "degrades at primitive silhouettes" is a different claim from "impossible" |
| True authored shading normal (e.g. a resource-pack normal map) | **No** | Vanilla terrain has no per-material normal map or authored surface-detail normal anywhere in this pipeline, patched or not. This isn't a data-availability gap 3a could close by patching harder — it's a feature vanilla Minecraft's renderer doesn't have, independent of the layer |

**Cost consequence, feeding back into §2.2**: the first three rows (albedo,
lighting, material proxy) only need the fragment shader's own SPIR-V patched
— same single-module scope §2.2 already costs. The geometric-normal row
needs a second module (vertex) patched too, with its output interface kept
in sync with the fragment module's input — genuinely more machinery, called
out as its own row in §2.2's table rather than folded silently into "patch
the fragment shader."

**The conclusion this actually supports**: 3a cannot reach a true, authored
per-fragment shading normal — that specific data is genuinely gone,
confounded into a lighting scalar before the GPU ever sees geometry. But
"normal or nothing" was the wrong frame. Real albedo, a real lighting term,
a usable-if-coarse material proxy, and a real (if primitive-bounded)
geometric normal are all structurally reachable through this route on the
evidence above — which is a materially bigger yield than the original draft
credited, and directly includes the albedo-separated-from-lighting
capability `QUALITY-ROADMAP.md` §1 names as a core Tier 3 unlock. What
hasn't changed is that none of it has been built or run (§2.5 names the
cheap next step), and §2.4's fragility argument applies identically
regardless of which of these signals a patch is chasing.

#### Prototype, run: four signals confirmed, and the normal's predicted edge degradation refuted

The paragraph above, "none of it has been built or run", has stopped being
true. A standalone experiment now patches 26.2's real `terrain.vsh`/`.fsh`
by hand. It compiles them through the game's own shader classes and renders
them on lavapipe. It then checks each signal against a CPU ray cast of the
same scene. Two pieces do this:
- `tools/mc-terrain-patch/build.sh` builds the variants. It needs a local
  26.2 install.
- `crates/testkit/tests/mc_terrain_patch.rs` renders and measures them. Run
  it with `FERRIDIAN_GPU_TESTS=1 cargo nextest run -p ferridian-testkit
  --test mc_terrain_patch` after the build.

Mojang's GLSL is still not committed. The tool reads it out of the jar at
run time, and everything it writes stays under the gitignored `target/`.

**How faithful the compile is (verified by what ran, not by assumption).**
Every step from GLSL text to rebound SPIR-V is a call into the real 26.2
class, loaded from the real client jar, rather than a re-implementation:
- Mojang's `GlslPreprocessor` is subclassed exactly as `ShaderManager$1`
  does it, so `#moj_import` is resolved the same way and each file is
  imported only once.
- `GlslPreprocessor.injectDefines` gets each terrain pipeline's own
  `getShaderDefines()`. That is none for solid, `ALPHA_CUTOUT=0.5` for
  cutout and `ALPHA_CUTOUT=0.1` for translucent.
- `GlslCompiler.createIntermediary` does the compile. That is LWJGL 3.4.1's
  bundled shaderc, using `GlslCompiler`'s own options object and global
  defines.
- `GlslCompiler.compile()`'s rebinding sequence runs on top. `addToBindGroup`
  is applied to the vertex module and then the fragment module, followed by
  `IntermediaryShaderModule.rebind()` on each.

The output is SPIR-V 1.5 with generator "Google Shaderc over Glslang; 11".
It passes `spirv-val --target-env vulkan1.2`, and
`pack-format::reflect_spirv` accepts every module.

All 11 variants × 3 terrain pipelines compile and rebind.

**What was *not* replicated, said plainly:**
- **The last step of `compile()`.** That step is
  `createVulkanShaderModule` plus `VulkanRenderPipeline.compile`, and it
  needs a live `VulkanDevice`.
- **The pipeline state that step would build.** It is restated by hand in
  the test, from these sources:
  - the tool's dump of the real `RenderPipeline` object, which gives the
    BLOCK format at a 28-byte stride, QUADS, cull on, depth
    `GREATER_THAN_OR_EQUAL` with write, and one `RGBA8_UNORM` target. The
    test asserts the dump still says all of this.
  - `javap -c` on 26.2's Vulkan backend. This gives back-face culling with
    `VK_FRONT_FACE_CLOCKWISE`, a positive-height viewport, a projection
    with no Y flip, and Mojang's `0,1,2,2,3,0` quad indices.
  - `javap -c` on `LevelRenderer`/`ChunkSectionsToRender`. This gives
    linear, clamp-to-edge samplers for both `Sampler0` and `Sampler2`.
- **The draws themselves.** They are recorded by the test, not by the game.
- **The output targets.** Each fragment output gets its own `RGBA32F`
  attachment, so values compare at full precision. The game's pipeline has
  only one `RGBA8_UNORM` attachment.

**Per signal — argued vs measured.** The scene is a unit cube on a 3×3
floor of separate one-block quads, in the BLOCK vertex format. It uses a
non-zero `ChunkPosition`, a fractional camera position, visible fog, and a
synthetic atlas and lightmap. The render is 384×320 with 7,436 covered
pixels. Two pixels sit exactly on an edge, where the rasterizer's
tie-break decides which face covers them, and are excluded. All 7,434
other pixels are checked for every signal. "Bitwise" below means
bit-identical `f32` readback.

| Signal | Argued (table above) | Measured | Verdict |
|---|---|---|---|
| Albedo | Raw atlas sample, before `vertexColor`, fragment-only patch | 5,133 px match the atlas texel at the ray-cast UV to 7.4e-8. The other 2,301 px sit in `sampleNearest`'s linear blend band at a texel edge. Every one of them stays inside the colour bounds of the atlas blocks it straddles. Albedo is **bitwise unchanged** under a relight: different vertex colours, different lightmap coordinates and a different lightmap texture | **Confirmed** |
| Lighting term | `vertexColor` itself, same patch | Equals `Color × lightmap(UV2)` to 3.7e-7 on all 7,434 px. **Bitwise unchanged** under a retexture | **Confirmed**, with one refinement below |
| Material proxy | `texCoord0`, coarse, ambiguous near tile edges under filtering | `texCoord0` to 5.2e-7, and the right atlas tile on 7,434/7,434 px | **Confirmed**. The caveat moves to albedo (below) |
| Geometric face normal | Two-shader patch, `normalize(cross(dFdx(p), dFdy(p)))`. "Degrades in the roughly one-pixel-wide band where a 2×2 quad straddles two primitives" | Max angular error **2.4e-3°** over all 7,434 px, broken down by 2×2-quad kind (next table). There is **no degradation band at all** | **Confirmed**, and the predicted edge degradation is **refuted** |
| Authored normal | Not reachable | Not tested; nothing to test | Unchanged |

The normal's error, broken down by which kind of 2×2 quad the pixel sits
in:

| 2×2 quad kind | Pixels | Max error | Mean error |
|---|---|---|---|
| All four pixels on one triangle | 6,331 | 2.41e-3° | 3.3e-4° |
| Straddling the quad's own diagonal, between its two triangles | 452 | 1.74e-3° | 3.9e-4° |
| Straddling two coplanar floor quads (a UV seam) | 236 | 1.27e-3° | 2.5e-4° |
| Straddling a block crease or the silhouette against the sky | 415 | 1.96e-3° | 3.0e-4° |

The errors at quad boundaries match the interior's; they are float
precision.

Why the degradation was wrong is *inferred* from the Vulkan derivative
rules, not separately measured:
- A 2×2 derivative quad is always shaded for a single primitive.
- Pixels the primitive does not cover run as helper invocations. They
  interpolate the *same* primitive's attributes, extrapolated across its
  plane.
- Every sample in a quad therefore lies on one plane. Their differences are
  exact tangents of that plane, whether derivatives are fine or coarse.

So the band §2.3 predicted belongs to reconstructing a normal from a
*depth buffer*, where neighbouring texels really do come from different
primitives. It does not apply to a position derivative inside the shader.

The sign of the formula is also measured. Under the game's own conventions,
`cross(dFdx(p), dFdy(p))` points out of the visible face. Those conventions
are a positive viewport, no Y flip and a clockwise front face. Swapping the
operands is off by exactly 180° on every pixel.

**What the measurements add that the argument did not have:**
- **The lighting term is `Color × lightmap`, so it carries biome tint
  too.** It also carries per-face shade and AO. The mesher bakes all of
  them into `Color`, the "confounded" point made above. The patch therefore
  separates the texture from *everything baked into the vertex*, and tint
  lands on the lighting side. A consumer that wants "tinted albedo" has to
  multiply the tint back in, but it cannot isolate it.
- **The atlas-edge caveat belongs to albedo, not to the material proxy.**
  The material output is the interpolated UV, which is never filtered, and
  it named the right tile on every pixel. Albedo is filtered, and 26.2's
  `sampleNearest` blends linearly over about half a screen pixel at every
  texel edge. That includes a face's own edge, where it blends into the
  neighbouring sprite in the atlas. The blend-band pixels above include
  exactly those. This is the game's own sampling, which the patch only
  names.
- **The patch does not perturb the game's image.**
  - `fragColor` is **bitwise identical** to the unpatched shader's on every
    pixel, in every non-sabotage variant.
  - The fragment-only variant's vertex SPIR-V is **byte-identical** to the
    unpatched module.
  - Both hold at shaderc optimisation level zero, which is what
    `GlslCompiler` uses.
- **A real trap, found only by compiling: the order of writes decides which
  output reaches the attachment.**
  - Before rebinding, `IntermediaryShaderModule.createFromSpirv` renumbers
    every stage output by its index in SPIRV-Cross's reflected output list.
    That list follows the order in which `main()` *first writes* each
    output.
  - The renumbering overrides any `layout(location = N)` in the source.
    Plain `glslc` honours those qualifiers, which pins this on Blaze3D
    rather than on shaderc.
  - A patch that writes its outputs before `fragColor`'s store therefore
    moves `fragColor` to location 3. Location 0 is then the game's only
    colour attachment, and it receives the raw albedo instead of the
    shaded, fogged pixel. That happened on all 7,436 covered pixels, with
    or without explicit locations, and both variants are kept as tests.
  - Writing the new outputs *after* the `fragColor` store keeps `fragColor`
    at 0.
- **The varyings stay matched by name.** Fragment *inputs* are rebound by
  name to the vertex module's reflected output order. The position varying
  links correctly whether it is declared first or last, so a GLSL-level
  patch never has to keep `layout(location)` in sync between the two
  stages by hand. That is a refinement of §2.2's last row.
- **The cutout pipeline gives the same answers.** It is compiled with
  `ALPHA_CUTOUT=0.5` and gives identical results on every check.

**The checks have teeth (sabotage, measured).** Each sabotage variant also
compiles through the game's toolchain. Each one fails exactly the check
aimed at it, and passes every other check:

| Sabotage | Check that fails | Result |
|---|---|---|
| `cross(dFdy, dFdx)`, operands swapped | normal | 7,434/7,434 px wrong, by 180° |
| Position varying declared `flat` in both stages | normal | 7,434/7,434 px. The derivatives are zero, so the normal is NaN |
| Albedo written from the lit colour instead of the raw sample | albedo | 7,429/7,434 px, max error 0.71 |
| Lighting written from the lit colour, so the texture is included | light | 7,434/7,434 px, max error 0.66 |
| Material written as a constant | material | 7,434/7,434 px, and 6,861 of them name the wrong tile |

**What this experiment does NOT establish:**
- **That it works inside the live game.** Nothing here ran through 26.2's
  own pipeline creation (`VulkanRenderPipeline.compile`) or its own command
  buffers. The cheapest live test is to override `terrain.vsh`/`.fsh`. The
  patch was applied to the GLSL text *before* preprocessing, which is
  plausibly where a resource pack's core-shader override enters
  (*inferred*, not tried). That test has not been run.
- **That the extra outputs reach anything in the game.** The game's terrain
  pipeline declares one colour target (§1.2). In the live game the three
  or four new outputs would write to locations with no attachment. Vulkan
  discards such writes, so the signals go nowhere until something adds the
  attachments. That something is §2.2's untouched machinery:
  `VkPipelineRenderingCreateInfo` and `vkCmdBeginRendering` rewriting in
  the layer, or a Blaze3D-side `ColorTargetState` change. Whether a
  validation layer objects to the unconsumed outputs was not tested either.
- **That a *layer* could make this edit.** The patch here is to GLSL text.
  At `vkCreateShaderModule` the layer would see post-rebind SPIR-V, and
  editing that still needs a SPIR-V writer that does not exist (§2.2). What
  this does provide is the exact target such an edit must produce: real,
  reflected, rebound modules for every variant.
- **Anything beyond one driver.** Only lavapipe was used. The
  helper-invocation argument for the normal is spec-level, but on other
  drivers it remains an argument rather than a measurement.
- **The other sampling paths and states.** These were not exercised:
  - the `UseRgss=1` (RGSS) sampling path, since only `UseRgss=0`
    (`sampleNearest`) was used;
  - mip levels and anisotropy;
  - section fade-in (`ChunkVisibility < 1`);
  - an atlas with transparent texels, so cutout's discard never fires.
  Translucent terrain is compiled and linked but never rendered, because
  its blend state is not restated.
- **Precision far away or at grazing angles.** The scene is all within
  about 10 blocks of the camera.
- **More than one version.** The anchors fail closed if 26.2's shader text
  stops matching, but they have only ever run against 26.2.
- **Continuous checking in CI.** The shaders cannot be committed, so these
  tests skip in CI. They only run where a local 26.2 jar exists.

### 2.4 Fragility — concrete, not hand-wavy

- **Shaders are plain-text GLSL assets, recompiled by the game at runtime**,
  not baked SPIR-V shipped in the jar (`lwjgl-shaderc`/`lwjgl-spvc` are on
  the client's own classpath — Mojang compiles `#version 330` GLSL,
  including `#moj_import`s of shared snippets like `chunksection.glsl`, to
  SPIR-V itself, per-launch). Any change to `terrain.{vsh,fsh}` or any
  `#moj_import`ed snippet changes the compiled SPIR-V byte-for-byte on the
  next client update. A structural SPIR-V patch (find this instruction,
  insert that one) has no version to pin against; it has to be re-derived
  per Minecraft release, and would fail closed (or, worse, fail open with
  garbage output) the moment an import changes.
- **Pipeline construction is internal, generated bytecode** —
  `VulkanRenderPipeline`/`VulkanDevice` are 24,468 / 23,084 bytes of class
  file respectively, built through `RenderPipeline.Builder`'s fluent API.
  There's no stable ABI to hook against attachment count, vertex binding
  slot, or shader identifier beyond "whatever order Mojang happens to call
  the builder in this version" — verified by reading that construction is a
  long, sequential `<clinit>` building ~100 named pipelines with no external
  hook points.
- **This breaks one layer deeper than the debug-label classification the
  engine already leans on.** Labels are strings a renderer refactor could
  rename (the roadmap already accepts this risk for classification). A
  SPIR-V/pipeline-shape patch breaks on a shader edit, an import reorder, an
  attribute rename, or a Blaze3D internals refactor that doesn't touch a
  single debug label. **Verified** by §2.6's four-version comparison, not
  merely inferred anymore: the compiled shader text changed byte-for-byte on
  every one of the three transitions examined, and the pipeline-construction
  API itself (`RenderPipeline$Builder`) was rewritten wholesale — new
  resource-declaration mechanism, new vertex-binding call shape, newly
  *possible* multi-target output where none existed before — at the one
  transition that happened to coincide with a major client-internals
  refactor. **Refined by the same data**, though: this fragility is not
  uniform across everything a patch could key on. A patch keyed to the
  terrain shader's *declared interface* (attribute names/types, varying
  names, the fragment output) rather than to raw bytes or to
  pipeline-construction calls survived two of the three transitions
  unchanged and would have needed a mechanical recompile, not a redesign, to
  survive the third — see §2.6 for the breakdown by patch kind.

### 2.5 First prototype for 3a, and its cost

Smallest experiment that would prove or kill this route without committing
to SPIR-V patching: **hook `vkCreateShaderModule` and `vkCreateGraphicsPipelines`
purely as observers first** (no rewriting) — log every `(location, format)`
pair Blaze3D's `core/terrain` module reflects (via the existing SPIR-V
reflection code in `pack-format`, reused, not rebuilt) across two consecutive
Minecraft snapshot/release versions of the client jar available on Fabric's
own maven. If the reflected shape (attribute list, binding count, entry
point) is stable release to release, the patching bet gets more plausible;
if it isn't, the fragility argument in §2.4 is confirmed empirically rather
than reasoned about. Cost: small — a few hours, no new interception beyond
two read-only hooks, reuses existing reflection code, produces a real
stability data point instead of a guess about "how often Mojang changes
this." This is worth doing regardless of which route wins, since it's cheap
and de-risks the fragility claim either way.

### 2.6 Cross-version stability, run: 1 of 3 transitions breaks a structural patch — but not the same way for every patch kind

§2.5 named this experiment; §4 said it "matters more than the original draft
gave it credit for." It has now been run, against four real client jars
already on this host — `1.21.8`, `1.21.10`, `1.21.11`, and `26.2` — using
`javap` (plain and `-c`), `unzip -l`/`unzip -p` for asset extraction, and
`sha256sum`, never a decompiler. That's three consecutive-release
transitions plus the specific major jump this repo already targets (26.2 is
the version everything else in this document, and the rest of the codebase,
is built against). The script that produced every number below is committed
at `tools/mc-shader-diff/compare-terrain.sh`; re-running it against a newer
jar is how this section gets kept honest as Mojang ships more versions.

**Obfuscation, established first rather than assumed**: `1.21.8`, `1.21.10`,
and `1.21.11` are obfuscated for the classes this probe needs —
`com.mojang.blaze3d.vertex.DefaultVertexFormat` and
`net.minecraft.client.renderer.RenderPipelines` do not exist under those
names in any of the three (`unzip -l` on each jar: zero matches). `26.2`
ships unobfuscated (matching what the README already says about `26.x`
elsewhere), so `DefaultVertexFormat`/`RenderPipelines` were read directly by
name for that version alone. For the three obfuscated jars, the equivalent
classes were located without guessing at semantics: the class containing the
literal string `"core/terrain"` (a shader identifier, which cannot be
obfuscated since it has to match the asset path) stands in for
`RenderPipelines`, and the class referencing `VertexFormat$Builder`'s type
descriptor the most times stands in for `DefaultVertexFormat`. Both
candidates were then confirmed by hand with `javap -c` before anything below
was reported as verified. Mojang's own lower-level Blaze3D API classes —
`VertexFormat`, `VertexFormatElement`, `RenderPipeline`,
`RenderPipeline$Builder`, `RenderPipeline$Snippet` — keep their real names in
all three obfuscated jars; only the per-game *usage* of that API
(`DefaultVertexFormat`'s named constants, `RenderPipelines`' named
pipelines) is obfuscated. That mixed scheme is itself a useful fact for
anyone repeating this exercise: `RenderPipeline$Builder`'s method list can be
read directly, by name, in every version examined, obfuscated or not.

**1. The terrain vertex format — stable for three versions, then one
attribute vanishes.** `DefaultVertexFormat.BLOCK`'s equivalent constant —
identified in each obfuscated jar as the field the terrain `RenderPipelines`
snippet actually binds, not merely "some format with a plausible attribute
list" — carries the exact same four-attribute *and* five-attribute shapes
`javap -c` reports directly:

| Version | Terrain vertex-format constant | Attributes, in order |
|---|---|---|
| `1.21.8` | (obfuscated, field `c` of the `DefaultVertexFormat`-equivalent class) | Position, Color, UV0, UV2, **Normal** |
| `1.21.10` | (obfuscated, field `b`) | Position, Color, UV0, UV2, **Normal** |
| `1.21.11` | (obfuscated, field `b`) | Position, Color, UV0, UV2, **Normal** |
| `26.2` | `DefaultVertexFormat.BLOCK` | Position, Color, UV0, UV2 |

The set and order are identical across all three `1.21.x` releases — and
that set **includes a `Normal` attribute that `26.2`'s `BLOCK` does not
have**. §2.3's verified finding that terrain's current (`26.2`) vertex
stream has no normal is unchanged and was independently re-confirmed here
directly against `26.2`'s unobfuscated class; what's new is that this was
not always true. Somewhere between `1.21.11` and `26.2`, Mojang dropped
`Normal` from the terrain vertex format. This is the single most
consequential fact this probe found: a hypothetical 3a patch that read the
*authored* `Normal` attribute (a design this document never actually
proposed — §2.3's corrected geometric-normal signal deliberately forwards
`Position` and takes a screen-space derivative instead, precisely because a
derivative doesn't depend on an attribute that turns out not to be safe to
depend on) would have silently lost its input at exactly this transition.
The attribute *order* — which is what a location-indexed patch actually
keys on — never moved a position relative to itself in any transition
examined; `Normal` was always last, so its removal drops a trailing location
rather than reshuffling the others. Also noted, not load-bearing: the
constant's field ordinal within its holder class shifted from index 2
(`1.21.8`) to index 1 (`1.21.10`/`1.21.11`) — something else in that class's
declaration order changed — which is exactly the reminder the task set out
looking for, that keying on positional index into a table is a different
(and strictly more fragile) bet than keying on the attribute's own identity.

**2. The terrain shader interface — the declared contract barely moved; the
body moved a lot.** Checksums first, since "did this change at all" should
never require reading the asset:

| Version | `terrain.vsh` sha256 (first 12) | bytes | `terrain.fsh` sha256 (first 12) | bytes |
|---|---|---|---|---|
| `1.21.8` | `d30e48b192d7` | 834 | `53743cbdcf63` | 620 |
| `1.21.10` | `735f77cc727a` | 849 | `2a0d3c709029` | 620 |
| `1.21.11` | `db72fa7d95cd` | 917 | `1d34a3b87bde` | 3376 |
| `26.2` | `1201187c8a9f` | 769 | `a924d8949231` | 3374 |

Every single checksum differs from its predecessor — **verified**: the
compiled shader text changed at all three transitions, not just the one
that also changed the vertex format. §2.4's "no version to pin against" is
now demonstrated outright for anything keyed to exact bytes, not inferred
from how the game happens to compile shaders.

But the *declared interface* — the `in`/`out`/`uniform` lines, which is what
a reflection-driven patch actually reads — is a different, much more stable
story:

| Version | vsh `in` (name:type) | vsh `out` (name:type) | vsh `uniform` | fsh `in` | fsh `out` | fsh `uniform` |
|---|---|---|---|---|---|---|
| `1.21.8` | Position:vec3, Color:vec4, UV0:vec2, UV2:ivec2, Normal:vec3 | sphericalVertexDistance:float, cylindricalVertexDistance:float, vertexColor:vec4, texCoord0:vec2 | Sampler2:sampler2D | (same 4, `in`) | fragColor:vec4 | Sampler0:sampler2D |
| `1.21.10` | *identical to `1.21.8`* | *identical* | *identical* | *identical* | *identical* | *identical* |
| `1.21.11` | *identical to `1.21.8`* | *identical* | *identical* | *identical* | *identical* | *identical* |
| `26.2` | Position:vec3, Color:vec4, UV0:vec2, UV2:ivec2 (Normal **gone**) | *identical* | *identical* | *identical* | *identical* | *identical* |

The fragment shader's declared interface — every name, every type, the
output — is byte-identical across **all four** versions, despite its body
growing from 23 lines to 97 (a new `#ifdef ALPHA_CUTOUT` branch among the
additions) between `1.21.10` and `1.21.11`. The vertex shader's declared
interface is identical across three of the four versions and loses exactly
the one attribute already identified in item 1. Concretely, for the
`1.21.8`→`1.21.10` transition specifically: the only differences in either
file, read directly, are a `#version 150`→`#version 330` bump and a one-line
change to the lightmap-UV sampling arithmetic in the vertex shader — a
body-only edit that changes the compiled output (per the checksum) while
touching not one declared name, type, or import.

**3. The `#moj_import` graph — changed at two of three transitions, both
times in the fragment/vertex shaders together.**

| Version | vsh imports | fsh imports |
|---|---|---|
| `1.21.8` | fog, dynamictransforms, projection | fog, dynamictransforms |
| `1.21.10` | *identical* | *identical* |
| `1.21.11` | fog, **globals, chunksection** (replacing dynamictransforms), projection | fog, **globals, chunksection** |
| `26.2` | fog, globals, chunksection, projection, **sample_lightmap** | *identical to `1.21.11`* |

`1.21.8`→`1.21.10`: no change at all. `1.21.10`→`1.21.11`: `dynamictransforms.glsl`
is dropped in favor of two new imports, `globals.glsl` and
`chunksection.glsl`, in both files identically. `1.21.11`→`26.2`: the vertex
shader alone gains a fifth import, `sample_lightmap.glsl`. §2.4's "an import
reorder alone breaks a patch" concern is confirmed real and specific: it
happened at exactly the transition that also restructured the pipeline's
uniform declarations (item 4) — the shader-side import swap and the
pipeline-side uniform-declaration change are the same underlying refactor
viewed from two files.

**4. Pipeline construction shape — stable through the point releases, rebuilt
wholesale at the major jump.** The terrain `RenderPipelines` snippet's
shader identifier (the literal `"core/terrain"`, used for both vertex and
fragment lookup) and the pattern of one shared snippet feeding separate
solid/cutout/translucent terrain pipeline objects are unchanged across all
four versions. Everything else about *how* that snippet is assembled is
stable for two transitions and rewritten for the third:

- **`1.21.8`→`1.21.10`**: `RenderPipeline$Builder`'s public `with*` method
  count is unchanged (23 in both), and the diff between the two is entirely
  cosmetic — obfuscated type-parameter names shifting (e.g. a field's
  declared type renamed from one single-letter/short obfuscated identifier
  to another) with no method added, removed, or resignatured. Terrain's
  snippet is built the same way: one combined
  `RenderPipeline$Builder.withVertexFormat(VertexFormat, VertexFormat.Mode)`
  call (an obfuscated two-argument method binding the format and its draw
  mode together, with no separate slot argument), `Sampler0`/`Sampler2`
  declared via two `withSampler(String)` calls, uniforms declared via
  `withUniform(String, UniformType)`.
- **`1.21.10`→`1.21.11`**: method count unchanged again (23→23), diff again
  cosmetic-only. But the terrain snippet's *construction sequence* gained
  two explicit `withUniform("Projection", …)` / `withUniform("ChunkSection",
  …)` calls immediately in its own chain, where `1.21.8`/`1.21.10`'s
  equivalent chain had none at that point — matching item 3's import-graph
  change exactly (a new `ChunkSection` uniform arriving alongside a new
  `chunksection.glsl` import is the same feature landing on both sides of
  the shader/pipeline boundary at once).
- **`1.21.11`→`26.2`**: method count drops from 23 to 19, and the diff is not
  cosmetic. Gone: `withSampler`, both `withUniform` overloads,
  `withDepthTestFunction`, `withBlend`/`withoutBlend`, both `withColorWrite`
  overloads, `withDepthWrite`, `withColorLogic`, the combined
  `withVertexFormat(VertexFormat, VertexFormat.Mode)`, `withDepthBias`.
  Added: `withBindGroupLayout(BindGroupLayout)`,
  `withColorTargetState(int, ColorTargetState)` and two related overloads,
  `withDepthStencilState(...)` (two overloads), `withVertexBinding(int,
  VertexFormat)`, `withPrimitiveTopology(PrimitiveTopology)`. Per-resource
  uniform declarations became shared `BindGroupLayout` objects
  (`BindGroupLayouts.PROJECTION`, `BindGroupLayouts.CHUNK_SECTION`,
  `BindGroupLayouts.SAMPLER0_SAMPLER2` stand in for what used to be direct
  `withUniform`/`withSampler` calls); the single combined vertex-format call
  became an explicit-slot `withVertexBinding(0, DefaultVertexFormat.BLOCK)`
  backed by a real `VertexFormat[]` array field (multiple vertex bindings
  are now structurally possible, where before there was only ever one
  `Optional<VertexFormat>`); and — confirmed by `unzip -l`, not inferred —
  `com.mojang.blaze3d.pipeline.BindGroupLayout` and
  `com.mojang.blaze3d.PrimitiveTopology` **do not exist as classes at all**
  in `1.21.8` or `1.21.11`. This directly refines §1.2's finding that a
  second terrain color attachment is "a content choice, not an engine
  ceiling": that's verified true of `26.2`, where
  `RenderPipeline$Builder` carries a real `ColorTargetState[]` and an
  `activeColorTargetStateCount`. It was **not** true of any `1.21.x` version
  examined — those `Builder`s have only ever singular `writeColor`/
  `writeAlpha`/`writeDepth`/`blendFunction`/`colorLogic` fields, no array,
  no `ColorTargetState` type at all. Multi-target output wasn't a road not
  taken in `1.21.x`; the road didn't exist yet.

**The verdict, with the number the brief asked for**: across the **3**
version transitions examined, **1** broke a structural patch outright — the
`1.21.11`→`26.2` major jump — and it broke every patch shape this document
considered that touches pipeline construction or an authored normal:
a patch reading the `Normal` attribute, a patch calling
`withVertexFormat`/`withSampler`/`withUniform` to extend the pipeline, and
any patch that assumed a real second color attachment was reachable (it
wasn't, before this transition). The other **2** of 3 transitions — both
ordinary point releases, `1.21.8→1.21.10` and `1.21.10→1.21.11` — broke
**none** of those things: the vertex format, the declared shader interface,
and the pipeline-builder API's method surface were all unchanged, even
though one of those two transitions quadrupled the fragment shader's body
size and swapped half its `#moj_import` graph. Distinguished by patch kind,
holding the same 3-transition sample fixed:

| Patch kind | Broke on transitions | Breaks / 3 |
|---|---|---|
| Byte/instruction-offset SPIR-V patch (keyed to exact compiled output) | all three (every checksum differs) | **3/3** |
| Patch consuming the authored `Normal` vertex attribute | `1.21.11`→`26.2` only | **1/3** |
| Patch that edits `RenderPipeline.Builder` calls directly (add a bind group, a real second attachment, change the vertex-binding call) | `1.21.11`→`26.2` only | **1/3** |
| Reflection-keyed, shader-source-only patch touching only the fragment shader's declared interface (§2.3's albedo/lighting/material-proxy rows: a second output next to `fragColor`, keyed to the store instruction for a *named, declared* output rather than a byte offset) | none | **0/3** |
| The two-shader derivative-normal patch from §2.3 specifically (forwards `Position`, never reads `Normal`) | none | **0/3** |

That last row is the one worth being plain about, because it's the finding
that cuts against this document's own earlier framing: **the specific patch
shape §2.3 already recommends — forward `Position`, don't touch `Normal`,
add outputs next to `fragColor` rather than rewrite the pipeline — is the
one shape in this table that survived the major version jump along with
both point releases.** It still needs to be *rebuilt* every release (the
checksums prove the compiled bytes never hold still) — this probe worked
from the GLSL source text and `javap` directly, not from a compiled SPIR-V
module, so it does not itself demonstrate the reflection step. What it does
show is that the thing a reflection-based lookup would search *for* —
a named, typed, declared interface, not a byte offset — held its identity
across the same transitions. §2.2 already established that the reflection
code such a lookup needs (`crates/pack-format/src/reflection.rs`) exists in
this codebase today, unused for this purpose; this section is what makes
pointing it at a real compiled terrain module (§5's still-open prototype
gap) worth doing rather than merely plausible. What §2.6 does not need, on
this evidence, is a *redesign* per release — which is a meaningfully weaker
fragility claim than "no version to pin against," even though both are true
statements about the same route depending on which part of it you're
describing.

*Update, after §2.3's prototype.* The two `0/3` rows were measured on 26.2
alone, not across versions. The finding is that the patch shapes they name
compile through the game's own toolchain and produce the signals they
claim. It also confirms that `pack-format`'s reflection accepts real
compiled terrain modules, which closes the "does not itself demonstrate the
reflection step" gap above for a single version. The prototype adds one
constraint on *how* the fragment-only patch has to be placed, which the
table above could not see. Its outputs must be stored after `fragColor`'s
store, because Blaze3D numbers outputs by the order in which they are first
written. Placing them before breaks the game's image on every pixel. That
is an ordering rule for the patch, not a version-stability finding, and the
`0/3` counts stand as measured.

**What this still doesn't establish**: four jars is a small sample, and the
one break observed lines up with a release this repo already knows carried
a deliberate internals overhaul (the experimental Vulkan backend everything
else in this document is written against) rather than a routine content
patch — it would be overreaching to conclude "point releases are safe,
major jumps aren't" from N=1 major-jump data point. It's equally possible a
future point release quietly reorders an import or renames an attribute for
unrelated reasons and a future major jump changes nothing about terrain
specifically. This section reports what these four jars show, not a law
about Minecraft's release cadence.

## 3. Route 3b: let packs rasterize real geometry

### 3.1 Section geometry is persistent — now verified against the running game, but not by the mechanism this section originally described

*Revision note: until §3.6's probe was built and run, everything in this
section was marked "verified" on the strength of a `javap` reading of
Blaze3D's class shapes — real evidence, but evidence about Java objects, not
about what reaches the Vulkan driver. It has now been checked against two
live sessions. The persistence claim survives, and survives more strongly
than the class shapes predicted. The **invalidation** claim built on top of
it does not survive in the form it was written, because the object it
assumed — a per-section GPU buffer with a lifetime — does not exist at the
Vulkan level at all. Both halves are below, the original reading kept rather
than quietly rewritten.*

**The Java-level reading, unchanged.**
`net.minecraft.client.renderer.chunk.CompiledSectionMesh` (`javap -p`)
tracks `Map<ChunkSectionLayer, AtomicBoolean> vertexBufferUploaded` and
`indexBufferUploaded`, with explicit `isVertexBufferUploaded`/
`setVertexBufferUploaded` (and the index-buffer equivalents) methods. This
is an upload-once-and-mark pattern: a section's mesh is uploaded when it
compiles, then reused across frames until the section is remeshed (a block
change, a lighting update, or a translucency resort —
`TranslucencyPointOfView`/`ResortTransparencyTask` exist specifically for
the resort-without-remesh case).

**What the running game actually does — verified, two live harness runs.**
Every number below is a count out of the probe's own log lines
(`crates/vk-layer/src/geometry_probe.rs`, armed with
`FERRIDIAN_GEOMETRY_PROBE`), from two sessions of Minecraft 26.2 under
`ci/run-live-client.sh`'s container at 854×480 on lavapipe, render distance
16: **1,240 and 1,258 probed frames** respectively. §3.6 has the full
method, the phase breakdown, and the caveats.

1. **Persistence holds, harder than upload-once-and-mark implies. Not one
   `vkDestroyBuffer` call landed on any buffer that had ever backed a
   terrain draw, in either run** — across boot, a stationary hold, a
   `/setblock`, a walk, and a 280-block teleport that replaced essentially
   the whole visible world. Zero handle recycles followed, because nothing
   was ever freed for a handle to be reissued from. A captured `VkBuffer`
   handle never went stale at any point in either session.
2. **But there is no per-section buffer to capture.** Every terrain draw in
   a frame — up to 1,354 of them — came out of exactly **two** `VkBuffer`s
   plus **one** index buffer, in both runs and in every frame of both runs.
   Every captured draw used `firstIndex = 0` against that one index buffer,
   which is Mojang's shared quad-index buffer (§3.2's
   `RenderSystem$AutoStorageIndexBuffer`) and carries no per-section
   information whatsoever. The only per-section discriminator on the wire is
   `baseVertex`. Sections are sub-allocations in a shared, never-freed
   vertex arena — "a section's GPU buffer" is a Java-side abstraction with
   no Vulkan object behind it.
3. **New geometry arrives as `vkCmdCopyBuffer` into that arena**: 4,393
   copies into terrain-backing buffers in run 1, 2,529 in run 2. The upload
   granularity is exact and worth recording because it double-checks two
   other claims in this document for free: the **greatest common divisor of
   all 4,393 copy sizes in run 1 is exactly 112 bytes, and the smallest copy
   is exactly 112 bytes**. That is 4 vertices × 28 bytes — one quad at
   §2.6's verified `DefaultVertexFormat.BLOCK` stride (Position 12 + Color 4
   + UV0 8 + UV2 4), under §3.2's verified `QUADS` topology. Two claims
   derived from class files, confirmed by arithmetic on 4,393 real driver
   calls.

**What this does to the cost model**, stated as which half got easier and
which got harder rather than as a verdict:

- **Easier.** §3.5's "a stale-handle read is a GPU crash, not a rendering
  glitch" does not describe what was observed. Nothing is destroyed, so
  there is no dangling handle to read, nothing to leak, and no destroy to
  race. The lifetime problem this section named as the cost of holding a
  capture is, on this evidence, not the problem.
- **Harder.** A capture keyed to §3.2's tuple is not keyed to geometry. The
  arena is rewritten underneath a live, unchanged handle, and §3.6 observed
  a write landing on *exactly* the bytes a captured draw reads while that
  draw's every parameter stayed valid. Invalidation is a byte-range
  question inside one long-lived buffer, not a lifetime question about many
  short-lived ones. It is detectable — `vkCmdCopyBuffer` is an ordinary
  interceptable call and the probe intercepted every one of them — but it is
  a different mechanism from the one §3.4's table costed, and it is per-copy
  work rather than per-section-death work.

Before this probe the layer had **no way to observe any of this**: grepping
`crates/vk-layer/src/lib.rs` for `CmdDraw`, `CmdBindVertexBuffers`,
`CmdBindIndexBuffer`, or `CreateBuffer` returned nothing, and the layer saw
render-pass boundaries, images and framebuffers only. §3.6's probe closes
that blindness for observation; it deliberately does not close it for
rendering (`docs/src/internals/pack-capabilities.md`'s pass-kinds table
still describes an executor that cannot draw a mesh).

### 3.2 What a captured draw actually looks like — verified

`com.mojang.blaze3d.systems.RenderPass$Draw` is a record carrying
`vertexBuffer`, `indexBuffer`, `indexType`, `firstIndex`, `indexCount`,
`baseVertex` — a complete, standard indexed-draw descriptor. Terrain's
declared `PrimitiveTopology` is `QUADS` (confirmed in the same
`GENERIC_BLOCKS_SNIPPET` builder chain as §1.2), which Vulkan has no native
topology for — Mojang's own `RenderSystem$AutoStorageIndexBuffer` exists
specifically to generate the triangle-list index buffer that makes
QUADS-authored vertex data drawable on real hardware. The good news for a
capture mechanism: by the time a draw reaches the Vulkan command buffer, the
topology question is already solved on Mojang's side — a captured draw is
already a plain indexed triangle-list draw with a real index buffer, no
runtime-side re-triangulation needed.

### 3.3 What's missing, and where — combining both audits

From `docs/src/internals/pack-capabilities.md`, re-verified against the
current file rather than trusting that document's (slightly stale, ~10-140
line drift after intervening commits) citations:

| Gap | Verified at |
|---|---|
| No vertex input state | `crates/vk-rt/src/exec.rs:973` — `vk::PipelineVertexInputStateCreateInfo::default()`, unconditionally |
| `cmd_draw` hardcoded to 3 vertices | `crates/vk-rt/src/exec.rs:1114` — `device.cmd_draw(command_buffer, 3, 1, 0, 0)` |
| No depth attachment as pass output | `build_graphics_pipeline` only builds attachments from `targets` (always intermediate/swapchain color formats); no depth-format branch, no `DepthStencilAttachment` reference anywhere in that function |
| No comparison samplers (shadow PCF) | Only two `vk::Sampler`s ever exist (`sampler_nearest`, `sampler_linear`); nothing sets `compare_enable` |
| No light-space matrices in the contract | `crates/contract/src/lib.rs`'s `CameraUniforms` has `sun_direction`/`sun_view_direction`/`time_seconds`/near/far — no light-space view or projection matrix field |

Plus, newly established here on the layer side: no buffer/draw interception
at all (§3.1). So a full G-buffer via this route needs new work in **both**
crates — `vk-layer` (capture buffers, bindings, draw parameters, and their
lifetime) and `vk-rt`/`pack-format` (real vertex input state, real draw
parameters, depth output, comparison samplers, light matrices) — not just
the executor-side gaps the existing audit already named.

### 3.4 The minimum viable version: shadow-map only

A shadow map needs a strict subset of full-G-buffer work, and — per the
task's own framing and this repo's pattern of shipping the screen-space
contact-shadow approximation specifically because a real shadow map isn't
available (`packs/reference/shaders/shadows.slang:3-4`, "real cascaded
shadow maps arrive once the layer taps the game's own shadow pass") — is
plausibly the single most-requested capability this could unlock.

What it needs, against the same gap table:

| Piece | Needed for shadow-only? | Needed for full G-buffer? |
|---|---|---|
| Layer: capture vertex/index buffers + draw params | Yes | Yes |
| ~~Layer: know when a section's buffers are replaced~~ → Layer: know when a section's *bytes* are rewritten (§3.1, §3.6) | Yes | Yes |
| Executor: real vertex input state | Yes (subset: `BLOCK`-shaped positions at minimum) | Yes (all formats) |
| Executor: real draw (indexed, real counts) | Yes | Yes |
| Executor: depth attachment as pass **output** | Yes — this *is* the shadow map | Yes |
| Comparison sampler (PCF) | Yes, for soft edges — a hard-edged shadow map works without it | Yes |
| Multi-target color output (albedo/normal/material) | **No** | Yes |
| Light-space view/projection in the contract | Yes (one light, not per-cascade) | Yes, plus per-cascade splits |
| Cascades | No — single splitless shadow map is a legitimate v1 | Eventually |

That second row was rewritten after §3.6's probe ran, and the change is not
cosmetic. As originally written it costed a *lifetime* tracker: watch
`vkDestroyBuffer`, drop captures whose buffer died. §3.1 now shows that
tracker would never fire — no terrain-backing buffer was destroyed once in
either live run — while the thing it was meant to protect against happens
anyway, as a `vkCmdCopyBuffer` into a shared arena. The replacement is a
byte-range invalidation: keep each capture's `[baseVertex × stride, +n)`
extent and drop it when a copy overlaps. That is one more hook than the
original table implied and per-copy rather than per-death work — but it is
still ordinary, bounded engineering against a public API, and §3.6 found
between 84 and 645 such copies per phase rather than a per-frame flood.

**That tracker has now been built and run (§3.6.1)**, and the row can be
costed from measurement rather than from its shape. Per copy region it is
one interval query against every live capture; the game issued 0.7–1.6
arena copies per frame standing still or walking and ~11 during the
teleport, and replaying a frame's ~1,230 draws plus its copies into the
tracker took 160–220 µs of CPU per frame on lavapipe (0.10–0.15% of the
frame). The paragraph above still describes the mechanism correctly. What
the run added are two things the row does not cost: byte validity is not
world membership — after the teleport ~900–990 captures stayed byte-valid
for sections 280 blocks behind the player, which a shadow pass trusting
validity alone would rasterize — so a consumer needs its own recency or
distance policy on top; and nothing in a captured tuple says *where* in the
world its section is, which a shadow pass re-issuing the draw from the
sun's frustum also needs and which this layer does not capture (whether
26.2 carries it in the vertex data or in per-draw state is not established
here).

This skips essentially all of "area 1" from `pack-capabilities.md`'s
three-area cost breakdown (multi-target material G-buffer) and the full
scope of "area 3" (temporal reuse, previous-frame matrices) — soft shadows
without temporal accumulation are a fine v1. It keeps all of "area 2" (the
shadow-map pass itself) and the layer-side geometry-capture work that both
routes need regardless. **Inferred cost**: roughly half of the full 3b
scope, concentrated on genuinely new capture machinery rather than spread
across three independent problem areas — and it produces something visible
(real shadows, not a contact-shadow screen-space approximation) rather than
an internal capability with no immediately visible payoff.

### 3.5 Per-frame cost and where it breaks — the draw count is now measured; the cost is still inferred

The two earlier trace sessions gave a floor for "how much geometry are we
talking about." In the fresh probe session, `"Section layers for opaque"`
began 1,595 times; in the earlier 3.5-minute session it began 163,104 times
over ~204 seconds — roughly 800/second. Neither was a per-frame draw count,
and this section originally said so and stopped there.

**§3.6 now measures it directly: up to 1,240 (run 1) and 1,354 (run 2)
terrain `vkCmdDrawIndexed` calls in a single frame, averaging ~1,230 while
the player stands still**, at 854×480 with render distance 16. Zero of them
were non-indexed and zero were indirect, so that is a draw count and not a
lower bound. A shadow pass re-issuing every visible section's draw a second
time, from the sun's frustum, therefore means recording **another ~1,200
draw calls per frame** — which is what "at minimum doubling the terrain
draw-call count" meant, now with the multiplicand filled in.

**Still inferred, not measured**: what that costs. No shadow-only prototype
exists to time, so "doubling ~1,200 draws is affordable" remains a
structural argument, not a profiled number. Where it plausibly breaks first
is unchanged: CPU-side command-buffer recording overhead, since Minecraft's
own section batching exists precisely because per-section draw calls are
already a known cost center.

**Corrected by §3.1**: this section used to name a second failure mode, at
the memory level — keeping every visible section's buffer handle alive and
correctly invalidated, where "a leak or a stale-handle read here is a GPU
crash, not a rendering glitch." That mode was not observed and, on the
evidence, cannot occur the way it was described: terrain geometry lives in
two never-destroyed buffers, so there is no handle to dangle and nothing to
leak. The real hazard is quieter and does not crash — a capture that stays
structurally valid while the bytes under it are replaced. That is a
correctness bug producing wrong shadows, not a fault, which makes it *less*
alarming to run into and *more* alarming to miss.

### 3.6 First prototype for 3b, run: persistence confirmed, invalidation is a different problem than this document assumed

§3.6 previously named this experiment. It has now been built and run. The
probe is committed at `crates/vk-layer/src/geometry_probe.rs` and is armed
by `FERRIDIAN_GEOMETRY_PROBE`; with the variable unset,
`ferridian_get_device_proc_addr` never hands its functions out at all, so
a GLOBAL implicit layer does not carry a per-draw hook into every Vulkan
application on the machine for a diagnostic's sake. It renders nothing —
every hook reads its arguments, updates a counter, and forwards the caller's
own arguments unmodified.

**Method.** Two sessions of real Minecraft 26.2 + Fabric under
`ci/run-live-client.sh`'s pinned Mesa container (854×480, lavapipe, render
distance 16, clock frozen at noon), driven through five phases announced
into the log so every frame can be attributed to one: **A** stationary with
no input at all, **B** a `/setblock` four blocks in front of the player
(remesh without camera motion), **C** an eight-second walk, **D** a
`/tp @s ~200 ~40 ~200` into fresh chunks, **E** stationary again. Run 1
probed 1,240 frames and completed all five; run 2 probed 1,258 frames with a
sharpened invalidation detector and died in phase E when a chat marker
failed to land, so its A–D data is complete and its E is absent. The driver
script was a throwaway copy of the harness under `target/`; the harness
itself is unchanged.

**Q1 — does a stationary player's section tuple come back identical frame
over frame, and over how many frames?** Yes, overwhelmingly.

| | run 1 | run 2 |
|---|---|---|
| Frames in phase A (stationary, zero input) | 196 | 215 |
| Mean terrain draws per frame | 1,227.3 | 1,235.3 |
| Mean tuples **added** per frame | 0.44 | 0.39 |
| Mean tuples **removed** per frame | 0.44 | 0.39 |
| Frames where the *entire* set was byte-identical to the previous frame | 166 (84.7%) | 183 (85.1%) |
| Longest unbroken run of one tracked tuple | **488 frames** | **852 frames** |

The tracked tuple — pinned deterministically as the lexicographic minimum of
the first frame that had any — was present in **every frame of phase A in
both runs**, and in run 2 in every frame from 96 to 947, spanning boot, the
stationary hold, the block change and the walk. §3.1's persistence claim is
confirmed against the running game, not merely against `javap`.

Worth stating rather than rounding away: it is not 100%. Even with literally
no input, roughly 0.4 of ~1,230 tuples (about 0.03%) turn over per frame.
The probe does not establish what those are; frustum-edge sections and
translucency resorts are both plausible and neither was isolated.

**Q2 — when the player moves or a block changes, do handles get replaced,
and can the layer tell?** Handles are never replaced, and what happens
instead is detectable, but only through a hook this document had not costed.

- **Zero `vkDestroyBuffer` calls on terrain-backing buffers, in either run.**
  Zero handle recycles. The 280-block teleport in phase D — which removed a
  mean of 48.6 tuples per frame at its peak and cut the drawn set from ~1,235
  to ~457 — freed nothing. §3.1(2) explains why: there is nothing per-section
  to free.
- **A block change is visible at draw-record time.** In run 1, 1.4 s after
  the `/setblock` acknowledgement, a single frame (595) swapped **25 tuples
  out and 25 in** while the total held at 1,227, and the tracked section was
  among them after 488 unbroken frames. The four frames before and the four
  after had zero churn. That is a remesh, legible in the draw parameters
  alone.
- **But tuple identity does not imply geometry identity.** Run 2's detector
  checks whether a `vkCmdCopyBuffer` lands on the exact vertex bytes the
  tracked draw reads. It fired **3 times**, all during phase D's churn, and
  one sequence is worth quoting in full because it is the case §3.5's cost
  model does not cover: the tuple `(vb, ib, type=UINT32, first=0, count=30,
  base=689639)` was drawn at frame 953; at frame 955 a 560-byte copy landed
  at offset 19,309,892 — `689639 × 28`, the first byte of that draw's own
  vertices, for exactly its 20 vertices; and **the identical tuple was drawn
  again at frame 956**, and again at 958. A capture taken at 953 and reused
  at 956 would have been describing different bytes with every field of
  §3.2's tuple unchanged.
- **Can the layer tell? Yes, two ways, and they are not equivalent.**
  `vkCmdCopyBuffer` carries destination buffer, offset and size; the probe
  intercepted all 6,922 of them across both runs and range-matched them
  against a live capture. Separately, in all three observed overwrites the
  tuple also left the drawn set in that same frame, so a tracker that
  re-derives the whole set every frame would have seen *something*. What the
  probe cannot do is rule out the fully silent case — an overwrite of a
  section whose tuple never leaves the set — because **it range-checks one
  section at a time**, and the other ~1,230 captured tuples in each frame
  were not watched. "3 overwrites" is a count on a sample of one, not a rate.
  *(§3.6.1 has since watched every capture; the rate and the fully silent
  count are there, and this bullet is left as it was measured.)*

**Q3 — how many distinct section draws are in a frame?** Measured, where
§3.5 had only an order of magnitude from label counts:

| | run 1 | run 2 |
|---|---|---|
| Max terrain `vkCmdDrawIndexed` in one frame | **1,240** | **1,354** |
| Mean while stationary | 1,227 | 1,235 |
| Distinct vertex buffers behind them | 2 | 2 |
| Distinct index buffers behind them | 1 | 1 |
| Terrain draws issued as `vkCmdDraw` | 0 | 0 |
| Terrain draws issued as `vkCmdDrawIndexedIndirect` | 0 | 0 |
| Terrain indexed draws whose binds the probe did **not** see | 0 | 0 |

The last three rows are the completeness check, and they are why the first
row can be read as a count rather than a lower bound: terrain draws nothing
non-indexed, nothing indirect, and there is no terrain draw the probe
failed to resolve to a bind. §3.2's "a captured draw is already a plain
indexed triangle-list draw" is confirmed at the Vulkan level, not only from
`RenderPass$Draw`'s record shape.

**Caveats, so these numbers are not read wider than they are.** This is one
world, one resolution, one render distance, on lavapipe. 1,240–1,354 is that
configuration's number, not Minecraft's. The absence of handle recycling is
unfalsifiable here in the strict sense — nothing was destroyed, so no driver
ever had the opportunity to reissue a handle — and recycling is driver
behaviour, so a different ICD proves nothing either way about it. The
28-byte vertex stride the overwrite detector needs is this probe's one
inference (from §2.6's verified attribute list, since the layer would need a
`vkCreateGraphicsPipelines` hook to observe a stride); the probe checks its
own assumption by tallying writes that are not a whole number of vertices,
and that tally was zero, with the independent 112-byte GCD in §3.1(3)
agreeing.

**Cost, in hindsight.** The estimate said "small-to-medium; three new hooks."
It took ten: the three named, plus `vkCreateBuffer`/`vkDestroyBuffer` (sizes,
and the only signal a handle ever dies), `vkCmdCopyBuffer`/`vkCmdUpdateBuffer`
(the in-place case, which is the finding), `vkCmdDraw`/`vkCmdDrawIndexedIndirect`
(counted only, so a zero indexed-draw count would read as "terrain draws some
other way" rather than "the probe is broken"), and `vkQueuePresentKHR` for a
frame boundary that does not depend on a second inference. No new manifest or
contract surface, as specified.

#### 3.6.1 Follow-up, run: every capture watched, and what "silently stale" turned out to be

*Added after §4's first named next step — the byte-range invalidation
tracker — was built and run. Everything in §3.6 above is kept as it was
measured; this subsection is what changed when the range check stopped
watching one section and started watching all of them.*

**What was built.** `crates/vk-layer/src/capture_tracker.rs` is the reusable
part, deliberately free of Vulkan calls, globals and logging so a future
shadow pass can consume it: a capture table keyed by the full draw tuple
(both bind offsets included), each capture holding two byte extents. The
**index extent** is exact arithmetic from the bound index type. The **vertex
extent**, `[vertexOffset + baseVertex × 28, + indexCount / 6 × 4 × 28)`, is
derived, not observed: it assumes the indices come from Mojang's shared
quad-index buffer under §3.2's `QUADS` topology, exactly as §3.6 did — the
tracker never reads index contents, and a draw that is not a whole number of
quads is held as untrackable and never offered as valid. Per `VkBuffer`,
valid extents sit in a start-ordered set whose scan is bounded by the
longest extent on that buffer, so **every** `vkCmdCopyBuffer` and
`vkCmdUpdateBuffer` region is checked against every live capture
(`vkCmdFillBuffer` and `vkCmdCopyBuffer2` are hooked too, so they cannot be a
silent bypass). An overlapping write invalidates; drawing the same tuple
again re-validates (the game has just vouched for the new bytes); destroying
a buffer drops every capture naming it on either side. A consumer reads
`valid_captures()`; the diagnostic counters stay in `geometry_probe.rs`. It
is still observation-only, and still never handed out unless
`FERRIDIAN_GEOMETRY_PROBE` is set — now pinned by a unit test that asks
`vkGetDeviceProcAddr` for every probe hook name with the variable unset.

Host-side, the interval logic has 16 unit tests (partial overlaps at both
ends, adjacent-not-overlapping writes, multi-region copies, the same tuple
redrawn after an overwrite, buffer destroy, nested captures, and a
brute-force oracle over a few thousand random captures and writes), plus
probe-level tests for submit ordering and the silent/churn/off-screen
classification, plus two hook-level tests that drive the real `extern`
copy and submit hooks through a fake dispatchable handle. Thirteen
deliberate sabotages — the end bound off by one either way, a vertex extent
one vertex short, the copy hook checking only its first region, the submit
hook replaying only its first command buffer, invalidating only the first
overlapped capture, dropping the scan's length bound, no revalidation on
redraw, destroy checking only the vertex side, writes applied at record
time, the silent test ignoring frame N−1, stale captures left in the index,
and the disarmed-guard removed — each made at least one test fail.

**The ordering assumption, and whether it matters for this game.** A
recorded copy takes effect when its command buffer *executes*, not when it
is recorded. The tracker does not assume the two orders agree. Each command
buffer's draws and writes are logged in recording order and applied to the
authoritative tracker when the buffer reaches `vkQueueSubmit`/
`vkQueueSubmit2`, in submission order, with secondaries spliced in at their
`vkCmdExecuteCommands`. That is sound on one queue for any copy/draw pair the
game itself separates with a barrier — which is the only case in which the
game's own draw reads defined bytes. Across queues submission order is not
execution order (semaphores are), but the layer only sees the game render on
one queue. A second tracker fed the same events at *record* time measured
whether the distinction matters here. It does not, in either run:

- the two models' valid sets **never differed in any of 2,565 frames**;
- the game submitted **three command buffers in two `vkQueueSubmit`s, every
  frame**;
- **11,879 of 11,881** arena copies were recorded in the *same* command
  buffer as that frame's terrain draws, *after* them, and **none** was in a
  command buffer submitted after a draw-carrying one. Uploads recorded in
  frame N therefore execute after frame N's terrain draws and are first read
  by frame N+1's.

So recording-time tracking would have been correct for 26.2 as it submits
today, but that is an observed property of its submission pattern, not a
guarantee, and the tracker does not lean on it. It also bounds the one
hazard a consumer recorded into the game's own command buffer would face —
a write recorded later into a different buffer that is submitted first: zero
occurrences.

**Method.** Two fresh sessions under the same harness, container, 854×480
lavapipe, render distance 16, and the same five announced phases, with two
deliberate differences from §3.6's runs. Each created a fresh world from the
harness's fixed seed (`--fresh-world`), because the save §3.6 left behind
loaded with the player dying from phase D's +40 teleport; and a `/gamemode
creative` step was added before phase A so that fall is no longer lethal (a
dead player cannot open chat, which is plausibly why §3.6's run 2 lost its
phase E marker). Both runs completed all five phases. The throwaway driver
was again a copy of the harness under `target/`; the harness is unchanged.
Every completeness check from §3.6 reproduced: two vertex buffers and one
index buffer in every frame; zero unbound, non-indexed or indirect terrain
draws; zero destroys of terrain-backing buffers; every arena write a
`vkCmdCopyBuffer` (no update, fill, or copy2 ever touched one); a GCD of
exactly 112 bytes and zero copies that were not a whole number of 28-byte
vertices across 5,818 and 6,063 copies; and every terrain draw a whole number
of quads, so zero untrackable captures.

**Results, per phase, run 1 / run 2.** "Silent" is §5's fully silent case:
a valid capture whose bytes were overwritten in frame N while its tuple was
drawn in N−1, N **and** N+1 — the drawn set never changed, so diffing it
every frame would have noticed nothing. "Churn" is an overwrite of a capture
that was on screen but whose tuple entered or left the set within N−1..N+1,
which a set diff would flag. "Off-screen" is an overwrite of a capture not
drawn in N−1 or earlier in N.

| Phase | Frames | Arena copies / frame | Invalidations / frame | Silent | Churn | Off-screen | Valid but not drawn this frame (mean) | Tracker CPU / frame, mean (p99) |
|---|---|---|---|---|---|---|---|---|
| Boot (join + 45 s settle) | 360 / 337 | 6.1 / 7.4 | 2.7 / 3.7 | 9 / 21 | 366 / 551 | 584 / 674 | 26 / 23 | 158 (811) / 169 (455) µs |
| A — stationary | 198 / 187 | 1.2 / 1.5 | 1.1 / 1.5 | 1 / 0 | 16 / 20 | 205 / 256 | 52 / 55 | 181 (381) / 181 (534) µs |
| B — `/setblock` | 145 / 143 | 1.5 / 1.4 | 1.4 / 1.4 | 2 / 4 | 16 / 10 | 192 / 183 | 59 / 62 | 211 (451) / 192 (332) µs |
| C — walk | 174 / 151 | 0.9 / 1.6 | 0.8 / 1.5 | 0 / 3 | 5 / 24 | 138 / 201 | 66 / 64 | 198 (341) / 219 (544) µs |
| D — `/tp ~200 ~40 ~200` | 261 / 232 | 10.9 / 11.5 | 7.3 / 7.6 | 10 / 3 | 889 / 920 | 1,019 / 832 | 903 / 934 | 160 (723) / 201 (1,263) µs |
| E — stationary again | 198 / 179 | 0.9 / 0.9 | 0.7 / 0.8 | 0 / 0 | 7 / 6 | 140 / 137 | 960 / 991 | 172 (291) / 207 (363) µs |

What that says, in order of how much it matters to a shadow pass:

1. **The fully silent case exists, and it is rare and specific.** 22 and 31
   across the two runs — 13 and 10 outside boot, roughly one every 75–90
   frames, and 0.6–0.8% of all invalidations. Run 2 logged each one with its
   write (run 1 predates that logging): **all 31 were exact in-place
   re-uploads** — the copy covered precisely the capture's vertex extent,
   same `baseVertex`, same size. A set diff cannot see these; the byte-range
   check sees every one. What the tracker cannot say is whether such a
   re-upload is the *same* section with new contents (a lighting or
   neighbour remesh with an unchanged quad count) or a *different* section of
   the same size reusing the slot — the tuple is identical either way.
2. **Most invalidations land on captures nobody is drawing.** 88–96% of
   classified overwrites in phases A, B, C and E (about half during the
   teleport) hit a capture not drawn in N−1 or N: the arena reuses the slots
   of sections that left the drawn set. A consumer that only re-issues
   tuples the game drew this frame never needs these. A shadow pass does —
   it wants exactly the sections the camera cannot see — and for it only
   byte tracking can tell a stale off-screen capture from a good one.
3. **Byte validity is not world membership.** After the teleport, ~900–990
   captures per frame stayed byte-valid while not being drawn: sections 280
   blocks back whose arena slots simply had not been reused yet. A shadow
   pass trusting `valid_captures()` alone would rasterize them. Bounding by
   recency (`valid_drawn_since`; the per-frame line uses 60 frames as an
   illustration, not a tuned value) brings the offered set back to ~1,250
   against ~1,225 drawn. Choosing that bound is consumer policy the tracker
   deliberately does not make.
4. **It is per-copy work, not a flood.** 0.7–1.6 arena copies per frame
   outside the teleport, ~11 during it, 55 at the single worst frame. Not one
   write ever landed on an index extent; every invalidation was vertex-side.
5. **The cost is measurable and small, on lavapipe.** 160–220 µs of CPU per
   frame for the authoritative tracker — replaying ~1,230 draw upserts plus
   each copy's interval query, timed once per submitted command buffer —
   with p99 ≤ 1.3 ms and a worst frame of 2.3 ms, against lavapipe frames of
   120–210 ms: 0.10–0.15%. Not in that number: the record-time event log (a
   mutex and a `Vec` push per draw) and the record-order comparison tracker
   (diagnostic only, untimed). On a real GPU's ~16 ms frame the same CPU
   time would be roughly 1–1.5% of the render thread's budget — an
   extrapolation, because lavapipe's rasterizer competes for the same cores
   the measurement ran on.

**Caveats.** Two runs, one seed, one resolution, one render distance, one
ICD. The fresh world, creative mode, and different spawn location mean the
absolute counts are not comparable to §3.6's three tracked overwrites, only
the mechanism is. A classification resolves at the end of frame N+1, so at a
phase boundary one frame's worth can land in the next phase. Host writes
through mapped memory remain invisible to any command hook: the copy
evidence says uploads go through `vkCmdCopyBuffer`, but a `memcpy` into a
mapped arena would not show up here at all. And the vertex extent's
quad-index derivation is still an assumption checked only indirectly, by the
zero-untrackable and 112-byte-GCD results.

## 4. Recommendation

**Prototype 3b's shadow-map-only slice as the primary path — it is still the
only route to real geometry, real depth, and anything beyond a
primitive-bounded normal. But elevate 3a's fragment-shader-only signals
(albedo, lighting, material proxy — §2.3's first three rows) to be
prototyped in parallel at equal priority, not as a lower-priority probe run
"if there's time." §2.6's cross-version data is why: it moved this
recommendation, genuinely, for a defined slice of 3a, while leaving the rest
of the original reasoning intact. Both revisions — the §2.3 capability
correction and this one — are stated plainly below rather than folded
silently into a rewritten conclusion.**

An earlier draft of this document concluded that 3a could never reach a
per-fragment normal "at any level of engineering effort," and used that
alone to prefer 3b. A second, independent `javap` run reproduced the
vertex-format and shader-interface findings exactly, and showed that
specific conclusion overreached: §2.3 (corrected) shows 3a can structurally
reach real albedo, a real lighting term, a coarse material proxy, and even a
real, if primitive-silhouette-bounded, geometric normal — via a patch that
adds a position varying and takes its screen-space derivative. None of that
is prototyped; it's inferred from a verified shader interface, not a
running result. But it is a materially bigger yield than "nothing," and the
original recommendation cannot lean on a capability gap that isn't actually
there.

What survives §2.3's correction, unchanged and independent of it: **§2.4's
fragility argument doesn't care which signal 3a is chasing, in the sense
that Blaze3D compiles plain-text GLSL assets to SPIR-V at runtime and
constructs its pipeline objects through internal, unversioned bytecode with
no external hook points.** §2.6 now confirms this outright rather than
inferring it: every checksum in the four-jar comparison differs, so there is
genuinely no version to pin a byte-level patch against, ever. That much of
§2.4 is stronger evidence than the original draft had, not weaker.

**What §2.6 changes is *which patches* that foundation problem actually
condemns.** It does not condemn all of them equally, and treating it as if
it did was the recommendation's remaining overreach. A patch that (a) would
key on only the terrain shader's *declared* interface — findable via the
reflection code `pack-format` already has (§2.2), not yet exercised against
a real compiled terrain module — and (b) never touches
`RenderPipeline.Builder` calls, only the GLSL text of
`terrain.vsh`/`.fsh` themselves, survived two of the three real transitions
examined with zero required changes and would need a mechanical recompile,
not a redesign, at the third. That is §2.3's albedo, lighting, and
material-proxy rows exactly — and, separately, the derivative-normal patch
specifically because it forwards `Position` rather than reading the
`Normal` attribute that turned out not to survive the major jump. A patch
that touches pipeline construction directly — to add a real second
attachment via `ColorTargetState`, or a new resource via `BindGroupLayout`
— is the one §2.6 shows breaking hard at the major jump, and not merely by
being differently shaped: the classes it would need
(`BindGroupLayout`, `PrimitiveTopology`) did not exist at all before it.

Route 3b's missing pieces remain, as before, ordinary engineering against a
stable, already-public API surface — persistent buffers and standard
indexed draws, now verified not only against Blaze3D's own classes but
against two live sessions of the running game (§3.6): buffers that are never
destroyed at all, and draws that are already plain indexed triangle lists
with nothing indirect and nothing unaccounted for. §3.6 also corrected the
shape of the invalidation work this route needs, from a lifetime tracker to
a byte-range one, which is a change of mechanism rather than a change of
order of magnitude — it does not move this comparison, and it would have
been found the expensive way if the probe hadn't been run first. Either way
this is not a moving, internal, unversioned target. That comparison still
favors 3b for anything this route cannot reach at all: real geometry, real
depth, an authored normal, temporal reuse. It does **not** still favor 3b
for the narrow slice — fragment-shader-only signals, reflection-keyed,
pipeline-construction untouched — that §2.6 just measured as durable. Runway
for a fast, low-maintenance win exists there in a way the original
"foundation problem, not a data-availability problem" framing didn't leave
room for, and the honest thing to do with that is act on it, not fold it
back into the same recommendation unchanged.

Within 3b, shadow-map-only is the pragmatic middle path the roadmap's own
Tier 3 section gestures at without naming: it shares 100% of the hardest
new piece (layer-side geometry capture, §3.1/3.3) with the full G-buffer
effort, but defers the two most speculative and highest-total-cost pieces
(multi-target material output, temporal reuse) to later. It converts
`packs/reference`'s existing, self-documented compromise — a screen-space
contact-shadow approximation, explicit about being one — into a real
shadow map, which is plausibly the single highest-visual-impact capability
this document costs out anywhere. Nothing in §2.6 touches this argument;
3b's shadow-first slice remains the primary path precisely because 3a, even
at its most durable, cannot reach depth or true geometry at all.

**Concretely**: §3.6's one-section capture probe has now been run, and 3b's
shadow-map-first plan survived contact with a real frame — with one
correction to *what* the layer has to watch, not to whether it can. The next
two steps are therefore a byte-range invalidation tracker on top of the
probe's existing `vkCmdCopyBuffer` hook (§3.4's rewritten second row, and
the one piece §3.6 sized and this document had not), and — in parallel, not
after — a hand-patched `terrain.vsh`/`.fsh` prototyping §2.3's
albedo/lighting/material-proxy signals and, separately, the two-shader
derivative-normal patch. That 3a prototype settles the one thing §2.6 could
not: whether a patched shader compiles and renders correctly at all, on real
hardware, through the game's own runtime `shaderc` pipeline — §2.6
established what the *interface* looks like release to release, not whether
writing to it actually works.

*(The first of those two steps is built and has been run — §3.6.1. It found
the fully silent overwrite rare but real, every one it logged an exact
in-place re-upload, and the order in which the game records and submits its
uploads harmless to a record-time tracker; it also found that byte validity
alone over-offers ~900 stale off-screen sections after a teleport, so a
shadow pass still needs a recency or world-position bound on top.)*

**Revision after that 3a prototype ran (§2.3, "Prototype, run").** The
"Concretely" paragraph above is kept as written. Half of what it said the prototype would
settle is now settled, and half is not:
- **Settled.** A hand-patched `terrain.vsh`/`.fsh` compiles through the
  game's own preprocessor, `shaderc` and rebinding. It renders exactly the
  signals §2.3 claimed: albedo, lighting, material proxy and a derivative
  normal, each against an independent CPU reference. The game's own
  `fragColor` is left bit-identical.
- **Better than claimed.** The derivative normal does not degrade at
  primitive edges at all. Its worst pixel is 2.4e-3° from the face normal,
  at creases and silhouettes as much as in face interiors.
- **Not settled.** None of this has run on real hardware, which here means
  lavapipe only. Nor has any of it run through the game's own pipeline
  creation.

The recommendation does not move. The prototype removes the risk that the
patch itself would not work. It does not touch the larger cost §2.2
itemises: putting the extra attachments into the game's pipeline and pass,
plus SPIR-V editing if the layer does the patch.

So the next 3a step is the live one. First, override `terrain.vsh`/`.fsh`
in the running game. That is plausibly a resource-pack core-shader override
(*inferred*, not tried). It would confirm that the game accepts the patched
shader, and that `fragColor` is unchanged in a real frame. Only then would
the layer-side attachment work of §2.2 be worth starting.

## 5. What this does not settle

Named plainly, per the brief, rather than glossed over:

- **Cross-version stability data for 3a now exists (§2.6) but only for four
  jars.** Three point-release transitions plus one major jump is a real
  sample, not a guess, but it is still `N=3`. The one break observed lines
  up with a version this repo already knows carried a deliberate internals
  overhaul (the experimental Vulkan backend); whether *routine* major
  version bumps break the terrain interface as reliably as this one did, or
  whether a future point release could just as easily rename an attribute
  for unrelated reasons, is not established by a single major-jump data
  point. Re-running `tools/mc-shader-diff/compare-terrain.sh` against each
  new Minecraft release is how this gets less uncertain over time, cheaply.
- **None of §2.3's per-signal capability table has been prototyped, and §2.6
  does not close this gap.** §2.6 establishes that the terrain shader's
  *declared interface* a reflection-keyed patch would key on is stable
  release to release (mostly); it says nothing about whether such a patch
  actually compiles and renders correctly through the game's own runtime
  `shaderc` toolchain. The albedo/lighting/material rows and the
  derivative-normal row are all inferred from a verified shader interface
  plus ordinary GLSL/SPIR-V derivative semantics (`dFdx`/`dFdy` giving an
  exact per-primitive tangent, degrading at a 2×2-quad boundary) — nobody
  has actually written and run a patched two-shader pipeline against this
  codebase or this game to confirm it. This is the single biggest gap
  between "argued" and "known" in this document, and it's cheap to close
  relative to everything else here: a standalone GLSL/SPIR-V experiment (no
  layer changes needed) that patches
  `terrain.vsh`/`.fsh` by hand, compiles with the same `slangc`/`shaderc`
  toolchain, and checks the derivative normal against a known cube's faces
  would settle it before any layer-side interception work is justified.

  **Update: that experiment has been run, and this gap has narrowed rather
  than closed.** The bullet above is kept as it was argued. §2.3's
  "Prototype, run" has the details.

  *Confirmed by measurement:*
  - The patch compiled with the game's own `shaderc`, preprocessor and
    Blaze3D rebinding, not with `slangc`.
  - Albedo, lighting and the material proxy are correct on every checked
    pixel.
  - Albedo and lighting are each bitwise independent of the other's inputs.
  - The derivative normal is within 2.4e-3° of the analytic face normal
    everywhere.

  *Refuted by measurement:* the "degrading at a 2×2-quad boundary" claim
  above. Quads that straddle a crease, a silhouette, a UV seam or the
  triangle diagonal are as exact as face interiors.

  *Found that nobody had argued:* Blaze3D numbers fragment outputs by the
  order in which they are first written. A patch therefore has to store its
  outputs after `fragColor`, or it takes over the game's only colour
  attachment.

  *Still open:*
  - whether the patch works in the live game, through its own pipeline
    creation and command buffers;
  - how the extra outputs reach an attachment that the game's one-target
    pipeline does not declare;
  - whether a layer, which only ever sees SPIR-V, could make the same edit;
  - any driver other than lavapipe;
  - the RGSS sampling path, mips, cutout discard and translucent blending;
  - any version other than 26.2.

  The tests cannot run in CI, because the shaders cannot be committed, so
  nothing keeps re-checking this automatically.
- **No timing data exists for either route.** §3.5's "another ~1,200 draw
  calls per frame" is now a measured multiplicand, but what re-recording
  them *costs* is still a structural argument, not a profiled frame time.
  §3.6's probe is observation-only by construction, so it could not produce
  this; getting a real number needs an actual rasterization prototype.
- **How often a capture goes silently stale, across all sections rather than
  one.** §3.6 established that the failure exists — a `vkCmdCopyBuffer`
  landing on exactly the bytes a still-valid captured draw reads, three
  times in run 2 — but its range check watches a single tracked section at a
  time, while each frame carried ~1,230 other captured tuples it did not
  watch. Three is a count on a sample of one, not a rate. Widening the range
  check to every live capture is the obvious next probe iteration and is
  cheap (an interval map instead of a single range); it is also exactly what
  the §3.4 invalidation tracker needs anyway, so it gets built regardless.
  *Now measured (§3.6.1):* with every capture watched, 22 and 31 fully
  silent overwrites in two runs (13 and 10 outside boot; about one every
  75–90 frames; under 1% of all invalidations), and in the run that logged
  them, every one was an exact in-place re-upload of the capture's vertex
  extent. What this still does not settle: whether such a re-upload is the
  same section with new contents or a different section reusing an
  equal-sized slot (the tuple cannot tell them apart, and the layer does not
  see the section origin); whether host writes through mapped memory ever
  touch the arena (no command hook can see them); and whether a
  non-lavapipe ICD, another seed, or a longer session moves the rate.
- **Whether handle recycling can happen at all.** §3.6 reports zero
  recycles, but that is unfalsifiable as stated: nothing was ever destroyed,
  so no driver ever had the opportunity to reissue a handle. Reuse of a
  numeric `VkBuffer` value is ICD behaviour, and both runs were on lavapipe.
  If a future Minecraft version does start destroying section buffers, the
  probe's recycle detector is already in place to catch it, but nothing here
  says what a different driver would do.
- **Whether §3.6's numbers generalise past one configuration.** One world,
  854×480, render distance 16, lavapipe, two runs. The shared-arena
  behaviour is Blaze3D's and above the driver, so it ought to be
  ICD-independent, but "ought to" is the marker this document uses for
  inference and it is the right one here.
- **Whether a second color attachment on the terrain pass would cost
  anything measurable on real hardware** (bandwidth, tile memory pressure on
  mobile-style GPUs) was not measured — this document only establishes that
  none currently exists and that Blaze3D's API doesn't prevent adding one.

## Cross-references

- `QUALITY-ROADMAP.md` §2 Tier 3 — the question this document answers
- `docs/src/internals/pack-capabilities.md` — the audited capability
  surface this document extends with layer-side and Blaze3D-side evidence
- `PORT-GAP-ANALYSIS.md` — what an Iris port costs once a G-buffer exists
- `crates/vk-layer/src/lib.rs` — every current interception point, cited
  directly throughout §1-3
- `crates/vk-layer/src/geometry_probe.rs` — §3.6's committed,
  observation-only capture probe, and the source of §3.1's and §3.5's live
  numbers; arm it with `FERRIDIAN_GEOMETRY_PROBE=1` on a
  `ci/run-live-client.sh` run to reproduce them
- `crates/vk-layer/src/capture_tracker.rs` — §3.6.1's all-captures
  byte-range tracker: pure, host-tested, and the piece a shadow pass would
  consume; `geometry_probe.rs` feeds it in submission order
- `packs/reference/shaders/shadows.slang` — the screen-space shadow
  approximation §3.4's shadow-map-only proposal would replace
- `tools/mc-shader-diff/compare-terrain.sh` — the script behind §2.6's
  four-jar comparison; re-run it against each new Minecraft release
- `tools/mc-terrain-patch/build.sh` and
  `crates/testkit/tests/mc_terrain_patch.rs`: §2.3's 3a prototype.
  - The script hand-patches the real 26.2 terrain shaders and compiles
    them through the game's own Blaze3D classes and `shaderc`.
  - The test renders the results and measures each signal against a ray
    cast.
  - The test skips unless the script has been run against a local 26.2
    jar.
