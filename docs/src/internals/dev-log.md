# Development log

The running status notes that used to live in the README, kept as a record
of how the engine got here and why. Newest work is in the git history.

## Status (2026-07): M2 closed visually — the reference pack composites on-screen over a live Minecraft's frames, fed by real camera state

M0 (walking skeleton) and M1 (safety net) are done: golden-image harness with
blessed lavapipe baselines (`mise run golden-bless`), upstream-watch doing
jar→classfile-signature extraction live-tested against real 26.2/26.3 jars
(it caught Mojang's `blaze3d`→`renderpearl` move in the 26.3 snapshots),
four fuzz targets (which evicted panicky rspirv from the untrusted path),
and a nightly Miri/ASan/sync-validation workflow.

M2, everything provable without a live game: the layer runs under the real
Vulkan loader beneath VVL with per-object dispatch tables (proven with two
concurrent instance+device stacks), intercepts debug-utils labels and
classifies render passes against the contract's anchors, and **composites
its own draw inside the game's render pass** — pixel-verified, and only
into classified passes; Unknown is forwarded untouched. M3's hot reload is
closed end to end: `packc serve` watches, rebuilds, and atomically publishes
artifact generations; `engine::pack::PackWatcher` consumes them (exactly-once
per generation, torn-read guarded, artifacts treated as untrusted input),
proven by a testkit round-trip that puts every reloaded module on a real
device under validation. And loaded packs now **execute**: `engine::exec`
re-reflects each module and wires descriptors by name (shader binding
`game_depth` ↔ manifest resource `game_depth` — mismatches are load-time
errors, not runtime surprises), and `vk-rt`'s `PackExecutor` instantiates the
plan (intermediate images, descriptor sets, one fullscreen pipeline per pass)
and replays the schedule writers-before-readers. The four-pass reference pack
— screen-space shadows → deferred lighting → volumetric fog → composite —
runs end to end on lavapipe under validation: synthetic game frames in,
correctly lit and fogged pixels out, deterministic across replays — and the
composite is pinned as a golden image, so any unintended shift in any pass
fails the build. Packs mix pipeline kinds now: the volumetric pass is a
**compute dispatch** (reflection reads the workgroup size and storage-image
bindings straight from the SPIR-V word stream; the executor barriers the
output between `GENERAL` and sampled around each dispatch), and converting
it from fragment to compute reproduced the blessed golden byte for byte.
**Executor v1 is now complete**: graphics passes can write multiple render
targets (reflection reads `SV_TargetN`'s attachment locations, the planner
holds them against the manifest's declared outputs in order, the executor
builds one attachment/blend-state per target), each input samples through
a per-pass declared filter (`filters = { name = "linear" }`, nearest by
default — the only mode legal on every depth format), and every pack
allocation — intermediates, the camera buffer, compositor taps — comes from
a shared `gpu-allocator` instance per device rather than one dedicated
`vkAllocateMemory` per resource. Packs
now read per-frame state through the contract's `camera` uniform block
(std140, one field table drives the Rust encoder and the generated Java
mirror), and the executor owns the buffer — updates are proven live
on-device. **The shim → layer camera transport now exists**: the same
std140 field table also drives a generated `NativeBridge` (JNI native
declarations — one setter, one getter per field), the layer receives
published values into a small process-global store
(`ferridian-vk-layer::camera_transport`), and the compositor reads through
it every frame instead of a hardcoded constant. Proven end to end by a real
JVM — not a stand-in — loading the actual cdylib and calling the actual
generated `NativeBridge.java` via `System.load`, publishing values and
reading them straight back. And real Minecraft-side capture now feeds it:
the shim's `CameraPublisher` polls the live game for sun angle (26.2's
environment-attribute probe), world time, and clip planes, and the layer's
compositor consumes them on real frames (see the visible-composite status
below). And the
layer↔executor seam is closed: with a pack artifact armed (`FERRIDIAN_PACK`),
the layer tracks the app's views/framebuffers/render passes, and at the end
of the world-final classified pass taps its color+depth attachments, runs
the pack over them (`vk-rt::PackCompositor`), and writes the composite back
into the app's own color attachment — later passes (hand, GUI) draw on top
untouched, the embedded overlay is replaced outright, and attachment
turnover (resize-shaped) invalidates and rebuilds cleanly. Proven end to end
on the real loader: the reference pack lights and fogs an intercepted
game-shaped frame, non-trigger and Unknown passes come back byte-identical.
Hot reload reaches through the layer too: a `PackWatcher` over the armed
directory is polled at the composite trigger, and a newly published
generation swaps compositors between frames (proven live — an
inverted-composite generation 2 flips the very next frame; a corrupt
generation 3 leaves it running). The Fabric shim builds against live Maven
(MC 26.2, loader 0.19.3, Loom 1.17.14, JDK 25) and CI rejects
contract/codegen drift.

The layer's attachment coverage now reaches beyond the classic render-pass
path: `vkCreateRenderPass2`/`vkCmdBeginRenderPass2{,KHR}`/
`vkCmdEndRenderPass2{,KHR}` classify and composite exactly like
`vkCreateRenderPass`/`vkCmdBeginRenderPass`/`vkCmdEndRenderPass` (same
`VkRenderPassBeginInfo`, same code); `VK_KHR_dynamic_rendering`
(`vkCmdBeginRendering`/`vkCmdEndRendering`) has no render-pass/framebuffer
object at all, so its attachments are resolved directly from
`VkRenderingInfo` at begin time and carried on the active pass (the embedded
overlay skeleton, which builds pipelines against a `VkRenderPass`, simply
stays out of these passes — a real pack's compositor has no such
limitation). And `vkCreateImage` now forces `TRANSFER_SRC` onto
attachment-usage images the app didn't request it for (checked against
`vkGetPhysicalDeviceImageFormatProperties` before patching), so the
compositor's tap-copy works against an unmodified game's own images.
Proving this real-loader coverage surfaced two genuine bugs along the way:
`VK_EXT_debug_utils`'s `Cmd*` label commands are spec-classified as
instance-level despite taking a command buffer, so GDPA-only interception
left classification silently dead whenever this layer sits above
`VK_LAYER_KHRONOS_validation` in the enabled-layers order; and the layer's
own gpu-allocator instance was held by two `Arc` clones that only dropped
*after* `vkDestroyDevice` forwarded to the real device — a use-after-free,
fixed by explicitly dropping both first (the same `ManuallyDrop` discipline
`VkRuntime` already uses).

GPU-assisted validation is unblocked and wired into nightly: every
`VkShaderModule` the codebase creates — pack artifacts, the layer's embedded
overlay, testkit's own render harness — is now single-stage (`packc`
compiles each entry point to its own SPIR-V module via `slangc -entry
... -stage ...`, discovered from a never-shipped combined probe compile),
since a module mixing vertex and fragment entry points is exactly the shape
VVL's GPU-assisted validation refuses to instrument ("Mixed stage shader
module not supported").

The shim is now a multi-module Gradle build: `shim/core` holds the generated
contract and stays loader-agnostic, `shim/fabric` is the Fabric entrypoint
(depends on `core`, embeds its classes directly into the jar task — 26.x
ships unobfuscated, so Loom's usual remapJar-hooked include() mechanism has
nothing to attach to). `shim/neoforge` is the same shape via NeoForge's
ModDevGradle instead of Loom (NeoForge 26.2.0.88, ModDevGradle 2.0.147 —
verified against `maven.neoforged.net/releases`; `neoforge-26.2.0.88.pom`
itself depends on `net.neoforged:neoform:26.2-2`, confirming it's really
built against Minecraft 26.2) and its `@Mod`-annotated entrypoint runs the
same layer bind on NeoForge's `FMLClientSetupEvent` instead of Fabric's
`ClientModInitializer`; `CameraPublisher` is intentionally duplicated rather
than shared, since sharing it would need a third Minecraft-artifact
toolchain in this build (see the comment on `shim/neoforge`'s copy for why
that lost to duplication). Supply-chain: `cargo-vet` is seeded
(`supply-chain/`, every current dependency audited or exempted) and wired
into the `gates` CI job alongside `cargo-deny`.

Most `crates/contract` pass anchors are real now, not `todo/*` placeholders:
harvested live from Minecraft 26.2's actual `VK_EXT_debug_utils` labels by
booting the real client headlessly in-container (no GPU passthrough needed —
Xvfb + lavapipe; recipe below) and grepping the layer's own debug-utils
interception for the strings Blaze3D really pushes. Classification against a
live game is proven this way (real per-frame
`terrain`/`translucent`/`sky`/`entities`/`gui` counts, not testkit's
synthetic anchors); `block_entities`/`particles`/`weather`/`hand` stay
`todo/*` honestly since nothing exercised them in that session.

**The reference pack now visibly composites over real game frames**
(2026-07-15, all three suspects from the previous session resolved). The
root cause of the invisible composite was none of the pass-order guesses:
the volumetric compute pipeline failed `vkCreateComputePipelines` with
`ERROR_VALIDATION_FAILED_EXT` on the game's device, because slangc emits
`StorageImage{Read,Write}WithoutFormat` capabilities for an unformatted
`RWTexture2D` and a real game — unlike testkit — doesn't enable those
optional features (and Mojang's `--vulkanValidation true`, the same flag
that produces the anchor labels, turns validation errors into hard
failures). Fixed by declaring `[format("rgba16f")]` on the storage image.
Finding it exposed a lying success metric: the layer counted "composites"
even when `record_over` bailed on its disabled path — it now returns whether
it actually recorded, and `ferridian_layer_composite_count` /
the `"pack composite recorded"` info line only count real recordings.
Proof is visual and live: a hot-swapped inverted-composite generation flips
the whole world (HUD/hand/clouds still vanilla on top, exactly the designed
seam), the next generation restores it, and a broken generation (probe
shader whose dead-code elimination unbound `game_color`) is rejected at
wire time while the old compositor keeps running. The shim side is real
too: `FerridianShim` now `System.load`s the layer cdylib
(`FERRIDIAN_LAYER_LIB`) and a `CameraPublisher` daemon thread polls
`Minecraft.getInstance()` at tick rate, publishing real sun direction (from
the 26.2 environment-attribute probe), world-clock time, and clip planes
through the generated `NativeBridge` — confirmed flowing in the live run.

The real 26.2 Vulkan frame order (from per-pass attachment tracing, now a
trace-level layer feature): atlas/lightmap upkeep → sky → `Section layers
for opaque` → `Section layers for translucent` → **Clouds → translucent
entity immediate draws** → `Blit render target` → GUI blur post chain →
GUI — every world/UI pass rendering into the *same* 854×480 color
attachment. So translucent is *not* the last world content (clouds and
translucent entities draw over the composite — acceptable, documented on
`composite_trigger`), and Mojang's "blit" is a fullscreen draw into the
same image, not a copy to another target.

Follow-ups tracked toward M2+:

- [x] **Minecraft 26.2's Vulkan backend uses reversed-Z** (proven live: a
  hot-swapped depth-visualizing generation renders sky ≈ 0.0, near ground
  bright) — **fixed**: `linearize_depth` (`packs/reference/shaders/common.slang`)
  assumed conventional depth (`d=0` near, `d=1` far), which made screen-space
  shadows and fog wrong on real frames — dark-ambient-only output even in
  daylight (night is legitimately dark: the sun term goes to zero, and the
  zombie that killed the test player agrees). Reversed-Z is the conventional
  formula with `d -> 1-d`; substituting and simplifying gives
  `near*far / (near + d*(far-near))`, now what `linearize_depth` computes
  (commented with the derivation and a `d=0`/`d=1` sanity check so a future
  reader doesn't have to re-derive which way depth runs). Testkit's synthetic
  `game_depth` fixtures (`crates/testkit/tests/pack_exec.rs`,
  `crates/testkit/fixtures/scene.slang`, the latter shared by the vk-layer
  compositor tests) are reversed-Z too now — each raw depth byte is the
  255-complement of its old value, which is exactly the `d -> 1-d`
  substitution in fixed point, so every fixture reproduces the identical
  view-space distances it did before. Re-blessed inside the pinned Mesa
  container (`mise run golden-bless` equivalent): the composite golden came
  back byte-identical, confirming the substitution is physically exact, not
  just directionally better; all 110 workspace tests plus the 14 testkit and
  15 vk-layer GPU-gated tests pass validation-clean.
- [x] The reference pack has no ambient/skylight floor beyond `0.25*albedo`,
  so nighttime is near-black — **fixed with the sky-ambient route**; the
  lightmap-aware route stays gated on real material taps, which haven't
  landed (the layer still only taps the world-final pass's color+depth). A
  new `sky_ambient(sun_elevation)` (`packs/reference/shaders/common.slang`)
  replaces the flat constant in `deferred.slang`, keyed on
  `camera.sun_direction.y`. The subtlety: `deferred.slang`'s `albedo` isn't a
  true material albedo, it's the intercepted world-final frame — already
  Minecraft's own lit output, which vanilla dims after dark — so a lower
  ambient at night would multiply two darkenings together and land back on
  near-black. The floor instead *rises* at night relative to day (a
  brighter, cool-blue moonlight multiplier) to undo that compounding, with a
  warm horizon band in the elevation-0 crossover for dawn/dusk; high sun
  reproduces the old flat `0.25` grey exactly, so daylight is bit-for-bit
  unaffected — confirmed both by hand (the composite golden's sampled pixels
  match the pre-change values precisely) and by re-running the golden test
  under `FERRIDIAN_BLESS=1` inside the pinned Mesa container, which came back
  byte-identical (same LFS oid) since the only pinned golden is a daytime
  frame. A scratch render sweep (day/dusk/night, day-bright vs
  night-dimmed synthetic albedo, deleted before landing) confirmed the
  actual target: night reads as a legible dim blue-tinted scene rather than
  near-black or a flat grey wash, and dusk reads warm.
  A day-only golden left the whole `sky_ambient` function unpinned — it
  could be gutted or have its lerp flipped and every existing golden would
  still pass, since daylight is invariant by design. Two more goldens close
  that gap: `reference_pack_composite_night`
  (`sun_direction = [0, -1, 0]`, straight down — `sky_ambient`'s `day` and
  `horizon` terms both saturate to 0, pinning `SKY_AMBIENT_NIGHT` exactly)
  and `reference_pack_composite_dusk` (`sun_direction = [1, 0, 0]`, sun
  elevation exactly 0 — pins the day/night crossover, the fiddliest part of
  the function). Both directions keep a zero sun z-component so the
  screen-space shadow march in `shadows.slang` stays horizontal across the
  fixture's flat plateaus, isolating the ambient term from an unrelated
  march-direction artifact. Coverage is verified, not assumed: gutting
  `sky_ambient` to unconditionally return the old flat constant left the
  original day golden green (as expected — that's the whole point of day
  being invariant) while both new goldens failed with a >8000/16384-pixel
  diff, then passed again once reverted.
- [x] Layer-side `vkCreateDevice` feature patching, shipped scoped rather
  than unconditional: when `vkGetPhysicalDeviceFeatures2{,KHR}` reports
  `shaderStorageImage{Read,Write}WithoutFormat` support and the app didn't
  request them (via `pEnabledFeatures` or a chained `VkPhysicalDeviceFeatures2`
  — the two are spec-mutually-exclusive, and both are handled), the layer
  deep-copies whichever shape the app used and force-enables just those bits,
  never touching the app's own memory — the same "patch, but only what's
  checked-supported" idiom `vkCreateImage`'s `TRANSFER_SRC` addition
  established, applied to device features instead of one image's usage
  flags. The judgement call was the scope: this is a `GLOBAL` implicit layer
  (see the manifest), so an unconditional patch would touch every Vulkan
  application on the machine's enabled feature set, not just Minecraft — a
  materially bigger blast radius than an image-usage tweak. Landed gated on
  `FERRIDIAN_PACK` being armed (free to check — the same env var already
  gates pack loading), so every other Vulkan app a user runs sees zero
  behavioural change; `FERRIDIAN_DISABLE_FEATURE_PATCH` opts a pack-armed
  process back out too, e.g. to confirm a pack's own `[format(...)]` fix is
  what's actually making it validate, not this safety net.

  First landing of this got the `VkPhysicalDeviceFeatures2` branch wrong in
  a way worth recording rather than quietly fixing: it checked whether the
  Features2 node was the head of `VkDeviceCreateInfo::pNext` as *this
  layer* sees it, which is never true under a real loader — the Khronos
  loader unconditionally prepends its own `VkLayerDeviceCreateInfo` link
  node(s) ahead of the app's entire original chain before calling any
  layer's `vkCreateDevice`, so that guard silently discarded the patch for
  every app chaining `Features2` instead of using `pEnabledFeatures` —
  which is the normal shape for any engine touching Vulkan 1.1+
  per-version feature structs (`VkPhysicalDeviceVulkan11Features` and
  later require chaining; there's no classic-struct equivalent for them).
  Framing that as an "edge case" in the first draft of this note was wrong:
  it was a bug that defeated the patch for exactly the modern-engine case
  defense-in-depth exists for. Confirmed empirically (not just reasoned
  about) with a real-loader test that chains a bare `Features2` as the
  app's sole `pNext` entry and checks the layer's own patch counters: it
  failed against the original guard and passes now. The fix anchors on the
  loader's own link node instead of the top-level `pNext` — that node's own
  `pNext` is the loader-forwarded head of the *app's* chain (confirmed
  identical across a one-layer and a two-layer stack), and it's already
  loader-owned scratch memory this layer mutates for its
  `VkLayerDeviceCreateInfo::u.p_layer_info` field as standard layer
  protocol — so relinking it to a caller-owned patched copy costs nothing
  extra in the trust model. What's left unpatched is narrower than before
  and now actually deserves the name "edge case": an app that chains
  something *of its own* ahead of its own `Features2` (e.g. a
  `VkDeviceGroupDeviceCreateInfo` first) — rewriting that would mean
  writing to the app's own memory, so it's still declined and logged at
  debug rather than silently spooky.

  Whether Minecraft 26.2 itself needed this fix to matter: the tracked
  `com.mojang.blaze3d.vulkan.VulkanBackend` signature inventory
  (`tools/upstream-watch/data/inventory.toml`, names/types only — no
  decompiled source ever enters this repo) exposes `VK10_FEATURES_STRUCT`,
  `VK11_FEATURES_STRUCT`, `VK12_FEATURES_STRUCT`, and several
  extension-feature constants, all uniformly typed
  `com.mojang.blaze3d.vulkan.init.VulkanPNextStruct`. `VkPhysicalDeviceFeatures`
  itself has no `sType`/`pNext` and can't be chained on its own, so
  representing the VK1.0 struct as one more `VulkanPNextStruct` alongside
  the VK1.1/1.2 ones is a strong (if not certain, since only signatures are
  visible, not the call site) signal that Blaze3D's Vulkan backend builds a
  `VkPhysicalDeviceFeatures2`-headed chain rather than using
  `pEnabledFeatures` — moderate-to-high confidence, not proof. If that's
  right, the original bug would have been dead code against the real
  target application from day one, not just a defensive nicety for
  hypothetical future engines.

  Proven two ways: exhaustive pure-logic unit tests for the pNext-splicing
  cases (already-enabled via either shape, an app's own node ahead of its
  own `Features2`, device-lacks-support — none need a real ICD, since a
  real device that lacks these near-universal features can't be produced
  to order), and real-loader integration tests under the pinned lavapipe +
  VVL 1.3.275 container confirming the patch fires — and stays
  validation-clean — exactly when a pack is armed, stays off otherwise,
  honors the opt-out, and now also fires for a bare `Features2`-only app
  chain, the shape the fix above was for.
- [x] **The reference pack fogs the sky to a flat colour on real frames.**
  Surfaced the moment the reversed-Z fix landed and the live harness ran
  against it. Turned out to be two independent mechanisms, both fixed, plus
  a third still open:
  - `volumetric.slang` marched from the camera to
    `linearize_depth(game_depth)` unconditionally; a sky pixel carries the
    reversed-Z clear value 0.0, which now correctly linearizes to the *far*
    plane (512), and at `FOG_DENSITY = 0.02` that's `exp(-10.24)`
    transmittance — effectively zero — so the sky read as flat, saturated
    fog colour. This is not a regression: before the depth fix,
    `linearize_depth(0)` returned the *near* plane, so the fog pass was
    silently doing nothing at all on sky pixels. Fixed with an
    `is_sky_depth` bail-out (`common.slang`) that skips the march entirely
    on sky pixels — the same sentinel test every pass below now shares for
    "is there a surface here at all."
  - Independently, `shadows.slang`'s occlusion march predicted how far a ray
    toward the sun should have advanced via `expectedZ = origin.z -
    rise*i`. That assumes there is something to march across; a sky pixel's
    depth is the *constant* clear value, so there is nothing to march
    toward, and at sun elevations below the horizon the mismatch between
    `expectedZ` and the (constant) sampled depth happened to satisfy the
    pass's own occlusion test — zeroing `shadow_mask`, and with it the
    volumetric pass's sunlight term, across the *entire* sky. Confirmed by
    an exhaustive depth-code sweep and live at night: before, solid black
    sky; after the same `is_sky_depth` bail-out (full visibility, no
    march), navy sky with visible clouds. This — not the fog saturation
    alone — is what the live harness actually showed as "pure black,"
    which the fog mechanism by itself does not explain.
  - **Resolved, and the "daytime" case was a measurement error.** This was
    left open on the grounds that the live harness's *daytime* frame also
    rendered a black sky at positive sun elevation, which neither mechanism
    above reproduced — an exhaustive depth-code sweep at what were believed
    to be the live camera values found nothing producing exact `(0, 0, 0)`.
    That premise was wrong. The `sun=(-0.807557, 0.58978957, 0.0)` vector it
    rested on came from the shim's `first real camera published` line, which
    fires **once at world join**, long before the screenshot; nothing in that
    capture established what the sun was doing at composite time. Once
    `--time` made the clock controllable and the layer began logging the
    camera at composite time, both ends came back clean against the same
    measurement that originally reported 58.2% exact-black sky:

    | capture | sun at composite time | sky exactly `(0,0,0)` |
    |---|---|---|
    | before the fixes | unknown (join-time line only) | 58.2% |
    | `--time=noon` | `[-0.622, 0.783, 0.0]` | 2.2% |
    | `--time=midnight` | `[0.801, -0.598, 0.0]` | 2.2% |

    The residual 2.2% is identical in both and is the HUD and toast, not sky.
    Midnight's `y = -0.598` sits squarely inside the negative-elevation band
    the self-occlusion bug lived in, so that row is a direct confirmation of
    the fix at the condition that used to fail. There is no evidence for a
    third mechanism, and the speculative one recorded here previously
    (multiplicative relighting crushing an already-dark vanilla sky) is
    withdrawn for want of any observation supporting it.

    The lasting lesson is the one that cost the time: **a screenshot and a
    camera vector read from different moments are not a measurement.**
  - While tracing the self-occlusion mechanism, also found that
    `shadows.slang`'s screen-space march direction used
    `sun_direction.z` to steer the ray, but the shim hardcodes world-space
    `z` to exactly `0.0` (Minecraft's sky rotates about the horizon axis,
    so the sun's path is confined to the x-y plane) — so the march always
    went exactly horizontal across the screen regardless of sun elevation
    or camera facing, never actually toward the sun. Swapped for
    `-sun_direction.y` (the same proxy `packs/ferrous` uses), which at
    least tilts with elevation. Still only a proxy: without a view matrix
    this pack cannot project the sun into screen space at all. The real
    fix is for the contract to publish a sun direction already transformed
    into view space — tracked as its own follow-up below.
- [x] **Derivative normals produce black speckle on alpha-tested foliage.**
  `deferred.slang` reconstructed its normal as
  `normalize(cross(ddy(position), ddx(position)))`, which is all a
  screen-space pass can know — but across a leaf's alpha-test edge the depth
  derivative is a discontinuity, not a surface slope, so the normal is
  garbage and `dot(normal, sun_direction)` lands anywhere. Replaced with
  `reconstruct_normal` (`common.slang`): explicit one-sided neighbour
  sampling on each axis, picking whichever neighbour is closer in depth.
  Measured, not assumed: a live-screenshot comparison was tried first and
  rejected as confounded (vanilla's own leaf texture dominates any
  isolated-dark-pixel count), so the claim rests on deterministic testkit
  fixtures with identical camera and lighting for every run. Standard
  deviation of luma across same-material "leaf" pixels — which should be
  nearly identical on a correctly lit fronto-parallel surface — went from
  **10.33 (naive ddx/ddy)** to **5.63 (first guard)** to **0.00 (current)**.

  The step from 5.63 to 0.00 came from measuring *where* the 5.63 was rather
  than tuning the threshold against it, and the answer was not where the
  first write-up assumed. Replaying the guard on the CPU and splitting the
  leaf pixels by whether it fired showed it rejecting **41.25%** of them
  while the 58.75% it did reconstruct scored a standard deviation of
  **exactly 0.000**. The guard was never failing to detect edges. It was
  giving up while usable information was still a texel further out, giving
  up on both axes whenever either one ran out, and then shading what it gave
  up on through `normalize(-centerPos)` — the view *ray*, which is the
  surface normal of a sphere centred on the eye and no real surface, and
  which under the unit-focal proxy swings through ninety degrees corner to
  corner. Four fifths of the residual variance was that swing *inside* the
  rejected population, not the seam against its neighbours. So the guard now
  searches up to three texels out before abandoning an axis, loses one axis
  at a time (one tangent still pins the normal to everything perpendicular
  to it), and when it truly has nothing falls back to the constant view
  *axis*, which says the same thing without the spurious gradient.

  Two fixtures, because one of them cannot falsify the fix.
  `foliage_edge_depth` is fronto-parallel, so the constant view-axis
  fallback happens to *be* its ground truth and its 0.00 flatters any such
  fallback. `tilted_foliage_depth` recedes down the screen, so a constant
  normal is demonstrably wrong there; measured within a row (one row shares
  one depth code and so one true normal, while the legitimate top-to-bottom
  lighting ramp lives between rows), it went from **4.207** to **1.387**.
  Both pinned with goldens and regression bounds in
  `crates/testkit/tests/pack_exec.rs`.
- [x] **The relative discontinuity threshold does not scale away with
  distance** — recorded because it was a plausible-sounding suspicion that
  the measurement refuted. `threshold = centerZ * NORMAL_EDGE_THRESHOLD`
  grows in absolute terms with depth, which looks like it would let distant
  foliage through the guard. It does not: a pixel's perspective footprint is
  `2 * z * texel` and the threshold is `0.02 * z`, so the maximum admitted
  *slope* is `0.01 / texel` with the depth cancelled out. Rendering a graded
  cutout fixture with the whole scene pushed a hundredfold further from the
  camera leaves the guard's accept/reject decision unchanged on every pixel
  in every band. What the threshold does depend on is screen resolution,
  which is worth knowing but was not what made distant tree lines the worst
  offender — that was fallback density, fine foliage stranding more pixels
  with no immediate neighbour to read, and it is what the widened search
  addresses.

**Where depth-only normal reconstruction actually runs out**, now that the
guard is no longer the limit. These are capability limits, not bugs, and
each names the engine work that would lift it:

- **A cutout's silhouette is not its orientation.** Depth can recover the
  plane a run of leaf pixels lies in; it cannot recover which way the leaf
  is facing, because that information was never written to the depth buffer.
  A leaf quad and a wall at the same distance are indistinguishable to every
  technique in this file. Lifting this needs a real normal or material tap —
  see `docs/src/internals/pack-capabilities.md`, which records that the layer
  taps only the world-final pass's colour and depth, with no G-buffer and no
  history buffer.
- **The reconstruction is single-frame.** With no history buffer there is
  nothing to accumulate a noisy estimate into, so every screen-space pass
  pays full price for its own sampling noise on every frame. The *spatial*
  half of that bill a pack can settle itself, and `packs/ferrous` now does:
  its `ao_mask` is a twelve-tap spiral rotated by a per-pixel hash, and it
  passes through a cross-bilateral `ao_blur_h`/`ao_blur_v` pair — taps
  weighted by linear-depth agreement, on the same edge model the AO pass
  reconstructs normals with — before `composite` reads it. On the pack's
  cutout comb that took within-row luma spread from 0.98 to 0.57 while
  leaking none of the occlusion across a depth step. The *temporal* half is
  still open, and it is the one that needs the contract to change: a history
  buffer would let twelve taps become hundreds.
- **Not a limit: the 1.387 on the tilted fixture.** Worth stating explicitly
  because it would otherwise read as one. That residual sits entirely on rows
  where the fixture's eight-bit depth texture steps a code — sweeping the
  ramp from ten codes across the frame to a hundred puts rows whose code
  matches both neighbours at exactly 0.000 every time, rows where it steps at
  1.88 to 2.32, and the overall figure tracks the proportion of stepping rows.
  A real depth buffer has no such staircase. This one is a fixture artefact
  and the engine roadmap does not need to carry it.
- [ ] Publish a view-space sun direction from the contract so screen-space
  passes (`shadows.slang`) can march toward the sun instead of guessing a
  screen-space proxy from a world-space vector with no view matrix to
  project it through — the shim already has the camera each frame, so the
  transform is cheap; this is a contract change, not a pack change.
- [ ] Switch CI gpu job to the immutable GHCR image tag once `container.yml` has pushed one

**Real-game harness, now a command**: `ci/run-live-client.sh` (or
`mise run live-client`) is the whole recipe above, scripted. One command on
a host with Docker: it builds/reuses `ci/mesa.Dockerfile`, re-execs itself
inside it as your own uid (not root — see below), builds the layer cdylib
and the pack named by `--pack=DIR` (repo-relative, default
`packs/reference`; this is how a second pack like `packs/ferrous` gets
armed instead), boots Xvfb, launches `gradle -p shim :fabric:runClient`
with the layer armed exactly as this section used to describe by hand
(`VK_ICD_FILENAMES` pinned to the container's lavapipe,
`VK_ADD_LAYER_PATH`/`VK_INSTANCE_LAYERS` at a staged dir holding the built
cdylib + manifest, `FERRIDIAN_PACK`/`FERRIDIAN_LAYER_LIB` at that same
cdylib, `FERRIDIAN_LOG`), and drops a screenshot at
`target/live-client/screenshot.png`. `--trace` turns on the per-pass
attachment map; `--gpu` runs on the host's real GPU instead of lavapipe;
`--fresh-world` regenerates the save from scratch (below); `--time=VALUE`
(`day`/`noon`/`night`/`midnight`/a raw tick, default `noon`) sets and
freezes the in-game clock before the screenshot (below).

The original recipe's `apt-get download` + `dpkg -x` + binary-patching
Xvfb's hardcoded `xkbcomp`/`xkb` paths was working around one specific
constraint: a rootless sandbox with no user namespaces, where you couldn't
just `apt-get install` things or write to `/var/lib/xkb`. A normal
Docker host doesn't have that problem — `ci/mesa.Dockerfile` now just
`apt-get install`s Xvfb/xdotool/x11-apps/netpbm alongside the Mesa/VVL/slang
it already pinned, and none of the patching survived the move because none
of it was needed once root (at build time) and ordinary package paths were
back on the table.

The "New World" save was the fragile part worth actually fixing, not just
scripting around: `shim/fabric/build.gradle.kts` hardcodes
`--quickPlaySingleplayer "New World"`, and quickPlay only ever *joins* a
save of that exact name — it has no create-if-missing mode. The harness
can't rename that save (`shim/` isn't this change's to edit), but it
doesn't need to: on first run it drives the vanilla "Create New World" UI
itself via `xdotool` — confirmed live: a missing quickplay target boots to
a "Failed to Quick Play" screen with one button, "Back to World List",
which (empty list) lands straight on "Create New World" with the name
already prefilled — and types a fixed seed
(`FERRIDIAN_HARNESS_SEED`/`--fresh-world`) into the seed field before
creating it. That makes the save's *content* reproducible even though its
name is pinned; a hand-clicked, undocumented seed from whoever ran the
first session was strictly worse than either committing a save (Mojang's
region-file format — generated data we'd rather not carry in a public
repo, in the same spirit as `overhaul.md` §5's decompiled-source
discipline) or hashing one out of thin air on every run (loses
run-to-run comparability). The resulting save lives under
`shim/fabric/run/saves/` like any other Loom run-dir output — already
gitignored (`/shim/**/run`), nothing game-derived gets committed, and
deleting it (or `--fresh-world`) regenerates byte-for-byte the same starting
point.

That world-creation flow used to blind-click through a fixed sequence with
no way to notice it had gotten stuck — and it did get stuck, on a first-run
"Welcome to Minecraft! Would you like to enable the Narrator..." screen that
a brand-new run dir shows before anything else, with every subsequent step
firing its keystrokes at that same unmoving screen and the failure only
surfacing at the very end as a missing `level.dat`. Fixed at the root rather
than raced: the harness now writes `onboardAccessibility:false` to
`options.txt` before the first launch of any kind, so that screen never
renders (Minecraft itself persists this key once the prompt is dismissed —
confirmed live, MC 26.2 — so it's a real, documented option, not a guess).
`ci/mesa.Dockerfile` also installs `flite1-dev`, since a missing narrator
library made that same screen's shape depend on the container's package
set, which a screen-scripted client shouldn't have to know about. And every
click in `ci/live-client-create-world.sh` now asserts the screen actually
changed afterward (mean per-pixel difference across consecutive
full-display captures, calibrated against panorama-animation noise) before
moving to the next step, so a stuck flow now fails immediately on the click
that didn't land, naming what it expected, instead of silently discovering
the problem two minutes later.

The screenshot is this project's primary visual evidence, so the in-game
time it's taken at needs to be an input, not an accident of how long
Gradle/Loom/quickplay happened to take. `--time=VALUE` (`day`, `noon`,
`night`, `midnight`, or a raw tick — `/time set`'s own vocabulary, passed
straight through; default `noon`, chosen specifically so a bare
`ci/run-live-client.sh` lands on an unambiguous "sun is up" capture instead
of whatever the clock happened to read) drives `/time set` through the
in-game chat via `xdotool` once the world has settled, immediately followed
by `/gamerule advance_time false` so the clock stays put through the
settle-and-capture that follows rather than drifting again. Both need
cheats allowed, which can only be set at world-creation time, so
`ci/live-client-create-world.sh` now also turns on "Allow Commands" on the
Create New World screen; a save from before this change won't have it, and
rather than silently capturing at the wrong time in that case, the harness
checks a marker file it writes alongside a cheats-enabled save and tells
you to rerun with `--fresh-world` if it's missing.

Hot reload against the armed dir still works the same way it always did:
`packc serve packs/reference` — note a restarted serve renumbers from
generation 1, which the in-game watcher has already consumed, so touch a
shader once to publish generation 2 before expecting a swap.
- [ ] Release attestations; cargo-semver-checks on publish (still blocked: every workspace crate is `publish = false`)
- [ ] MoltenVK on GitHub macOS runners — real render or capability-lint only? (open question)
- [ ] Photon port permission outreach (human task, before any port work)
