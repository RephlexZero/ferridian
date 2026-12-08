# Getting from `ferrous` to something worth looking at

Written after `packs/ferrous` first ran on a real client on real hardware and
the honest reaction was that it looks bad. It does. This is what that is
actually caused by, and what it would take to fix, ordered by how much of the
gap each step closes.

## 0. It is not the pack

`ferrous` is nine passes of reasonable screen-space technique — sky regrade,
contact shadows, depth-only AO with guarded normal reconstruction and a
cross-bilateral filter, three-pass bloom, a filmic composite. Every one of
those is written about as well as it can be written *given what it is handed*,
and several were measured rather than eyeballed.

What it is handed is this, and this is the whole list:

- `game_color` — one image, **already lit, shaded and composited by the game**
- `game_depth` — reversed-Z depth
- a 352-byte uniform block: sun direction (world and view space), world clock,
  near and far planes, view and projection matrices (and the projection's
  analytic inverse), the previous frame's view-projection product, the
  camera's world position this frame and last, whether the eye is under
  water, and this frame's TAA jitter
- whatever textures the pack ships itself, and whatever it computed last frame

> **Since this was written, all of Tier 1 has landed, and so has Tier 2's
> history half.** The three paragraphs below were written against a 48-byte
> uniform block, no pack textures, no per-pass scale or format choice, no mip
> chains, and no previous frame; that list is updated above, and the tier
> tables further down mark what is built. Everything else in this document —
> including, most importantly, its conclusion — survives the update unchanged,
> because none of what landed touches the wall. The pack has better
> instruments now. It is still photographing a finished photograph.

That is the entire capability surface (`docs/src/internals/pack-capabilities.md`
is the audited version, with per-row evidence). No normals. No albedo. No
material IDs. No shadow map. No per-object motion vectors. Intermediates can
now choose their own format and resolution and carry mip chains, but there
is still nothing in the frame that the game did not already finish drawing.

A pack on that surface is doing forensics. It is looking at a finished
photograph and trying to work out where the light came from. `ferrous`
reconstructs its normals by differencing neighbouring depth samples, which is
why so much care went into what happens at a cutout edge — that guard exists
because the information genuinely is not there, not because the first attempt
was careless.

So the pack is not the bottleneck and rewriting it will not move this. A
better pack on this surface gets a better-graded version of the same
photograph.

## 1. Why "just make it like Complementary" is not a small ask

Complementary, BSL, Photon, Rethinking Voxels, Revelation are not
post-processing. They are **deferred renderers that replace the game's own
geometry rendering**. Under Iris/OptiFine a pack supplies `gbuffers_*`
programs, and the game draws its world *through the pack's shaders*. That
gives the pack, per fragment:

- surface normal, as rendered, not inferred
- albedo separated from lighting
- specular/roughness/metalness from the resource pack's material maps
- a material ID, so water, glass, foliage and emissives can be treated
  differently
- a **shadow map**, because the pack also gets to render the scene a second
  time from the sun's point of view
- a **history buffer**, so this frame can build on the last one

Essentially every effect people actually want is downstream of that list.
Soft shadows need the shadow map. Water reflections need normals and a
material ID. Volumetric light shafts need the shadow map. Coloured lighting
needs albedo separated from light. TAA, temporal denoising, and anything that
looks clean while moving needs history and motion vectors.

None of it is reachable by post-processing a finished frame, at any level of
cleverness. The lighting has already been multiplied in and cannot be
un-multiplied.

This is the same wall `PORT-GAP-ANALYSIS.md` hit from the other direction:
`gbuffers_*` and `shadow` have no destination in Ferridian's model, so a
faithful port of an Iris pack is not merely expensive today, it is
undefined.

**So both of your questions have the same answer.** "Make ours as good as
theirs" and "run theirs on ours" are blocked on the identical thing: the
engine has to stop being a post-processor. Everything below is about that,
and the choice between clean-room and port only becomes real once it is done.

## 2. The ladder

Ordered by visual payoff per unit of engineering, not by dependency. Each
tier is useful on its own.

### Tier 1 — things that make the current surface pay off properly

No architectural change. Each is a bounded piece of engine work that a pack
can immediately exploit.

Status: everything here is built and `ferrous` uses all of it.

| Capability | Status | Unlocks | Rough cost |
|---|---|---|---|
| **Pack-supplied texture assets** (noise, LUTs, blue noise) | **Built** | Proper dithering, much better AO sampling, film grain, colour-grading LUTs, sky gradients that aren't hand-rolled maths | Small. `packc` needs an asset section, a loader, and a descriptor path. No new Vulkan concepts. |
| **Per-pass resolution scaling** | **Built** | Bloom and fog at half or quarter res — cheaper *and* better-looking than the full-res chain, which was both slow and undersampled | Small–medium. `PassDecl` gains a scale; the executor sizes intermediates accordingly. |
| **Mip chains** | **Built**, and `ferrous`'s bloom is a six-level downsample/upsample pyramid on them. A pass declares `mips = { X = N }` and writes level 0; later passes write `X_mip<k>` and read one level by that name or the whole chain as `X_mips`. Proven by `crates/testkit/tests/pack_mips.rs` under synchronization validation, with every per-level barrier, view, extent and sampler sabotaged and caught | Real bloom (downsample pyramid instead of a wide separable blur), depth-of-field, cheap wide-radius effects | Medium. Image creation, barriers per level, a blit or compute downsample. (The levels turned out to be pack-written, not an engine blit, so the pack chooses the filter.) |
| **Pack-declared uniforms / push constants** | **Built** | User-facing settings. Every constant used to be baked in at compile time, with no way to ship a shader with a quality slider. | Small–medium. |
| **Intermediate format choice** | **Built** | Stop paying 16-bit-float bandwidth for a single-channel AO mask | Small. |
| **View/projection matrices in the contract** | **Built** | Correct world-space reconstruction instead of a unit-focal proxy. `ferrous` used to fake elevation from screen Y and azimuth from the sun's X sign, and said so in its own comments. | Small on the engine side; the shim already proves it can publish derived camera state accurately. |

Tier 1 alone gets `ferrous` from "bad" to "a decent, tasteful post-process" —
comparable to a good ReShade preset. Not comparable to Complementary. Having
now built all of it, that prediction looks about right: the AO reconstructs
from a real inverse projection instead of an assumed focal length, the bloom
is a half-resolution mip pyramid with a long soft tail instead of one
truncated Gaussian, the masks stopped paying 16-bit bandwidth for one
channel, and the pack has knobs. It is a better-graded photograph.

### Tier 2 — history, and the first real quality multiplier

| Capability | Status | Unlocks |
|---|---|---|
| **History buffer / ping-pong resources** | **Built**, and `ferrous` uses it | Temporal accumulation: TAA, temporally denoised AO and shadows, accumulated volumetrics |
| **Motion vectors** | Camera-only, derived in the pack | The thing that makes history usable while the camera moves |

History is the single highest-leverage item on this page. Every screen-space
estimate `ferrous` makes is currently paid for in full, every frame, from
scratch — which is exactly why the AO needed a bilateral filter to look
acceptable and why it still cannot be cranked up. With history, the same
sample budget spread over eight frames looks dramatically better.

Motion vectors are the hard half. The README's own pass trace says Blaze3D
does not expose them, so they would have to be derived — reprojecting through
previous and current view-projection matrices handles camera motion, which is
most of the benefit; moving entities would ghost.

That is exactly how it landed, and the ghosting caveat was not theoretical.
`ferrous`'s AO now accumulates across frames: per-pixel frame-to-frame noise
drops 81% against unaccumulated frames, which bought the per-frame spiral down
from twelve taps to six. Two things are worth carrying forward rather than
leaving in a commit message. First, naive accumulation is *worse* than none —
without a disocclusion reject, newly-revealed ground renders with 89% of the
occlusion of whatever used to be in front of it, a smear that a noise
measurement alone will happily call an improvement. Second, the reprojection
is camera-only: there are no per-object motion vectors, so entities ghost as
predicted. Camera *translation* used to be approximated too — last frame's
orientation was published and last frame's position was not — and that half
is now closed: `previous_camera_world_position` is on the wire and
reprojection is exact for a camera that moves, measured at 1e-5 blocks of
landing error against an analytic ground truth where withholding the field
costs the full camera translation (0.33 blocks for a walking step, 4.39 for
elytra speed). Through the whole pack it raises history retention across a
0.8-block move from 41% of the frame to 77%.

Those numbers are from the GPU tests, whose synthetic depth used whatever
uv-to-NDC mapping the pack used, so they could not catch that the mapping
itself was upside down against the game's real depth: history under pitch
was fetched from the vertically mirrored motion. In the game it shows as
smear. `tools/capture.sh`'s `pan=dyaw/dpitch` flag turns the camera every
frame for 30 frames and grabs the last, pixel-aligned with a still shot of
the same angles. With the mapping fixed, a camera pitching 0.25 degrees a
frame lands 6.6% of the frame's stable pixels beyond ΔE 2.3 of the still
shot (mean ΔE 0.95); the mirrored mapping, 17.4% (1.63), visibly blurring
texture detail.

What remains of that 6.6% is the temporal resolve, and it is a known TAA
limit rather than a reprojection error: with `aa_strength` at 0 a panned
frame matches the still one to the noise floor. Under motion the history is
resampled at a sub-pixel offset every frame, and Catmull-Rom's small
high-frequency loss compounds through the accumulator, so magnified block
textures near the camera lose about 40% of their gradient energy against a
still (jittered, converged) frame: 57 against 97 at 0.25 degrees a frame,
and nearly the same from 0.05 to 1 degree a frame, or with jitter off. The
`sharpen` dial restores the energy but not the image (mean ΔE to the still
frame rises from 2.7 to 4.0 at `sharpen = 4`), and a sharper history kernel
in the loop (Keys a = -0.75, Lanczos-3) recovers only a few percent in a 1D
model before it overshoots. The real options are correcting the resampling
error (BFECC-style, more taps) or trusting history less while the camera
moves (more crawl).

Part of the second comes free when the trust follows the resampling error
rather than the speed: the history weight drops where the fetch lands
between texels, by up to a cut at half a texel, scaled by 4 f (1 - f), and
not at all at whole-pixel offsets or for a still camera
(`aa_temporal.slang`). Unjittered, a cut of 0.25 holds the wire-drift
test's crawl (3.71 to 3.61) while its error against supersampled falls
7-12%. Jittered (the default), the long history is what hides the jitter
cycle, and 0.25 brings crawl back (+16 to +32%), so the jittered cut is
0.1: crawl flat but at the slowest drift (+10%), error down 7-15%. In game
that recovers half the gap: panned frames keep 63-66% of the still frame's
gradient energy, not 53-58%, and land at 0.76 mean ΔE from it instead of
0.88 (pitch). A jittered 0.25 reaches 70-74% and 0.66 with that crawl;
where to sit between them is the look judgement.

Pan numbers taken before the layer wrote the camera block in-stream are
suspect. It used to write the block from the host as it recorded each frame,
while the game still had earlier frames queued, so a frame could run with the
next frame's matrices; still shots cannot tell, but under motion whether a
frame reprojected with the right pair depended on CPU/GPU timing. The same
pan shot came out two ways from run to run (pitching 0.25 degrees a frame:
mean ΔE 0.91 or 2.45 to the still frame). Writing the block inside each
frame's command buffer settled it on the good one in eight runs out of
eight: pitch 0.91, yaw 0.87, forest pitch 1.26 (was 3.00). The softness
above is not that: it was there either way, and the numbers above are taken
after this fix.

One finding from that work is worth carrying forward, because it bounds what
temporal accumulation can buy here regardless of how good the reprojection
gets: **screen-space AO is view-dependent**. Correctly reprojected history
lands on the right surface, but the AO value that surface had from the
previous viewpoint genuinely differs from the one this viewpoint computes —
measured at about 2 luma over a 0.8-block move, larger than the per-frame
sampling noise the accumulation exists to average away. So a moving camera's
accumulated AO is always slightly stale in a way no reprojection can fix, and
any future attempt to measure this pipeline end to end by "distance from the
converged answer" will rank a *working* reprojection as worse for it. Measure
the reject branch (a rejected pixel is bit-identical to a historyless render)
rather than the magnitude.

The second consumer is anti-aliasing: `ferrous` runs FXAA and then a
temporal resolve (`aa_fxaa`, `aa_temporal`) on `game_color`, ahead of the
composite. Under motion the temporal half pays off on its own, since the
game's rasterisation lands on fresh sub-pixel offsets every frame: it cuts
frame-to-frame crawl on thin wires and a shallow edge under a sub-pixel
drift from 6.65 to 3.71 luma (FXAA alone: 4.71). A still camera now gets the
same from jitter: the shim offsets the projection by a Halton(2,3) sequence
(`TAA_JITTER` in `settings.glsl`, the offset in `camera.jitter`), FXAA steps
aside on a jittered frame, and the resolve accumulates the offsets. On a
still frame's edges that nearly halves the error against a supersampled render
(7.79 to 4.17 luma) and brings the gradient energy along shallow edges close
to supersampled (111711 to 65435; supersampled 56427), with no trail behind
a disocclusion. What remains is a 1.15-luma shimmer on a still frame (the
raw jittered frames move 14.67). Jitter without the resolve would show that
raw shimmer, so the shim only jitters while `aa_strength` is above 0. Two
findings worth keeping: an
anti-aliased edge pixel has to be reprojected with the *nearest* depth
around it (it moves with the foreground), and an f16 accumulator on
lavapipe stalls up to about one 8-bit code from its target unless the last
step is snapped.

**Cost: medium-to-large, and mostly design.** Ping-pong resources touch the
manifest, the planner, the executor's barriers, and image lifetime across
frames.

### Tier 3 — the G-buffer, and the actual answer

This is where it stops being a post-processor. Two routes, and they are very
different bets:

**3a. Tap more of the game's own rendering.** The layer already classifies
passes by debug label and taps attachments. If the game's geometry passes can
be made to write normals and material data into extra attachments, the pack
gets a G-buffer without re-rendering anything. The obstacle: 26.2 renders the
world into a single colour attachment, so this means injecting into the
game's own pipelines — patching its shaders or its pipeline creation from
inside the layer. Technically the most elegant, and by far the most fragile
against Mojang changing anything.

**3b. Let packs rasterize real geometry.** Give the engine vertex buffers,
meshes, depth-as-output, and the pack renders its own G-buffer and shadow map
from scene geometry the layer captures. This is the Iris model, and it is
what makes a *port* conceivable rather than merely a clean-room
reimplementation. The capability audit lists every missing piece: no vertex
input state at all, `cmd_draw` hardcoded to 3 vertices, no depth attachment
output, no comparison samplers for shadow PCF.

**Cost: large either way.** This is a milestone, not a task — comparable in
scope to everything M2 and M3 already took.

### Tier 4 — the port question, reopened

Only once Tier 3 exists does "run Complementary on Ferridian" become a
*translation* problem rather than an *impossibility* problem. It would then
still need: a GLSL→Slang path, Iris's uniform and texture naming conventions,
`shaders.properties` semantics, and the `#define` settings-menu system.
`PORT-GAP-ANALYSIS.md` §4 costs that out.

## 3. Recommendation

**Do not chase a port. Build the ladder, and let the house pack grow with
it.** That was already the plan of record (`overhaul.md` §6, M4/M5) and
nothing seen on real hardware changes it — if anything the live run reinforces
it, because the gap is so clearly structural rather than aesthetic.

Concretely, in this order:

1. **Tier 1, all of it.** It is a handful of bounded engine tasks with
   immediate visible payoff, and every one is a prerequisite for something
   later anyway. Textures and resolution scaling first; they are the cheapest
   and buy the most.
2. **Matrices into the contract.** Small, and it retires a pile of proxy
   hacks that currently limit every pass in `ferrous`.
3. **History + camera-only motion vectors.** The big quality multiplier, and
   it makes every existing effect better without writing a new one.
4. **Then decide 3a vs 3b**, with Tiers 1–2 shipped and something worth
   looking at on screen. That decision deserves its own prototype of each,
   not a guess made now.

Expect the honest curve to be: Tier 1 gets to "nice", Tier 2 to "good", and
only Tier 3 to anything that would be mentioned in the same sentence as
Complementary.

## 4. What this does not need

Worth saying, because these are the obvious-looking moves that would not
help:

- **Rewriting `ferrous`'s existing passes.** They are at the ceiling of what
  the surface allows.
- **Adding more post-process effects.** More screen-space effects fed by the
  same missing information compound each other's artefacts.
- **Porting an Iris pack today.** There is nowhere for half of it to go.

## Cross-references

- `docs/src/internals/pack-capabilities.md` — the audited capability surface,
  per-row evidence, GPU-proven vs code-only
- `PORT-GAP-ANALYSIS.md` — what an Iris port costs, feature by feature
- `PORT-CANDIDATES.md` — 19 packs, licences read at primary source
- `overhaul.md` §6, M4/M5 — the plan of record this refines
