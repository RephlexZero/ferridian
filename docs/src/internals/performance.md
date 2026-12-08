# Performance

Where a Ferridian frame's time goes, how to measure it, what has been
optimised, and what is left. All numbers come from one machine:

- Ryzen 7 5800X and RX 7800 XT (RADV), Linux;
- a 2560×1440 window, the `ferrous` pack and the dev save;
- 16-chunk render distance, "fancy" graphics, and the default 2048² shadow map, 128 blocks.

Re-measure on your own hardware before trusting any single figure.

## Measuring

Three tools, all opt-in:

| Tool | What it gives you |
|---|---|
| `tools/bench.sh <out> [configs] [runs] [shots]` | Frame times for each config and shot. A config is `vanilla` (empty resource pack, no shadows, no layer), `geometry` (the pack's world shaders, no layer) or `full` (geometry plus the Vulkan layer's post chain). Runs are interleaved; it reports the median over runs and the min–max spread, and writes `<out>/summary.tsv`. |
| `FERRIDIAN_CAPTURE_BENCH=<s>` | What `bench.sh` uses underneath. In a capture, each shot settles, then its frames are timed for `<s>` seconds and logged as `[ferridian-bench] <shot>: N frames, fps mean, median/p95/p99/max ms`. Pair it with `FERRIDIAN_CAPTURE_UNCAPPED=1`, which turns off vsync and the frame cap. Captures freeze the clouds and the geometry stage's clock; that fixes the animations' phase, not their cost (interleaved runs, frozen against `FERRIDIAN_CAPTURE_LIVE=1`: noon 1.89 against 1.88 ms, forest 2.61 against 2.60, night 2.35 against 2.35). |
| `FERRIDIAN_GPU_TIMING=1` | The layer writes GPU timestamps around every post pass and every debug label the game opens (render passes, `Terrain layer: solid` and so on). Every 2 s it logs `[ferridian-gpu]` lines: per-frame ms for each, the post chain's total, and the layer's own CPU time per frame. That CPU time is split into the composite trigger and the render-pass and label hooks. |

Notes on `FERRIDIAN_GPU_TIMING`:

- It reads results back a few frames later from a ring of query slots and
  never waits on the GPU. A slot that is not ready is dropped and counted.
- A label opened twice per frame, such as `Terrain layer: solid` (once in
  the shadow pass and once in the main pass), reports its sum and `2.0 per
  frame`.
- Off, it costs one relaxed atomic load per hook.

Measurement pitfalls (each of these has produced a misleading number):

- **Contention.** Other builds or a second game client running at the
  same time can cut fps fivefold. `capture.sh` and `bench.sh` hold
  `/tmp/ferridian-client.lock`, so only one client runs at a time.
  Builds are not covered by the lock. Expect outlier runs; that is why
  the bench reports medians.
- **GPU clocks.** They follow the load. On a CPU-bound frame the GPU idles
  down and every pass looks up to twice as slow. When comparing GPU
  numbers across runs, compare each pass's share of something the change
  did not touch (the post chain, for a geometry change), not raw ms.
- **AFK limit.** The game drops to 30 fps after a minute without input.
  Captures now turn this off when uncapped (`InactivityFpsLimit.MINIMIZED`).
- **Pause on lost focus.** A capture in a background window used to time
  the pause menu. Captures now turn pause-on-lost-focus off.
- **Random spawn points.** `@x,z` shots land through `spreadplayers`, which
  picks a random spot within a block, and in a forest that changes the
  view entirely. The bench's shots teleport to exact positions instead.

For the CPU, attach JFR to the client once the world has loaded:

```
jcmd <pid> JFR.start settings=profile duration=40s filename=client.jfr
```

The client's pid is the `KnotClient` / `devlaunchinjector` JVM, not
Gradle's. Then read `jdk.ExecutionSample` and `jdk.ObjectAllocationSample`
for the `Render thread`.

## Where the frame goes

`full` config, after the changes below. GPU time per frame from
`FERRIDIAN_GPU_TIMING`; all of these frames are GPU-bound.

| | noon (open field) | forest |
|---|---|---|
| Frame (median) | 1.94 ms (509 fps) | 2.64 ms (377 fps) |
| GPU, labelled work | 1.91 ms | 2.61 ms |
| — post chain (layer) | 0.77 ms | 0.84 ms |
| — main pass (`Main`) | 0.84 ms | 1.24 ms |
| — terrain shadow pass | 0.08 ms | 0.23 ms |
| — sky disc | 0.10 ms | 0.17 ms |
| — entity shadow pass | 0.005 ms | 0.006 ms |
| Layer CPU (composite + hooks) | 0.09 ms | 0.09 ms |

The post chain at noon, in ms per frame:

| Pass | ms | Pass | ms |
|---|---|---|---|
| `aa_temporal` | 0.182 | `composite` (with the AO upsample) | 0.101 |
| `aa_fxaa` | 0.092 | `taps` (game color/depth copies) | 0.053 |
| `ssao` (half resolution) | 0.070 | `camera` | 0.037 |
| `ao_blur_h` + `ao_blur_v` | 0.048 | bloom, 11 passes | 0.131 |
| `ao_temporal` + `ao_temporal_depth` | 0.030 | shafts + mask + exposure | 0.026 |

These were measured in a later session than the first before/after table
below, with more of the pack in place (labPBR, the End sky, water), so
compare numbers within one table, not across them.

The cost splits into:

- **Main-pass shading, now the largest share.** Terrain is solid 0.40 ms
  and cutout 0.36 ms at noon; both labels also include the shadow pass's
  share. In the forest, cutout (leaves) rises to 1.0 ms.
- **The post chain, about 0.77 ms.** With AO at half resolution (0.15 ms
  for the whole AO chain, plus its upsample inside `composite`), the
  anti-aliasing passes are its largest item: `aa_temporal` 0.18 ms and
  `aa_fxaa` 0.09 ms.
- **The shadow pass**, small in the open (0.08 ms). In a forest it is
  0.23 ms, nearly all of it leaves.

CPU, from JFR on the render thread, Java samples only:

- Before the caster change, `renderShadows` was a third of the samples.
  Most of that was `collectShadowCasters`' per-section lookups plus the
  game's `prepareChunkRendersIndirect` over about 5,800 sections.
- It is about 30% now, and the cost has moved. 20 times fewer sections
  are handed on, but `collectShadowCasters` itself still visits about
  4,000–5,800 candidate sections a frame. Its time is now one cache miss
  per section, reading `getSectionMesh()` (see "Remaining hot spots").
- `Materials.tag`, entity-shadow extraction, the UBO write and the
  `LayerBridge` publish are each 0–5% of samples.
- Render-thread allocation is about 200–290 MB/s, nearly all vanilla:
  per-layer `RenderSectionBufferSlice` records in the game's own section
  preparation, and GUI text. Ferridian's own per-frame allocation is
  small. Some remains: `FrameState.updateShadowMatrices` builds a few
  vectors, and `bindTo` builds buffer slices.

The layer's own CPU is about 85–95 µs a frame at the composite trigger,
which records 22 passes of descriptor updates, barriers and draws. A
further 6 µs goes to the 67 render-pass and label hooks a frame.

## What changed

Each change below is its own commit. The image is unchanged, or for
half-resolution AO changed only within capture noise, as checked by the
method in the "Verified by" column.

| Change | Measured gain | Verified by |
|---|---|---|
| The light shafts' march reads the clouds' cell texture for their cloud shadow (one tap) instead of the volumetric clouds' full shape (five taps and a 3D noise) at each of its seven steps; ground shadows keep the full shape. | Night (moon high, geometry only) 2.60 → 2.34 ms median frame; the cloud shadows' share of it 0.53 → 0.22 ms (`set=CLOUD_SHADOWS=0` against 1 in the same run). Noon within noise. | Morning and night captures beside the earlier regression set: no visible change to the shafts or the ground. |
| `terrain.fsh` evaluates the fog sky once per fragment instead of twice, and not at all where neither fog mix takes any of it. | `Main` 0.74 → 0.63 ms at noon (−16%, as a share of the unchanged post chain: 0.77–0.81 → 0.65). Noon 481–489 → 518 fps. | A temporary shader computed both the old and the new colour per fragment and painted any 8-bit difference magenta: 0 magenta pixels over noon, forest, night and sunset. Sabotaged, the same check lit 1.8M pixels. |
| The shadow pass hands the game only sections that have solid or cutout geometry (about 280 instead of 5,800), and solves each column's in-reach run once instead of transforming every section. | Noon 503 → 525 fps, night 527 → 535; forest and mobs within noise (3 runs each). These frames are GPU-bound; the gain is render-thread time. | A temporary check ran the old scan beside the new one and compared sets: 0 mismatches over 11,448 frames of a six-shot capture. A 10% reach sabotage was flagged in 46 of 103 frames. The shadow pass's GPU time is unchanged. |
| The AO chain (`ssao`, both blurs, both temporal passes) runs at half resolution; `composite` upsamples it with a depth-guided bilateral filter (`ao_upsample`), so AO does not bleed across silhouettes. | AO chain 0.38 → 0.15 ms at noon (forest 0.52 → 0.20); `composite` +0.024 ms for the upsample. Post chain 0.97 → 0.77 ms at noon (−21%), 1.13 → 0.84 ms in the forest (−26%). | Captures at fixed positions (noon, forest, sunset) against the commit before: the difference stays within the noise floor of two runs of one build. The re-blessed `ferrous_composite_day` golden moves by 0.26/255 on average, only along the thin AO crease where the test boxes meet the ground. The GPU suite's AO tests (no bleed across a silhouette, temporal noise, history across motion) pass. |
| Shadow-caster frustum culling: a section is dropped when its box, swept away from the light, stays outside one of the view's side planes that the light does not point into, with a 4-block margin for the normal offset and PCF. | Forest shadow pass 0.251 → 0.232 ms (−8%); elsewhere within noise. A daytime view keeps most casters: the light points into two of the four planes. | `FERRIDIAN_SHADOW_CULL=0` vs on: within capture noise. `FERRIDIAN_SHADOW_CULL=invert` (draw only the dropped casters) removes the visible terrain shadows, so the cull is live. A sabotaged cull that also tested the planes the light points into was caught: in a side-lit sunset shot the left ground brightened, a region difference of 4.4 grey levels against 0.7 between two unchanged runs. |
| `shadow.glsl` shares one shadow-map lookup between PCF visibility and the coloured-shadow tint (`ferridian_shadow_colored`), and skips the tint where the opaque map is fully dark. `volumetric.glsl` marches in clip space from one transformed origin and step. | `Main` −3% at noon, −7% in the forest (cutout −8%). | The same capture comparison as the AO change. |

Before and after, `tools/bench.sh`, 3 runs each, median fps (min–max):

| Config, shot | Before | After | Change |
|---|---|---|---|
| `full`, noon | 499 (487–502) | 530 (71–538) | +6.1% |
| `full`, forest | 378 (377–381) | 414 (77–416) | +9.5% |
| `full`, mobs | 504 (504–506) | 541 (70–543) | +7.2% |
| `full`, night | 507 (440–512) | 545 (85–546) | +7.4% |
| `geometry`, best of 3: noon / forest / mobs / night | 971 / 661 / 944 / 985 | 996 / 708 / 1015 / 1004 | +3% / +7% / +8% / +2% |
| `vanilla`, for scale | | 1460 / 1444 / 1425 / 1532 | |

"Before" is 47a8cd9: daily-driver at the start of this work (40e1b12)
plus the bench tooling, with the AFK and pause-menu capture fixes applied
so it is measured the same way. In the `after` column for `full`, one of
the three runs ran alongside another build; that run is the 70–85 fps
minimum, so the median is the lower of the other two. The `geometry`
config runs at about 1,000 fps. It is CPU-bound there, and its medians swung 10x with other builds running on the
machine (`summary.tsv` medians of 73–878 fps). So it is reported as
best-of-3, not as a median.

For the last three rows, `tools/bench.sh`, `full` config, 3 runs each
interleaved with the before build, median fps (min–max):

| Shot | Before | After | Change |
|---|---|---|---|
| noon | 457 (456–458) | 509 (509–511) | +11.4% |
| forest | 328 (328–329) | 377 (375–380) | +15.0% |
| mobs | 457 (456–457) | 511 (511–513) | +12.0% |
| night | 385 (385–386) | 428 (424–428) | +11.0% |

"Before" is d41711c (daily-driver just before them), built in a separate
worktree. Every run of the after build beats every run of the before
build.

### Tried and dropped

- **Separate solid and cutout shadow pipelines.** The idea was to drop
  the alpha-test `discard` from the solid layer's shadow caster, so the
  GPU could depth-test early. There was no measurable change in the
  shadow pass (noon 0.082 → 0.087, forest 0.243 → 0.246 of the post
  chain). Its 2048² depth-only target is cheap per fragment; the pass's
  cost is vertices.
- **Sharing `aa_temporal`'s four footprint loads with its Catmull-Rom
  fetch.** This is 4 fewer texel loads per pixel. The pass went from
  0.190 to 0.184 ms while the rest of the chain sped up about 10% in the
  same run (GPU clock), so relative to its neighbours it got slower. The
  likely cause is the extra live registers holding the footprint. Not
  committed.
- **Exact early-outs in `ferridian_apply_specular`**: skip the sky
  reflection (a whole `ferridian_sky` evaluation) where sky access is 0,
  and the GGX highlight where no direct light arrives. Bit-identical (the
  old and new functions side by side painted any difference magenta: 0
  pixels over noon, forest, sunset, rain and night; a gate moved to sky
  access 0.99 lit 229k pixels in the forest, a GGX gate at 0.3 lit 93k at
  night). But it bought 0.01 ms of forest cutout (−1%) and nothing
  elsewhere: outdoors, sky access is high nearly everywhere, even under
  leaves, and a 2×2 quad pays for a branch if any of its lanes takes it.
  Not committed.
- **Throttling the pack watcher's per-frame `generation` read.** One
  `open` fails with ENOENT under a one-shot `packc build`, a few µs. Not
  worth a change.

## Remaining hot spots, by expected payoff

1. **Caching the caster list.** The walk is now one pointer chase per
   candidate section (`getSectionMesh`). Re-collect only when the camera
   changes section, the light moves past a tolerance, or a section mesh
   is re-uploaded (a mixin counter on `setSectionMesh`). Pad the reach so
   the list stays a superset in between. This matters on CPU-bound
   machines, not on this one.
2. **Bloom as one compute pass.** The 11 bloom passes cost 0.13 ms, and
   most of the small ones are fixed per-pass overhead (render-pass
   begin/end and barriers), not work. A single-pass downsampler (SPD
   style) plus a merged upsample would remove most of it.
3. **`aa_temporal` and `aa_fxaa`** (0.27 ms together, now the largest post-chain item). They are
   fetch-heavy at full resolution, about 36 fetches a pixel for the
   temporal pass. Gather-based 3×3 depth (9 loads to 2 gathers plus 2
   loads) is exact, but the footprint experiment above shows that
   register pressure, not fetch count, may be what limits it. Check the
   ISA (`RADV_DEBUG=shaders`) before changing it.
4. **Cutout terrain in the forest** (1.0 ms with the shadow pass's
   leaves): `shade()` and the 8-tap PCF on every leaf fragment, once per
   overdrawn layer. Turning features off one at a time in the forest
   (GPU ms per frame, `Main`): specular −0.15 (leaves are deliberately
   glossy, smoothness 0.30), volumetric light −0.08 (and −0.09 in the sky
   disc), labPBR −0.07, coloured shadows −0.02, cloud shadows −0.04.
   Options: a cheaper sheen for foliage (no sky reflection, an analytic
   lobe), fewer PCF taps at distance, or moving the volumetric march out
   of the geometry pass into the post chain so it runs once per pixel
   instead of once per layer. All change the image slightly.
5. **The sky disc** (0.10 ms at noon, 0.17 ms in the forest): the full `ferridian_sky` per sky pixel. A
   small LUT indexed by view elevation and sun angle would be cheaper,
   but it is not exact.

## For other changes

- The GPU-timing labels come from the game's own debug groups. A new
  pass in the shim shows up automatically if it opens a render pass with
  a label.
- The fog-sky pattern in `terrain.fsh` applies to any shader that calls
  `ferridian_fog_color`: evaluate it once, and only when the fog value or
  a fade-in uses it.
