# Pack Format

The manifest is `pack.toml`. Schema source of truth:
`crates/pack-format` (Rust types with serde).

```toml
[pack]
name = "reference"
version = "0.1.0"
authors = ["you"]

[requirements]
tier = "baseline"        # or "enhanced" (mesh shading + ray query)

[[pass]]
name = "composite"
kind = "graphics"        # or "compute"
shader = "shaders/composite.slang"
inputs = ["game_color"]
outputs = ["swapchain"]
filters = { game_color = "linear" }   # optional; default is "nearest"
```

Rules enforced at build time:

- Pass names are unique, and use only `[A-Za-z0-9_-]` (they become artifact
  file names).
- Every `input` is a builtin (`game_color`, `game_depth`, `swapchain`) or the
  `output` of an earlier pass.
- Each resource has exactly one writer.
- The pass graph is acyclic.
- Every key of `filters` names a declared `input` of that pass.

Wiring rules, enforced when the engine loads the artifact (it re-reflects
every module rather than trusting `reflection.toml`):

- Descriptors bind **by name**: declare each input as
  `[[vk::binding(n, 0)]] Sampler2D <input name>;` — the binding name must
  match a declared `input` of that pass, and every declared `input` must be
  bound (an unused input would put false edges in the pass graph).
- The engine's per-frame camera block may be bound on any free slot as
  `ConstantBuffer<Camera> camera` without declaring it as an input — it is
  engine state, not a graph resource (layout: `crates/contract`, std140).
- Exactly one pass writes `swapchain`; no pass reads it or writes
  `game_color`/`game_depth`.
- A **graphics** pass has exactly one vertex and one fragment entry point
  and writes its outputs through color attachments (a fullscreen triangle —
  see `packs/reference/shaders/fullscreen.slang`). One output writes through
  `SV_Target`/`SV_Target0`; declaring more than one `output` means the
  fragment entry must write `SV_Target0`, `SV_Target1`, … up to its count,
  one struct field per location, in exactly that order (manifest order =
  attachment location) — a location the shader never writes, or writes but
  isn't declared, is a load-time error. A pass writing `swapchain` must
  write nothing else (the game's image is single-target).
- A **compute** pass has exactly one compute entry point with a
  `[numthreads(…)]` workgroup size (the engine dispatches
  `ceil(extent / workgroup size)` groups over the frame), binds its single
  output as a `RWTexture2D` named after the declared output, and samples
  inputs with `SampleLevel` (no implicit derivatives in compute). Compute
  cannot write `swapchain` — the game's image has no storage usage; write an
  intermediate and composite it with a graphics pass. Unlike graphics,
  compute always has exactly one output.
- Each `input` samples through the pass's declared filter (`"nearest"` if
  unlisted in `filters`) — nearest is the only mode legal on every depth
  format, so it's the safe default.
- Still load-time errors until the executor grows them: uniform blocks
  other than `camera`, storage buffers, and descriptor sets other than 0.

## Mip chains

An intermediate can carry a mip chain, for downsample pyramids such as
bloom. The engine creates the image; your passes write and read its
levels, so you choose the filter.

```toml
[[pass]]
name = "down0"
kind = "graphics"
shader = "shaders/down0.slang"
inputs = ["game_color"]
outputs = ["pyr"]
scale = "half"
mips = { pyr = 4 }          # level 0 is `pyr`; levels 1..3 follow

[[pass]]
name = "down1"
kind = "graphics"
shader = "shaders/down1.slang"
inputs = ["pyr"]            # level 0, by name
outputs = ["pyr_mip1"]      # level 1
filters = { pyr = "linear" }

# ... down2 writes pyr_mip2 from pyr_mip1, down3 writes pyr_mip3 ...

[[pass]]
name = "use"
kind = "graphics"
shader = "shaders/use.slang"
inputs = ["pyr_mips"]       # every level at once
outputs = ["swapchain"]
filters = { pyr_mips = "linear" }
```

- The pass that writes level 0 declares the count, `mips = { <name> = N }`,
  with N from 2 to 16. Level `k` is the resource `<name>_mip<k>`, and level 0
  is `<name>` itself.
- Every level must have exactly one writer. A pass that writes a level names
  it as its **only** output and must not declare `scale` or `format`: every
  level shares the chain's format, and is half the size of the one above it,
  rounded down and never below 1 (Vulkan's rule, `max(1, dim >> k)`).
- Read one level by naming it (`pyr_mip2`). It samples like any other
  image, and `GetDimensions` reports that level's size. Read the whole chain
  as `<name>_mips` and pick the level in the shader with
  `SampleLevel(uv, lod)`. A whole-chain read blends between levels at a
  fractional LOD when its filter is `linear`, and snaps to one level when
  it is `nearest`.
- Names ending in `_mip<digits>` or `_mips` are reserved. A chain cannot be
  `swapchain` or a `history` resource.
- A chain deeper than the frame allows fails when the pack is instantiated
  (`MipChainTooDeep`), because only then is the frame size known. N levels
  need level 0, at the chain's scale, to be at least 2^(N-1) pixels on its
  longer side: a 6-level chain at half scale needs a frame of at least 63
  pixels.
- Descriptors bind by name, so each level's pass needs its own small shader
  file that binds the right level names. `packs/ferrous`'s bloom
  (`bloom_prefilter`, `bloom_down1..5`, `bloom_up4..0`) is a working example.

TODO: resource formats/sizes, settings/options surface, capability
requirements per pass — designed during M3.
