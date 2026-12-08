# Getting Started

## Play it

You need Rust (rustup picks the pinned toolchain), [mise](https://mise.jdx.dev)
for JDK 25 and Gradle, glslang, and a Vulkan driver. `ferridian doctor
--fix` downloads the pinned `slangc` from Slang's GitHub releases (checked
against the SHA-256 in `ci/slang.sha256`).

```bash
mise install
cargo install --path tools/ferridian
ferridian doctor --fix                                           # once
cd packs/ferrous && ferridian dev
```

`ferridian dev` checks the pack, builds the Vulkan layer and the post
chain, then launches Minecraft 26.3 (Fabric, Vulkan backend) straight into
the bundled dev world. Run it in any pack; `--no-layer` runs the geometry
shaders alone, without the layer or the post chain. (`tools/dev.sh [pack]`
does the same.) New to this? [Your first pack in 10 minutes](first-pack.md)
starts from nothing.

For a normal launcher instead of the dev client, see "Playing it yourself"
in the repository README (`ci/prism-setup.sh` wires a PrismLauncher
instance to the working tree).

## What a pack is

A pack has two halves, and you can write either or both:

```
mypack/
├── pack.toml                 # post chain: metadata, requirements, pass graph
├── shaders/                  # post chain: Slang fullscreen passes
│   └── composite.slang
└── resourcepack/             # geometry stage: GLSL core-shader overrides
    ├── pack.mcmeta
    └── assets/
        ├── minecraft/shaders/core/terrain.fsh   (… entity, item, sky, clouds …)
        └── ferridian/shaders/include/*.glsl     # your includes
```

- **The geometry stage** (`resourcepack/`) replaces Minecraft's own world
  shaders. This is where lighting, shadows, sky, water and waving plants
  live: the shader sees each block as it is drawn, with its material id, its
  world position, and a sun shadow map the shim renders for you. See
  [Geometry Shaders](geometry-shaders.md).
- **The post chain** (`pack.toml` + `shaders/`) runs inside the Vulkan layer
  after the world is drawn and before the hand and GUI: fullscreen passes
  over the finished colour and depth — ambient occlusion, bloom, grading.
  See [Pack Format](pack-format.md).

`packs/ferrous` is the house pack and the best example of both.

## The edit loop

With `ferridian dev` running, save a file:

| You changed | What happens |
|---|---|
| a geometry shader (`resourcepack/`) | every variant is compiled offline first; if all pass the game reloads its shaders (shaders only, about a second). If not, nothing is sent: the game keeps the last good shaders and the errors appear in the terminal and over the game, with file, line and a caret |
| a post pass (`shaders/`, `pack.toml`) | rebuilt and published; the layer swaps it in on the next frame, or keeps the last good chain and shows the errors |

Check without launching (CI, pre-commit, your editor):

```bash
ferridian check                 # both halves; exit 1 on errors
ferridian check --format short  # file:line:col: error: message
```

It compiles every geometry override in every variant the game builds (alpha
cutout, order-independent transparency, multi-draw terrain, …), with and
without Ferridian's uniforms, every Slang pass, and the manifest's wiring,
and reports each problem once against your own file, line and column.

## Debug views

```bash
ferridian debug list            # what this pack has
ferridian debug view normals    # or F7 / Shift+F7 in game
ferridian debug show ao_history # any post-chain resource, fullscreen
ferridian debug off
```

No file edits: the view is injected on reload. `ferrous` names its views in
`settings.glsl` (shadow term, shadow map, normals, lightmap, material ids).

## Looking at it without playing

```bash
ferridian capture --golden      # the shots in shots.toml -> goldens/
ferridian capture               # after a change
ferridian diff golden           # HTML report: swipe view and heatmaps per shot
```

See [the CLI reference](cli.md) for shot syntax and everything else, and
[Troubleshooting](troubleshooting.md) when something doesn't work.
`tools/capture.sh <dir> [shots]` remains the repository-wide harness (it
writes a `montage.jpg`; `LAYER=1` adds the post chain).

