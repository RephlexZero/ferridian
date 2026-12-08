# Ferridian

A **Vulkan-native shader engine for Minecraft: Java Edition** (26.3, Fabric).

Minecraft 26.x can render through Vulkan. Ferridian hooks into that renderer
in two places:

- **A Fabric mod** (`shim/`) replaces the game's world shaders with a pack's
  GLSL: lighting, shadow maps, sky, water, weather. It also publishes camera
  state and adds the Shader Packs menu.
- **A Vulkan layer** (`crates/vk-layer`) sits between the game and the
  driver and runs a pack's post-processing chain, written in Slang and
  compiled to SPIR-V ahead of time: AO, bloom, light shafts, anti-aliasing,
  grading, camera effects.

Packs are checked offline, every GLSL variant and every Slang pass, so a
broken shader is a compile error with a file and line, not a black screen.
`packs/ferrous` is the house pack.

Dual-licensed under MIT or Apache-2.0.

## Getting started

### 1. What you need

Linux with a Vulkan driver (Mesa RADV/ANV or NVIDIA's own), plus:

| Tool | Why | Install |
|---|---|---|
| git and git-lfs | the repo; golden images are LFS objects | your package manager |
| [rustup](https://rustup.rs) | builds the layer and tools; `rust-toolchain.toml` pins the version | `curl https://sh.rustup.rs -sSf \| sh` |
| [mise](https://mise.jdx.dev) | JDK 25, Gradle and the lint tools, pinned in `mise.toml` | `curl https://mise.run \| sh` |
| glslang | offline check of the GLSL half | `glslang` (Arch), `glslang-tools` (Debian/Ubuntu) |
| Docker (optional) | the Prism wrapper and the CI harness build in a pinned image | your package manager |

You don't need to install `slangc` yourself. `ferridian doctor --fix` downloads
the pinned release and checks it against `ci/slang.sha256`.

### 2. Clone and bootstrap

```bash
git clone https://github.com/RephlexZero/ferridian.git
cd ferridian
git lfs install && git lfs pull
mise install                              # JDK 25, Gradle, taplo, nextest, …
cargo install --path tools/ferridian      # the pack CLI
ferridian doctor --fix                    # fetches slangc, the game jars, builds the layer
```

`ferridian doctor` checks the JDK, Gradle, slangc, glslang, the Vulkan driver,
the layer and LFS, and gives a fix for anything that's wrong. Run it again
until it's all green.

### 3. Run it

```bash
cd packs/ferrous
ferridian dev
```

This checks the pack, builds the layer and the post chain, and launches a
development Minecraft client (Fabric, Vulkan backend, offline account) into a
bundled world. Leave it running and edit the shaders:

- If a save compiles, the game hot-reloads it in about a second.
- If it doesn't, the game keeps the last good shaders and shows the errors in
  the terminal and over the game, with file, line and column.

`ferridian dev --no-layer` runs only the geometry shaders, without the Vulkan
layer.

### 4. Or play it in PrismLauncher

To play on your own account with a normal launcher:

1. In Prism, create an instance named `Ferridian` (any version; the script
   changes it), then **close Prism**. Prism rewrites the instance's config
   files when it exits.
2. From the repo, run:

   ```bash
   ci/prism-setup.sh --instance=Ferridian
   ```

   This moves the instance to Minecraft 26.3 and Fabric 0.20.1. It builds the
   mod and symlinks it into `mods/`, and sets the instance's wrapper command
   to `ci/prism-launch-wrapper.sh`. Mods built for another Minecraft version
   are moved to `mods/.ferridian-displaced/`. You can run it again safely.
3. Launch from Prism. On every launch the wrapper rebuilds the layer and the
   pack, so edits show up on the next Launch. It also arms the layer and
   passes `--graphicsBackend VULKAN --renderDebugLabels` to the game. The
   first launch also builds the `ferridian-mesa:harness` Docker image, which
   takes a few minutes. Set `FERRIDIAN_PRISM_NO_BUILD=1` to skip the rebuild.

The wrapper logs to `target/prism/wrapper.log`, and the layer's output goes
to `target/prism/game.log`.

To install it by hand in another launcher, see
[Installing Ferridian](docs/src/players/install.md).

## If the game looks vanilla

Look in the game log for:

1. **`Using graphics backend Vulkan`.** If it says OpenGL, the layer can't
   see the frame. After a startup that didn't finish, Minecraft forces
   OpenGL on the next launch to recover. If the wrapper sees that happened,
   it warns at the top of `wrapper.log`. The launch after a clean exit goes
   back to Vulkan.
2. **`camera state at composite time`**, about every two seconds. If this
   is missing, the layer never matched a render pass. That usually means
   `--renderDebugLabels` didn't reach the game. `compositing armed` on its
   own only means the pack loaded.

`ferridian doctor` and
[Troubleshooting](docs/src/pack-authors/troubleshooting.md) cover the rest.

## Writing a pack

```bash
ferridian new my-pack && cd my-pack && ferridian dev
```

Start with [Your first pack in 10 minutes](docs/src/pack-authors/first-pack.md).
A pack has two halves, and you can write either or both:

- `resourcepack/`: GLSL overrides of the game's core shaders.
- `pack.toml` and `shaders/`: a graph of Slang fullscreen passes, which the
  layer runs over the finished colour and depth.

`ferridian check` compiles both halves without launching. `capture` and
`diff` take scripted screenshots and compare them. `debug` switches debug
views while the game runs. The full book is in [`docs/`](docs/), and
`mdbook serve docs` serves it locally.

## Repository layout

| Path | What it is |
|---|---|
| `crates/vk-layer` | the Vulkan layer: intercepts passes, composites the pack |
| `crates/vk-rt` | device, queue and allocator runtime; runs a pack's pass graph |
| `crates/engine` | pass graph, scheduling, hot reload (no Vulkan; Miri-tested) |
| `crates/pack-format` | manifest schema and SPIR-V reflection (fuzzed) |
| `crates/pack-compiler` | Slang → SPIR-V, one module per entry point |
| `crates/contract` | Java ↔ Rust ABI and pass anchors: the single source of truth |
| `crates/testkit` | lavapipe test harness; any validation error fails a test |
| `tools/ferridian` | the pack CLI: `new`, `check`, `dev`, `debug`, `capture`, `diff`, `doctor` |
| `tools/packc` | the low-level post-chain compiler |
| `tools/shim-codegen` | generates the shim's Java from `crates/contract` |
| `tools/upstream-watch` | watches Mojang releases for signature changes |
| `shim/` | the mod: `core` (generated, loader-agnostic), `fabric`, `neoforge` |
| `packs/ferrous` | the house pack |
| `packs/reference` | a minimal post-chain pack used by the tests |
| `goldens/` | blessed reference images (git-lfs) |
| `ci/` | the pinned Mesa image, the real-game harness, the Prism scripts |

## Contributing

```bash
mise run setup        # git hooks and LFS
mise run ci           # fmt, clippy -D warnings, taplo, typos, tests
mise run gpu-test     # GPU tests against lavapipe (in the container)
mise run live-client  # boot the real game headless and take a screenshot
```

Golden images are blessed only inside the pinned Mesa container
(`mise run golden-bless`), never from a desktop GPU. See
[Contributing](docs/src/internals/contributing.md) and
[Architecture](docs/src/internals/architecture.md). The project's earlier
status notes are in the [development log](docs/src/internals/dev-log.md).

Shader code in this repository is our own or from published papers. Code
from other shader packs is only ported with the author's permission (see
`PORT-CANDIDATES.md`).
