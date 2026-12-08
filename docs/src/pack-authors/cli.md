# The ferridian CLI

`ferridian` is the whole pack-author toolchain in one binary: scaffold,
check, build, play with hot reload, debug views, screenshots and visual
diffs, and a machine check. Run it from anywhere inside a pack, or pass
`--pack <dir>`.

```bash
cargo install --path tools/ferridian      # or: cargo run --release -p ferridian -- <command>
ferridian doctor --fix                     # once: JDK, Minecraft, vanilla shaders, slangc, the layer
```

`check` (for vanilla's shaders) and the commands that launch the game
(`dev`, `capture`, `diff rev:…`) need a Ferridian checkout. They use, in
order: `FERRIDIAN_HOME`, the checkout containing the pack or the working
directory, then the checkout `ferridian` was installed from (`cargo install
--path tools/ferridian` remembers it). So a pack anywhere works with no
setup; set `FERRIDIAN_HOME=/path/to/ferridian` only to use a different
clone, or after moving or deleting the one you installed from.
`ferridian doctor` shows which checkout it found and why.

| Command | What it does |
|---|---|
| [`new`](#new) | scaffold a pack that already checks clean |
| [`check`](#check) | compile both halves offline; one error format |
| [`build`](#build) | compile and publish the post chain |
| [`dev`](#dev) | build, launch, hot-reload both halves on save |
| [`debug`](#debug) | switch debug views at runtime; screenshot the game |
| [`capture`](#capture) | scripted screenshots, goldens |
| [`diff`](#diff) | perceptual diff of two captures, as an HTML report |
| [`doctor`](#doctor) | check the machine, print (or apply) fixes |
| [`editor`](#editor) | VS Code settings, tasks, snippets, include tree, reference |
| [`reference`](#reference) | print every uniform, define and material id |
| [`settings`](#settings) | list the pack's settings (read-only) |

Exit codes: `0` success, `1` the pack has errors (or a diff exceeded
`--fail-over`), `2` usage errors. Every error that points into the pack has
a `file:line:col`.

## new

```bash
ferridian new my-pack            # --no-editor to skip .vscode/
```

Writes a pack with both halves: a terrain override with shadows, lighting,
saturation and five debug views; the shadow pass; both again for
[Sodium](geometry-shaders.md#sodium), sharing terrain's fragment body; a one-pass post chain
(`grade`: contrast and vignette); `settings.glsl`; `shots.toml`; a README
explaining each file; and the [editor setup](#editor). The generated
`uniforms.glsl`, `material.glsl` and `camera.slang` come from the engine's
contract tables, so they always match the shim you build against. The pack
passes `ferridian check` as created.

## check

```bash
ferridian check                  # both halves
ferridian check --geometry       # GLSL only     (--post: Slang + manifest only)
ferridian check --format short   # file:line:col: error: message   (for editors and grep)
ferridian check --format json    # for scripts
ferridian check --watch          # re-check on every save
```

- **Geometry**: every core-shader override in every define set the game
  compiles it with (`tools/shader-variants.toml`), each with and without the
  shim's `FERRIDIAN`, through glslang, with `#include <ns:file>` resolved
  the way the game does. An error that only happens in some variants says so
  (`in 4 of 8 variants of block.fsh (only with the shim: FERRIDIAN)`); one
  that happens in every variant of many shaders is reported once.
- **Post**: every Slang pass through slangc (cached by content, so an
  unchanged pass costs nothing), the manifest's schema, and the wiring the
  engine checks at load: every input bound, every binding a resource, every
  push-constant member a declared constant.

Errors are rustc-style: the location, the line, a caret, and a note or a
hint. A warm check of `ferrous` (152 GLSL variants, 22 Slang passes) takes
about a second.

## build

```bash
ferridian build                  # -> <pack>/build/  (--out elsewhere)
```

Compiles the post chain and publishes it atomically. A running game (any
started by `dev`) swaps the new chain in on its next frame, or keeps the
last good one.

## dev

```bash
ferridian dev                    # --no-layer: geometry only; --no-game: watch only
```

Checks both halves, builds the Vulkan layer and the post chain, then
launches Minecraft into the dev world (under the one-client lock: a
`capture` or another `dev` waits its turn). Then, on every save:

| You saved | What happens |
|---|---|
| a geometry file, and every variant compiles | the game reloads its shaders (shaders only, ~1 s; no texture or sound reload) |
| a geometry file that doesn't compile | **nothing is sent to the game**: it keeps the last good shaders. The errors print here and appear in the in-game overlay |
| a post-chain file that builds | the new chain is published and swapped in next frame |
| a post-chain file that doesn't | the last good chain stays; errors here and in the overlay |

If the game's own compiler still rejects a reload (rare: a driver-level
difference), it keeps the last good shaders too and reports the error back
(`game: …` in the terminal, and in the overlay).

**In game:**

| Key | Does |
|---|---|
| F7 / Shift+F7 | next / previous `DEBUG_VIEW` (reloads the shaders with it; no file edit) |
| Ctrl+F7 | hide / show the error overlay |

The overlay sits top-left over the HUD: every problem with its file, line,
message, the offending source line and a caret, until the next clean save.
A badge top-right names the active debug view.

## debug

Debug views without editing the pack. They work with a game started by
`ferridian dev`.

```bash
ferridian debug list                         # the pack's DEBUG_VIEW names and post-chain resources
ferridian debug view normals                 # or a number; `off` for 0
ferridian debug show ao_history              # a post-chain resource, fullscreen
ferridian debug show game_depth --mode depth # log-scaled reversed-Z
ferridian debug show bloom_mip2 --gain 4 --split   # final image left, resource right
ferridian debug screenshot shot.png          # what the game shows now, overlay included
ferridian debug off                          # clear both
```

`debug view` reads the views from the comment above `DEBUG_VIEW` in
`settings.glsl` (`// 0 normal, 1 sunlight, 2 normals, …`), and injects the
value as a define on reload. For that to win, guard the default:

```glsl
#ifndef DEBUG_VIEW
#define DEBUG_VIEW 0
#endif
```

`debug show` splices a display pass after the pack's chain (the pack's own
files are untouched) and publishes it; `--mode` picks the channel (`auto`,
`rgb`, `r`, `g`, `b`, `a`, `depth`).

## capture

```bash
ferridian capture                    # every shot in shots.toml -> .ferridian/captures/<time>/
ferridian capture noon forest        # just these
ferridian capture 'dusk:12600:-60:6@0,-400'   # an inline shot
ferridian capture --golden           # write the pack's goldens/
ferridian capture --rev HEAD~3       # the pack as it was at a git revision
ferridian capture --fresh            # a new client even while `dev` runs
```

A shot is `name:time:yaw:pitch[:flags][@where]`. Flags: `rain`, `hand`,
`mobs`, `third`, `ground`. `where` is `x,z` (the surface there), `x,y,z`,
`nether:x,z`, `end:x,y,z` or `water:x,z`. `shots.toml` names them:

```toml
[[shot]]
name = "sunset"
time = 12600
yaw = -60
pitch = 6
at = "0,-400"
```

A capture boots its own client, which takes a few minutes (the game
boots, loads the world, waits for every chunk). `latest` always points at
the newest one. It needs the dev save; without it `capture` stops at once
and says how to make it.

While `ferridian dev` runs a game for the pack, `capture` takes the shots
in that game instead, through [the dev channel](#the-dev-channel): seconds
per shot, no boot. Afterwards the game puts back what the shots changed
(where you stood and looked, the game mode, the time and weather and their
game rules, the HUD, the camera) and carries on. The dev overlay stays out
of the shots. So that nothing else in the dev world changes, only shots
with no flags but `rain`, `third` and `ground`, and none in the End, are
taken this way; for the others, a debug view left on, or a capture
`--no-layer` when `dev` runs with the layer (or the other way round),
`capture` says so and stops. `--fresh` always boots a new client (it waits
for the dev game to exit), and `--rev` always does.

A shot in the dev game is close to one from a fresh client, not identical:
it has the dev window's size, chunks and mobs as the session left them, and
the post chain's history so far. Take goldens and the captures you compare
with them the same way.

## diff

```bash
ferridian diff golden                # goldens vs the latest capture
ferridian diff rev:main latest       # captures main on demand, then compares
ferridian diff golden --fail-over 80 # exit 1 if any shot has >80% visibly changed pixels
```

Compares shot by shot in CIELAB (ΔE76, after a 3×3 blur so single-pixel
noise from TAA and dithering doesn't count). For each shot it reports the
mean and 99th-percentile ΔE and the share of pixels that changed visibly
(ΔE > 2.3, a just-noticeable difference) and obviously (ΔE > 10). It
writes `index.html`: per shot, a swipe slider between before and after and
a heatmap of where it changed.

During a capture the clouds, the rain and the geometry stage's clock
(waving plants, water, rain shading) stand still, an `x,z` shot lands on
the same spot every time, and every shot ends on the same 64-frame run-up
of temporal-AA jitter, so two runs of an unchanged pack nearly match: on
`ferrous`, 0.05 to 0.2 mean ΔE and 0.1 to 0.6 % of pixels past ΔE 2.3,
rain included (a busy CPU, which loads far chunks less evenly, can double
that). What still varies is the post chain's noise (its clock keeps
running, for eye adaptation), wandering mobs and rain's splashes. Diff two runs once to learn the floor before choosing
`--fail-over`. Set `FERRIDIAN_CAPTURE_LIVE=1` to let time run. See
[Troubleshooting](troubleshooting.md#captures-and-diffs).

## doctor

```bash
ferridian doctor          # report
ferridian doctor --fix    # apply the safe fixes
```

Checks the pack, the checkout, JDK 25 (through mise), gradle, glslang,
vanilla's shaders, slangc (against the pinned version), a Vulkan driver,
whether the layer is built and current, git-lfs and the goldens, and the dev
save. Every failure prints the command that fixes it. `--fix` applies the
safe ones in dependency order, carrying on past any that fail:

1. JDK 25 and gradle: `mise install java gradle` in the checkout (with mise);
2. the Minecraft client jar: gradle in `shim/` once, so Loom downloads it;
3. vanilla's shaders, extracted from it;
4. the pinned slangc (below);
5. the Vulkan layer, if it's missing or older than its sources;
6. the goldens: `git lfs pull`, if any are still LFS pointers;
7. the dev save, copied from the main checkout when you're in a worktree.

glslang, git-lfs and the Vulkan driver come from your package manager, and
a fresh clone's dev save from creating it once in game (`doctor` says how).

slangc comes from Slang's official release archive for your OS and CPU
(`SLANG_VERSION` in `ci/mesa.Dockerfile`, the version CI uses), verified
against the SHA-256 pinned in `ci/slang.sha256` and unpacked whole to
`~/.cache/ferridian/slang-<version>/` (`$XDG_CACHE_HOME` if set). If the
download fails it copies the same build out of the `ferridian-mesa:harness`
Docker image, when you have it. `--fix` leaves slangc alone when
`FERRIDIAN_SLANGC` is set or the one found is already the pinned version.
`check` looks for slangc in `--slangc`, `FERRIDIAN_SLANGC`, that cache,
then `PATH`.

## editor

```bash
ferridian editor          # --force to overwrite
```

Writes, under the pack:

- `.vscode/settings.json`: file associations, the GLSL include path, the
  Slang language server's search paths and defines;
- `.vscode/tasks.json`: a background **ferridian check** task (Ctrl+Shift+B)
  whose problem matcher puts every error in the Problems panel;
- `.vscode/ferridian.code-snippets`: `ifferridian` (a FERRIDIAN guard), `incf` / `incm`
  (includes), `debugview`, `ismat`, `pass`, `constants`, `[[pass]]`, `[[constant]]`;
- `.vscode/extensions.json`: the Slang, GLSL and TOML extensions;
- `.ferridian/include/`: every include the shaders can reach (yours, the
  shim's, vanilla's), laid out so `#include <ns:file>` resolves in the
  editor;
- `.ferridian/reference/ferridian.d.glsl` and `.slang`: every uniform,
  sampler, define and material id with what it means.

`new` runs it for you. The reference is generated from the engine's
contract tables, so it can't drift from the shim.

## reference

```bash
ferridian reference          # GLSL (geometry)
ferridian reference slang    # Slang (post chain)
```

Prints the same reference to stdout.

## settings

```bash
ferridian settings           # --json for scripts
```

Lists the pack's settings: each `#define` in `settings.glsl` with its value
and the comment above it, and each post-chain constant with its default and
range. Read-only; change a value by editing the file (a `dev` session
reloads it).

## Old scripts

| Script | Now |
|---|---|
| `tools/dev.sh [pack]` | runs `ferridian dev` (`NO_LAYER=1` is `--no-layer`) |
| `tools/check-shaders.py [resourcepack]` | the same GLSL check as `ferridian check --geometry`, from the same `tools/shader-variants.toml`; kept for the pre-commit hook and CI |
| `tools/capture.sh <dir> [shots]` | the repository's capture harness (goldens, CI). Use `ferridian capture` for a pack's own shots |

## The dev channel

`dev` and the game talk through plain files in `<pack>/.ferridian/dev/`,
written atomically and polled on both sides, so either can restart and
every message can be read with `cat`:

| File | From | Meaning |
|---|---|---|
| `diagnostics.json` | CLI | what the overlay shows: `geometry` and `post` diagnostics, a status line per half, the active `post_view` |
| `reload` | CLI | a number; when it changes, the game reloads its shaders |
| `defines.properties` | CLI | `NAME=value` defines injected on that reload (`DEBUG_VIEW`) |
| `views.json` | CLI | the pack's debug views, for F7 |
| `screenshot` | CLI | a path; the game saves its next frame there and answers in `screenshot.done` |
| `capture.json` | CLI | `id`, `out`, `shots` (`name:time:yaw:pitch[:flags][@where]`, comma-separated); the game takes the file away when it starts, and answers in `capture.done` (`id`, `ok`, `message`) |
| `game.json` | game | the last reload: `ok`, `millis`, `message`, the game's own compile `errors`, the active `debug_view` |
| `session.json` | CLI | the `dev` process's pid, and whether its game runs the post chain (`layer`), while it runs |
| `client.log` | CLI | the full game log |

The game only polls the channel when `dev` launched it
(`FERRIDIAN_DEV_DIR`) or a `dev` session is live for the mounted pack, so a
player never sees any of it.
