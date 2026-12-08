# Troubleshooting

Start with `ferridian doctor`. It checks everything below that can be
checked, and prints the fix. `ferridian doctor --fix` applies the safe ones.

## Setup

**`slangc not found`**
: `ferridian doctor --fix` downloads the pinned version's release archive
  for your OS and CPU from github.com/shader-slang/slang, checks it against
  the SHA-256 in `ci/slang.sha256`, and unpacks it whole (slangc loads the
  libraries beside it) to `~/.cache/ferridian/slang-<version>/`. Offline,
  or if the download fails, it falls back to copying it out of the
  `ferridian-mesa:harness` Docker image when you have that
  (`docker build -f ci/mesa.Dockerfile -t ferridian-mesa:harness .`). To
  use your own instead, set `FERRIDIAN_SLANGC=/path/to/slangc` or pass
  `--slangc`. A different version works, but `doctor` warns: diagnostics
  and codegen may differ from CI.

**`… has SHA-256 …, but ci/slang.sha256 pins …`**
: The download isn't the archive the checkout pins, so nothing was
  installed. Retry (a proxy or a truncated download), and if it persists,
  `git pull` the checkout: a Slang bump changes `SLANG_VERSION` and
  `ci/slang.sha256` together.

**`glslangValidator not found`**
: Install glslang from your distribution (`glslang`, `glslang-tools`).
  The geometry check needs it; the game doesn't.

**`vanilla shaders aren't extracted yet` / `no Minecraft … client jar`**
: Your shaders `#include <minecraft:…>` files from the game jar.
  `ferridian doctor --fix` runs gradle in `shim/` once so Loom downloads
  the game (to `~/.gradle/caches/fabric-loom/`, or `$GRADLE_USER_HOME`),
  then extracts them. A pack made before that has no vanilla files in
  `.ferridian/include/`: `ferridian editor` relinks them.

**`java 17` / `need 25+`**
: The repository's `mise.toml` pins JDK 25 and gradle;
  `ferridian doctor --fix` runs `mise install java gradle` for you. The
  tool runs gradle through `mise exec`, so your system Java doesn't
  matter. Without mise, install JDK 25 and gradle 9 yourself.

**`goldens are Git LFS pointers`**
: `ferridian doctor --fix` runs `git lfs pull` when git-lfs is
  installed; otherwise install it and run `git lfs install && git lfs
  pull`. Until then `diff golden` compares against 130-byte text files.

**`no Ferridian checkout found` / `FERRIDIAN_HOME`**
: `check`, `dev`, `capture` and `diff rev:` need a Ferridian checkout (for
  vanilla's shaders and the game). `ferridian` finds the one containing the
  pack, else the one it was installed from with `cargo install --path
  tools/ferridian`. If you moved or deleted that clone, reinstall from where
  it is now, or `export FERRIDIAN_HOME=/path/to/ferridian` (which always
  wins). `ferridian doctor`'s `checkout` line says which one it uses.

## Launching

**`waiting for another Ferridian game client (a capture?) to finish...`**
: Only one dev client runs at a time (they share a run directory and a
  GPU). A `capture`, a `dev`, or `tools/capture.sh` holds
  `/tmp/ferridian-client.lock`; yours starts when it exits. Close the other
  game, or wait.

**`Failed to Quick Play` / `no dev save`**
: The dev client opens the "New World" save in `shim/fabric/run/saves/`.
  In a git worktree, `ferridian doctor --fix` copies it from the main
  checkout. On a fresh clone there's none yet, and the game can't make it
  by itself: click **Back to World List**, then **Create New World** (the
  name is already "New World"). `capture` refuses to start without it
  rather than wait out its timeout.

**The game sits at the title screen or a "Welcome to Minecraft" screen**
: The launcher turns off the first-launch accessibility screen in
  `shim/fabric/run/options.txt`; if you started the game some other way,
  click Continue once.

**No post chain, but the geometry shaders are on**
: The post chain runs in the Vulkan layer, so the game must use the
  Vulkan backend (the dev client does) and the layer must be built
  (`doctor`). Check the terminal for `post: …` errors: until the chain
  builds once there is nothing to show. `--no-layer` turns the post chain
  off on purpose.

**`Could not authorize you against Realms` / `sessionserver … timed out`**
: Harmless. The dev client is offline.

## Editing

**I saved and nothing happened**
: Look at the terminal. A geometry edit that doesn't compile in *every*
  variant is never sent to the game (`not reloaded, the game keeps the
  last good shaders`), and the errors are in the in-game panel. If the
  panel is hidden, Ctrl+F7 shows it.

**An error only "in 2 of 8 variants" / "only with the shim: FERRIDIAN"**
: The game compiles each core shader several times with different
  defines (alpha cutout, transparency phases, multi-draw terrain), and
  once more with Ferridian's `FERRIDIAN` define. The note names the
  variants that fail and gives an example. Typically it's code that uses a
  Ferridian uniform outside `#ifdef FERRIDIAN`, or an input that only
  exists in some variants (`#ifdef OIT_ALPHA_ONLY` has no colour output).
  `tools/shader-variants.toml` lists them all.

**The check passes but the game says `the game rejected the shaders`**
: The game's compiler disagreed with glslang (rare, and usually a
  driver-specific limit). It kept the last good shaders, and its error is in
  the terminal (`game: …`) and in the panel, with the file and line it
  gave. Please report it: the offline check should catch it.

**`Unable to find shader defined uniform (FerridianSceneColor)`** (or another `Ferridian…` sampler)
: The game rejects a pipeline that declares a sampler the shim doesn't bind
  there, even an unused one, and falls back to vanilla's shaders. Some only
  exist under their own define (`FerridianSceneColor`/`Depth` with
  `FERRIDIAN_SCENE`, `FerridianNormals`/`Specular` with `FERRIDIAN_PBR`;
  `ferridian reference` lists them), so declare them inside
  `#ifdef` that define. Packs made by an older `ferridian new` have them
  unguarded in `uniforms.glsl`: copy the current one from a fresh
  `ferridian new`. `ferridian check` can't see this one; the game reports
  it in the terminal and the overlay.

**Light levels look wrong, or everything is fullbright, when I override `terrain`**
: While a pack overrides terrain, the shim stamps material ids into the
  high bits of `UV2`. Mask the light before using it:
  `ferridian_light(UV2)` (from `material.glsl`), or `UV2 & 255`.

**F7 does nothing / `debug view` doesn't change anything**
: The pack's `DEBUG_VIEW` must be overridable, so wrap its default in
  `#ifndef DEBUG_VIEW … #endif` (a new pack already does), and name every
  value in the comment above it (`// 0 normal, 1 sunlight, …`). F7 is
  ignored while a menu or chat is open.

**`input "x" isn't produced by any earlier pass` (post)**
: Inputs bind by name: the Slang parameter, the pass's `inputs` entry and
  some earlier pass's `outputs` (or a `[[resource]]`, or a builtin:
  `game_color`, `game_depth`) must all match. The error points at the
  quoted name in `pack.toml`.

**A push-constant value is ignored (post)**
: Constants match the `[[vk::push_constant]]` struct by *member name*, and
  the struct must fit in 128 bytes. `ferridian check` reports a member with
  no `[[constant]]`.

## Captures and diffs

**`a ferridian dev game is running for this pack, but …`**
: `capture` takes its shots in the running dev game when it can (see
  [capture](cli.md#capture)). It can't for shots that change the world
  (`mobs`, `hand`, End shots), with a debug view on, or when it and `dev`
  disagree about the layer. Fix what it names, or `--fresh` to boot a new
  client once the dev game exits.

**`capture` times out**
: Captures wait for every chunk to render. On a slow machine raise
  `--timeout` (seconds); the game log is in the capture directory.

**`diff` reports changes I didn't make**
: Captures freeze the clouds, the rain and the geometry stage's
  animations, but two runs are still not pixel-identical: the post chain's
  AO noise and eye adaptation run on real time, mobs wander, and rain
  splashes at random. On `ferrous`, two identical runs measure 0.05 to 0.2
  mean ΔE and 0.1 to 0.6 % "visible" pixels, where a real change
  (saturation 2.2 → 1.08) measured 15–21 mean ΔE and over 99 %. Diff two
  runs of the unchanged pack first to learn your noise floor, judge by the
  heatmap and mean ΔE, and set `--fail-over` above that floor. If time
  must run during the shots, set `FERRIDIAN_CAPTURE_LIVE=1`.

## Still stuck

`ferridian dev --verbose` prints the whole game log, and
`<pack>/.ferridian/dev/client.log` always has it. The dev channel files
next to it (`diagnostics.json`, `game.json`) show what the tool and the game
last told each other; see [the CLI reference](cli.md#the-dev-channel).
