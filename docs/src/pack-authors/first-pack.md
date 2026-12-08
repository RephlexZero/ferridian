# Your first pack in 10 minutes

By the end you'll have a pack with sun shadows and a colour grade running
in Minecraft, changed it live, broken it on purpose and seen exactly where,
and compared two versions side by side.

You need a Ferridian checkout (this repository), Rust, and
[mise](https://mise.jdx.dev). Everything else `ferridian doctor` fetches.

## 1. Install the tool and check the machine (2 minutes)

```bash
cd ferridian                              # the checkout
cargo install --path tools/ferridian
ferridian doctor --fix
```

`doctor` checks the JDK, gradle, glslang, slangc, the Vulkan driver, the
layer and the dev world, and prints the command for anything missing.
`--fix` does the safe ones for you, in order: JDK 25 and gradle (through
mise), Minecraft itself (gradle has Loom download it; a few minutes the
first time), vanilla's shaders out of it (your shaders include them), the
pinned `slangc`, the Vulkan layer, the goldens (`git lfs pull`) and, in a
worktree, the dev world. It ends with `ready`, or a list of what's left.
glslang and the GPU driver come from your system's package manager.

On a fresh clone the only thing left is the dev world: the first
`ferridian dev` opens on "Failed to Quick Play"; click **Back to World
List**, then **Create New World** (it's already named "New World"). Every
`dev` and `capture` after that opens it.

Your packs can live anywhere: `ferridian` remembers the checkout it was
installed from and launches the game from there. (`FERRIDIAN_HOME` points
it at a different clone.)

## 2. Make a pack (30 seconds)

```bash
ferridian new sunset
cd sunset
ferridian check
```

```text
created sunset
  geometry  resourcepack/   terrain shaders with sun shadows; knobs in settings.glsl
  post      pack.toml       one `grade` pass (shaders/grade.slang)
  ...
ok: geometry: 116/116 variants of 10 shader(s) compile; post: 1 pass(es) compile and wire (704 ms)
```

A Ferridian pack has two halves, and you can use either or both:

| | Where | Language | Runs |
|---|---|---|---|
| **geometry** | `resourcepack/` | GLSL, Minecraft's own core shaders | as each block, entity and particle is drawn: lighting, shadows, materials |
| **post chain** | `pack.toml` + `shaders/` | Slang | after the world, over the finished frame: AO, bloom, grading |

The scaffold's `README.md` walks through every file. The ones you'll touch
first:

- `resourcepack/assets/ferridian/shaders/include/settings.glsl`: the knobs;
- `resourcepack/assets/ferridian/shaders/include/terrain_fragment.glsl`: how
  terrain is lit (`core/terrain.fsh` and Sodium's fragment shader both
  include it);
- `shaders/grade.slang` and its `[[pass]]` in `pack.toml`: the colour grade.

Open the folder in VS Code. The **ferridian: check (watch)** task starts by
itself and puts every error in the Problems panel. Hover a uniform for what
it means; the reference is generated at `.ferridian/reference/ferridian.d.glsl`.

## 3. Play it (2 minutes, mostly Minecraft starting)

```bash
ferridian dev
```

This checks the pack, builds the post chain, and launches Minecraft 26.3
into the dev world with your pack on. Leave it running. From now on, every
time you save a file the tool checks it first, then hands it to the game.

## 4. Change it live (1 minute)

In `settings.glsl`, make shadows darker and the world more saturated:

```glsl
#define SHADOW_STRENGTH 0.9
#define SATURATION      1.4
```

Save. The terminal says

```text
changed: resourcepack/assets/ferridian/shaders/include/settings.glsl
geometry: 116 variants ok (412 ms) -> reload #1
game: shaders reloaded (reload #1) (150 ms)
```

and the game updates in about a second. Only the shaders reload, so the
world stays where it is.

Now the post chain. In `pack.toml`, set the vignette's `default = 0.8` and
save. The new chain is swapped in on the next frame.

## 5. Break it on purpose (1 minute)

Make a typo in `terrain_fragment.glsl`, `SATURATION` → `SATURATON`, and one in
`grade.slang`, `settings.contrast` → `settings.contrst`. Save both.

```text
error: [geometry] 'SATURATON' : undeclared identifier
  --> resourcepack/assets/ferridian/shaders/include/terrain_fragment.glsl:78:48
   |
78 |     color.rgb = max(mix(vec3(grey), color.rgb, SATURATON), 0.0);
   |                                                ^^^^^^^^^
   = note: in 23 variants of 2 shaders (only with the shim: FERRIDIAN): block_layer_opaque.fsh 7/12, terrain.fsh 16/28; e.g. terrain.fsh [FERRIDIAN]

error[E30027]: [post] 'contrst' is not a member of 'Settings'
  --> shaders/grade.slang:25:47
   |
25 |     color = saturate((color - 0.5) * settings.contrst + 0.5);
   |                                               ^^^^^^^
   = note: in pass grade

geometry: 1 error(s); not reloaded, the game keeps the last good shaders
```

Nothing broken reaches the game. It keeps drawing the last good shaders,
and the same errors appear in a red panel over the game, with the line and
a caret. Fix the typos and save: the panel clears and the game reloads.

`ferridian check` gives the same report without a game, and exits 1, so it
works in CI and in a pre-commit hook.

## 6. Look inside (1 minute)

Press **F7** in game to step through the pack's debug views: sunlight,
normals, lightmap, material ids. **Shift+F7** steps back. They're the
values named in `settings.glsl`'s `DEBUG_VIEW` comment, and adding your own
is one more `#elif` and one more name in that comment.

From the terminal:

```bash
ferridian debug view normals        # same as F7, by name
ferridian debug show game_depth     # any post-chain resource, fullscreen
ferridian debug off
ferridian debug screenshot          # what the game shows, as a PNG
```

## 7. Compare before and after (3 minutes, unattended)

```bash
ferridian capture --golden          # the reference: noon, sunset, forest (shots.toml)
# ... change something ...
ferridian capture
ferridian diff golden
```

`diff` writes `.ferridian/diffs/golden-vs-latest/index.html`: per shot, a
swipe slider between the two and a heatmap of what changed, scored by how
visible the change is. `ferridian diff rev:main` compares against the pack
as it was on another git revision, without a checkout.

## Next

- [The ferridian CLI](cli.md): every command and flag.
- [Geometry Shaders](geometry-shaders.md): what the shim gives a core
  shader (uniforms, the shadow map, material ids) and the rules.
- [Pack Format](pack-format.md): passes, resources, constants, mips.
- [Troubleshooting](troubleshooting.md): when something doesn't work.
- `packs/ferrous` is the house pack, the biggest example of both halves.
