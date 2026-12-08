# The Options Menu

Players change a pack's settings in game, from **Video Settings → Shader
Packs… → Shader Options…**. You do not write that menu. The game builds it
from two files you already have:

- `#define`s in `resourcepack/assets/ferridian/shaders/include/settings.glsl`,
  which configure the geometry stage;
- `[[constant]]` entries in `pack.toml`, which configure the post chain.

A short comment beside each line is enough to make a good menu. A line with
no comment still shows up, with sensible guesses, so a pack that never heard
of this page still gets a working menu.

## `settings.glsl`

Annotations go in the trailing `//` comment of a `#define`. The part in
square brackets says what kind of control the player gets. The rest of the
comment becomes the tooltip.

```glsl
// @screen Lighting
#define SUN_BRIGHTNESS  1.5   // [0.0 4.0] How bright direct sunlight is
#define BLUR            2.0   // [0.0 4.0 step=0.5] Shadow softness
#define SHADOW_SAMPLES  16    // [4 8 16 32] Shadow filter taps
#define HELD_LIGHT      1     // [OFF ON] Held torches light the world
#define DEBUG_VIEW      0     // [0=Normal 1=Shadow_visibility 2=Normals]
#define FANCY_FOG             // Volumetric-looking fog
// #define CHEAP_WATER        // Flat water instead of waves
```

| Annotation | Control | What gets written back |
|---|---|---|
| `[min max]` | slider from `min` to `max`, about 100 steps | the number, with the same decimal style as the default (`1.25`, `3`) |
| `[min max step=s]` | slider with step `s` | as above |
| `[a b c ...]` | button that cycles through these values | the chosen value |
| `[0=Label 1=Label ...]` | cycle button with names; `_` reads as a space | the number |
| `[OFF ON]` | on/off toggle | `0` or `1` |
| no value (`#define NAME`) | on/off toggle | the line, or the line commented out (`// #define NAME`) |
| `// @screen Name` (its own line) | puts every option below it on the "Name" sub-screen | — |
| a view list in the comment right above (see below) | cycle button with names | the number |

The label is the define's name in title case: `SUN_BRIGHTNESS` becomes "Sun
Brightness". A value-less define that is commented out (`// #define NAME`)
counts as a toggle that is off. A commented-out define *with* a value
(`// #define NAME 2`) is just a comment.

Options above the first `// @screen` line go on the menu's main page. Each
`@screen` gets a button on the main page, in file order.

**View lists.** A whole-number define with no brackets can take its
choices from the comment block directly above it, written as numbered
entries separated by commas:

```glsl
// 0 normal, 1 shadow visibility, 2 shadow map depth (top-left inset),
// 3 normals, 4 lightmap (r = block, g = sky), 5 material id.
#ifndef DEBUG_VIEW
#define DEBUG_VIEW 0
#endif
```

This gives a cycle button with "Normal", "Shadow visibility", "Shadow map
depth (top-left inset)" and so on. This is the format `ferridian debug view`
and F7 read for `DEBUG_VIEW`, so one comment serves the menu and the
developer tools. Don't add a bracket annotation to `DEBUG_VIEW` as well,
because the tools read its trailing comment as part of the list. The
comment counts as a list only if it starts with an entry, has at least two
entries, and includes the default. A blank line between the comment and
the define (or a `// @screen` line) breaks the link. An ordinary
description such as `// 2 cascades cover 64 blocks` stays a description.

**Without annotations.** A plain `#define NAME 1.5` becomes a slider from
`min(0, default)` to twice the default (or 0 to 1 for a default of 0). Its
trailing comment, if any, is the tooltip. These lines are never hidden, so a
pack that annotates nothing still has a menu. The guessed range is often
wrong, though, so annotate anything a player is likely to touch.

**What the menu skips.** Vectors and other expressions
(`#define TINT vec3(...)`), the include guard (`#ifndef X` / `#define X`
with no value), and anything it cannot parse are left out. A malformed line
is skipped. It never breaks the menu or the shader.

**Defaults a tool can override.** A define wrapped as `#ifndef X` /
`#define X 0` / `#endif` is still an option. The menu sets the value inside
the guard. If something defined `X` first (for example `ferridian debug view`
or F7 for `DEBUG_VIEW`), that value wins.

**How a change reaches the shader.** The menu never edits your file. When
the game loads `settings.glsl`, the player's values replace the values on
the matching `#define` lines in memory. Comments and alignment are kept.
Changing a define means recompiling, so the menu applies these changes with
one resource reload when the player presses Apply or Done (the same as
F3+T). Make sure every value in a range compiles. `tools/check-shaders.py`
only checks the defaults.

A define that no shader mentions outside its own `#define` line (comments
aside) is applied without the reload, since there is nothing to recompile.
Ferrous's `TAA_JITTER` is one: only the shim reads it.

## `pack.toml` constants

Every `[[constant]]` becomes a slider for a number (`f32`, `i32`, `u32`) or a
toggle (`bool`), using the `min`/`max` you already declare. They go on a
"Post-processing" screen unless you say otherwise. Three optional keys
improve them:

```toml
[[constant]]
name = "bloom_intensity"
type = "f32"
default = 0.55
min = 0.0
max = 2.0
label = "Bloom"                                  # instead of "Bloom Intensity"
description = "Glow around bright light; 0 turns it off."
screen = "Effects"                               # instead of "Post-processing"
```

An integer constant (`i32`, `u32`) can name its values instead, and becomes
a button that cycles through them, like a `[0=A 1=B]` define. `choices` lists
one name for every value from `min` to `max`, in order (`packc validate`
refuses a list of any other length):

```toml
[[constant]]
name = "grade"
type = "u32"
default = 0
min = 0
max = 4
label = "Colour grade"
choices = ["Neutral", "Warm", "Cool", "Film", "Vivid"]
```

Constants change **live**, without a reload or a rebuild. The values are
push constants, so the layer re-encodes them (clamped to `min`/`max`) on the
next frame, and the player sees each slider move as they drag it. Vector
constants are not shown yet.

## Pack description and profiles

```toml
[pack]
name = "mypack"
version = "1.0"
authors = ["you"]
description = "One line for the pack list."

[[profile]]
name = "Low"
values = { bloom_intensity = 0.0, HELD_LIGHT = 0 }

[[profile]]
name = "High"
values = {}
```

`description` is the line under the pack's name on the Shader Packs screen.

Each `[[profile]]` is an entry on the options menu's Profile button, in the
order you declare them. Low/Medium/High/Ultra is the convention. Choosing a
profile resets every option to its default, then applies the profile's
`values`. Those can name constants or `settings.glsl` defines. If the
player's values match no profile, the button shows "Custom". `packc validate`
checks that profile values for constants are in range. A name that is not a
constant is taken to be a define and is checked when the game reads it.

## Where a player's choices live

Choices are saved in `<game>/ferridian/packs/<pack>.txt` as `NAME=value`
lines, holding only the values that differ from the default. Values are
checked against your declarations when they load. A hand-edited value out
of range is clamped. A name your pack no longer declares is ignored, so
renaming an option resets it rather than breaking anything.

## A worked example: `ferrous`

`packs/ferrous` shows how small the change is. Its `settings.glsl` gained
`// @screen` lines and `[OFF ON]` on `HELD_LIGHT`. `DEBUG_VIEW` needed
nothing, because its existing view list already names the choices. Every
other knob uses the unannotated fallback. Its
`pack.toml` gained a description, `label`/`description` on each constant,
and four profiles.
