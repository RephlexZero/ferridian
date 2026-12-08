# Geometry Shaders

A pack's `resourcepack/` directory is mounted by the Fabric shim as a
required, top-priority resource pack, straight from your source tree. Any
file you put under `assets/minecraft/shaders/core/` replaces the vanilla
shader of the same name; the game compiles it itself (GLSL, Vulkan
semantics), so an override has exactly the inputs and outputs of the
shader it replaces. Start from the vanilla file: `ferridian doctor --fix`
extracts all of them to `target/vanilla-shaders/<version>/` (and `ferridian new`
scaffolds a pack that already overrides terrain).

What Ferridian adds on top of vanilla:

## The `FERRIDIAN` define and uniforms

World shaders (`terrain`, `block`, `entity`, `item`, `particle`, `clouds`,
`sky`, `stars`, `position_tex` (the sun, moon and End flash: check the
dimension and that the projection is a perspective one before changing
anything), and a few world-only render types) are compiled with
`FERRIDIAN` defined and get one extra uniform block and the shadow map.
Include `<ferridian:uniforms.glsl>` from `ferrous` (or copy it — the layout
must match exactly) and guard everything with `#ifdef FERRIDIAN`, so the
same file still compiles for the pipelines that don't get them.

| Uniform | Meaning |
|---|---|
| `ShadowView`, `ShadowProj` | world (camera-relative) → shadow clip space |
| `GbufferView`, `GbufferProj` (+ `Inverse`, `Prev…`) | this frame's and last frame's camera matrices |
| `SunDirection`, `MoonDirection` | world space; `w` = height |
| `ShadowLightDirection` | whichever body casts shadows; `w` = 1 sun, 0 moon |
| `SkyColorRain` | vanilla sky colour; `a` = rain strength |
| `FogColorEnd` | vanilla fog colour; `a` = render-distance fog end |
| `CameraPositionWrapped` | camera world position mod 4096; `w` = eye in water (1), lava (2), powder snow (3) |
| `CameraDeltaFrameTime` | camera movement since last frame; `w` = frame time (s) |
| `TimeParams` | day-time ticks, seconds (wraps hourly), moon phase, star brightness |
| `ShadowParams` | half extent (blocks), resolution, distortion, enabled |
| `ViewParams` | width, height, near, far |
| `WorldParams` | dimension (0 overworld, −1 nether, 1 end), thunder, night vision, darkness |
| `SunriseColor` | vanilla sunrise/sunset tint |
| `HeldLight` | light emitted by the item in each hand, 0..1 (x main, y off hand); z the sky light where the camera is, 0..1, eased over about a second as eyes adapt (0 deep underground: cave fog); w the colour of the brighter hand's light, packed as an integer of 5-6-5 bits (red in the top 5, so `floor(w / 2048) / 31` is red), 0 for a light of no particular colour (a torch) |
| `CloudParams` | the vanilla cloud layer: `xy` where the camera (world x, z) sits on `FerridianClouds` in blocks (12 per texel, wrapped), `z` the layer's bottom relative to the camera, `w` its opacity (0 when the game draws no clouds) |
| `WeatherParams` | `x` a lightning flash: 1 while the sky flashes, fading over about a tenth of a second; always 0 when the player has turned on the game's **Hide Lightning Flashes**. `y` wetness, 0..1: rises with the rain over a few seconds and dries over about a minute after it stops (ferrous's rainbow is `wetness - rain`); both follow the rain falling where the camera is, so they stay 0 in deserts and snowy biomes. `z` how wet open ground is: the rain falling at the camera, and as it dries about half of `y` (the ground drains first). `w` 1 where the camera's biome is cold enough to snow, 0 elsewhere (and outside the overworld), eased over a few seconds (ferrous shows its aurora there) |
| `ShadowMap` (sampler) | sun/moon depth, reversed-Z, distorted — see `shadow.glsl` |
| `ShadowMapTranslucent` (sampler) | depth of the translucent casters alone (stained glass, ice, slime…), same projection; 0 where there are none |
| `ShadowColor` (sampler) | RGBA8 colour those translucent casters filter sunlight to; white where there are none |
| `FerridianClouds` (sampler) | the game's cloud texture, repeat-wrapped and linear; alpha marks a cloud cell. At camera-relative `pos`, cloud cover is `texture(FerridianClouds, (CloudParams.xy + pos.xz) / (12.0 * textureSize(FerridianClouds, 0))).a` — ferrous's `ferridian_cloud_shadow` (`shadow.glsl`) projects along the light to the layer first |
| `FerridianLights` (sampler, terrain, entities, items and moving blocks, with `FERRIDIAN_LIGHTS`) | the light-emitting blocks within 24 blocks of the camera, nearest first, up to 64, one column each of a 64 x 3 RGBA8 texture: row 0 holds x and z, row 1 y (each 16 bits, low byte first: the block centre wrapped to 4096 blocks, in sixteenths of a block, like `CameraPositionWrapped`) and `b` = light level * 17; row 2 the light's linear colour, with alpha 0 past the last light. Read with `texelFetch`. `ferrous`'s `ferridian_set_block_light_color` (`lighting.glsl`) tints block light by it, on terrain and on models in the world (not GUI items: their position is on the screen); `FERRIDIAN_LIGHTS=0` turns it off |

**Jitter.** When the selected pack declares a `TAA_JITTER` option that is on
(ferrous does, in `settings.glsl`), the Vulkan layer is running its post chain,
and the game is drawing a level, the shim nudges the level's projection by a
sub-pixel Halton (2, 3) offset each frame, for the pack's temporal resolve to
un-jitter. `GbufferProj` and `GbufferProjInverse` are then the jittered
matrices the world is actually rasterised with (so screen-space lookups such
as water reflections line up); the post chain gets the unjittered ones plus
the offset in `camera.jitter`. The hand and GUI are never jittered.

The shadow map is rendered by the shim before the main pass from the
terrain around the camera (`FERRIDIAN_SHADOW_RES`, default 2048;
`FERRIDIAN_SHADOW_DISTANCE`, default 128 blocks; `FERRIDIAN_SHADOWS=0`
turns it off). Its caster shader is the pack's own
`core/ferridian_shadow.vsh/.fsh`, so waving plants can sway in their
shadows too.

In the overworld the shadow light is the sun by day and the moon by night.
The End has neither, so there the shim casts shadows from a fixed light high
in its sky, tilted so the pillars' shadows fall across the island
(`ShadowLightDirection`, `w` = 1); `ferrous` lights the End with it
(`END_LIGHT`). The Nether has no shadow map (`ShadowParams.w` = 0).

### What casts shadows

- **Terrain**: every chunk section inside the shadow frustum, through
  `core/ferridian_shadow`.
- **Entities and block entities**: everything within 64 blocks of the
  camera and inside the shadow map — mobs, players (your own body too, in
  third person and in first person, though not while in spectator mode),
  armor stands and what they wear or hold, item frames, dropped items,
  chests, signs, beds, banners and so on. An entity also casts when the
  camera can't see it, for example when it's behind you or behind a hill,
  as long as its shadow could fall into view.
  Their caster shader is the pack's `core/ferridian_entity_shadow.vsh/.fsh`. It
  is depth-only and gets `Position`, `UV0`, `DynamicTransforms`, `Sampler0`
  and the Ferridian uniforms. The fragment shader discards below
  `ALPHA_CUTOUT`: 0.1 for cutout draws and 0.5 for translucent ones, so a
  ghast's or slime's outer layer still casts. `FERRIDIAN_ENTITY_SHADOWS=0`
  turns this part off.

Nothing else casts shadows:

- enchantment glint;
- emissive layers (eyes, glowing parts);
- scrolling-texture and additive render types (beacon beams, the end
  portal, energy swirls);
- name tags and sign text that renders as text;
- vanilla's round blob shadows;
- particles, the world border and weather.

Block entities only cast shadows while their chunk section is visible to
the camera, because that is the only time the game extracts them.

### Coloured shadows

After the opaque casters, the shim renders the translucent chunk layer
into a second pair of targets, `ShadowMapTranslucent` (depth) and
`ShadowColor` (colour), through the same `core/ferridian_shadow` shader
compiled with `TRANSLUCENT_SHADOW` defined. The shader writes the colour
light keeps after passing through the surface (ferrous: the texel's tint,
darker for more opaque glass) and can cull vertices (ferrous culls water,
whose own shading handles its light). A receiver behind a translucent
caster (`receiver < ShadowMapTranslucent`, reversed-Z) multiplies its
sunlight by `ShadowColor`; `ferridian_shadow_tint` in ferrous's
`shadow.glsl` does this with a few filtered taps. Both targets are cleared
to "nothing here" every frame, and when shadows are off.

## The End sky: `FERRIDIAN_END_SKY`

The End's sky is a box of six quads 100 blocks out, drawn with
`core/position_tex_color` and the `end_sky.png` texture, the same shader
the GUI draws its textured quads with. The shim compiles the sky box's
pipeline with `FERRIDIAN_END_SKY` (and `FERRIDIAN`), so an override of
`position_tex_color` can paint its own End sky inside `#ifdef
FERRIDIAN_END_SKY` and keep the vanilla body for everything else.
`Position` there is camera-relative and unrotated, so
`normalize(Position)` is the world direction of the pixel. `ferrous`'s
`position_tex_color` and `end_sky.glsl` do this.

While the Ender Dragon's boss bar is up, the game skips the sky pass
altogether and pulls the fog in to 96 blocks (the boss bar's "world fog"),
so no sky shader runs during the fight; the frame behind the terrain is
the fog colour.

## Rain and snow: `FERRIDIAN_WEATHER`

Falling rain and snow are camera-facing quads drawn with `core/particle`,
the shader every particle uses, with `Sampler0` bound to `rain.png` or
`snow.png`. The shim compiles the two weather pipelines with
`FERRIDIAN_WEATHER` (and `FERRIDIAN`), so an override of `particle` can
style the weather on its own. `ferrous`'s `particle.fsh` draws rain as
faint streaks of clear water lit by the sky (`RAIN_OPACITY`) instead of the
texture's blue.

## The scene behind translucent terrain: `FERRIDIAN_SCENE`

The pipelines that draw the translucent terrain layer (water, stained
glass, ice, slime and honey blocks) also get the opaque scene: a copy of
the main target's colour and depth, taken once a frame just before any
translucent terrain is drawn, after the sky, opaque and cutout terrain, and
solid entities and block entities. Those pipelines are compiled with
`FERRIDIAN_SCENE` defined as well as `FERRIDIAN`, and get two more samplers:

| Sampler | Meaning |
|---|---|
| `FerridianSceneColor` | the main target's colour, display-encoded like the target itself (8-bit, already tonemapped); linear filtering |
| `FerridianSceneDepth` | the main target's depth: the game's reversed-Z device depth, 1 at the near plane and 0 at the far plane and where only sky was drawn; nearest filtering |

Both are the size of the main target; `textureSize` gives it, and
`gl_FragCoord.xy / textureSize(...)` is the current fragment's own uv. To
turn a uv into a view-space position, use `GbufferProjInverse` with
`ndc = uv * 2 - 1` and the depth as is. The game's Vulkan viewport is not
flipped, so uv and NDC agree on both axes; the target is stored upside down
and flipped at the final blit. `ferrous`'s `water.glsl` has
`ferridian_view_to_uv` and `ferridian_scene_distance` for both directions.

Guard every use with `#ifdef FERRIDIAN_SCENE`, not just `FERRIDIAN`. Opaque
and cutout terrain, and every other shader, never get the samplers, and
`FERRIDIAN_WATER_SSR=0` turns the whole feature off: no copy, no samplers,
no define.

`ferrous` uses this for water. It ray-marches reflections against the
depth and falls back to the analytic sky where the ray misses or leaves the
screen. It refracts the bed through the waves and absorbs light with depth.
It then outputs alpha 1, because it has already composited what is behind
it. If your translucent shader does the same, the OIT alpha-only stages
(`OIT_ALPHA_ONLY`) must report the same coverage, or improved transparency
weights it inconsistently; `ferrous`'s `terrain.fsh` shows how. Anything
translucent that was drawn before your surface (other translucent terrain
behind it, translucent entities) is not in the copy, so a surface that
covers fully hides it.

How the shim takes the copy depends on the game's transparency mode.
Normally the game draws solid and translucent geometry in one "Main" render
pass, so the shim ends that pass after the solid half, copies, and reopens
"Main" for the translucent half. Under improved transparency the copy goes
between the solid pass and the OIT stages.

## labPBR resource packs: `FERRIDIAN_PBR`

Players can pair a shader pack with a PBR resource pack in the
[labPBR 1.3](https://shaderlabs.org/wiki/LabPBR_Material_Standard) format,
as they would with BSL or Iris. Such a pack ships `<texture>_n.png` and
`<texture>_s.png` beside a block's texture. The shim reads both for every
sprite in the block atlas and builds two textures laid out exactly like the
atlas, at the same size and with the same mip levels and padding. Terrain
samples them with its own `texCoord0`. Every terrain pipeline (opaque,
cutout, translucent, multi-draw and the OIT stages) is compiled with
`FERRIDIAN_PBR` defined as well as `FERRIDIAN`, and gets two more samplers:

| Sampler | Meaning |
|---|---|
| `FerridianNormals` | the `_n` maps: rg the normal's x and y (DirectX order: green points down the texture, toward +v), b ambient occlusion, a height (255 at the top). A sprite with no `_n` reads `(128, 128, 255, 255)`: flat, unoccluded, full height |
| `FerridianSpecular` | the `_s` maps: r perceptual smoothness, g F0 (0..229 linear) or a metal (230..255), b porosity (0..64) or subsurface (65..255), a emission (0..254; 255 none). A sprite with no `_s` reads all zero |

Both use nearest filtering with mipmaps, so `texture(FerridianNormals,
texCoord0)` picks the same texel and mip level the atlas does. Sample them
before any `discard`, so the mip choice sees the whole pixel quad.

**Telling "no map" apart.** labPBR treats alpha 0 and 255 alike: neither
emits. The shim uses that to keep an all-zero texel free. A pack texel that
really is `(0, 0, 0, 0)` is stored as `(0, 0, 0, 255)`, so
`dot(spec, vec4(1)) > 0` means "this sprite has a specular map". Where it
does not, keep whatever your pack does for vanilla textures. `ferrous` keeps
its per-material guess, so iron still shines without a PBR pack.

**Tangent frame.** Terrain has no normal or tangent attribute. Build the
frame from screen-space derivatives of the position and `texCoord0`. The
cotangent frame (T along +u, B along +v, N the face) is exact for blocks,
whose UVs are affine across a face. Then the normal is
`T * x + B * y + N * z`, with `xy = rg * 2 - 1` and
`z = sqrt(1 - dot(xy, xy))`. `ferrous`'s `pbr.glsl` has `ferridian_tbn`,
`ferridian_labpbr_normal` and `ferridian_surface_from_labpbr`.

**What is and isn't covered.**
- Only the block atlas has companions. Entities, block entities with their
  own textures, items and particles get none.
- Animated sprites get the first frame of their companion.
- A companion of a different resolution from its texture is resampled to
  the texture's size: the layout is the atlas's, so a 128x normal map on a
  16x texture is reduced to 16x.
- In the mip chain, smoothness and porosity average, but F0 and emission
  come from one texel of each 2x2, because averaging a metal id with a
  dielectric F0 gives neither.
- The shim only loads companions while a shader pack is mounted, on the
  resource reload's worker threads, after the atlas is stitched.
- `FERRIDIAN_PBR=0` in the environment turns all of it off: no loading, no
  samplers, no define.

`ferrous` uses the normal for direct and ambient light and for specular.
The face's own normal still decides which side of the terminator a texel is
on, the shadow lookup and wetness. The AO channel darkens ambient light, and
the specular map replaces the per-material guess. Emission adds light, and
subsurface lets light through as foliage does. Its settings are `PBR`,
`PBR_NORMAL_STRENGTH` and `PBR_NORMAL_AO`.

`PBR_POM` (off by default) adds parallax occlusion mapping from the height
channel. Marching through the height map has to wrap inside the sprite, and
no vertex attribute says where the sprite is (Iris passes a mid-texcoord;
the game's vertex format has no room). `ferridian_parallax` recovers it
instead. Block models nearly always take their UVs from the element's own
position in the block, so a face maps one block onto one sprite. The UV's
world-space gradient then gives the sprite's size, and the fragment's
position within its block gives its place in the sprite. Faces whose UV
does not run along a world axis, such as crossed plants, are left flat.

To try it, `python3 tools/labpbr-testpack.py <dir>` writes a small test pack
with stone, cobblestone, planks, grass, three metals, polished diorite,
`_n`-only dirt and emissive diamond ore. Put it in the game's
`resourcepacks/` and enable it.

## Material ids

While your pack overrides `terrain`, the shim stamps a material id into the
high bits of terrain's `UV2` (vanilla uses only 0..240 of each channel):

```
UV2.x = block light | material << 8
UV2.y = sky light   | flags << 8      bit 0: this vertex is at the top of its plant
```

Mask with `& 255` before using the light values. The ids (leaves, plants,
tall-plant halves, water, glass, lava, emissive, torch, vine, lily pad, ice,
metal, fire, portal) are listed in `ferrous`'s `material.glsl`; they must
match `Materials.java` in the shim.

## Sodium

With Sodium installed, terrain is drawn by Sodium's chunk renderer with
Sodium's shader, `assets/sodium/shaders/blocks/block_layer_opaque.{vsh,fsh}`,
compiled once per pass (solid, cutout with `ALPHA_CUTOUT`, translucent
through the game's OIT stages). Override it in your pack and the shim treats
it like vanilla's `terrain`: it gets `FERRIDIAN`, the Ferridian uniform block
and shadow map, `FERRIDIAN_PBR` and, on the translucent pass,
`FERRIDIAN_SCENE`. A pack without the override gets Sodium's own shading.

Sodium's vertices are compact (`CompactChunkVertex`: quantised position,
packed texture coordinates, a light word and a material byte), and its
uniforms have their own names (`u_Globals`, `u_BlockTex`, push constants
for the region offset). `ferrous` keeps one fragment body for both
renderers:

- `ferridian:sodium.glsl` declares Sodium's inputs and uniforms and
  decodes them: `sodium_model_position()`, `sodium_texture_coord()`,
  `sodium_light()` (0..240 block and sky light, as vanilla's `UV2`),
  `sodium_material()` and `sodium_uv2()`, which rebuilds vanilla's
  `UV2` with the [material id](#material-ids) and plant-top flag, so
  code written for vanilla's `UV2` works unchanged.
- `block_layer_opaque.fsh` `#define`s vanilla's names (`Sampler0`,
  `FogColor`, the fog function) onto Sodium's, then includes the same
  `ferridian:terrain_fragment.glsl` as `core/terrain.fsh`.

The shadow casters are Sodium's too: the shim draws Sodium's chunks into
the shadow map with `sodium:blocks/ferridian_shadow.{vsh,fsh}` (with
`ALPHA_CUTOUT=0.5` for cutout blocks and `TRANSLUCENT_SHADOW` for coloured
shadows). Copy `ferrous`'s pair; only the vertex shader differs from
`core/ferridian_shadow`.

Material ids sit in bits 3..7 of Sodium's material byte, so there are 32
of them under Sodium (vanilla has 256); `sodium_material()` reads them.
`ferridian check` compiles the Sodium shaders in the variants
`tools/shader-variants.toml` lists under `"sodium:blocks/…"`.

## Things that are easy to get wrong

- The colour target is 8-bit: light, then tonemap to display range in the
  same shader. Nothing above 1.0 reaches the post chain.
- `#if` can't compare floats: `#if ALPHA_CUTOUT < 0.3` fails every terrain
  variant. `ferridian check` catches this.
- Terrain has no normal attribute; derive it from `dFdx`/`dFdy` of the
  position, and guard the `normalize` against zero-area slivers.
- Vanilla bakes a per-face shade (up 1.0, down 0.5, N/S 0.8, E/W 0.6) into
  the vertex colour; divide it out if you light with N·L yourself.
- `entity` and `item` also draw the GUI. `ProjMat[3][3] < 0.5` (perspective)
  means world or hand; keep vanilla lighting otherwise.
