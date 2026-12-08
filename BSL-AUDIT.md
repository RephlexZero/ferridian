# BSL references in the ferrous pack

`PORT-CANDIDATES.md` (§4.14) records BSL's licence as permission-only:
**not portable**. The ferrous pack nonetheless cites BSL in about 30
places, most added on 2026-10-31. This file lists them, so each one can be
checked against BSL's source and then rewritten from first principles, kept
with the author's permission, or reworded if it only names the idea.

Nothing here was compared against BSL's source when this list was written
(2026-11-19); the grouping is by what the comment claims.

## Named after a specific BSL function or file

None left. The last six were rewritten on 2026-12-08 (see below) before the
repository went public.

## Names the idea only (reword if wanted)

These describe a standard technique, compare with BSL, or note BSL's
defaults; no code is claimed to follow BSL's.

- `shadow.glsl` shadow-map distortion ("BSL-style")
- `lighting.glsl` Nether ambient colour: checked on 2026-11-19, three lines
  of our own that take the hue from the game's fog colour; BSL's
  `lib/color/netherColor.glsl` uses a table per biome. The comment now
  names the idea only.
- `shadow.glsl` `ferridian_glass_tint` and the cloud shadow: checked on
  2026-11-19. Both are built on the shim's own inputs (its translucent
  shadow colour map; the game's cloud texture, aligned through
  `CloudParams`) with code of our own; the comments now name the shared
  idea only.
- `end_sky.glsl` End sky: checked on 2026-11-19. A two-colour gradient
  in exp(-|y|) with our own value-noise nebula and cube-face stars; BSL's
  `GetEndSkyColor` is a noise box. The comment now names the idea only.
- `composite.slang` colour grading (an ASC CDL, "BSL-style rather than a 3D LUT")
- `shaft_mask.slang` screen-space light shafts (GPU Gems 3, ch. 13)
- `noise.glsl`, `pbr.glsl` header, `ferridian_shadow.vsh` (water casts no colour, "as in BSL")
- `camera.slang` pass order and hand-mask notes
- `pack.toml` comments on BSL's defaults (colour grading off, camera effects off, lens flare on, underwater distortion on)

## Rewritten

- `weather.glsl` `ferridian_ripple_height` cited `GetRipple` and followed
  its structure and constants; replaced on 2026-11-19 by an original drop
  grid (two offset grids, one ring per cell at a time, kept inside it).
- `lighting.glsl` `ferridian_vibrance` cited `ColorSaturation` and followed
  it line by line; replaced on 2026-11-19 by a textbook luma-based
  vibrance. Off by default (`VIBRANCE` 1.0), as before.
- `shadow_caster.glsl` translucent caster tint cited `program/shadow.glsl`
  and used its curve; replaced on 2026-11-19 by a square-root tint and a
  cut-off at full opacity. Stained-glass shadows look the same.
- `material.glsl` `ferridian_ore_mask` cited `GetOreEmission` and used its
  thresholds; replaced on 2026-11-19 by smooth saturation and value ramps.
  Glowing ores are off by default (`GLOWING_ORES`), as before.
- `waving.glsl` lava swell cited `CalcLavaMove` and used its two sines and
  constants; replaced on 2026-11-19 by two octaves of drifting value noise.
  The fire flicker was already our own noise; its comment no longer cites
  BSL.
- `celestial.glsl` `ferridian_stars` cited `DrawStars` and followed its
  projection, grid size, triple hash product and threshold; replaced on
  2026-11-19 by round dots, sized in screen pixels, at random spots in an
  octahedral grid of cells, hashed with PCG3D (Jarzynski and Olano, 2020),
  with magnitudes on a steep power curve.
- `celestial.glsl` `ferridian_aurora` cited `DrawAurora` and followed its
  march, constants and colours; replaced on 2026-11-19 by a model of the
  real thing: sheets along the zero line of a drifting noise field in a
  slab of sky, a sharp lower edge fading upward, green low and violet-red
  high, streaked into vertical rays.
- `celestial.glsl` `ferridian_sun_moon` and `ferridian_horizon_fade` cited
  `lib/atmospherics/sunmoon.glsl` and followed its disc shape, glare and
  horizon fade; replaced on 2026-11-19 by discs of a set angular radius
  with pixel-wide antialiased edges, linear-law limb darkening on the
  sun, exponential aureoles, and a fade that sets each body behind the
  horizon line. The moon's phase terminator was already our own.
- `volumetric.glsl` `ferridian_scatter_phase` cited
  `GetLightShaftsFalloff` and used its falloff formula; replaced on
  2026-11-19 by the Henyey-Greenstein phase function scaled to 1 toward
  the light, its g fitted to the same breadth knobs. Sunset shots match the
  old ones in all but 0.003-0.02 % of pixels.
- `camera.slang` `sharpen` cited `SharpenFilter` and used its four-tap
  kernel and constant; replaced on 2026-11-19 by an unsharp mask on
  luminance over the 3x3 neighbourhood, clamped to its range. Off by
  default, as before.
- `volumetric.glsl` light-shaft march cited `lib/atmospherics/lightShafts.glsl`
  and used its exponential sample spacing and stretch factor; replaced on
  2026-11-19 by seven dithered samples evenly spaced in s and placed at
  128 s^3 blocks, so they crowd near the eye. Sunset shots match the old
  ones in all but 0.005-0.009 % of pixels (shafts on vs off: 1.5 %).
- `material.glsl` `ferridian_emissive_mask` cited
  `lib/surface/hardcodedEmission.glsl` and used its saturation and
  brightness ramps; replaced on 2026-11-19 by smooth ramps of our own:
  coloured texels glow on a cubic brightness curve, grey ones only near
  white. Night shots of glowstone and a lit redstone lamp match the old
  ones in all but 0.025 % of pixels.
- `pbr.glsl` `ferridian_ggx` cited `lib/surface/ggx.glsl`; now cites the
  papers its terms come from: the GGX distribution (Walter et al., 2007),
  height-correlated Smith visibility (Heitz, 2014, replacing a
  Smith-Schlick fit) and Schlick's Fresnel (replacing a spherical-Gaussian
  fit). Wet shots match the old ones in all but 0.005-0.02 % of pixels.

- `lighting.glsl` `ferridian_tonemap_bsl` cited `BSLTonemap` and followed
  its desaturation matrix and p-norm shoulder; replaced on 2026-12-08 by
  `ferridian_tonemap_filmic`: log-space contrast around mid grey, an
  extended-Reinhard shoulder on luminance, and a highlight bleach. The four
  `TONEMAP_*` knobs keep their names and meanings. Not the default curve.
- `weather.glsl` `ferridian_puddles` cited `rainPuddles.glsl` and used its
  two-octave weights and thresholds; replaced on 2026-12-08 by a
  three-octave rotated ground-height field filled from the bottom by a
  rain-driven waterline.
- `camera.slang` underwater distortion cited `UnderwaterDistort` and used
  two crossed screen-axis sines; replaced on 2026-12-08 by refraction
  through the gradient of four travelling plane waves in different
  directions.
- `camera.slang` `motion_blur` cited `MotionBlur` and used its velocity
  falloff and five-tap loop; replaced on 2026-12-08 by a shutter-angle
  blur with a length cap, a sample count by streak length and tent weights.
- `camera.slang` `depth_of_field` cited `DepthOfField` and used its CoC
  formula, curve and 24-tap golden-angle disc; replaced on 2026-12-08 by a
  thin-lens CoC (|1 - focus/z|), a five-tap nearest autofocus, and a
  ring-sampled scatter-as-gather with per-tap CoC and occlusion.
- `camera.slang` `lens_flare` cited `lensFlare.glsl` and used its ghost
  functions, positions and colours; replaced on 2026-12-08 by hexagonal
  aperture ghosts on the optical axis tinted by a hue wheel, a centred halo
  ring and a horizontal streak.

## Not affected

The features added on 2026-11-19 (Sodium support, snow sparkle, lava
patches, Milky Way, shooting stars, storm wind, slanting rain, rough storm
water, damp mobs) add no BSL references.
