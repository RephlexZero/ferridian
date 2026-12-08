# The ferrous Pack

`ferrous` is the pack that comes with Ferridian. This page lists what it
does and which page of **Shader Options** each part is on. It works the
same with or without Sodium (see [Compatibility](compatibility.md)).

## Lighting

- **Sun and moon shadows**, soft at the edges. Stained glass and ice
  cast coloured shadows (**Shadow Color**).
- **Coloured block light.** Light takes the colour of what gives it off:
  soul fire and soul lanterns are cyan, redstone red, amethyst violet,
  torches and lava warm. This applies to blocks, mobs and items in the
  world (**Colored Lights**, **Colored Lights Strength**).
- **Held light.** A torch, lantern or glowstone in your hand lights the
  world around you, in its own colour: a soul torch lights cyan
  (**Held Light**).
- **Cave fog.** Underground, the distance fades into dark instead of
  the sky's blue. It eases in over about a second as you go down
  (**Cave Fog**).
- Leaves and plants let light through, and dim scenes lose their colour
  the way eyes do at night.

## Sky and Clouds

- **Volumetric clouds.** Soft clouds lit by the sun and the sky, warm at
  sunrise and sunset. They sit where the game's clouds would be, drift
  with them, and hide the sun when they pass in front of it. Their shadows
  move across the ground. **Volumetric Clouds** turns them off (the
  game's flat clouds come back), and **Cloud Steps** trades smoothness
  for speed.
- **Light shafts** through the air in sunlight and moonlight
  (**Volumetric Light**).
- Shader stars that twinkle, and optional round sun and moon discs
  (**Sun Moon**).
- A faint **Milky Way** crosses clear night skies (**Milky Way**).
- Now and then a **shooting star** streaks across a clear night sky
  (**Shooting Stars**).
- **Aurora**: northern lights on clear nights in snowy biomes, or
  everywhere, or never (**Aurora**).

## Weather

- **Rain** falls as faint streaks of clear water (**Rain Opacity**).
- **Thunderstorms** pile the clouds higher and darker than plain rain, and
  the wind bends leaves and plants downwind, slants the rain and roughens
  open water.
- **Lightning** lights up the world, the sky and the clouds for a moment
  (**Lightning Flash**). The game's **Hide Lightning Flashes** setting
  turns it off too.
- **Rainbows.** For a minute or so after rain stops, while the air is
  still wet, a rainbow stands opposite the sun when it is low enough
  (**Rainbow Strength**).
- Open ground gets wet in rain, with puddles that ripple where drops land
  (**Rain Puddles**). After the rain it dries over a minute or so, the
  puddles shrinking as it does. Mobs and items out in it darken a little
  too. Rain also ripples water surfaces.

## Materials

- Shiny blocks (metal, ice, glass, polished stone) get highlights and reflect
  the sky.
- Snow glitters: a few crystals catch the sun, or the moon, as you move
  (**Snow Sparkle**).
- **labPBR resource packs**: a resource pack's normal and specular maps
  are used if it has them. Parallax (**PBR POM**) is off by default.
- Lava surfaces rise and fall a little, and their bright veins glow
  hotter than the crust, with cooler patches drifting across lava seas
  (**Lava Contrast**). Flames flicker.

## Water and Dimensions

- **Water** reflects what is around it, bends what is behind it, and casts
  light patterns (caustics) on the ground below it. Foam laps the shore
  where it thins (**Water Foam**). Underwater, light comes down in shafts.
- **The Nether**: each biome lights the world in the colour of its air.
  The lava seas glow on the cliffs and overhangs above them, and the air
  above them glows too (**Nether Lava Glow**).
- **The End** has a violet sky with a nebula and stars. A pale light high
  in that sky casts shadows (**End Light**).

## Post-processing

Ambient occlusion, bloom, sun glare and light shafts on screen, automatic
exposure, colour grading presets, temporal anti-aliasing, and optional
motion blur, depth of field, lens flare, chromatic aberration and
sharpening. These change at once as you move a slider.

## Profiles

**Profile** at the top of Shader Options sets many options at once:

| Profile | What it changes |
|---|---|
| Low | No ambient occlusion, bloom, light shafts or anti-aliasing, no held light, wetness, caustics, shore foam or aurora, and the game's flat clouds. The fastest. |
| Medium | Lighter ambient occlusion and bloom, no light shafts or caustics, and volumetric clouds with fewer samples. |
| High | The defaults. |
| Ultra | Stronger ambient occlusion, bloom and light shafts, more light through leaves, and smoother clouds. |

The volumetric clouds cost the most of the geometry options, so they are
the first thing to turn off on a slow GPU.
