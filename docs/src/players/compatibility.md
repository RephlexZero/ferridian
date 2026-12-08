# Compatibility with Other Mods

Tested with Minecraft 26.3, Fabric Loader, the Vulkan renderer, the
`ferrous` pack and the Ferridian layer, on 2026-10-31 (Sodium on 2026-11-19). Each mod was run
alongside Ferridian in a real game, day and night, with the Shader Packs
screen open and options changed through the menu.

| Mod | Version | Result | Notes |
|---|---|---|---|
| Fabric API | 0.165.0+26.3 | Works | Not required by Ferridian. |
| Sodium | mc26.3-0.9.3-beta.1 | Works | Re-tested 2026-11-19. Sodium draws the world, and a pack that ships Sodium versions of its terrain shaders (`ferrous` does) looks as it does without Sodium: terrain lighting, materials, waving plants, water and shadows, including casters behind you. A pack without them gets Sodium's own terrain shading under its post-processing. See [Sodium](#sodium). |
| Lithium | mc26.3-0.26.3 | Works | Game-logic only. |
| Distant Horizons | 3.3.4-26.3 | Works, partly shaded | Everything inside your render distance uses the pack. The distant LODs and Distant Horizons' own clouds are drawn with its own shading, so no pack shadows or lighting reach them. Post-processing applies to the whole frame, and Ferridian writes the LODs' depth into the game's (out to the game's own far plane), so temporal anti-aliasing tracks them as you walk instead of treating them as sky. Tested with Sodium too (2026-11-19). Distant Horizons switches vanilla clouds off in `options.txt`, so if you remove it, turn **Clouds** back on in Video Settings. |
| Mod Menu | 21.0.0 | Works | Ferridian's entry has a configure button that opens the Shader Packs screen. |
| Entity Culling | 1.11.3 | Works | |
| ImmediatelyFast | 1.17.1+26.3 | Works | |
| Continuity | 3.0.1+26.3 | Works | |
| LambDynamicLights | 4.13.0+26.3 | Works | Not yet tried with a light in hand. The pack has its own held-light option (**Lighting → Held light**). If both together look too bright, turn that off. |
| Iris | — | Not tested; do not combine | Two shader mods cannot both own the world's shaders. If Iris is installed, Ferridian says so on its Shader Packs screen. Use one at a time. |

"Works" means the game ran and the pack rendered as it does without the
other mod. Nothing on the list crashed.

## Sodium

Sodium replaces Minecraft's chunk renderer: it builds its own chunk
meshes and draws them with its own shaders. Ferridian works with it
rather than around it:

- **Terrain** goes through Sodium's own shader,
  `assets/sodium/shaders/blocks/block_layer_opaque.{vsh,fsh}`. A pack that
  overrides it gets the same uniforms, samplers and defines as its vanilla
  terrain shader (see [Geometry shaders](../pack-authors/geometry-shaders.md#sodium)).
- **Material ids** (leaves, water, glass, emissive blocks...) are stamped
  into Sodium's meshes as it builds them, so the pack can tell blocks apart.
- **Shadows** are drawn by Sodium's chunk renderer into Ferridian's shadow
  map, from a list of sections around you that includes the ones behind
  the camera, which Sodium itself would skip.
- Sodium's warning that the pack "replaces terrain shaders" is silenced
  for Ferridian's own pack, since replacing them is the point.

On ten shots of the dev save (day, sunset, night, rain, thunderstorm,
snow, the Nether and the End), `ferrous` with Sodium and without it differ
in 0.01 to 0.4 % of pixels by more than 8 % (`magick compare -fuzz 8%`),
mostly the phase of swaying leaves, wandering mobs and snow's sparkles.

Sodium's internals are not an API and change between releases. Ferridian
is tested against the version in the table; if a newer Sodium changes the
parts Ferridian hooks, the mod still loads (its Sodium mixins are
optional) but the world shaders may fall back to Sodium's own.

## Testing a mod yourself

From a checkout, the dev client can load any of the mods above:

```bash
cd shim
mise exec -- gradle :fabric:runClient -Pferridian.compat=sodium,modmenu
# or every one of them:
mise exec -- gradle :fabric:runClient -Pferridian.compat=all
```

`tools/capture.sh` passes the same switch through the environment:
`ORG_GRADLE_PROJECT_ferridian.compat=sodium tools/capture.sh <out> <shots>`.
The mod versions are pinned in `shim/fabric/build.gradle.kts`.
