# {{name}}

A Ferridian shader pack, in two halves:

- **Geometry** (`resourcepack/`): GLSL overrides of Minecraft's core shaders.
  They draw the world: lighting, shadows, materials. `terrain.vsh` and
  `ferridian/shaders/include/terrain_fragment.glsl` are the place to start;
  the knobs are in `resourcepack/assets/ferridian/shaders/include/settings.glsl`.
  With Sodium installed, Sodium draws terrain with
  `resourcepack/assets/sodium/shaders/blocks/` instead: the same fragment
  body, with a vertex shader for Sodium's vertex format.
- **Post** (`pack.toml`, `shaders/`): Slang passes the Ferridian Vulkan layer
  runs over the finished frame. `shaders/grade.slang` is the one pass so far.

## The loop

```sh
ferridian dev            # build, launch the game, hot-reload both halves on save
ferridian check          # compile everything offline, every variant
ferridian debug list     # debug views (F7 in game cycles them)
ferridian debug view normals
ferridian debug show game_depth --mode depth
ferridian debug off
ferridian capture --golden   # reference screenshots (shots.toml)
ferridian capture && ferridian diff golden
```

Errors from either half show in the terminal, in VS Code's Problems panel
(the `ferridian: check (watch)` task), and in game, with file and line. A
shader that doesn't compile is never loaded: the game keeps the last good one.

Generated, don't edit: `uniforms.glsl`, `material.glsl` and
`shaders/camera.slang` come from the Ferridian contract (`ferridian reference`
prints the documented versions).
