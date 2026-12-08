#ifndef FERRIDIAN_SETTINGS_GLSL
#define FERRIDIAN_SETTINGS_GLSL

// The pack's knobs. Save while `ferridian dev` runs and the game reloads the
// shaders within a second; a mistake shows in game with its file and line,
// and the last good shaders stay on screen. `ferridian settings` lists these.

#define SHADOW_STRENGTH 0.65                   // how dark sun shadows get; 0 turns them off
#define SHADOW_COLOR    vec3(0.50, 0.58, 0.85) // the tint shade takes on: skylight is blue
#define SATURATION      1.1                    // 1 is vanilla

// Debug views: switch with `ferridian debug view <name>` or F7 in game, no
// edit needed. Name every value in this comment; the tools read it.
// 0 normal, 1 sunlight, 2 normals, 3 lightmap (r = block, g = sky), 4 material id.
#ifndef DEBUG_VIEW
#define DEBUG_VIEW 0
#endif

#endif
