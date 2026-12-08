#ifndef FERRIDIAN_SETTINGS_GLSL
#define FERRIDIAN_SETTINGS_GLSL

// Pack-wide knobs. Edit and press F3+T in game, or change them in the
// in-game Shader Options menu (annotations: docs/src/pack-authors/options-menu.md).

// @screen Lighting

#define EXPOSURE              1.0
#define SATURATION            1.08
#define TONEMAP               0     // [0=ACES 1=Filmic 2=Reinhard] tone curve; Filmic uses the four TONEMAP_ knobs below
#define TONEMAP_WHITE_CURVE   2.0   // [1.0 4.0 step=0.5] Filmic: how hard highlights roll off to white (higher is harder)
#define TONEMAP_LOWER_CURVE   1.0   // [0.5 1.5 step=0.1] Filmic: shadow contrast (above 1 deepens the darks)
#define TONEMAP_UPPER_CURVE   1.0   // [0.5 1.5 step=0.1] Filmic: highlight contrast
#define TONEMAP_WHITE_PATH    1.0   // [0.0 4.0 step=0.25] Filmic: how far bright colours bleach toward white
#define VIBRANCE              1.0   // [0.0 2.0 step=0.05] above 1 saturates dull colours more than vivid ones; 1 is off
#define SUN_BRIGHTNESS        1.5
#define SKY_BRIGHTNESS        1.7   // sky light on the world
#define SKY_EXPOSURE          1.35  // the sky itself
#define PARTICLE_DIRECT       0.6   // particles and rain: share of direct light (no surface to face it)
#define MOON_BRIGHTNESS       0.55
#define NIGHT_BRIGHTNESS      2.6
#define NIGHT_DESATURATION    0.65  // dim light loses its colour and shifts blue, as eyes do
#define MIN_LIGHT             1.0
#define HELD_LIGHT            1     // [OFF ON] held torches, lanterns, glowstone... light the world around you
#define HELD_LIGHT_FALLOFF    1.0   // light levels lost per block of distance from the camera
#define BLOCKLIGHT_COLOR      vec3(1.0, 0.60, 0.30)
#define BLOCKLIGHT_BRIGHTNESS 0.55
#define COLORED_LIGHTS        1     // [OFF ON] block light takes the colour of what emits it: soul fire cyan, redstone red, amethyst violet...
#define COLORED_LIGHTS_STRENGTH 1.0 // [0.0 1.0 step=0.1] how strongly; 0 keeps every light the warm default
#define SHADOW_STRENGTH       1.0   // 0 disables the shadow map's darkening
#define SHADOW_COLOR          1     // [OFF ON] sunlight through stained glass and ice casts coloured shadows
#define CAVE_FOG              1     // [OFF ON] underground, the distance fades into dark instead of the sky's blue
#define CAVE_FOG_COLOR        vec3(0.004, 0.0045, 0.006)
#define FOLIAGE_SUBSURFACE    0.55  // light let through leaves and plants
#define SELECTION_COLOR       vec4(0.0, 0.0, 0.0, 0.7)  // block selection outline, rgb and opacity (the game's is 0.4 opaque)

// @screen Sky and Clouds

// Clouds
#define VOLUMETRIC_CLOUDS     1     // [OFF ON] soft, lit volumetric clouds in place of the flat blocks (same places and drift)
#define CLOUD_SUN             0.9
#define CLOUD_AMBIENT         1.3
#define CLOUD_ALBEDO          0.8
#define CLOUD_OPACITY         1.15
#define CLOUD_THICKNESS       36.0  // [16.0 96.0 step=4.0] how tall they pile, in blocks
#define CLOUD_DENSITY         0.2   // [0.04 0.6 step=0.04] how solid they are
#define CLOUD_STEPS           24    // [12 16 24 32 48] march samples: more is smoother and slower
#define CLOUD_DISTANCE        2400.0 // [800.0 4000.0 step=400.0] how far out they are drawn, in blocks
#define CLOUD_SHADOWS         1     // [OFF ON] the clouds cast moving shadows on the ground and in the lit air
#define CLOUD_SHADOW_STRENGTH 0.7   // [0.0 1.0 step=0.05] how much sunlight a cloud blocks

// Volumetric light
#define VOLUMETRIC_LIGHT      1     // [OFF ON] light shafts through the air, traced through the shadow map (costs frame time at dawn and dusk)
#define VOLUMETRIC_LIGHT_STRENGTH 1.0  // [0.0 2.0 step=0.25] brightness of the lit air
#define VOLUMETRIC_LIGHT_MORNING 0.25 // [0.05 1.0 step=0.05] spread of the glow around the sun at dawn and dusk (bigger is wider)
#define VOLUMETRIC_LIGHT_DAY  0.10  // [0.05 1.0 step=0.05] spread of the glow around the sun at midday
#define VOLUMETRIC_LIGHT_NIGHT 0.50 // [0.05 1.0 step=0.05] spread of the glow around the moon

// Sky
#define SUN_MOON              0     // [0=Game_textures 1=Round_discs] the game's sun and moon, or round discs with glare and a phase-lit moon
#define SUN_MOON_SIZE         1.0   // [0.5 2.0 step=0.1] size of those discs
#define SUN_INTENSITY         1.0   // [0.25 4.0 step=0.25] brightness of the sun disc
#define MOON_INTENSITY        1.0   // [0.25 4.0 step=0.25] brightness of the moon disc
#define STARS                 1     // [0=Game_stars 1=Shader_stars] fine shader stars that twinkle, or the game's
#define STAR_BRIGHTNESS       1.0   // [0.0 2.0 step=0.1] brightness of the shader stars
#define STAR_TWINKLE          0.4   // [0.0 1.0 step=0.05] how much they twinkle; 0 steady
#define MILKY_WAY             1.0   // [0.0 2.0 step=0.25] a faint band of the Milky Way across clear night skies; 0 none
#define SHOOTING_STARS        1.0   // [0.0 2.0 step=0.25] now and then a meteor streaks across the night sky; 0 none
#define AURORA                1     // [0=Off 1=Cold_biomes 2=Everywhere] northern lights on clear nights: in snowy biomes, or anywhere
#define AURORA_BRIGHTNESS     1.0   // [0.0 2.0 step=0.1] brightness of the aurora

// @screen Weather

#define WETNESS               1.0   // how wet open ground looks in rain; 0 off
#define RAIN_PUDDLES          1     // [OFF ON] puddles with rain-drop ripples on open flat ground
#define RAIN_PUDDLE_AMOUNT    1.0   // [0.0 2.0 step=0.1] how much open ground puddles cover in full rain (about 2 floods it)
#define RAIN_RIPPLES          1     // [OFF ON] rain drops ripple water surfaces
#define RAIN_OPACITY          0.35  // [0.0 1.0 step=0.05] how much falling rain shows: faint streaks of clear water; 1 as solid as the game's
#define RAINBOW_STRENGTH      1.0   // [0.0 2.0 step=0.25] a rainbow opposite the sun as rain clears; 0 off
#define LIGHTNING_FLASH       1.0   // [0.0 2.0 step=0.25] how brightly a lightning strike lights the world and the sky; 0 off
#define LIGHTNING_COLOR       vec3(0.5, 0.56, 0.75)

// @screen Materials

#define SPECULAR              1     // [OFF ON] sun/moon highlights and sky reflections on shiny surfaces
#define SPECULAR_VANILLA      1     // [OFF ON] guess shininess of vanilla blocks from their material (metal, ice, glass, polished stone)
#define SPECULAR_STRENGTH     1.0   // [0.0 2.0 step=0.1] brightness of sun and moon highlights
#define SPECULAR_REFLECTION   1     // [OFF ON] smooth and wet surfaces reflect the sky
#define SPECULAR_REFLECTION_STRENGTH 1.0  // [0.0 2.0 step=0.1] brightness of those reflections
#define EMISSIVE_STRENGTH     1.0   // [0.0 4.0 step=0.1] glow of light-emitting blocks (glowstone, lamps, torches)
#define GLOWING_ORES          0     // [OFF ON] ores glow faintly in the dark
#define GLOWING_ORES_STRENGTH 0.6   // [0.0 2.0 step=0.1] how brightly, when on
#define SNOW_SPARKLE          1.0   // [0.0 2.0 step=0.25] sunlit snow glitters; 0 off
// labPBR resource packs (`_n` normal and `_s` specular maps; FERRIDIAN_PBR=0 stops the shim loading them):
#define PBR                   1     // [OFF ON] use a resource pack's labPBR normal and specular maps on terrain
#define PBR_NORMAL_STRENGTH   1.0   // [0.0 2.0 step=0.1] depth of normal-mapped bumps; 0 is flat
#define PBR_NORMAL_AO         1     // [OFF ON] the normal map's ambient occlusion darkens its crevices
#define PBR_POM               0     // [OFF ON] parallax occlusion mapping: the normal map's height gives blocks real depth up close (costs frame time)
#define PBR_POM_DEPTH         1.0   // [0.25 2.0 step=0.25] how deep it looks; 1 is labPBR's quarter of a block
#define PBR_POM_STEPS         16    // [8 16 32] march steps: more is smoother at grazing angles and slower
#define PBR_POM_DISTANCE      24.0  // [8.0 64.0 step=8.0] blocks from the camera it reaches, fading out over the last third

#define LAVA_CONTRAST         1.0   // [0.0 1.0 step=0.25] lava's bright veins glow hotter than its darker crust; 0 a flat glow

// Movement
#define WAVING_FIRE           1     // [OFF ON] flames flicker at their tips
#define WAVING_LAVA           1     // [OFF ON] lava surfaces rise and fall a little

// @screen Post-processing

// Read by the shim, not by any shader: on, it nudges the world's projection
// by a sub-pixel offset each frame for the post chain's temporal resolve
// (aa_temporal.slang) to un-jitter, so still frames converge on smooth edges.
#define TAA_JITTER            1     // [OFF ON] sub-pixel jitter for temporal anti-aliasing: still frames settle to smooth edges (stays off while Anti-aliasing is 0)

// @screen Debug

// 0 normal, 1 shadow visibility, 2 shadow map depth (top-left inset),
// 3 normals, 4 lightmap (r = block, g = sky), 5 material id.
#ifndef DEBUG_VIEW // `ferridian debug view` and F7 override it at runtime
#define DEBUG_VIEW            0
#endif

// @screen Water and Dimensions
#define UNDERWATER_FOG_COLOR  vec3(0.12, 0.42, 0.55)
#define CAUSTICS              1.0   // [0.0 2.0 step=0.1] sunlight patterns underwater; 0 off
#define UNDERWATER_SHAFTS     1.0   // [0.0 2.0 step=0.1] shafts of sunlight through the water around you (with Volumetric Light on); 0 off
#define UNDERWATER_TINT       vec3(0.42, 0.78, 0.88)
#define NETHER_AMBIENT        vec3(0.54, 0.43, 0.37)
#define NETHER_SATURATION     0.72  // [0.0 1.0] colour of reflected light in the Nether
#define NETHER_BIOME_TINT     0.6   // [0.0 1.0 step=0.05] how much each Nether biome's air colour tints its light; 0 one colour everywhere
#define NETHER_LAVA_GLOW      1.0   // [0.0 2.0 step=0.1] the lava seas' glow on the cliffs and ceilings above them, and in the haze; 0 off
#define NETHER_LAVA_LEVEL     31.0
#define NETHER_GLOW_COLOR     vec3(1.0, 0.32, 0.06)
#define END_AMBIENT           vec3(0.30, 0.27, 0.40)
#define END_LIGHT             1     // [OFF ON] a pale light high in the End's sky casts shadows (the shim's shadow map)
#define END_LIGHT_STRENGTH    0.85  // [0.0 2.0 step=0.1] its brightness; the ambient dims a little as it rises
#define END_LIGHT_COLOR       vec3(0.62, 0.52, 0.80)
#define END_SKY               1     // [0=Game_texture 1=Shader_sky] the End's sky: the game's textured box, or a violet void with a nebula and stars
#define END_SKY_BRIGHTNESS    1.0   // [0.25 2.0 step=0.05] brightness of that sky (and the End's fog, which fades into it)
#define END_NEBULA            1.0   // [0.0 2.0 step=0.1] the nebula drifting through the End sky; 0 off
#define END_STARS             1.0   // [0.0 2.0 step=0.1] stars in the End sky; 0 off
#define END_SKY_ZENITH        vec3(0.012, 0.007, 0.026)
#define END_SKY_HORIZON       vec3(0.075, 0.040, 0.125)
#define WATER_COLOR           vec3(0.08, 0.32, 0.42)
#define WATER_ALPHA           0.62  // [0.2 1.0] water opacity
#define WATER_WAVE_STRENGTH   0.35  // [0.0 1.0] wave normal strength
// With the shim's scene copy (FERRIDIAN_SCENE; FERRIDIAN_WATER_SSR=0 turns it off):
#define WATER_SSR_STEPS       20    // [8 12 20 32 48] reflection ray-march steps (plus a 5-step refine)
#define WATER_REFRACTION      1.0   // [0.0 2.0 step=0.1] how far waves bend the view of the bed
#define WATER_FOAM            1.0   // [0.0 2.0 step=0.25] foam where water laps the shore; how wide; 0 off
#define WATER_ABSORPTION      0.12  // [0.0 0.5] per block of water seen through; 0 is perfectly clear

#endif
