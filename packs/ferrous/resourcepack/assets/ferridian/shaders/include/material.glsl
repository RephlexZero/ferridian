#ifndef FERRIDIAN_MATERIAL_GLSL
#define FERRIDIAN_MATERIAL_GLSL

#include <ferridian:settings.glsl>

// The shim encodes a material id and per-vertex flags into the high bits of
// terrain's UV2 (vanilla only uses 0..240 of each 16-bit channel):
//   UV2.x = block light | material << 8
//   UV2.y = sky light   | flags << 8      (bit 0: vertex is at the top of its plant)
// With no encoding active every id decodes to MAT_DEFAULT.
#define MAT_DEFAULT      0
#define MAT_LEAVES       1
#define MAT_PLANT        2
#define MAT_TALL_LOWER   3
#define MAT_TALL_UPPER   4
#define MAT_WATER        5
#define MAT_GLASS        6
#define MAT_LAVA         7
#define MAT_EMISSIVE     8
#define MAT_TORCH        9
#define MAT_VINE         10
#define MAT_LILY         11
#define MAT_ICE          12
#define MAT_METAL        13
#define MAT_FIRE         14
#define MAT_PORTAL       15
#define MAT_POLISHED     16
#define MAT_ORE          17
#define MAT_NETHER_ORE   18
#define MAT_SNOW         19

ivec2 ferridian_light(ivec2 uv2) {
    return uv2 & 255;
}

int ferridian_material(ivec2 uv2) {
    return (uv2.x >> 8) & 127;
}

bool ferridian_is_top(ivec2 uv2) {
    return ((uv2.y >> 8) & 1) != 0;
}

float ferridian_wave_strength(int material, bool top) {
    if (material == MAT_LEAVES) return 0.045;
    if (material == MAT_VINE) return 0.04;
    if (material == MAT_PLANT) return top ? 0.11 : 0.0;
    if (material == MAT_TALL_LOWER) return top ? 0.07 : 0.0;
    if (material == MAT_TALL_UPPER) return top ? 0.15 : 0.07;
    return 0.0;
}

vec3 ferridian_rgb_to_hsv(vec3 c) {
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 1e-10)), d / (q.x + 1e-10), q.x);
}

// Which texels of an emissive block actually glow: the bright ones (a
// lamp's filament, glowstone's crystals), not the dark frame around them.
// Colour lowers the bar: a coloured texel glows from about a third
// brightness up, on a steep curve, while a grey one has to be near white.
float ferridian_emissive_mask(vec3 hsv) {
    float bright = smoothstep(0.3, 1.0, hsv.z);
    float coloured = smoothstep(0.03, 0.4, hsv.y) * bright * bright * bright;
    float white = smoothstep(0.84, 1.0, hsv.z);
    return max(coloured, white);
}

// The ore in an ore block: the coloured flecks, not the grey stone around
// them (stone's highlights are as bright as some ore, so brightness alone
// would light the stone too). Nether ores are the opposite way round: the
// ore is pale, netherrack red.
float ferridian_ore_mask(vec3 hsv, bool nether) {
    if (nether) {
        return (1.0 - smoothstep(0.15, 0.25, hsv.y)) * smoothstep(0.3, 0.4, hsv.z);
    }
    return smoothstep(0.15, 0.3, hsv.y) * smoothstep(0.35, 0.5, hsv.z);
}

// Emitted light, as a multiplier on albedo, for blocks that glow.
// `albedo` is the display-space texel colour.
float ferridian_emission(int material, vec3 albedo) {
    float luma = dot(albedo, vec3(0.299, 0.587, 0.114));
    if (material == MAT_EMISSIVE) {
        return EMISSIVE_STRENGTH * (0.3 + 2.2 * ferridian_emissive_mask(ferridian_rgb_to_hsv(albedo)));
    }
    if (material == MAT_TORCH || material == MAT_FIRE) return EMISSIVE_STRENGTH * 3.0 * smoothstep(0.45, 0.9, luma);
    if (material == MAT_LAVA) {
        // The texture's yellow veins burn hotter than its orange crust;
        // a flat glow saturates the whole sea to one orange.
        // Mean ~1 over the vanilla texture, so the sea's overall glow holds.
        float hot = mix(0.55, 1.9, smoothstep(0.35, 0.85, luma));
        return 2.2 * mix(1.0, hot, LAVA_CONTRAST);
    }
    if (material == MAT_PORTAL) return 1.5;
#if GLOWING_ORES != 0
    if (material == MAT_ORE || material == MAT_NETHER_ORE) {
        return GLOWING_ORES_STRENGTH * ferridian_ore_mask(ferridian_rgb_to_hsv(albedo), material == MAT_NETHER_ORE);
    }
#endif
    return 0.0;
}

#endif
