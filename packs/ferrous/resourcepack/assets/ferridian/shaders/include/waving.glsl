#ifndef FERRIDIAN_WAVING_GLSL
#define FERRIDIAN_WAVING_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:material.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:noise.glsl>

// Wind displacement for foliage, in blocks. Must be a pure function of the
// vertex so the shadow pass and the main pass move geometry identically.
vec3 ferridian_wave(vec3 pos, ivec2 uv2) {
#ifdef FERRIDIAN
    int material = ferridian_material(uv2);
    vec3 world = pos + CameraPositionWrapped.xyz;
    float t = TimeParams.y;
#if WAVING_LAVA != 0
    // A lava surface rises and falls a little; its vertices on block
    // boundaries (the sides' bottoms) stay put so nothing tears. Two
    // octaves of slow value noise drifting apart: a swell with no repeat.
    if (material == MAT_LAVA) {
        if (fract(world.y + 0.005) <= 0.01) {
            return vec3(0.0);
        }
        float swell = ferridian_value_noise(world.xz * 0.3 + t * vec2(0.20, 0.12)) * 0.7
            + ferridian_value_noise(world.xz * 0.7 - t * vec2(0.10, 0.25) + 9.1) * 0.3;
        return vec3(0.0, (swell - 0.5) * 0.05, 0.0);
    }
#endif
#if WAVING_FIRE != 0
    // Flames flicker up and down at their tips.
    if (material == MAT_FIRE) {
        if (!ferridian_is_top(uv2)) {
            return vec3(0.0);
        }
        return vec3(0.0, (ferridian_value_noise(world.xz * 2.0 + t * 3.0) - 0.5) * 0.5, 0.0);
    }
#endif
    float strength = ferridian_wave_strength(material, ferridian_is_top(uv2));
    if (strength <= 0.0) {
        return vec3(0.0);
    }
    // A thunderstorm blows harder still, and leans everything downwind.
    float storm = WorldParams.y;
    float rain = SkyColorRain.a + storm * 0.6;
    float gust = 0.6 + 0.4 * sin(t * 0.35 + world.x * 0.021 + world.z * 0.017);
    float speed = 1.0 + rain * 0.8;
    vec3 offset = vec3(
        sin(t * 1.7 * speed + world.x * 0.9 + world.z * 0.4 + world.y * 0.3),
        sin(t * 1.3 * speed + world.x * 0.6 + world.z * 0.8) * 0.3,
        sin(t * 1.9 * speed + world.z * 0.9 + world.x * 0.35 + world.y * 0.2));
    offset += 0.35 * vec3(sin(t * 4.1 + world.x * 2.3 + world.z * 1.1), 0.0, sin(t * 3.7 + world.z * 2.1 + world.x * 1.3));
    offset += vec3(0.8, 0.0, 0.3) * storm * (0.5 + gust);
    return offset * strength * gust * (1.0 + rain);
#else
    return vec3(0.0);
#endif
}

#endif
