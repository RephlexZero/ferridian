#ifndef FERRIDIAN_END_SKY_GLSL
#define FERRIDIAN_END_SKY_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:noise.glsl>

// The End's sky, in linear radiance like `ferridian_sky`: a violet void,
// deepest overhead and underfoot, a paler haze along the horizon, a faint
// nebula drifting through it and fine stars: the dim violet void other
// shader packs (BSL's among them) paint, here as a two-colour gradient
// with the horizon glow built in, plus the nebula and stars the vanilla
// box's texture only hints at.
//
// `position_tex_color` paints it over the game's End sky box (the shim
// compiles that pipeline with FERRIDIAN_END_SKY); terrain fog in the End
// fades toward `ferridian_end_sky` alone, so far islands sink into exactly
// the sky behind them.

#ifdef FERRIDIAN
vec3 ferridian_end_sky(vec3 dir) {
    float y = dir.y;
    vec3 sky = mix(END_SKY_ZENITH, END_SKY_HORIZON, exp(-abs(y) * 2.6));
    // The void below the islands is a little darker than the sky above.
    sky *= mix(1.0, 0.6, smoothstep(0.0, -0.7, y));
    return sky * END_SKY_BRIGHTNESS;
}

float ferridian_hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

// Value noise over 3D, so the nebula has no seams where the sky box's
// faces meet.
float ferridian_value_noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = mix(ferridian_hash13(i), ferridian_hash13(i + vec3(1.0, 0.0, 0.0)), f.x);
    float b = mix(ferridian_hash13(i + vec3(0.0, 1.0, 0.0)), ferridian_hash13(i + vec3(1.0, 1.0, 0.0)), f.x);
    float c = mix(ferridian_hash13(i + vec3(0.0, 0.0, 1.0)), ferridian_hash13(i + vec3(1.0, 0.0, 1.0)), f.x);
    float d = mix(ferridian_hash13(i + vec3(0.0, 1.0, 1.0)), ferridian_hash13(i + vec3(1.0, 1.0, 1.0)), f.x);
    return mix(mix(a, b, f.y), mix(c, d, f.y), f.z);
}

// Slow wisps of magenta and blue: four octaves of noise, kept only where
// they bunch up, so most of the sky stays clear void.
vec3 ferridian_end_nebula(vec3 dir) {
    if (END_NEBULA <= 0.0) {
        return vec3(0.0);
    }
    vec3 p = dir * 2.2 + vec3(0.0, TimeParams.y * 0.0015, 0.0);
    float n = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
        n += ferridian_value_noise3(p) * amp;
        p = p * 2.07 + vec3(7.1, 3.3, 11.7);
        amp *= 0.5;
    }
    n /= 0.9375;
    float cloud = smoothstep(0.48, 0.82, n);
    float hue = ferridian_value_noise3(dir * 1.3 + 19.0);
    vec3 color = mix(vec3(0.55, 0.14, 0.80), vec3(0.14, 0.24, 0.85), smoothstep(0.3, 0.7, hue));
    // Thinner toward the void below.
    float fade = mix(1.0, 0.35, smoothstep(0.1, -0.6, dir.y));
    return color * cloud * cloud * 0.07 * fade * END_NEBULA;
}

// Fine stars on a grid laid on the faces of a cube around the camera (as
// the vanilla box is), so each one is a crisp few-pixel square.
vec3 ferridian_end_stars(vec3 dir) {
    if (END_STARS <= 0.0) {
        return vec3(0.0);
    }
    vec3 a = abs(dir);
    vec2 uv;
    if (a.x >= a.y && a.x >= a.z) {
        uv = dir.yz / a.x + vec2(0.0, dir.x > 0.0 ? 8.0 : 16.0);
    } else if (a.y >= a.z) {
        uv = dir.xz / a.y + vec2(dir.y > 0.0 ? 24.0 : 32.0, 0.0);
    } else {
        uv = dir.xy / a.z + vec2(40.0, dir.z > 0.0 ? 48.0 : 56.0);
    }
    vec2 cell = floor(uv * 320.0);
    float h = ferridian_hash12(cell);
    float star = clamp(h - 0.9975, 0.0, 1.0) * 400.0;
    if (star <= 0.0) {
        return vec3(0.0);
    }
    float seed = ferridian_hash12(cell + 71.3);
    float twinkle = 1.0 - STAR_TWINKLE * (0.5 + 0.5 * sin(TimeParams.y * (1.5 + 2.5 * seed) + seed * 40.0));
    vec3 tint = mix(vec3(0.80, 0.70, 1.0), vec3(0.70, 0.85, 1.0), seed);
    return star * star * twinkle * tint * 0.9 * END_STARS;
}
#endif

#endif
