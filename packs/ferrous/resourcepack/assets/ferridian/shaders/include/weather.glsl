#ifndef FERRIDIAN_WEATHER_GLSL
#define FERRIDIAN_WEATHER_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:noise.glsl>

#ifdef FERRIDIAN
// Rain puddles: where open, flat ground collects water; 0 dry to 1
// standing water. A puddle map is a terrain of hollows: three octaves of
// value noise in world XZ, each half the size of the last, rotated against
// each other so their grids never line up, make a ground height that is
// mostly broad and shallow with some small dips. Water fills it from the
// bottom up, so the waterline climbs with the rain: light rain wets only
// the deepest hollows, a downpour joins them into sheets. The shore is a
// narrow soft band in ground height, so puddles have
// crisp but not aliased edges.
// How wet open ground is (WeatherParams.z): the rain falling where the
// camera is (none in deserts or snow), and after it the ground drying
// over a minute or so, so puddles shrink rather than vanish.
float ferridian_wetness() {
    return WeatherParams.z;
}

float ferridian_puddles(vec3 world, vec3 normal, float skyLight) {
#if RAIN_PUDDLES == 0
    return 0.0;
#endif
    float rain = ferridian_wetness();
    if (rain < 0.001 || normal.y < 0.9) {
        return 0.0;
    }
    // Ground height 0..1, lowest in the hollows.
    vec2 p = world.xz * 0.11;
    const mat2 turn = mat2(0.8, 0.6, -0.6, 0.8); // ~37 degrees, doubling scale
    float ground = 0.0;
    float amp = 0.57;
    for (int i = 0; i < 3; i++) {
        ground += ferridian_value_noise(p) * amp;
        p = turn * p * 2.0 + vec2(13.7, 5.1);
        amp *= 0.5;
    }
    // Waterline: 0 is dry, ~0.5 floods the hollows at the default amount,
    // and twice the amount covers nearly all open ground.
    float waterline = rain * RAIN_PUDDLE_AMOUNT * 0.48;
    float puddles = smoothstep(-0.03, 0.03, waterline - ground);
    // Only under open sky (the top of the sky-light range) and on flat tops.
    return puddles * smoothstep(0.92, 1.0, skyLight) * smoothstep(0.9, 1.0, normal.y);
}

// Height of the ripple field at world XZ `p` at time `t`. Two offset grids
// of drops: each cell lands one drop at a time, somewhere in its middle,
// and its ring spreads and fades before the next lands elsewhere. Drops
// stay inside their own cell, so no neighbours need checking. A slow swell
// of value noise lies under the rings.
float ferridian_ripple_height(vec2 p, float t) {
    float h = ferridian_value_noise(p * 0.4 + t * 0.3) * 0.12 + ferridian_value_noise(p * 0.4 - t * 0.2 + 17.3) * 0.12;
    for (int layer = 0; layer < 2; layer++) {
        vec2 q = p * 1.2 + float(layer) * vec2(0.5, 0.37);
        vec2 cell = floor(q) + float(layer) * 41.0;
        float life = t * 1.5 + ferridian_hash12(cell);
        float age = fract(life);
        vec2 drop = 0.4 + 0.2 * ferridian_hash22(cell + floor(life) * 7.31);
        float d = length(fract(q) - drop);
        float front = d - age * 0.25; // reaches 0.35 from the drop: inside the cell
        float band = clamp(1.0 - abs(front) * 10.0, 0.0, 1.0);
        h += sin(front * 45.0) * band * (1.0 - age) * (1.0 - age) * 0.3;
    }
    return h;
}

// An up-facing normal (world space) disturbed by rain drops, `strength` 0..1.
vec3 ferridian_rain_ripple_normal(vec3 world, float strength) {
    float t = TimeParams.y;
    const float e = 0.06;
    vec2 p = world.xz;
    float hx1 = ferridian_ripple_height(p + vec2(e, 0.0), t);
    float hx2 = ferridian_ripple_height(p - vec2(e, 0.0), t);
    float hz1 = ferridian_ripple_height(p + vec2(0.0, e), t);
    float hz2 = ferridian_ripple_height(p - vec2(0.0, e), t);
    vec2 slope = vec2(hx1 - hx2, hz1 - hz2) / (2.0 * e);
    return normalize(vec3(-slope.x * 0.03 * strength, 1.0, -slope.y * 0.03 * strength));
}
#endif

#endif
