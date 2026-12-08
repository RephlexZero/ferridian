#ifndef FERRIDIAN_NOISE_GLSL
#define FERRIDIAN_NOISE_GLSL

// Small procedural noise kit. BSL samples a noise texture for all of this;
// a geometry-stage pack has no texture of its own to bind, so these are
// computed instead (cheap enough for the few places that use them).

float ferridian_hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 ferridian_hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Value noise in [0, 1], smooth (C1) between lattice points.
float ferridian_value_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = ferridian_hash12(i);
    float b = ferridian_hash12(i + vec2(1.0, 0.0));
    float c = ferridian_hash12(i + vec2(0.0, 1.0));
    float d = ferridian_hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// A few octaves of the same, normalised back to [0, 1].
float ferridian_fbm(vec2 p, int octaves) {
    float sum = 0.0;
    float amp = 0.5;
    float norm = 0.0;
    for (int i = 0; i < octaves; i++) {
        sum += ferridian_value_noise(p) * amp;
        norm += amp;
        p = mat2(1.6, 1.2, -1.2, 1.6) * p + 17.0;
        amp *= 0.5;
    }
    return sum / norm;
}

#endif
