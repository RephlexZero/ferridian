#ifndef FERRIDIAN_SHADOW_GLSL
#define FERRIDIAN_SHADOW_GLSL

#include <ferridian:uniforms.glsl>

// The shim renders a shadow map from the sun (the moon at night) before the
// world, with this pack's core/ferridian_shadow shader. This file is the
// lookup side.
//
// Distortion spends shadow-map texels near the camera, where shadow edges are
// looked at. The caster (ferridian_shadow.vsh) and the receiver (below) must
// distort identically, which is why both call this one function.
vec3 ferridian_distort(vec3 clip, float factor) {
    float d = length(clip.xy);
    float scale = d * factor + (1.0 - factor);
    return vec3(clip.xy / scale, clip.z);
}

#ifdef FERRIDIAN
// How visible the shadow light is at camera-relative world position `pos`
// on a surface facing `normal`: 0 in shadow, 1 lit. `dither` (0..1, per
// pixel) rotates the soft-edge kernel so 8 taps read as a smooth penumbra.
float ferridian_shadow(vec3 pos, vec3 normal, float dither) {
    if (ShadowParams.w < 0.5) {
        return 1.0; // shadows are off (ShadowParams.w = enabled)
    }
    float factor = ShadowParams.z;
    float res = ShadowParams.y;
    float nDotL = dot(normal, ShadowLightDirection.xyz);

    // Push the lookup off the surface by about a texel, more at grazing
    // angles, so a surface doesn't shadow itself ("shadow acne").
    vec4 clip = ShadowProj * (ShadowView * vec4(pos, 1.0));
    float scale = length(clip.xy) * factor + (1.0 - factor);
    float texel = (2.0 * ShadowParams.x / res) * scale;
    vec3 offsetPos = pos + normal * texel * (1.5 + 3.0 * (1.0 - abs(nDotL)) + length(pos) * 0.01);
    clip = ShadowProj * (ShadowView * vec4(offsetPos, 1.0));
    vec3 shadowPos = ferridian_distort(clip.xyz, factor);
    vec2 uv = shadowPos.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        return 1.0; // outside the map
    }
    // Reversed-Z: nearer the light is larger.
    float receiver = shadowPos.z + 0.00005;

    const vec2 disc[8] = vec2[](
        vec2(-0.7071, 0.7071), vec2(0.0, -0.875), vec2(0.5303, 0.5303), vec2(-0.625, 0.0),
        vec2(0.3536, -0.3536), vec2(0.0, 0.375), vec2(-0.1768, -0.1768), vec2(0.125, 0.0));
    float angle = dither * 6.2831853;
    mat2 rot = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
    float lit = 0.0;
    for (int i = 0; i < 8; i++) {
        float occluder = texture(ShadowMap, uv + rot * disc[i] * (1.6 / res)).r;
        lit += receiver >= occluder ? 1.0 : 0.0;
    }
    return lit / 8.0;
}
#endif

#endif
