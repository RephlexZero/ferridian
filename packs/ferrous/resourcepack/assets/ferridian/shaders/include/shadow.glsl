#ifndef FERRIDIAN_SHADOW_GLSL
#define FERRIDIAN_SHADOW_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:clouds.glsl>

// BSL-style distortion: texels concentrate near the camera, where shadow
// edges are actually looked at. The caster and the receiver must agree.
vec3 ferridian_distort(vec3 clip, float factor) {
    float d = length(clip.xy);
    float scale = d * factor + (1.0 - factor);
    return vec3(clip.xy / scale, clip.z);
}

// Derivative of the distortion's scale, for a texel-size-aware bias.
float ferridian_distort_scale(vec2 clip, float factor) {
    return length(clip) * factor + (1.0 - factor);
}

#ifdef FERRIDIAN
// Where camera-relative world `pos` with face normal `normal` (world) reads
// the shadow maps: the map uv, the receiver's depth, and how far it is from
// the map's edge (`edge`, 1 well inside, fading to 0 over the last 16 blocks
// so the map ends without a seam). `valid` is false when shadows are off or
// the point is outside the map: then the light reaches it unshadowed.
struct FerridianShadowLookup {
    vec2 uv;
    float receiver;
    float edge;
    bool valid;
};

FerridianShadowLookup ferridian_shadow_lookup(vec3 pos, vec3 normal) {
    FerridianShadowLookup s = FerridianShadowLookup(vec2(0.0), 0.0, 0.0, false);
    if (ShadowParams.w < 0.5) {
        return s;
    }
    float factor = ShadowParams.z;
    float res = ShadowParams.y;
    float nDotL = dot(normal, ShadowLightDirection.xyz);

    // Normal offset scaled by distance: farther pixels get coarser texels.
    float dist = length(pos);
    vec3 lightSpace = (ShadowView * vec4(pos, 1.0)).xyz;
    vec4 clip = ShadowProj * vec4(lightSpace, 1.0);
    float scale = ferridian_distort_scale(clip.xy, factor);
    float texelWorld = (2.0 * ShadowParams.x / res) * scale;
    // Grazing light needs more: one texel then spans a long run of surface.
    vec3 offsetPos = pos + normal * texelWorld * (1.5 + 3.0 * (1.0 - abs(nDotL)) + dist * 0.01);
    clip = ShadowProj * (ShadowView * vec4(offsetPos, 1.0));
    vec3 shadowPos = ferridian_distort(clip.xyz, factor);
    s.uv = shadowPos.xy * 0.5 + 0.5;
    if (any(lessThan(s.uv, vec2(0.0))) || any(greaterThan(s.uv, vec2(1.0)))) {
        return s;
    }
    s.receiver = shadowPos.z + 0.00005;
    s.edge = clamp((ShadowParams.x - max(abs(lightSpace.x), abs(lightSpace.y))) / 16.0, 0.0, 1.0);
    s.valid = true;
    return s;
}

// The opaque map's PCF: the share of a rotated Poisson disc, ~1.5 texels
// across at the camera, that sees the light. `dither` in [0, 1) rotates the
// kernel per pixel so a small kernel reads as a soft edge instead of bands.
float ferridian_shadow_pcf(FerridianShadowLookup s, float dither) {
    const vec2 disc[8] = vec2[](
        vec2(-0.7071, 0.7071), vec2(-0.0000, -0.8750), vec2(0.5303, 0.5303), vec2(-0.6250, -0.0000),
        vec2(0.3536, -0.3536), vec2(-0.0000, 0.3750), vec2(-0.1768, -0.1768), vec2(0.1250, 0.0000));
    float angle = dither * 6.2831853;
    mat2 rot = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
    float radius = 1.6 / ShadowParams.y;
    float lit = 0.0;
    for (int i = 0; i < 8; i++) {
        vec2 tap = s.uv + rot * disc[i] * radius;
        float occluder = texture(ShadowMap, tap).r;
        lit += s.receiver >= occluder ? 1.0 : 0.0;
    }
    return lit / 8.0;
}

// The translucent map's four taps: the colour the light keeps after the
// stained glass or ice in its way, white where nothing coloured is. The
// colour is only fetched behind a coloured caster; everywhere else (most
// of the world) a tap is one depth read.
vec3 ferridian_shadow_tint_taps(FerridianShadowLookup s, float dither) {
    float angle = dither * 6.2831853;
    mat2 rot = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
    const vec2 disc[4] = vec2[](vec2(-0.6, 0.6), vec2(0.6, 0.6), vec2(-0.6, -0.6), vec2(0.6, -0.6));
    vec3 tint = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        vec2 tap = s.uv + rot * disc[i] * (1.6 / ShadowParams.y);
        float caster = textureLod(ShadowMapTranslucent, tap, 0.0).r;
        if (s.receiver < caster) {
            tint += pow(textureLod(ShadowColor, tap, 0.0).rgb, vec3(2.2));
        } else {
            tint += vec3(1.0);
        }
    }
    return tint * 0.25;
}

// Visibility of the shadow light at camera-relative world `pos` with face
// normal `normal` (world), in [0, 1].
float ferridian_shadow(vec3 pos, vec3 normal, float dither) {
    FerridianShadowLookup s = ferridian_shadow_lookup(pos, normal);
    if (!s.valid) {
        return 1.0;
    }
    // Fade to unshadowed at the map's edge instead of a hard seam.
    return mix(1.0, ferridian_shadow_pcf(s, dither), s.edge);
}

// Colour of the shadow light after it passed through stained glass or ice
// on its way to `pos` (linear, white when nothing coloured is in the way).
// Same lookup as ferridian_shadow, four taps, into the shim's translucent
// shadow colour map (coloured shadows are a long-standing shader-pack
// idea; BSL has them too).
vec3 ferridian_glass_tint(vec3 pos, vec3 normal, float dither) {
#if SHADOW_COLOR == 0
    return vec3(1.0);
#else
    FerridianShadowLookup s = ferridian_shadow_lookup(pos, normal);
    if (!s.valid) {
        return vec3(1.0);
    }
    return mix(vec3(1.0), ferridian_shadow_tint_taps(s, dither), s.edge);
#endif
}

// How much of the shadow light the vanilla cloud layer lets through to
// camera-relative `pos`, in [0, 1]: the cloud texture where the ray toward
// the light crosses the middle of the layer, which the shim keeps aligned
// with the clouds the game draws (CloudParams). Moves with them, and
// reaches past the shadow map to the whole view. Fades out as the light
// nears the horizon (where the projection would stretch a cell across the
// world) and for points at or above the layer. (BSL shadows its own
// clouds the same way; this casts the game's.)
//
// `coarse`: the volumetric clouds' cells without their noise, one texture
// tap instead of five and a 3D noise. The light shafts take it at every step
// of their march, where it is blurred anyway (at night, with the moon high,
// the full shape there cost half a millisecond).
float ferridian_cloud_shadow(vec3 pos, bool coarse) {
#if CLOUD_SHADOWS == 0
    return 1.0;
#else
    vec3 L = ShadowLightDirection.xyz;
    float rise = smoothstep(0.08, 0.3, L.y);
#if VOLUMETRIC_CLOUDS != 0
    // The volumetric clouds' shapes, where the ray toward the light crosses
    // the lower third of their layer.
    vec2 layer = ferridian_cloud_layer();
    float mid = mix(layer.x, layer.y, 0.3);
    float height = mid - pos.y;
    float below = clamp(height * 0.1, 0.0, 1.0);
    float weight = CloudParams.w * CLOUD_SHADOW_STRENGTH * rise * below;
    if (weight <= 0.0 || WorldParams.x != 0.0) {
        return 1.0;
    }
    vec2 hit = pos.xz + L.xz * (height / L.y);
    if (coarse) {
        vec2 size = vec2(textureSize(FerridianClouds, 0)) * 12.0;
        float cell = texture(FerridianClouds, (CloudParams.xy + hit) / size).a;
        return 1.0 - weight * smoothstep(0.3, 0.8, mix(cell, 1.0, SkyColorRain.a * 0.6));
    }
    return 1.0 - weight * ferridian_cloud_alpha(vec3(hit.x, mid, hit.y));
#else
    // Half way up the 4-block layer, above the point.
    float height = CloudParams.z + 2.0 - pos.y;
    float below = clamp(height * 0.5, 0.0, 1.0);
    float weight = CloudParams.w * CLOUD_SHADOW_STRENGTH * rise * below;
    if (weight <= 0.0) {
        return 1.0;
    }
    vec2 hit = pos.xz + L.xz * (height / L.y);
    vec2 size = vec2(textureSize(FerridianClouds, 0)) * 12.0;
    float alpha = texture(FerridianClouds, (CloudParams.xy + hit) / size).a;
    // The game draws a cell whole or not at all; a smoothstep on the
    // bilinear alpha keeps that block edge but softens it over a few blocks.
    return 1.0 - weight * smoothstep(0.25, 0.75, alpha);
#endif
#endif
}

float ferridian_cloud_shadow(vec3 pos) {
    return ferridian_cloud_shadow(pos, false);
}

// Colour of the shadow light after it passed through the clouds and any
// stained glass or ice on its way to `pos` (linear, white when nothing is in
// the way).
vec3 ferridian_shadow_tint(vec3 pos, vec3 normal, float dither) {
    return ferridian_glass_tint(pos, normal, dither) * ferridian_cloud_shadow(pos);
}

// ferridian_shadow(...) * ferridian_shadow_tint(...), the light that
// reaches `pos` and its colour, for the price of one lookup: the two share
// it, and where the opaque map has the point fully in shadow neither the
// glass nor the clouds can change the (black) answer, so neither is read.
vec3 ferridian_shadow_colored(vec3 pos, vec3 normal, float dither) {
    FerridianShadowLookup s = ferridian_shadow_lookup(pos, normal);
    if (!s.valid) {
        // Off the map (or shadows off): the clouds still reach it.
        return vec3(ferridian_cloud_shadow(pos));
    }
    float visibility = mix(1.0, ferridian_shadow_pcf(s, dither), s.edge);
    if (visibility <= 0.0) {
        return vec3(0.0);
    }
    visibility *= ferridian_cloud_shadow(pos);
#if SHADOW_COLOR == 0
    return vec3(visibility);
#else
    return visibility * mix(vec3(1.0), ferridian_shadow_tint_taps(s, dither), s.edge);
#endif
}
#endif

#endif
