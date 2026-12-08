#ifndef FERRIDIAN_VOLUMETRIC_GLSL
#define FERRIDIAN_VOLUMETRIC_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:shadow.glsl>

#ifdef FERRIDIAN
// How strongly air scatters light from the sun or moon toward the eye
// along `dir`: a forward peak that is tight at noon, broad at dawn and dusk
// and broadest at night and in rain. The Henyey-Greenstein phase function,
// scaled to 1 looking straight at the light; its asymmetry g comes from the
// pack's breadth knobs (a broader lobe is a smaller g), mapped so a lobe
// falls to the same fraction at 90 degrees as before.
float ferridian_scatter_phase(vec3 dir) {
    float day = ferridian_day_factor();
    float noon = smoothstep(0.1, 0.6, SunDirection.y);
    float breadth = mix(VOLUMETRIC_LIGHT_MORNING, VOLUMETRIC_LIGHT_DAY, noon);
    breadth = mix(VOLUMETRIC_LIGHT_NIGHT, breadth, day);
    breadth *= mix(1.0, 8.0, SkyColorRain.a) * 0.1;
    float g = clamp(0.2 - 0.12 * log(max(breadth, 1e-3)), 0.1, 0.95);
    float c = dot(dir, ShadowLightDirection.xyz);
    // HG(c) / HG(1) = ((1 - g)^2 / (1 + g^2 - 2 g c))^(3/2).
    float ratio = (1.0 - g) * (1.0 - g) / (1.0 + g * g - 2.0 * g * c);
    return ratio * sqrt(ratio);
}

// Sunlight (or moonlight) scattered toward the eye by the air between the
// camera and camera-relative `pos`, through the shadow map: light shafts
// where the light gets in, none where terrain blocks it. Seven samples out
// to 128 blocks, evenly spaced in s and placed at 128 s^3, so they crowd
// near the eye, where shafts are seen against the most; `dither` in
// [0, 1) staggers them per pixel and per frame. Linear radiance to add
// before tonemapping.
//
// Under water the same march traces the water instead: water scatters far
// more widely than air, so the lobe is broad,
// the samples crowd into the nearest 64 blocks, light fades along the ray
// as water absorbs it, and what is scattered takes the water's colour.
// Water itself casts no shadow, so the shafts are what kelp, overhangs
// and the land around the water carve out of the light.
vec3 ferridian_volumetric_light(vec3 pos, float dither) {
#if VOLUMETRIC_LIGHT == 0
    return vec3(0.0);
#else
    bool underwater = CameraPositionWrapped.w == 1.0 && UNDERWATER_SHAFTS > 0.0;
    if (WorldParams.x != 0.0 || ShadowParams.w < 0.5 || (CameraPositionWrapped.w != 0.0 && !underwater)) {
        return vec3(0.0);
    }
    float dist = length(pos);
    vec3 dir = pos / max(dist, 1e-4);
    float phase = ferridian_scatter_phase(dir);
    if (underwater) {
        phase = 0.3 + 0.7 * phase;
    }
    // Away from the light the lobe is near zero and the march would add
    // under a hundredth of the light colour: skip it. At dawn and dusk this
    // spares well over half the screen.
    if (phase < 0.02) {
        return vec3(0.0);
    }
    float factor = ShadowParams.z;
    // Frame-varying, so the temporal resolve averages the stagger away.
    dither = fract(dither + fract(TimeParams.y * 7.0) * 0.618034);
    // The shadow transform is affine (an orthographic light), so a point
    // `d` blocks along the ray is the camera's own shadow-clip position
    // plus `d` times the ray's: two transforms for the whole march instead
    // of two per sample.
    vec3 clipOrigin = (ShadowProj * (ShadowView * vec4(0.0, 0.0, 0.0, 1.0))).xyz;
    vec3 clipDir = (ShadowProj * (ShadowView * vec4(dir, 0.0))).xyz;
    vec3 total = vec3(0.0);
    float reach = underwater ? 64.0 : 128.0;
    for (int i = 0; i < 7; i++) {
        float s = (float(i) + dither) / 7.0;
        float d = reach * s * s * s;
        if (d > min(dist, reach)) {
            break;
        }
        // Water absorbs light along the way; air, here, does not.
        float keep = underwater ? exp(-d * 0.07) : 1.0;
        vec3 shadowPos = ferridian_distort(clipOrigin + clipDir * d, factor);
        vec2 uv = shadowPos.xy * 0.5 + 0.5;
        // The cloud layer shades the air under it too (shafts between
        // clouds); only read where the map lets the light through.
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
            total += vec3(keep * ferridian_cloud_shadow(dir * d, true));
            continue;
        }
        float receiver = shadowPos.z;
        if (receiver < textureLod(ShadowMap, uv, 0.0).r) {
            continue;
        }
        keep *= ferridian_cloud_shadow(dir * d, true);
#if SHADOW_COLOR != 0
        // The colour is only fetched behind a coloured caster.
        if (receiver < textureLod(ShadowMapTranslucent, uv, 0.0).r) {
            total += keep * pow(textureLod(ShadowColor, uv, 0.0).rgb, vec3(2.2));
        } else {
            total += vec3(keep);
        }
#else
        total += vec3(keep);
#endif
    }
    float rain = SkyColorRain.a;
    if (underwater) {
        return total / 7.0 * phase * ferridian_light_color() * UNDERWATER_FOG_COLOR * 0.6
            * UNDERWATER_SHAFTS * (1.0 - 0.75 * rain);
    }
    return total / 7.0 * phase * ferridian_light_color() * 0.25 * VOLUMETRIC_LIGHT_STRENGTH * (1.0 - 0.875 * rain);
#endif
}
#endif

#endif
