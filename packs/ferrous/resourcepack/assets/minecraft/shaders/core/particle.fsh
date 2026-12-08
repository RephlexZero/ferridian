#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:oit.glsl>
#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:shadow.glsl>
#include <ferridian:sky.glsl>
#include <ferridian:volumetric.glsl>

uniform sampler2D Sampler0;

layout(location = 0) in float sphericalVertexDistance;
layout(location = 1) in float cylindricalVertexDistance;
layout(location = 2) in vec2 texCoord0;
layout(location = 3) in vec4 vertexColor;
layout(location = 4) in vec3 worldPos;
layout(location = 5) in vec2 lightLevels;
layout(location = 6) in vec4 vanillaLight;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

#ifdef FERRIDIAN
// A billboard has no surface to shade: light it as a small cloud of
// material, half wrapped toward the light, in the sun's shadow and the
// sky's (upward) ambient. Full-bright particles (flame, lava, glow) keep
// their vanilla colour.
vec3 ferridian_particle_light(vec3 albedoDisplay) {
    vec2 levels = ferridian_with_held_light(lightLevels, worldPos);
    if (lightLevels.x > 0.99 && lightLevels.y > 0.99) {
        return albedoDisplay * vanillaLight.rgb;
    }
    vec3 albedo = ferridian_to_linear(albedoDisplay);
    if (WorldParams.x != 0.0) {
        return ferridian_to_display(ferridian_tonemap(ferridian_through_medium(albedo * ferridian_other_dimension(levels))));
    }
    vec3 L = ShadowLightDirection.xyz;
    float skyAccess = smoothstep(0.02, 0.35, levels.y);
    vec3 shadow = vec3(1.0);
    if (skyAccess > 0.0) {
        float dither = ferridian_ign(gl_FragCoord.xy);
        shadow = mix(vec3(1.0), ferridian_shadow_colored(worldPos, L, dither),
            SHADOW_STRENGTH);
    }
    vec3 direct = ferridian_light_color() * PARTICLE_DIRECT * shadow * skyAccess;
    vec3 lit = albedo * (direct + ferridian_indirect(levels, vec3(0.0, 1.0, 0.0), 1.0));
    return ferridian_to_display(ferridian_tonemap(ferridian_through_medium(lit)
        + ferridian_volumetric_light(worldPos, ferridian_ign(gl_FragCoord.xy))));
}
#endif

vec4 calculateFinalColor(vec4 color) {
    vec4 baseFog = FogColor;
#ifdef FERRIDIAN
    color.rgb = ferridian_particle_light(color.rgb);
    baseFog = ferridian_fog_color(worldPos, FogColor);
#endif
    #ifdef OIT_ACCUMULATE
    color = sampleColorForAccumulation(color);
    vec4 fogColor = vec4(baseFog.rgb * color.a, baseFog.a);
    #else
    vec4 fogColor = baseFog;
    #endif
    return apply_fog(color, sphericalVertexDistance, cylindricalVertexDistance, FogEnvironmentalStart, FogEnvironmentalEnd, FogRenderDistanceStart, FogRenderDistanceEnd, fogColor);
}

void main() {
    vec4 color = texture(Sampler0, texCoord0) * vertexColor * ColorModulator;
    if (color.a < 0.1) {
        discard;
    }
#if defined(FERRIDIAN) && defined(FERRIDIAN_WEATHER)
    // Rain (snow's texture is white): the texture's blue streaks become
    // faint ones of clear water, which take their colour from the light
    // around them (ferridian_particle_light), not from a tint of their own.
    if (color.b > color.r * 1.15 + 0.02) {
        color.rgb = vec3(0.8 + 0.2 * dot(color.rgb, vec3(0.2126, 0.7152, 0.0722)));
        color.a *= RAIN_OPACITY;
    }
#endif
    #ifdef OIT_ALPHA_ONLY
    executeAlphaOnlyPhase(gl_FragCoord.z, color.a);
    #else
    fragColor = calculateFinalColor(color);
    #endif
}
