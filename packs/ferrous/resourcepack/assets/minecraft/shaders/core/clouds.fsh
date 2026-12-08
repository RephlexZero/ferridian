#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:fog.glsl>
#include <minecraft:oit.glsl>
#include <ferridian:sky.glsl>

layout(location = 0) in float vertexDistance;
layout(location = 1) in vec4 vertexColor;
layout(location = 2) in vec3 cloudPos;
layout(location = 3) flat in int cloudFace;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

vec4 calculateFinalColor(vec4 color) {
    #ifdef OIT_ACCUMULATE
    color = sampleColorForAccumulation(color);
    #endif
    return color;
}

#ifdef FERRIDIAN
const vec3 faceNormals[6] = vec3[](
    vec3(0, -1, 0), vec3(0, 1, 0), vec3(0, 0, -1), vec3(0, 0, 1), vec3(-1, 0, 0), vec3(1, 0, 0));

// Clouds as lit volumes: sun on the faces that see it, sky light from above,
// a bright rim toward the sun, and distance fading into the sky behind them
// rather than to transparent.
vec3 ferridian_cloud() {
    vec3 n = faceNormals[clamp(cloudFace, 0, 5)];
    vec3 L = ShadowLightDirection.xyz;
    vec3 V = normalize(cloudPos);
    float rain = SkyColorRain.a;
    // Not vanilla's vertex colour: that already carries its own time-of-day
    // darkening and face shading, and lighting it again turns sunsets grey.
    vec3 albedo = vec3(CLOUD_ALBEDO) * mix(1.0, 0.55, rain);
    float wrap = clamp(dot(n, L) * 0.6 + 0.4, 0.0, 1.0);
    // Moonlit clouds are lit evenly: a directional moon term draws only their
    // edges, which reads as outlines.
    float day = ferridian_day_factor();
    vec3 sun = ferridian_light_color() * mix(0.6, wrap, day) * CLOUD_SUN * mix(0.3, 1.0, day);
    // Lit by the whole sky dome (warm at golden hour) and by each other.
    vec3 ambient = ferridian_sky_ambient(n) * CLOUD_AMBIENT;
    float silver = pow(max(dot(V, L), 0.0), 6.0) * 0.8;
    vec3 lit = albedo * (sun + ambient) + ferridian_light_color() * silver * 0.3 * (1.0 - rain);
    // At night they should read as shapes against the stars, not glow.
    lit *= mix(0.55, 1.0, day);
    vec3 sky = ferridian_sky(V);
    float fade = linear_fog_value(vertexDistance, 0.0, FogCloudsEnd);
    return ferridian_to_display(ferridian_tonemap(mix(lit, sky, fade * fade)));
}
#endif

void main() {
    vec4 color = vertexColor;
    #ifdef FERRIDIAN
    color.rgb = ferridian_cloud();
    color.a = clamp(color.a * CLOUD_OPACITY, 0.0, 1.0);
    #ifndef OIT_DEPTH_BOUNDS
    color.a *= 1.0f - pow(linear_fog_value(vertexDistance, 0, FogCloudsEnd), 4.0);
    #endif
    #else
    #ifndef OIT_DEPTH_BOUNDS
    color.a *= 1.0f - linear_fog_value(vertexDistance, 0, FogCloudsEnd);
    #endif
    #endif

    #ifdef OIT_ALPHA_ONLY
    executeAlphaOnlyPhase(gl_FragCoord.z, color.a);
    #else
    fragColor = calculateFinalColor(color);
    #endif
}
