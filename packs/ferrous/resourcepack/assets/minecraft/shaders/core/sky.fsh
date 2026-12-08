#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <ferridian:sky.glsl>
#include <ferridian:celestial.glsl>
#include <ferridian:volumetric.glsl>
#include <ferridian:clouds.glsl>

layout(location = 0) in float sphericalVertexDistance;
layout(location = 1) in float cylindricalVertexDistance;
layout(location = 2) in vec4 viewRay;
layout(location = 3) in vec4 viewRayFar;

layout(location = 0) out vec4 fragColor;

void main() {
#ifdef FERRIDIAN
    // The two points' difference along the ray, pointing away from the eye
    // (the farther point has the more negative view z, whichever depth
    // convention the projection uses).
    vec3 a = viewRay.xyz / viewRay.w;
    vec3 b = viewRayFar.xyz / viewRayFar.w;
    vec3 dir = normalize(mat3(GbufferViewInverse) * (b.z < a.z ? b - a : a - b));
    vec3 sky = ferridian_sky(dir);
    if (WorldParams.x == 0.0) {
        float dither = ferridian_ign(gl_FragCoord.xy);
        vec3 behind = sky;
        sky += ferridian_sun_moon(dir) + ferridian_stars(dir) + ferridian_shooting_star(dir) + ferridian_milky_way(dir) + ferridian_aurora(dir, dither);
        vec4 clouds = ferridian_clouds(dir, behind, fract(dither + fract(TimeParams.y * 7.0) * 0.618034));
        sky = sky * clouds.a + clouds.rgb;
        // In the rain under the clouds, so in front of them.
        sky += ferridian_rainbow(dir);
        sky += ferridian_volumetric_light(dir * 1000.0, dither);
    }
    vec3 color = ferridian_to_display(ferridian_tonemap(sky));
    // Dither away 8-bit banding in the gradient.
    color += (ferridian_ign(gl_FragCoord.xy) - 0.5) / 255.0;
    fragColor = vec4(color, 1.0);
#else
    fragColor = apply_fog(ColorModulator, sphericalVertexDistance, cylindricalVertexDistance, 0.0, FogSkyEnd, FogSkyEnd, FogSkyEnd, FogColor);
#endif
}
