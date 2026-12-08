#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <ferridian:clouds.glsl>

uniform sampler2D Sampler0;

layout(location = 0) in vec2 texCoord0;
layout(location = 1) in vec3 worldDir;

layout(location = 0) out vec4 fragColor;

void main() {
    vec4 color = texture(Sampler0, texCoord0);
    if (color.a == 0.0) {
        discard;
    }
    fragColor = color * ColorModulator;
#ifdef FERRIDIAN
    // The game's sun and moon are drawn after the sky, so on top of the
    // volumetric clouds in it: let through only what the clouds do.
    if (WorldParams.x == 0.0 && ProjMat[2][3] != 0.0) {
        float transmittance = ferridian_clouds(normalize(worldDir), vec3(0.0), 0.5).a;
        fragColor *= transmittance;
    }
#endif
}
