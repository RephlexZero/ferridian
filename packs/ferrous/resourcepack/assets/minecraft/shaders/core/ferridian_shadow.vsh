#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:globals.glsl>
#ifndef MULTIDRAW_TERRAIN
    #include <minecraft:chunksection.glsl>
#endif
#include <ferridian:shadow.glsl>
#include <ferridian:waving.glsl>
#include <ferridian:material.glsl>
#include <ferridian:settings.glsl>

layout(location = 0) in vec3 Position;
layout(location = 1) in vec4 Color;
layout(location = 2) in vec2 UV0;
layout(location = 3) in ivec2 UV2;
#ifdef MULTIDRAW_TERRAIN
layout(location = 4) in ivec3 ChunkPosition;
layout(location = 5) in float ChunkVisibility;
#endif

layout(location = 0) out vec2 texCoord0;

void main() {
    vec3 pos = Position + (ChunkPosition - CameraBlockPos) + CameraOffset;
#ifdef FERRIDIAN
    pos += ferridian_wave(pos, UV2);
    vec4 clip = ShadowProj * (ShadowView * vec4(pos, 1.0));
    gl_Position = vec4(ferridian_distort(clip.xyz, ShadowParams.z), 1.0);
#ifdef TRANSLUCENT_SHADOW
    // The translucent layer's colour caster: stained glass, ice, slime...
    // Water stays clear (as in BSL), and with SHADOW_COLOR off nothing is
    // drawn at all.
    if (SHADOW_COLOR == 0 || ferridian_material(UV2) == MAT_WATER) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    }
#endif
#else
    gl_Position = vec4(0.0, 0.0, -1.0, 1.0);
#endif
    texCoord0 = UV0;
}
