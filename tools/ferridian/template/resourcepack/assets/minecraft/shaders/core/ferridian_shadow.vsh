#version 330
#extension GL_ARB_separate_shader_objects : require

// Shadow casters: the shim draws every solid and cutout chunk section from
// the sun with this shader, into ShadowMap. If you move vertices in
// terrain.vsh (waving leaves), move them the same way here, or shadows
// won't match what casts them.

#include <minecraft:globals.glsl>
#ifndef MULTIDRAW_TERRAIN
    #include <minecraft:chunksection.glsl>
#endif
#include <ferridian:shadow.glsl>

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
    vec4 clip = ShadowProj * (ShadowView * vec4(pos, 1.0));
    gl_Position = vec4(ferridian_distort(clip.xyz, ShadowParams.z), 1.0);
#else
    gl_Position = vec4(0.0, 0.0, -1.0, 1.0);
#endif
    texCoord0 = UV0;
}
