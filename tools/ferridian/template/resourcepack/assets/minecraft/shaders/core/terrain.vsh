#version 330
#extension GL_ARB_separate_shader_objects : require

// Every chunk block (solid, cutout and translucent layers) goes through this
// shader. It starts as vanilla's terrain.vsh; the lines marked FERRIDIAN are
// what the pack adds. `ferridian check` compiles it in every variant the game
// can ask for (OIT phases, multi-draw, with and without the shim).

#include <minecraft:fog.glsl>
#include <minecraft:globals.glsl>
#include <minecraft:projection.glsl>
#include <minecraft:sample_lightmap.glsl>
#include <minecraft:terrainglobals.glsl>
#ifndef MULTIDRAW_TERRAIN
    #include <minecraft:chunksection.glsl>
#endif
#include <ferridian:material.glsl>

layout(location = 0) in vec3 Position;
layout(location = 1) in vec4 Color;
layout(location = 2) in vec2 UV0;
layout(location = 3) in ivec2 UV2;
#ifdef MULTIDRAW_TERRAIN
layout(location = 4) in ivec3 ChunkPosition;
layout(location = 5) in float ChunkVisibility;
#endif

#ifndef OIT_ALPHA_ONLY
uniform sampler2D Sampler2;
#endif

layout(location = 0) out float sphericalVertexDistance;
layout(location = 1) out float cylindricalVertexDistance;
layout(location = 2) out vec4 vertexColor;
layout(location = 3) out vec2 texCoord0;
layout(location = 4) out float chunkVisibility;
layout(location = 5) out vec3 worldPos;      // FERRIDIAN: camera-relative world position
layout(location = 6) out vec2 lightLevels;   // FERRIDIAN: block, sky light in [0, 1]
layout(location = 7) flat out int material;  // FERRIDIAN: MAT_* id (material.glsl)

void main() {
    vec3 pos = Position + (ChunkPosition - CameraBlockPos) + CameraOffset;
    gl_Position = ProjMat * ModelViewMat * vec4(pos, 1.0);

    sphericalVertexDistance = fog_spherical_distance(pos);
    cylindricalVertexDistance = fog_cylindrical_distance(pos);
    // FERRIDIAN: the shim packs a material id into UV2's high bits while
    // this pack overrides terrain. Mask it off before using the light.
    ivec2 light = ferridian_light(UV2);
    #ifndef OIT_ALPHA_ONLY
    vertexColor = Color * sample_lightmap(Sampler2, light);
    #else
    vertexColor = Color;
    #endif
    texCoord0 = UV0;
    worldPos = pos;
    lightLevels = clamp(vec2(light) / 240.0, 0.0, 1.0);
    material = ferridian_material(UV2);

    const float chunkFullyVisibleRange = 16.0;
    float dist = length(pos);
    chunkVisibility = mix(1.0, ChunkVisibility, clamp((dist - chunkFullyVisibleRange) / chunkFullyVisibleRange, 0.0, 1.0));
}
