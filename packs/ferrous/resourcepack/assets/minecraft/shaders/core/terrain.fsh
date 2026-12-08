#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:fog.glsl>
#include <minecraft:globals.glsl>
#include <minecraft:texture_sampling.glsl>
#include <minecraft:oit.glsl>
#include <minecraft:terrainglobals.glsl>
#ifndef MULTIDRAW_TERRAIN
    #include <minecraft:chunksection.glsl>
#endif
#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:material.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:shadow.glsl>
#include <ferridian:water.glsl>
#include <ferridian:sky.glsl>
#include <ferridian:pbr.glsl>
#include <ferridian:weather.glsl>
#include <ferridian:volumetric.glsl>

uniform sampler2D Sampler0;

layout(location = 0) in float sphericalVertexDistance;
layout(location = 1) in float cylindricalVertexDistance;
layout(location = 2) in vec4 vertexColor;
layout(location = 3) in vec2 texCoord0;
layout(location = 4) in float chunkVisibility;
layout(location = 5) in vec3 worldPos;
layout(location = 6) in vec2 lightLevels;
layout(location = 7) flat in int material;
layout(location = 8) in vec4 vanillaLight;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

#define FERRIDIAN_FOG_VALUE(spherical, cylindrical) total_fog_value(spherical, cylindrical, FogEnvironmentalStart, FogEnvironmentalEnd, FogRenderDistanceStart, FogRenderDistanceEnd)

#include <ferridian:terrain_fragment.glsl>
