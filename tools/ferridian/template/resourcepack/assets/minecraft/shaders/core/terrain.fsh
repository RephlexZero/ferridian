#version 330
#extension GL_ARB_separate_shader_objects : require

// Terrain's fragment stage: vanilla's terrain.fsh plus sun shadows, a
// saturation knob and debug views. Everything Ferridian adds sits under
// `#ifdef FERRIDIAN`, so the file still compiles (and looks vanilla) when
// the shim isn't extending the pipeline. The shading itself is in
// ferridian:terrain_fragment.glsl, which Sodium's terrain shares.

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
#include <ferridian:shadow.glsl>

uniform sampler2D Sampler0;

layout(location = 0) in float sphericalVertexDistance;
layout(location = 1) in float cylindricalVertexDistance;
layout(location = 2) in vec4 vertexColor;
layout(location = 3) in vec2 texCoord0;
layout(location = 4) in float chunkVisibility;
layout(location = 5) in vec3 worldPos;
layout(location = 6) in vec2 lightLevels;
layout(location = 7) flat in int material;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

#define FERRIDIAN_APPLY_FOG(color, fogColor) apply_fog(color, sphericalVertexDistance, cylindricalVertexDistance, FogEnvironmentalStart, FogEnvironmentalEnd, FogRenderDistanceStart, FogRenderDistanceEnd, fogColor)

#include <ferridian:terrain_fragment.glsl>
