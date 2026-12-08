#version 330
#extension GL_ARB_separate_shader_objects : require

// Terrain under Sodium: Sodium's uniforms under vanilla's names, then the
// same fragment body as core/terrain.fsh.

#include <ferridian:sodium.glsl>

uniform sampler2D u_BlockTex;

#define Sampler0 u_BlockTex
#define TextureSize ivec2(round(1.0 / u_TexelSize))
#define UseRgss (u_UseRGSS ? 1 : 0)
#define FogColor u_FogColor

float ferridian_sodium_fog(float distance, vec2 range) {
    return clamp((distance - range.x) / max(range.y - range.x, 1e-4), 0.0, 1.0);
}

#define FERRIDIAN_FOG_VALUE(spherical, cylindrical) max(ferridian_sodium_fog(spherical, u_EnvironmentFog), ferridian_sodium_fog(cylindrical, u_RenderFog))

#include <minecraft:texture_sampling.glsl>
#include <minecraft:oit.glsl>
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

#include <ferridian:terrain_fragment.glsl>
