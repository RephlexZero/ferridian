#version 330
#extension GL_ARB_separate_shader_objects : require

// Terrain under Sodium: Sodium's chunk vertex in, the same outputs as
// core/terrain.vsh out, so the shared fragment body shades both alike.

#define FERRIDIAN_SODIUM_VERTEX
#include <ferridian:sodium.glsl>
#include <ferridian:material.glsl>
#include <ferridian:waving.glsl>

uniform isamplerBuffer u_SectionTimeInfo;

#ifndef OIT_ALPHA_ONLY
uniform sampler2D u_LightTex;
#endif

layout(location = 0) out float sphericalVertexDistance;
layout(location = 1) out float cylindricalVertexDistance;
layout(location = 2) out vec4 vertexColor;
layout(location = 3) out vec2 texCoord0;
layout(location = 4) out float chunkVisibility;
layout(location = 5) out vec3 worldPos;       // camera-relative world
layout(location = 6) out vec2 lightLevels;    // block, sky in [0, 1]
layout(location = 7) flat out int material;
layout(location = 8) out vec4 vanillaLight;

void main() {
    vec3 pos = sodium_camera_relative_position();
    ivec2 uv2 = sodium_uv2();
    pos += ferridian_wave(pos, uv2);
    gl_Position = u_ProjectionMatrix * u_ModelViewMatrix * vec4(pos, 1.0);

    sphericalVertexDistance = length(pos);
    cylindricalVertexDistance = max(length(pos.xz), abs(pos.y));
    vertexColor = a_Color;
#ifndef OIT_ALPHA_ONLY
    vanillaLight = texture(u_LightTex, sodium_lightmap_coord());
#else
    vanillaLight = vec4(1.0);
#endif
    texCoord0 = sodium_texture_coord();
    worldPos = pos;
    lightLevels = clamp(vec2(sodium_light()) / 240.0, 0.0, 1.0);
    material = ferridian_material(uv2);

    // Sodium fades a newly built section in over u_FadePeriodInv^-1 ms.
    chunkVisibility = 1.0;
#ifdef USE_FOG
    int built = texelFetch(u_SectionTimeInfo, int(u_RegionID * 256u + a_LightAndData.w)).r;
    if (built >= 0) {
        chunkVisibility = clamp(float(u_CurrentTime - built) * u_FadePeriodInv, 0.0, 1.0);
    }
#endif
}
