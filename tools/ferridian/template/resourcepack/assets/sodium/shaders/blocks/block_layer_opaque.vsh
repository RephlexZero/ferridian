#version 330
#extension GL_ARB_separate_shader_objects : require

// Terrain when Sodium is installed: Sodium draws the chunks with this shader
// instead of core/terrain.vsh. It reads Sodium's compact chunk vertex
// (ferridian:sodium.glsl decodes it) and writes the same outputs as
// core/terrain.vsh, so one fragment body shades both. If you change one
// vertex shader, change the other.

#define FERRIDIAN_SODIUM_VERTEX
#include <ferridian:sodium.glsl>
#include <ferridian:material.glsl>

uniform isamplerBuffer u_SectionTimeInfo;

#ifndef OIT_ALPHA_ONLY
uniform sampler2D u_LightTex;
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
    vec3 pos = sodium_camera_relative_position();
    gl_Position = u_ProjectionMatrix * u_ModelViewMatrix * vec4(pos, 1.0);

    sphericalVertexDistance = length(pos);
    cylindricalVertexDistance = max(length(pos.xz), abs(pos.y));
    #ifndef OIT_ALPHA_ONLY
    vertexColor = a_Color * texture(u_LightTex, sodium_lightmap_coord());
    #else
    vertexColor = a_Color;
    #endif
    texCoord0 = sodium_texture_coord();
    worldPos = pos;
    lightLevels = clamp(vec2(sodium_light()) / 240.0, 0.0, 1.0);
    material = sodium_material();

    // Sodium fades a newly built section in over 1 / u_FadePeriodInv ms.
    chunkVisibility = 1.0;
    #ifdef USE_FOG
    int built = texelFetch(u_SectionTimeInfo, int(u_RegionID * 256u + a_LightAndData.w)).r;
    if (built >= 0) {
        chunkVisibility = clamp(float(u_CurrentTime - built) * u_FadePeriodInv, 0.0, 1.0);
    }
    #endif
}
