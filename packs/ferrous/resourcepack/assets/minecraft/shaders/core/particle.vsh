#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <minecraft:sample_lightmap.glsl>
#include <ferridian:uniforms.glsl>

layout(location = 0) in vec3 Position;
layout(location = 1) in vec2 UV0;
layout(location = 2) in vec4 Color;
layout(location = 3) in ivec2 UV2;

uniform sampler2D Sampler2;

layout(location = 0) out float sphericalVertexDistance;
layout(location = 1) out float cylindricalVertexDistance;
layout(location = 2) out vec2 texCoord0;
layout(location = 3) out vec4 vertexColor;
layout(location = 4) out vec3 worldPos;
layout(location = 5) out vec2 lightLevels;
layout(location = 6) out vec4 vanillaLight;

void main() {
    vec3 position = Position;
#if defined(FERRIDIAN) && defined(FERRIDIAN_WEATHER)
    // In a thunderstorm the wind that leans the foliage (waving.glsl) slants
    // the rain: the higher a column's vertex, the further upwind.
    if (WorldParams.y > 0.0) {
        vec3 world = mat3(GbufferViewInverse) * (ModelViewMat * vec4(Position, 1.0)).xyz;
        vec3 shift = vec3(-0.8, 0.0, -0.3) * (world.y * 0.35 * WorldParams.y);
        position += inverse(mat3(ModelViewMat)) * (mat3(GbufferView) * shift);
    }
#endif
    gl_Position = ProjMat * ModelViewMat * vec4(position, 1.0);

    sphericalVertexDistance = fog_spherical_distance(position);
    cylindricalVertexDistance = fog_cylindrical_distance(position);
    texCoord0 = UV0;
    lightLevels = clamp(vec2(UV2 & 255) / 240.0, 0.0, 1.0);
    vanillaLight = sample_lightmap(Sampler2, UV2);

#ifdef FERRIDIAN
    // Particles and weather share this shader. Both are camera-facing
    // quads, so the world position is all the geometry there is.
    worldPos = mat3(GbufferViewInverse) * (ModelViewMat * vec4(position, 1.0)).xyz;
    vertexColor = Color;
#else
    worldPos = position;
    vertexColor = Color * vanillaLight;
#endif
}
