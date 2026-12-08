#version 330
#extension GL_ARB_separate_shader_objects : require

// Sun shadow casters for what the feature renderers draw: mobs, players,
// dropped items, item frames, chests and other block entities. The shim
// re-submits them each frame and draws them into the same map as the terrain
// (ferridian_shadow), so the transform and distortion here must match that
// shader and the receivers in shadow.glsl.
//
// Only Position and UV0 are read. The shim builds one pipeline per vertex
// format, and the game binds attributes by name, so the same source serves
// the entity, item and block formats alike.

#include <minecraft:dynamictransforms.glsl>
#include <ferridian:shadow.glsl>

layout(location = 0) in vec3 Position;
layout(location = 1) in vec2 UV0;

layout(location = 0) out vec2 texCoord0;

void main() {
#ifdef FERRIDIAN
    // Feature vertices are camera-relative world, drawn through the camera's
    // rotation (plus any layering nudge): undo the rotation, as entity.vsh
    // does for its receivers.
    vec3 pos = mat3(GbufferViewInverse) * (ModelViewMat * vec4(Position + ModelOffset, 1.0)).xyz;
    vec4 clip = ShadowProj * (ShadowView * vec4(pos, 1.0));
    gl_Position = vec4(ferridian_distort(clip.xyz, ShadowParams.z), 1.0);
#else
    gl_Position = vec4(0.0, 0.0, -1.0, 1.0);
#endif
    texCoord0 = UV0;
}
