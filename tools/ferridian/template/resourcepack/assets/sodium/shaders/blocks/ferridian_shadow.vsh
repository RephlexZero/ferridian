#version 330
#extension GL_ARB_separate_shader_objects : require

// Shadow casters when Sodium is installed: core/ferridian_shadow.vsh for
// Sodium's chunk vertex. The shim has Sodium draw its chunks into ShadowMap
// with this. Move vertices here as block_layer_opaque.vsh does.

#define FERRIDIAN_SODIUM_VERTEX
#include <ferridian:sodium.glsl>
#include <ferridian:shadow.glsl>

layout(location = 0) out vec2 texCoord0;

void main() {
    vec3 pos = sodium_camera_relative_position();
#ifdef FERRIDIAN
    vec4 clip = ShadowProj * (ShadowView * vec4(pos, 1.0));
    gl_Position = vec4(ferridian_distort(clip.xyz, ShadowParams.z), 1.0);
#else
    gl_Position = vec4(0.0, 0.0, -1.0, 1.0);
#endif
    texCoord0 = sodium_texture_coord();
}
