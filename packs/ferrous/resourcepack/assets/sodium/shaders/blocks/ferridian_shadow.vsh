#version 330
#extension GL_ARB_separate_shader_objects : require

// Shadow casters under Sodium: core/ferridian_shadow.vsh for Sodium's chunk
// vertex. The shim draws Sodium's chunks with this into the shadow map.

#define FERRIDIAN_SODIUM_VERTEX
#include <ferridian:sodium.glsl>
#include <ferridian:shadow.glsl>
#include <ferridian:waving.glsl>
#include <ferridian:material.glsl>
#include <ferridian:settings.glsl>

layout(location = 0) out vec2 texCoord0;

void main() {
    vec3 pos = sodium_camera_relative_position();
#ifdef FERRIDIAN
    ivec2 uv2 = sodium_uv2();
    pos += ferridian_wave(pos, uv2);
    vec4 clip = ShadowProj * (ShadowView * vec4(pos, 1.0));
    gl_Position = vec4(ferridian_distort(clip.xyz, ShadowParams.z), 1.0);
#ifdef TRANSLUCENT_SHADOW
    // As in core/ferridian_shadow.vsh: water stays clear, and with
    // SHADOW_COLOR off nothing is drawn.
    if (SHADOW_COLOR == 0 || ferridian_material(uv2) == MAT_WATER) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    }
#endif
#else
    gl_Position = vec4(0.0, 0.0, -1.0, 1.0);
#endif
    texCoord0 = sodium_texture_coord();
}
