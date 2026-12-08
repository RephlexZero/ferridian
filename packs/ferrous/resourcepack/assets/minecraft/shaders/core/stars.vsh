#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <ferridian:settings.glsl>

layout(location = 0) in vec3 Position;

void main() {
#if defined(FERRIDIAN) && STARS != 0
    // The sky shader draws its own stars; drop the game's.
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
#else
    gl_Position = ProjMat * ModelViewMat * vec4(Position, 1.0);
#endif
}
