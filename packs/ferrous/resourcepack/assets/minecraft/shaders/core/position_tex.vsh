#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>

layout(location = 0) in vec3 Position;
layout(location = 1) in vec2 UV0;

layout(location = 0) out vec2 texCoord0;
layout(location = 1) out vec3 worldDir;

void main() {
    gl_Position = ProjMat * ModelViewMat * vec4(Position, 1.0);
    texCoord0 = UV0;
#ifdef FERRIDIAN
    worldDir = mat3(GbufferViewInverse) * (ModelViewMat * vec4(Position, 1.0)).xyz;
#else
    worldDir = Position;
#endif
#if defined(FERRIDIAN) && SUN_MOON != 0
    // The game's only user of this shader is the sky's sun, moon and End
    // flash. With shader discs on, the sky shader draws the sun and moon;
    // drop the textured ones (the End flash stays).
    if (WorldParams.x == 0.0 && ProjMat[2][3] != 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    }
#endif
}
