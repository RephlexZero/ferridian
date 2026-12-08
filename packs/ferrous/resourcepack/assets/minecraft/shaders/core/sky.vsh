#version 330
#extension GL_ARB_separate_shader_objects : require

#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <ferridian:uniforms.glsl>

layout(location = 0) in vec3 Position;

layout(location = 0) out float sphericalVertexDistance;
layout(location = 1) out float cylindricalVertexDistance;
layout(location = 2) out vec4 viewRay;
layout(location = 3) out vec4 viewRayFar;

void main() {
    sphericalVertexDistance = fog_spherical_distance(Position);
    cylindricalVertexDistance = fog_cylindrical_distance(Position);
#ifdef FERRIDIAN
    // The game draws an upper disc (y = +16) for the sky and a lower one
    // (y = -16) to darken below the horizon. The sky shader paints the whole
    // sphere itself, so the upper fan is stretched over the full screen and
    // the lower one is dropped.
    if (Position.y < 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        viewRay = vec4(0.0, 0.0, 0.0, 1.0);
        viewRayFar = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec2 ndc = Position.xz / 512.0 * 3.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    // Two points on the pixel's ray, homogeneous so linear interpolation
    // across the screen stays exact. The ray's direction is their
    // difference, not the far point alone: view bobbing puts a translation
    // into the projection, and a point a tenth of a block out read as a
    // direction from the eye swung the sky's colour with every step.
    viewRay = GbufferProjInverse * vec4(ndc, 0.25, 1.0);
    viewRayFar = GbufferProjInverse * vec4(ndc, 0.75, 1.0);
#else
    gl_Position = ProjMat * ModelViewMat * vec4(Position, 1.0);
    viewRay = vec4(0.0, 0.0, 0.0, 1.0);
    viewRayFar = vec4(0.0, 0.0, 0.0, 1.0);
#endif
}
