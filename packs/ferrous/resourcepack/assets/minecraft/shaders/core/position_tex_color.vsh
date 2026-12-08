#version 330
#extension GL_ARB_separate_shader_objects : require

// The game's textured-quad shader: the GUI's, and the End's sky box. The
// GUI path is vanilla's, unchanged (and like vanilla it imports nothing:
// the game uses this shader before any resource pack is loaded). On the
// End sky box the shim adds FERRIDIAN_END_SKY, and the fragment shader
// paints ferrous's End sky; it needs only the direction of each pixel.

// Can't moj_import in things used during startup, when resource packs don't exist.
// This is a copy of dynamicimports.glsl and projection.glsl
layout(std140) uniform DynamicTransforms {
    mat4 ModelViewMat;
    mat4 TextureMat;
    vec4 ColorModulator;
    vec3 ModelOffset;
};
layout(std140) uniform Projection {
    mat4 ProjMat;
};

layout(location = 0) in vec3 Position;
layout(location = 1) in vec2 UV0;
layout(location = 2) in vec4 Color;

layout(location = 0) out vec2 texCoord0;
layout(location = 1) out vec4 vertexColor;
#ifdef FERRIDIAN_END_SKY
// The box is camera-relative and unrotated: Position is a world direction.
layout(location = 2) out vec3 skyDirection;
#endif

void main() {
    gl_Position = ProjMat * ModelViewMat * vec4(Position, 1.0);

    texCoord0 = UV0;
    vertexColor = Color;
#ifdef FERRIDIAN_END_SKY
    skyDirection = Position;
#endif
}
