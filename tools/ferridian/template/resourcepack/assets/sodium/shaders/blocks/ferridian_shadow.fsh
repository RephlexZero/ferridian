#version 330
#extension GL_ARB_separate_shader_objects : require

// Depth only: cut-out texels (leaf gaps) cast no shadow. Sodium calls the
// block atlas u_BlockTex.

uniform sampler2D u_BlockTex;

layout(location = 0) in vec2 texCoord0;

void main() {
    if (texture(u_BlockTex, texCoord0).a < 0.1) {
        discard;
    }
}
