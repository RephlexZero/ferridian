#version 330
#extension GL_ARB_separate_shader_objects : require

// Depth only: cut-out texels (leaf gaps) cast no shadow.

uniform sampler2D Sampler0;

layout(location = 0) in vec2 texCoord0;

void main() {
    if (texture(Sampler0, texCoord0).a < 0.1) {
        discard;
    }
}
