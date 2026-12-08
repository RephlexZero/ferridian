#version 330
#extension GL_ARB_separate_shader_objects : require

// Distant Horizons' LOD depth, re-expressed in the game's depth range and
// written into the game's depth buffer (see DhDepth.java). Both are
// reversed-Z perspective depths, which are affine in 1/distance, so the
// conversion is one multiply-add.

layout(location = 0) in vec2 texCoord;

uniform sampler2D DhDepth;

layout(std140) uniform FerridianDhDepth {
    // x: scale, y: offset (game depth = DH depth * x + y), z: the smallest
    // game depth worth writing (farther LODs stay sky), w: unused.
    vec4 Remap;
};

void main() {
    float d = texture(DhDepth, texCoord).r;
    // 0 is DH's clear value: no LOD here.
    if (d <= 0.0) {
        discard;
    }
    float depth = d * Remap.x + Remap.y;
    if (depth <= Remap.z) {
        discard;
    }
    gl_FragDepth = min(depth, 1.0);
}
