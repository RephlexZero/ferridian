#version 330
#extension GL_ARB_separate_shader_objects : require

uniform sampler2D Sampler0;

layout(location = 0) in vec2 texCoord0;

// ALPHA_CUTOUT is set by the shim: 0.1 for opaque and cutout models (an
// armor stand's gaps, leaves held by an enderman), 0.5 for blended ones
// (player skin overlays, banners), so a mostly clear texel casts nothing.
void main() {
#ifdef ALPHA_CUTOUT
    if (texture(Sampler0, texCoord0).a < ALPHA_CUTOUT) {
        discard;
    }
#endif
}
