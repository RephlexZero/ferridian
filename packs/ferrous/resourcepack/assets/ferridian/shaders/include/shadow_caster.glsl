#ifndef FERRIDIAN_SHADOW_CASTER_GLSL
#define FERRIDIAN_SHADOW_CASTER_GLSL

// The shadow casters' fragment shader, shared by core/ferridian_shadow.fsh
// and Sodium's sodium:blocks/ferridian_shadow.fsh. The includer declares
// the block atlas as Sampler0.

#include <ferridian:settings.glsl>

layout(location = 0) in vec2 texCoord0;

#ifdef TRANSLUCENT_SHADOW
layout(location = 0) out vec4 fragColor;
#endif

void main() {
    vec4 texel = texture(Sampler0, texCoord0);
#ifdef TRANSLUCENT_SHADOW
    if (texel.a < 0.02) {
        discard;
    }
    // What a pane of this lets through: white light where it is clear,
    // filtered toward its own colour as it thickens (the square root, so a
    // half-clear pane already tints most of the light), and nothing where a
    // texel is fully opaque (an 8-bit alpha of 255; 254 still lets some by).
    float a = texel.a;
    vec3 through = mix(vec3(1.0), texel.rgb, sqrt(a)) * (1.0 - smoothstep(0.985, 1.0, a));
    fragColor = vec4(through, 1.0);
#else
    if (texel.a < 0.1) {
        discard;
    }
#endif
}

#endif
