#version 330
#extension GL_ARB_separate_shader_objects : require

// See position_tex_color.vsh: vanilla, except on the End's sky box.

// Can't moj_import in things used during startup, when resource packs don't exist.
// This is a copy of dynamicimports.glsl
layout(std140) uniform DynamicTransforms {
    mat4 ModelViewMat;
    mat4 TextureMat;
    vec4 ColorModulator;
    vec3 ModelOffset;
};

uniform sampler2D Sampler0;

layout(location = 0) in vec2 texCoord0;
layout(location = 1) in vec4 vertexColor;

layout(location = 0) out vec4 fragColor;

#if defined(FERRIDIAN_END_SKY) && defined(FERRIDIAN)
#include <ferridian:end_sky.glsl>

layout(location = 2) in vec3 skyDirection;
#endif

void main() {
#if defined(FERRIDIAN_END_SKY) && defined(FERRIDIAN) && END_SKY != 0
    vec3 dir = normalize(skyDirection);
    vec3 sky = ferridian_end_sky(dir) + ferridian_end_nebula(dir) + ferridian_end_stars(dir);
    // The game's own End sky texture (or a resource pack's) as faint dust
    // over the void: its brightness, about 1 on average, shades the sky.
    float dust = dot(texture(Sampler0, texCoord0).rgb, vec3(0.2126, 0.7152, 0.0722)) / 0.4;
    sky *= mix(1.0, dust, 0.3);
    vec3 color = ferridian_to_display(ferridian_tonemap(sky));
    // Dither away 8-bit banding in the gradient.
    color += (ferridian_ign(gl_FragCoord.xy) - 0.5) / 255.0;
    fragColor = vec4(color, 1.0);
#else
    vec4 color = texture(Sampler0, texCoord0) * vertexColor;
    if (color.a == 0.0) {
        discard;
    }
    fragColor = color * ColorModulator;
#endif
}
