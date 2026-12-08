#ifndef FERRIDIAN_SODIUM_GLSL
#define FERRIDIAN_SODIUM_GLSL

// What Sodium's chunk renderer hands its shader (sodium:blocks/*), for a
// pack's overrides of it. Sodium binds these by name; the block layout must
// match its uniform buffer exactly.

layout(std140) uniform u_Globals {
    mat4 u_ProjectionMatrix;
    mat4 u_ModelViewMatrix;
    vec4 u_FogColor;
    vec2 u_EnvironmentFog;  // spherical fog start, end
    vec2 u_RenderFog;       // cylindrical (render distance) fog start, end
    vec2 u_TexelSize;       // 1 / block atlas size
    vec2 u_TexCoordShrink;
    float u_FadePeriodInv;
    bool u_UseRGSS;
};

#ifdef FERRIDIAN_SODIUM_VERTEX

// The compact chunk vertex: 20-bit positions split over two words, 15-bit
// texture coordinates with a corner bit each, light, material and section.
layout(location = 0) in uvec2 a_Position;
layout(location = 1) in vec4 a_Color;
layout(location = 2) in uvec2 a_TexCoord;
layout(location = 3) in uvec4 a_LightAndData;

#ifdef VULKAN
layout(push_constant) uniform SodiumPushConstants {
    vec3 u_RegionOffset;
    int u_CurrentTime;
    uint u_RegionID;
};
#else
uniform vec3 u_RegionOffset;
uniform int u_CurrentTime;
uniform uint u_RegionID;
#endif

// Position within the section's 32-block model range, from -8.
vec3 sodium_model_position() {
    uvec3 hi = (uvec3(a_Position.x) >> uvec3(0u, 10u, 20u)) & 0x3FFu;
    uvec3 lo = (uvec3(a_Position.y) >> uvec3(0u, 10u, 20u)) & 0x3FFu;
    return vec3((hi << 10u) | lo) * (32.0 / 1048576.0) - 8.0;
}

// Camera-relative position: the region's offset plus the section's place in
// its region (8 x 4 x 8 sections).
vec3 sodium_camera_relative_position() {
    uint section = a_LightAndData.w;
    vec3 sectionOffset = vec3((uvec3(section) >> uvec3(5u, 0u, 2u)) & uvec3(7u, 3u, 7u)) * 16.0;
    return sodium_model_position() + u_RegionOffset + sectionOffset;
}

// Which corner of its sprite the vertex is at: +1 on an axis where the
// vertex has the sprite's smaller coordinate, -1 where it has the larger
// (the direction Sodium nudges each corner inward by u_TexCoordShrink).
vec2 sodium_texture_corner() {
    return mix(vec2(-1.0), vec2(1.0), bvec2(a_TexCoord >> 15u));
}

vec2 sodium_texture_coord() {
    return vec2(a_TexCoord & 0x7FFFu) / 32768.0 + sodium_texture_corner() * u_TexCoordShrink;
}

// Block and sky light in vanilla's 0..240 units.
ivec2 sodium_light() {
    return max(ivec2(a_LightAndData.xy) - 8, 0);
}

// The lightmap coordinate, as vanilla's sample_lightmap computes it.
vec2 sodium_lightmap_coord() {
    return clamp(vec2(a_LightAndData.xy) / 256.0, vec2(0.5 / 16.0), vec2(15.5 / 16.0));
}

// The shim's material id (bits 3..7 of Sodium's material byte; see
// material.glsl for the ids) and, since Sodium's vertex has no room for it,
// the plant-top flag from the texture: a plant's top edge is its sprite's.
int sodium_material() {
    return int(a_LightAndData.z >> 3u) & 31;
}

bool sodium_is_top() {
    return sodium_texture_corner().y > 0.0;
}

// The same, packed the way vanilla terrain's UV2 carries them, for code
// shared with it (ferridian_wave, ferridian_material).
ivec2 sodium_uv2() {
    ivec2 light = sodium_light();
    return ivec2(light.x | (sodium_material() << 8), light.y | ((sodium_is_top() ? 1 : 0) << 8));
}

#endif

#endif
