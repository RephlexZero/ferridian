// Terrain's fragment body, shared by core/terrain.fsh (vanilla's renderer)
// and sodium:blocks/block_layer_opaque.fsh (Sodium's). Each declares its
// inputs and maps its own names onto vanilla's (Sampler0, TextureSize,
// UseRgss, FogColor, FERRIDIAN_APPLY_FOG) before including this.

vec4 calculateFinalColor(vec4 color) {
    #ifdef OIT_ACCUMULATE
    color = sampleColorForAccumulation(color);
    vec4 fogColor = vec4(FogColor.rgb * color.a, FogColor.a);
    #else
    vec4 fogColor = FogColor;
    #endif
    return FERRIDIAN_APPLY_FOG(color, fogColor);
}

// Terrain has no vertex normals; the face normal falls out of how the
// position changes across the screen. Exact for blocks.
vec3 faceNormal(vec3 pos) {
    vec3 n = cross(dFdx(pos), dFdy(pos));
    float len2 = dot(n, n);
    n = len2 > 1e-20 ? n * inversesqrt(len2) : vec3(0.0, 1.0, 0.0);
    return dot(n, -pos) < 0.0 ? -n : n;
}

// Per-pixel noise in [0, 1) that hides banding and rotates shadow kernels.
float dither(vec2 fragCoord) {
    return fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
}

#ifdef FERRIDIAN
bool isFoliage() {
    return material == MAT_LEAVES || material == MAT_PLANT || material == MAT_TALL_LOWER
        || material == MAT_TALL_UPPER || material == MAT_VINE;
}

// How much of the sun (or moon) reaches this fragment, 0..1.
float sunlight(vec3 normal) {
    vec3 L = ShadowLightDirection.xyz;
    // Leaves and plants are thin: light them from either side.
    if (!isFoliage() && dot(normal, L) <= 0.0) {
        return 0.0;
    }
    return ferridian_shadow(worldPos, isFoliage() ? L : normal, dither(gl_FragCoord.xy));
}

vec3 debugView(vec3 normal) {
    #if DEBUG_VIEW == 1
    return vec3(sunlight(normal));
    #elif DEBUG_VIEW == 2
    return normal * 0.5 + 0.5;
    #elif DEBUG_VIEW == 3
    return vec3(lightLevels, 0.0);
    #else
    return vec3(float(material & 3) / 3.0, float((material >> 2) & 3) / 3.0, float(material > 0));
    #endif
}
#endif

void main() {
    vec4 color = (UseRgss == 1 ? sampleRGSS(Sampler0, texCoord0, 1.0f / TextureSize) : sampleNearest(Sampler0, texCoord0, 1.0f / TextureSize)) * vertexColor;
    #ifdef ALPHA_CUTOUT
    if (color.a < ALPHA_CUTOUT) {
        discard;
    }
    #endif

    #ifdef OIT_ALPHA_ONLY
    executeAlphaOnlyPhase(gl_FragCoord.z, color.a);
    #else
    #ifdef FERRIDIAN
    vec3 normal = faceNormal(worldPos);
    // Shadows only darken what the sky lights (caves and torch-lit rooms keep
    // vanilla's light), and fade out as the sun sets.
    float open = smoothstep(0.5, 0.95, lightLevels.y) * clamp(ShadowLightDirection.y * 4.0, 0.0, 1.0);
    float lit = mix(1.0, sunlight(normal), open * SHADOW_STRENGTH);
    color.rgb *= mix(SHADOW_COLOR, vec3(1.0), lit);
    float grey = dot(color.rgb, vec3(0.2126, 0.7152, 0.0722));
    color.rgb = max(mix(vec3(grey), color.rgb, SATURATION), 0.0);
    #if DEBUG_VIEW != 0
    color.rgb = debugView(normal);
    #endif
    #endif
    color = mix(FogColor * vec4(1, 1, 1, color.a), color, chunkVisibility);
    fragColor = calculateFinalColor(color);
    #endif
}
