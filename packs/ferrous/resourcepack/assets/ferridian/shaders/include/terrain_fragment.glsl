#ifndef FERRIDIAN_TERRAIN_FRAGMENT_GLSL
#define FERRIDIAN_TERRAIN_FRAGMENT_GLSL

// The terrain fragment shader's body, shared by vanilla's chunk shader
// (core/terrain.fsh) and Sodium's (sodium:blocks/block_layer_opaque.fsh).
// The includer declares the inputs below `in`, `fragColor`, and these names,
// in vanilla's terms:
//   Sampler0                   the block atlas
//   TextureSize, UseRgss       its size in texels; whether to supersample
//   FogColor                   the fog colour
//   FERRIDIAN_FOG_VALUE(s, c)  how much fog, 0..1, at spherical distance s
//                              and cylindrical distance c
// and includes texture_sampling.glsl and oit.glsl from minecraft.

vec4 sceneFogColor() {
    #ifdef FERRIDIAN
    return ferridian_fog_color(worldPos, FogColor);
    #else
    return FogColor;
    #endif
}

vec4 calculateFinalColor(vec4 color, vec4 baseFog) {
    #ifdef OIT_ACCUMULATE
    color = sampleColorForAccumulation(color);
    vec4 fogColor = vec4(baseFog.rgb * color.a, baseFog.a);
    #else
    vec4 fogColor = baseFog;
    #endif
    float fogValue = FERRIDIAN_FOG_VALUE(sphericalVertexDistance, cylindricalVertexDistance);
    return vec4(mix(color.rgb, fogColor.rgb, fogValue * fogColor.a), color.a);
}

// Fragment normal from screen-space derivatives of position: exact per face
// for blocks, and it is all terrain gives us (the vertex has no normal).
vec3 faceNormal(vec3 pos) {
    vec3 n = cross(dFdx(pos), dFdy(pos));
    // Sliver triangles seen edge-on have no area on screen: guard the
    // normalize, or the NaN shades the pixel black.
    float len2 = dot(n, n);
    n = len2 > 1e-20 ? n * inversesqrt(len2) : vec3(0.0, 1.0, 0.0);
    return dot(n, -pos) < 0.0 ? -n : n;
}

#ifdef FERRIDIAN
// Lava's glow in slow, drifting patches: brighter channels and cooler crust
// across a lava sea, where far off the texture's own veins mip away to one
// flat orange. Mean ~1. `pos` camera-relative.
float ferridian_lava_flow(vec3 pos) {
    vec2 p = (pos.xz + CameraPositionWrapped.xz) * 0.08 + TimeParams.y * vec2(0.013, 0.008);
    float n = ferridian_value_noise(p) * 0.65 + ferridian_value_noise(p * 2.7 - TimeParams.y * 0.02) * 0.35;
    return mix(1.0, mix(0.55, 1.45, smoothstep(0.2, 0.8, n)), LAVA_CONTRAST);
}

// Snow glitters: each texel of a snow face holds a crystal tilted at random,
// and the few that mirror the sun into the eye flash. View-dependent, so
// they come and go as you move. `pos` camera-relative, `normal` the face's.
float ferridian_snow_glint(vec3 pos, vec3 normal) {
    vec3 world = pos + CameraPositionWrapped.xyz;
    vec3 cell = floor(world * 16.0 - normal * 0.01);
    vec2 key = cell.xz + cell.y * vec2(17.13, 31.71);
    vec2 tilt = ferridian_hash22(key) - 0.5;
    float pick = ferridian_hash12(key + 7.31);
    vec3 t = normalize(cross(normal, abs(normal.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 n = normalize(normal + (t * tilt.x + cross(normal, t) * tilt.y) * 0.6);
    vec3 V = normalize(-pos);
    float mirror = max(dot(reflect(-ShadowLightDirection.xyz, n), V), 0.0);
    // Fade with distance before the texels shrink under a pixel and alias.
    float near = 1.0 - smoothstep(16.0, 40.0, length(pos));
    return step(0.5, pick) * pow(mirror, 250.0) * 12.0 * SNOW_SPARKLE * near;
}
#endif

// `normal` is the face's; `bumped` is the same with the resource pack's
// labPBR normal map applied (the face's own where there is none), and
// `pbrNormal`/`pbrSpecular` the raw `_n`/`_s` texels (see pbr.glsl).
vec3 shade(vec4 texel, vec3 normal, vec3 bumped, vec4 pbrNormal, vec4 pbrSpecular) {
    vec3 tint = vertexColor.rgb;
#ifdef FERRIDIAN
    vec2 lightLevels = ferridian_with_held_light(lightLevels, worldPos);
    ferridian_set_block_light_color(worldPos, normal, lightLevels.x);
    if (WorldParams.x != 0.0) {
        // Emission (lava, glowstone, fire) keeps its colour; only reflected
        // light goes through the eye's adjustments.
        vec3 light = ferridian_other_dimension(lightLevels);
        // The lava seas' glow stays out of the Nether's desaturation
        // (ferridian_through_medium), so it stays orange.
        vec3 glow = ferridian_nether_glow(worldPos, normal);
#if END_LIGHT != 0
        if (WorldParams.x > 0.5) {
            // The End: the shim casts shadows from a fixed light high in its
            // sky; vanilla's face shade (in the vertex colour) gives way to it.
            vec3 L = ShadowLightDirection.xyz;
            float nl = dot(normal, L);
            float lit = nl > 0.0 ? ferridian_shadow(worldPos, normal, ferridian_ign(gl_FragCoord.xy)) * nl : 0.0;
            tint /= ferridian_vanilla_shade(normal);
            light = light * mix(1.0, 0.75, END_LIGHT_STRENGTH) * mix(0.8, 1.0, normal.y * 0.5 + 0.5)
                + END_LIGHT_COLOR * END_LIGHT_STRENGTH * lit;
        }
#endif
        return ferridian_to_display(ferridian_tonemap(
            ferridian_through_medium(ferridian_to_linear(texel.rgb * tint) * light)
            + ferridian_to_linear(texel.rgb * tint) * glow
            + ferridian_to_linear(texel.rgb) * ferridian_emission(material, texel.rgb)
                * (material == MAT_LAVA ? ferridian_lava_flow(worldPos) : 1.0)));
    }
    float vanillaShade = ferridian_vanilla_shade(normal);
    vec3 albedo = ferridian_to_linear(texel.rgb * tint / vanillaShade);
    // Vanilla bakes its own ambient occlusion into the vertex colour along
    // with the face shade; what is left after dividing the shade out is the
    // tint times AO, which is what we want to keep.
    float ao = 1.0;
#if defined(FERRIDIAN_PBR) && PBR != 0 && PBR_NORMAL_AO != 0
    ao = pbrNormal.b;
#endif

    FerridianSurface surface = ferridian_surface_from_material(material);
    float subsurface = 0.0;
    float pbrEmission = 0.0;
#if defined(FERRIDIAN_PBR) && PBR != 0
    if (ferridian_has_specular_map(pbrSpecular)) {
        surface = ferridian_surface_from_labpbr(pbrSpecular, subsurface);
        pbrEmission = surface.emission;
    }
#endif

    bool foliage = material == MAT_LEAVES || material == MAT_PLANT || material == MAT_TALL_LOWER
        || material == MAT_TALL_UPPER || material == MAT_VINE || material == MAT_LILY;
    vec3 L = ShadowLightDirection.xyz;
    float nDotL = dot(normal, L);
    // The bumped normal decides how lit a texel is, but only the face's
    // own decides whether the sun reaches it at all (bumps can catch a
    // little light just past the face's terminator, not on its dark side).
    float lambert = max(dot(bumped, L), 0.0) * clamp(nDotL * 20.0 + 1.0, 0.0, 1.0);
    float diffuse = mix(lambert, 1.0, foliage ? FOLIAGE_SUBSURFACE : subsurface * FOLIAGE_SUBSURFACE);
    // No direct light in caves, regardless of what the shadow map thinks.
    float skyAccess = smoothstep(0.02, 0.35, lightLevels.y);
    vec3 shadow = vec3(1.0);
    if (diffuse > 0.0 && skyAccess > 0.0) {
        vec3 shadowNormal = foliage ? L : normal;
        float dither = ferridian_ign(gl_FragCoord.xy);
        shadow = mix(vec3(1.0), ferridian_shadow_colored(worldPos, shadowNormal, dither), SHADOW_STRENGTH);
    }
    vec3 shadowedLight = ferridian_light_color() * shadow * skyAccess;
    if (CameraPositionWrapped.w == 1.0 && CAUSTICS > 0.0) {
        shadowedLight *= mix(1.0, ferridian_caustics(worldPos), CAUSTICS);
    }
    vec3 direct = shadowedLight * diffuse;
    vec3 indirect = ferridian_indirect(lightLevels, bumped, ao);
    vec3 emission = albedo * max(ferridian_emission(material, texel.rgb), pbrEmission * 2.5 * EMISSIVE_STRENGTH);
    if (material == MAT_LAVA) emission *= ferridian_lava_flow(worldPos);
    // Rain: open-sky ground darkens and turns glossy (porous surfaces darken
    // more and shine less).
    float wet = ferridian_wetness() * smoothstep(0.85, 0.97, lightLevels.y) * smoothstep(0.6, 0.9, normal.y)
        * (foliage ? 0.3 : 1.0) * WETNESS;
    albedo *= mix(1.0, 1.0 - 0.4 * surface.porosity, wet);
    surface.smoothness = mix(surface.smoothness, max(surface.smoothness, 0.9 - 0.4 * surface.porosity), wet);
    surface.f0 = max(surface.f0, 0.02 * wet);
    // Puddles: standing water on open flat ground, rippled by the rain.
    vec3 specNormal = bumped;
    float puddle = foliage || material == MAT_LAVA ? 0.0 : ferridian_puddles(worldPos + CameraPositionWrapped.xyz, normal, lightLevels.y);
    if (puddle > 0.0) {
        albedo *= 1.0 - puddle * (0.5 * surface.porosity + 0.15);
        surface.smoothness = mix(surface.smoothness, 1.0, puddle * sqrt(1.0 - 0.75 * surface.porosity));
        surface.f0 = max(surface.f0, 0.02 * puddle);
        vec3 ripples = ferridian_rain_ripple_normal(worldPos + CameraPositionWrapped.xyz, 1.0);
        // Standing water fills the bumps in.
        specNormal = normalize(mix(mix(bumped, normal, puddle), ripples, puddle * SkyColorRain.a));
    }
    vec3 lit = albedo * (direct + indirect);
    lit = ferridian_apply_specular(lit, albedo, surface, specNormal, normalize(-worldPos), lightLevels, shadowedLight);
    lit += emission;
#ifdef FERRIDIAN
    if (material == MAT_SNOW && SNOW_SPARKLE > 0.0) {
        lit += ferridian_light_color() * shadow * skyAccess * ferridian_snow_glint(worldPos, normal);
    }
#endif
    return ferridian_to_display(ferridian_tonemap(ferridian_through_medium(lit)
        + ferridian_volumetric_light(worldPos, ferridian_ign(gl_FragCoord.xy))));
#else
    return texel.rgb * tint * vanillaLight.rgb;
#endif
}

#if defined(FERRIDIAN) && DEBUG_VIEW != 0
vec3 ferridian_debug_view(vec3 pos, vec3 normal, vec3 bumped, vec2 light, int mat, vec2 fragCoord) {
    #if DEBUG_VIEW == 1
    return vec3(ferridian_shadow(pos, normal, ferridian_ign(fragCoord)));
    #elif DEBUG_VIEW == 2
    vec2 inset = fragCoord / (ViewParams.y * 0.5);
    if (inset.x < 1.0 && inset.y < 1.0) {
        float d = texture(ShadowMap, inset).r;
        return vec3(fract(d * 64.0), d, d > 0.0 ? 1.0 : 0.0);
    }
    return vec3(ferridian_shadow(pos, normal, ferridian_ign(fragCoord)));
    #elif DEBUG_VIEW == 3
    return bumped * 0.5 + 0.5;
    #elif DEBUG_VIEW == 4
    return vec3(light, 0.0);
    #else
    return vec3(float(mat & 3) / 3.0, float((mat >> 2) & 3) / 3.0, float(mat > 0));
    #endif
}
#endif

void main() {
    #if defined(FERRIDIAN_PBR) && PBR != 0 && PBR_POM != 0 && !defined(OIT_ALPHA_ONLY)
    // Parallax: everything below samples the displaced UV, with the
    // undisplaced UV's derivatives (the displaced one jumps where the
    // march wraps around the sprite).
    vec2 pomUv = ferridian_parallax(texCoord0, worldPos, faceNormal(worldPos), normalize(-worldPos));
    vec2 uv = material == MAT_WATER ? texCoord0 : pomUv;
    vec2 du = dFdx(texCoord0);
    vec2 dv = dFdy(texCoord0);
    vec4 texel = sampleNearest(Sampler0, uv, 1.0f / TextureSize, du, dv, sqrt(du * du + dv * dv));
    #else
    vec2 uv = texCoord0;
    vec4 texel = UseRgss == 1 ? sampleRGSS(Sampler0, texCoord0, 1.0f / TextureSize) : sampleNearest(Sampler0, texCoord0, 1.0f / TextureSize);
    #endif
    vec4 color = vec4(texel.rgb, texel.a * vertexColor.a);
    // labPBR maps, sampled before any discard so their mip selection sees
    // the whole pixel quad.
    #if defined(FERRIDIAN_PBR) && PBR != 0 && !defined(OIT_ALPHA_ONLY)
    vec4 pbrNormal = textureGrad(FerridianNormals, uv, dFdx(texCoord0), dFdy(texCoord0));
    vec4 pbrSpecular = textureGrad(FerridianSpecular, uv, dFdx(texCoord0), dFdy(texCoord0));
    #else
    vec4 pbrNormal = vec4(0.5, 0.5, 1.0, 1.0);
    vec4 pbrSpecular = vec4(0.0);
    #endif
    #ifdef ALPHA_CUTOUT
    if (color.a < ALPHA_CUTOUT) {
        discard;
    }
    #endif

    #ifdef OIT_ALPHA_ONLY
    #ifdef FERRIDIAN_SCENE
    // Water composites what is behind it itself (see ferridian_water), so it
    // must occlude by the same amount in the transmittance stages.
    if (material == MAT_WATER) {
        color.a = ferridian_water_coverage(faceNormal(worldPos));
    }
    #endif
    executeAlphaOnlyPhase(gl_FragCoord.z, color.a);
    #else
    vec3 normal = faceNormal(worldPos);
    vec3 bumped = normal;
    #if defined(FERRIDIAN_PBR) && PBR != 0
    bumped = ferridian_labpbr_normal(pbrNormal, ferridian_tbn(normal, worldPos, texCoord0), normalize(-worldPos));
    #endif
    #ifdef FERRIDIAN
    if (material == MAT_WATER) {
        color = ferridian_water(worldPos, normal, texel, vertexColor, lightLevels, gl_FragCoord.xy);
    } else
    #endif
    {
        color.rgb = shade(texel, normal, bumped, pbrNormal, pbrSpecular);
    }
    #if defined(FERRIDIAN) && DEBUG_VIEW != 0
    color.rgb = ferridian_debug_view(worldPos, normal, bumped, lightLevels, material, gl_FragCoord.xy);
    #endif
    // The scene's fog colour is a whole sky evaluation: once per fragment for
    // both mixes, not once each, and not at all where neither takes any of it
    // (the section fully faded in, and short of where the fog starts).
    vec4 fog = FogColor;
    if (chunkVisibility < 1.0 || FERRIDIAN_FOG_VALUE(sphericalVertexDistance, cylindricalVertexDistance) * FogColor.a > 0.0) {
        fog = sceneFogColor();
    }
    color = mix(fog * vec4(1, 1, 1, color.a), color, chunkVisibility);
    fragColor = calculateFinalColor(color, fog);
    #endif
}

#endif
