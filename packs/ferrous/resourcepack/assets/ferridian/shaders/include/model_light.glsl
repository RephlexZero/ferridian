#ifndef FERRIDIAN_MODEL_LIGHT_GLSL
#define FERRIDIAN_MODEL_LIGHT_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:shadow.glsl>
#include <ferridian:volumetric.glsl>

#ifdef FERRIDIAN
// Terrain's light model for models drawn outside the chunk mesh: entities,
// items (in hand, dropped, in frames) and moving blocks. Faces get their
// normal from screen derivatives, since the Normal attribute's space differs
// between world, hand and GUI, and some pipelines have none.
vec3 ferridian_model_light(vec3 albedoDisplay, vec3 worldPos, vec2 lightLevels) {
    lightLevels = ferridian_with_held_light(lightLevels, worldPos);
    vec3 n = cross(dFdx(worldPos), dFdy(worldPos));
    float len2 = dot(n, n);
    n = len2 > 1e-20 ? n * inversesqrt(len2) : vec3(0.0, 1.0, 0.0);
    n = dot(n, -worldPos) < 0.0 ? -n : n;
    // Coloured block light, in the world only: a GUI item's position is on
    // the screen, not near any emitter. (ProjMat: the including shader
    // brings in minecraft:projection.glsl.)
    if (ProjMat[2][3] != 0.0) {
        ferridian_set_block_light_color(worldPos, n, lightLevels.x);
    }
    if (WorldParams.x != 0.0) {
        // No sun: a soft top-down term stands in for the face shade terrain
        // has baked into its vertex colour.
        float shade = 0.7 + 0.3 * (n.y * 0.5 + 0.5);
        return ferridian_to_display(ferridian_tonemap(ferridian_through_medium(ferridian_to_linear(albedoDisplay) * shade * ferridian_other_dimension(lightLevels))));
    }
    vec3 albedo = ferridian_to_linear(albedoDisplay);
    // Out in the rain, mobs, block entities and dropped items are damp and
    // a little darker, as the ground around them is (terrain_fragment.glsl).
    albedo *= 1.0 - 0.2 * WETNESS * WeatherParams.z * smoothstep(0.85, 0.97, lightLevels.y);
    vec3 L = ShadowLightDirection.xyz;
    float nDotL = max(dot(n, L), 0.0);
    float skyAccess = smoothstep(0.02, 0.35, lightLevels.y);
    vec3 shadow = vec3(1.0);
    if (nDotL > 0.0 && skyAccess > 0.0) {
        float dither = ferridian_ign(gl_FragCoord.xy);
        shadow = mix(vec3(1.0), ferridian_shadow_colored(worldPos, n, dither),
            SHADOW_STRENGTH);
    }
    vec3 direct = ferridian_light_color() * nDotL * shadow * skyAccess;
    vec3 lit = albedo * (direct + ferridian_indirect(lightLevels, n, 1.0));
    return ferridian_to_display(ferridian_tonemap(ferridian_through_medium(lit)
        + ferridian_volumetric_light(worldPos, ferridian_ign(gl_FragCoord.xy))));
}
#endif

#endif
