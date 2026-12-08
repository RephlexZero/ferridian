#ifndef FERRIDIAN_LIGHTING_GLSL
#define FERRIDIAN_LIGHTING_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>

// All lighting is done in linear light and tonemapped back to display space
// in the same shader: the game's colour target is 8-bit, so nothing above
// 1.0 survives to the post chain.

vec3 ferridian_to_linear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 ferridian_to_display(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }

float ferridian_luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float ferridian_ign(vec2 fragCoord) {
    return fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
}

// TONEMAP 1: a filmic curve with its own dials, built in three steps.
//
// Contrast first, in log space around mid grey (0.18): stops below grey are
// scaled by TONEMAP_LOWER_CURVE and stops above it by TONEMAP_UPPER_CURVE,
// so each half of the range can be made punchier or flatter without moving
// grey itself.
//
// Then the shoulder: extended Reinhard, x (1 + x / W^2) / (1 + x), applied
// to luminance and carried to the colour as a ratio, so hues hold. W is the
// input that maps to white; TONEMAP_WHITE_CURVE pulls it in (8 at 1, 2 at
// 4), so a higher setting clips highlights harder.
//
// Last, highlights bleach: a colour pushed toward white by its own mapped
// brightness, as film's dyes saturate, by TONEMAP_WHITE_PATH (0 keeps hue
// to the top, which reads as neon).
//
// The input scale puts mid grey near where the ACES fit puts it, so
// switching curves changes contrast, not exposure.
vec3 ferridian_tonemap_filmic(vec3 x) {
    x = max(x * 1.5, vec3(1e-6));
    float grey = 0.18;
    vec3 stops = log2(x / grey);
    stops *= mix(vec3(TONEMAP_LOWER_CURVE), vec3(TONEMAP_UPPER_CURVE), step(0.0, stops));
    x = grey * exp2(stops);

    float white = 8.0 / TONEMAP_WHITE_CURVE;
    float lum = max(ferridian_luma(x), 1e-6);
    float mapped = lum * (1.0 + lum / (white * white)) / (1.0 + lum);
    vec3 color = x * (mapped / lum);

    float bleach = clamp(0.35 * TONEMAP_WHITE_PATH * smoothstep(0.55, 1.0, mapped), 0.0, 1.0);
    color = mix(color, vec3(mapped), bleach);
    // Anything still above 1 in one channel spills into the others rather
    // than clipping to a hue shift.
    float peak = max(color.r, max(color.g, color.b));
    if (peak > 1.0) {
        color = mix(color / peak, vec3(1.0), clamp(peak - 1.0, 0.0, 1.0));
    }
    return clamp(color, 0.0, 1.0);
}

// Vibrance: saturates the dull colours more than the vivid ones (1.0 is
// off, below 1 desaturates the dull ones first). The push away from luma
// shrinks as a colour's own saturation nears 1, so vivid colours do not
// clip.
vec3 ferridian_vibrance(vec3 color) {
    float mx = max(color.r, max(color.g, color.b));
    float mn = min(color.r, min(color.g, color.b));
    float saturation = (mx - mn) / max(mx, 1e-4);
    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    float push = (VIBRANCE - 1.0) * (1.0 - saturation);
    return max(mix(vec3(luma), color, 1.0 + push), 0.0);
}

// ACES fitted (Narkowicz) by default. The fit expects its input pre-scaled
// by 0.6; EXPOSURE is on top of that, so 1.0 is "as authored".
vec3 ferridian_tonemap(vec3 x) {
    x *= EXPOSURE * 0.6;
#if TONEMAP == 1
    vec3 mapped = ferridian_tonemap_filmic(x);
#elif TONEMAP == 2
    vec3 mapped = x / (1.0 + x); // Reinhard: flat and gentle, no toe
#else
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    vec3 mapped = clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
#endif
    if (VIBRANCE != 1.0) {
        mapped = clamp(ferridian_vibrance(mapped), 0.0, 1.0);
    }
    // Restore some saturation the curve takes out of bright foliage and sky.
    float l = ferridian_luma(mapped);
    return clamp(mix(vec3(l), mapped, SATURATION), 0.0, 1.0);
}

#ifdef FERRIDIAN
float ferridian_day_factor() {
    return smoothstep(-0.12, 0.18, SunDirection.y);
}

// Direct light colour from whichever body casts shadows.
vec3 ferridian_light_color() {
    float rain = SkyColorRain.a;
    if (ShadowLightDirection.w > 0.5) {
        float h = SunDirection.y;
        float horizon = 1.0 - smoothstep(0.0, 0.4, h);
        vec3 noon = vec3(1.0, 0.94, 0.86) * SUN_BRIGHTNESS;
        vec3 golden = vec3(1.0, 0.52, 0.22) * SUN_BRIGHTNESS * 0.75;
        vec3 sun = mix(noon, golden, horizon * horizon);
        sun *= smoothstep(-0.04, 0.10, h);
        return sun * (1.0 - 0.85 * rain);
    }
    vec3 moon = vec3(0.55, 0.68, 1.0) * MOON_BRIGHTNESS;
    float phase = 1.0 - abs(TimeParams.z - 4.0) / 4.0; // full moon = phase 0
    moon *= mix(1.0, 0.35, phase);
    return moon * smoothstep(-0.04, 0.10, MoonDirection.y) * (1.0 - 0.8 * rain);
}

// Hemispherical sky light at an open-sky surface facing `normal`.
vec3 ferridian_sky_ambient(vec3 normal) {
    float rain = SkyColorRain.a;
    float day = ferridian_day_factor();
    vec3 sky = ferridian_to_linear(SkyColorRain.rgb);
    // Mostly neutral: the raw sky colour is saturated blue, and lighting the
    // world with it turns every shadow cyan.
    vec3 dayAmbient = (mix(vec3(ferridian_luma(sky)), sky, 0.4) * 0.8 + vec3(0.03, 0.035, 0.045)) * SKY_BRIGHTNESS;
    vec3 nightAmbient = vec3(0.022, 0.03, 0.055) * NIGHT_BRIGHTNESS;
    vec3 ambient = mix(nightAmbient, dayAmbient, day);
    // Golden hour: the sky light warms with the sun.
    float horizon = (1.0 - smoothstep(0.0, 0.35, SunDirection.y)) * day;
    ambient = mix(ambient, ambient * vec3(1.25, 0.9, 0.75), horizon * 0.6);
    ambient *= mix(1.0, 0.65, rain) * (1.0 - WorldParams.y * 0.15);
    // Lightning: a cold flash over everything open to the sky.
    ambient += LIGHTNING_COLOR * (LIGHTNING_FLASH * WeatherParams.x);
    // Up-facing surfaces see more sky than walls, walls more than floors.
    float up = normal.y * 0.5 + 0.5;
    return ambient * mix(0.55, 1.0, up);
}

// The colour of block light here: BLOCKLIGHT_COLOR, unless a shader that
// knows its position sets it from the emitters around it
// (ferridian_set_block_light_color).
vec3 ferridian_block_light_color = BLOCKLIGHT_COLOR;

vec3 ferridian_block_light(float blockLight) {
    float b = blockLight;
    float falloff = b * b * b * 2.2 + b * b * 0.35;
    return ferridian_block_light_color * falloff * BLOCKLIGHT_BRIGHTNESS;
}

#ifdef FERRIDIAN_LIGHTS
// Coloured block light: the hue of the emitters the shim found around the
// camera (FerridianLights), each weighted the way the game's light falls
// off, one level a block, and by whether this surface faces it. The game's
// lightmap still decides how bright; this only decides the colour, so walls
// still stop it. Light the list does not cover keeps BLOCKLIGHT_COLOR.
// `pos` camera-relative, `normal` the face's.
void ferridian_set_block_light_color(vec3 pos, vec3 normal, float blockLight) {
#if COLORED_LIGHTS != 0
    if (blockLight <= 0.0) {
        return;
    }
    vec3 here = CameraPositionWrapped.xyz + pos;
    // The game lights a block with the brightest emitter that reaches it,
    // so blend by a soft maximum of each emitter's level here: the
    // strongest dominates, near-equal ones mix.
    vec3 sum = vec3(0.0);
    float total = 0.0;
    float strongest = 0.0;
    for (int i = 0; i < 64; i++) {
        vec4 color = texelFetch(FerridianLights, ivec2(i, 2), 0);
        if (color.a < 0.5) {
            break;
        }
        vec4 a = texelFetch(FerridianLights, ivec2(i, 0), 0) * 255.0;
        vec4 b = texelFetch(FerridianLights, ivec2(i, 1), 0) * 255.0;
        vec3 at = vec3(a.x + a.y * 256.0, b.x + b.y * 256.0, a.z + a.w * 256.0) / 16.0;
        vec3 d = at - here;
        d -= 4096.0 * round(d / 4096.0);
        // Manhattan distance, as the game's light spreads, from the face of
        // the emitter's block rather than its centre.
        float steps = max(abs(d.x) + abs(d.y) + abs(d.z) - 0.5, 0.0);
        float level = b.z / 17.0 - steps;
        if (level <= 0.0) {
            continue;
        }
        // Light from behind the surface reached it around a corner: a level less.
        level -= 1.0 - clamp(dot(normal, d) / max(length(d), 1e-3) * 2.0 + 1.0, 0.0, 1.0);
        float w = exp2(level * 1.5);
        sum += color.rgb * w;
        total += w;
        strongest = max(strongest, level);
    }
    // What the player holds is a light at the camera.
    float held = max(HeldLight.x, HeldLight.y) * 15.0 - (abs(pos.x) + abs(pos.y) + abs(pos.z));
    if (HELD_LIGHT != 0 && held > 0.0) {
        float w = exp2(held * 1.5);
        // A soul torch in hand lights cyan: the shim packs the held light's
        // colour 5-6-5 into HeldLight.w (0, a torch's warm default).
        vec3 heldColor = BLOCKLIGHT_COLOR;
        if (HeldLight.w > 0.5) {
            float c = HeldLight.w;
            heldColor = vec3(floor(c / 2048.0) / 31.0, mod(floor(c / 32.0), 64.0) / 63.0, mod(c, 32.0) / 31.0);
        }
        sum += heldColor * w;
        total += w;
        strongest = max(strongest, held);
    }
    if (total <= 0.0) {
        return;
    }
    vec3 tint = sum / total;
    // Keep the warm default's brightness: colour moves, light level doesn't.
    tint *= clamp(ferridian_luma(BLOCKLIGHT_COLOR) / max(ferridian_luma(tint), 1e-3), 0.5, 1.8);
    // Lit mostly by emitters the list doesn't hold (too far, or too many): stay warm.
    float covered = smoothstep(-3.0, -0.5, strongest - blockLight * 15.0);
    ferridian_block_light_color = mix(BLOCKLIGHT_COLOR, mix(BLOCKLIGHT_COLOR, tint, COLORED_LIGHTS_STRENGTH), covered);
#endif
}
#else
void ferridian_set_block_light_color(vec3 pos, vec3 normal, float blockLight) {}
#endif

// Handheld light: what the player holds lights the world around the
// camera like a placed block would, falling off one level per block.
vec2 ferridian_with_held_light(vec2 lightmap, vec3 pos) {
#if HELD_LIGHT == 0
    return lightmap;
#endif
    float level = max(HeldLight.x, HeldLight.y) * 15.0 - length(pos) * HELD_LIGHT_FALLOFF;
    return vec2(max(lightmap.x, clamp(level / 15.0, 0.0, 1.0)), lightmap.y);
}

// Everything that is not direct light: sky, torches, a floor so caves are
// dark rather than black, and night vision.
vec3 ferridian_indirect(vec2 lightmap, vec3 normal, float ao) {
    float sky = lightmap.y;
    vec3 ambient = ferridian_sky_ambient(normal) * (sky * sky);
    vec3 block = ferridian_block_light(lightmap.x);
    vec3 floorLight = vec3(0.010, 0.011, 0.014) * MIN_LIGHT;
    vec3 nv = vec3(WorldParams.z * 0.35);
    return (ambient + floorLight + nv) * ao + block * mix(1.0, ao, 0.6);
}

// What the camera sees through: underwater, everything has lost some red
// and green on the way to the eye (distance fog does the rest).
//
// And in dim light the eye's rods take over: colour drains toward a cool
// grey (the Purkinje shift). Torch-lit and daylit surfaces are bright
// enough to keep theirs.
vec3 ferridian_through_medium(vec3 lit) {
    if (WorldParams.x < -0.5) {
        // The nether's red-on-red saturates under the tonemap's curve.
        lit = mix(vec3(ferridian_luma(lit)), lit, NETHER_SATURATION);
    } else if (WorldParams.x == 0.0) {
        float dim = 1.0 - smoothstep(0.004, 0.08, ferridian_luma(lit));
        float amount = dim * NIGHT_DESATURATION * (1.0 - ferridian_day_factor());
        lit = mix(lit, vec3(ferridian_luma(lit)) * vec3(0.78, 0.9, 1.25), amount);
    }
    return CameraPositionWrapped.w == 1.0 ? lit * UNDERWATER_TINT : lit;
}

// Dimensions without a sun: a flat, tinted ambient (vanilla's own face
// shade, still in the vertex colour, is the only directional term) plus the
// same block light as the overworld, so torches and lava look alike
// everywhere.
vec3 ferridian_other_dimension(vec2 lightmap) {
    vec3 ambient = WorldParams.x < -0.5 ? NETHER_AMBIENT : END_AMBIENT;
    if (WorldParams.x < -0.5) {
        // Each Nether biome's air has its own colour (the game's fog colour:
        // red wastes, teal warped forest, blue soul sand valley); light the
        // world in that hue at the ambient's brightness. (BSL has the same
        // idea, from a table of colours per biome; this takes the game's.)
        vec3 fog = ferridian_to_linear(FogColorEnd.rgb);
        vec3 hue = normalize(fog + 1e-4) * 1.732;
        ambient = mix(ambient, hue * ferridian_luma(ambient), NETHER_BIOME_TINT);
    }
    vec3 nv = vec3(WorldParams.z * 0.35);
    return ambient + nv + ferridian_block_light(lightmap.x);
}

// How much of the Nether's lava-sea glow reaches camera-relative `pos`:
// 1 at the sea's surface, falling off with height above it. The seas lie at
// one level across the whole dimension, so height alone is a fair guess at
// how close one is.
float ferridian_nether_glow_amount(vec3 pos) {
    float height = CameraPositionWrapped.y + pos.y - NETHER_LAVA_LEVEL;
    return exp2(-max(height, 0.0) / 9.0) * NETHER_LAVA_GLOW;
}

// That glow as light on a surface facing `normal`: strongest on what faces
// down toward the sea (overhangs and the undersides of ledges), weakest on
// what faces up away from it.
vec3 ferridian_nether_glow(vec3 pos, vec3 normal) {
    if (WorldParams.x > -0.5) {
        return vec3(0.0);
    }
    return NETHER_GLOW_COLOR * ferridian_nether_glow_amount(pos) * mix(0.12, 0.5, normal.y * -0.5 + 0.5);
}
#endif

// Undo vanilla's per-face "shade" (up 1.0, down 0.5, N/S 0.8, E/W 0.6) so the
// sun's N.L is the only directional term. Only for axis-aligned faces.
float ferridian_vanilla_shade(vec3 n) {
    vec3 a = abs(n);
    if (a.y > 0.95) return n.y > 0.0 ? 1.0 : 0.5;
    if (a.z > 0.95) return 0.8;
    if (a.x > 0.95) return 0.6;
    return 1.0;
}

#endif
