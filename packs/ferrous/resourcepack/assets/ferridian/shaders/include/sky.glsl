#ifndef FERRIDIAN_SKY_GLSL
#define FERRIDIAN_SKY_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:end_sky.glsl>

#ifdef FERRIDIAN
// Sky radiance (linear) seen along world direction `dir`. Built from the
// game's own sky, fog and sunrise colours so biomes, weather and other mods'
// sky tweaks still come through, then reshaped into a gradient with a sun
// glow and a sunset band. Terrain fog uses the same function, so distant
// land fades into exactly the sky behind it.
vec3 ferridian_sky(vec3 dir) {
    float rain = SkyColorRain.a;
    float day = ferridian_day_factor();
    vec3 zenith = ferridian_to_linear(SkyColorRain.rgb);
    // Deepen the zenith: vanilla's sky colour is a flat mid blue.
    zenith = max(mix(vec3(ferridian_luma(zenith)), zenith, 1.9), vec3(0.0)) * 0.68;
    vec3 fog = ferridian_to_linear(FogColorEnd.rgb);
    // The horizon is paler and brighter than the zenith on a clear day.
    vec3 horizon = mix(fog, vec3(ferridian_luma(fog)), 0.1);

    float y = dir.y;
    float up = clamp(y, 0.0, 1.0);
    vec3 sky = mix(horizon, zenith, pow(up, 0.6));
    // Below the horizon: the haze darkens a little toward the ground.
    sky *= mix(1.0, 0.55, smoothstep(0.0, -0.4, y));

    float sunDot = dot(dir, SunDirection.xyz);
    // Sunrise/sunset: a warm band hugging the horizon, strongest toward the sun.
    vec3 glow = ferridian_to_linear(SunriseColor.rgb);
    float band = exp(-abs(y - 0.02) * 7.0);
    float toward = pow(sunDot * 0.5 + 0.5, 3.0);
    sky = mix(sky, glow * 1.4, clamp(SunriseColor.a * band * (0.25 + 0.75 * toward), 0.0, 1.0) * (1.0 - rain * 0.7));

    // Forward scattering around the sun.
    float mie = pow(max(sunDot, 0.0), 10.0) * 0.25 + pow(max(sunDot, 0.0), 80.0) * 0.6;
    sky += ferridian_light_color() / SUN_BRIGHTNESS * mie * day * (1.0 - rain);

    // Night: keep a faint blue so the horizon reads against the land.
    vec3 night = vec3(0.004, 0.006, 0.014) * NIGHT_BRIGHTNESS * mix(0.6, 1.0, up);
    sky = max(sky, night);

    // Overcast: flatten toward grey.
    sky = mix(sky, vec3(ferridian_luma(sky)) * 0.9, rain * 0.6);
    // Lightning lights the whole sky (and through it, the clouds' undersides).
    sky += LIGHTNING_COLOR * (LIGHTNING_FLASH * 0.3 * WeatherParams.x) * mix(0.5, 1.0, up);
    return sky * SKY_EXPOSURE;
}

vec3 ferridian_sky_display(vec3 dir) {
    return ferridian_to_display(ferridian_tonemap(ferridian_sky(dir)));
}

// Render-distance fog toward the sky, but only for plain air: underwater,
// lava, powder snow and blindness keep the game's own fog colour.
vec4 ferridian_fog_color(vec3 pos, vec4 vanillaFog) {
    if (CameraPositionWrapped.w == 1.0 && WorldParams.w <= 0.0) {
        // Underwater: vanilla's fog is a saturated electric blue. Keep its
        // brightness (it follows daylight and biome) but pull the hue toward
        // a deep teal, the colour of light that has lost its red to water.
        float brightness = clamp(ferridian_luma(vanillaFog.rgb) * 2.6, 0.04, 1.0);
        return vec4(UNDERWATER_FOG_COLOR * brightness, vanillaFog.a);
    }
#if END_SKY != 0
    if (WorldParams.x > 0.5 && CameraPositionWrapped.w == 0.0 && WorldParams.w <= 0.0) {
        // The End: far islands fade into the void behind them.
        return vec4(ferridian_to_display(ferridian_tonemap(ferridian_end_sky(normalize(pos)))), vanillaFog.a);
    }
#endif
    if (WorldParams.x < -0.5 && CameraPositionWrapped.w == 0.0 && WorldParams.w <= 0.0) {
        // The Nether: the air over the lava seas glows. Faded out toward the
        // render distance, where the fog meets the game's plain clear colour.
        float edge = 1.0 - smoothstep(0.45, 0.95, length(pos) / max(FogColorEnd.a, 1.0));
        vec3 fog = ferridian_to_linear(vanillaFog.rgb)
            + NETHER_GLOW_COLOR * 0.05 * ferridian_nether_glow_amount(pos) * edge;
        return vec4(ferridian_to_display(fog), vanillaFog.a);
    }
    if (CameraPositionWrapped.w != 0.0 || WorldParams.x != 0.0 || WorldParams.w > 0.0) {
        return vanillaFog;
    }
    vec3 fog = ferridian_sky_display(normalize(pos));
#if CAVE_FOG != 0
    // Underground (the camera out of the sky's light), distance fades into
    // the dark of the cave rather than the sky's blue.
    float open = smoothstep(0.15, 0.7, HeldLight.z);
    fog = mix(ferridian_to_display(CAVE_FOG_COLOR * mix(1.0, 3.0, WorldParams.z)), fog, open);
#endif
    return vec4(fog, vanillaFog.a);
}
#endif

#endif
