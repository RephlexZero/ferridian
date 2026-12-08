#ifndef FERRIDIAN_CLOUDS_GLSL
#define FERRIDIAN_CLOUDS_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:sky.glsl>

#ifdef FERRIDIAN
// Volumetric clouds, raymarched in the sky shader in place of the game's
// flat blocks. Their shapes come from the game's own cloud map
// (FerridianClouds, placed by CloudParams), so they sit where the game's
// clouds would, drift with them, and line up with the cloud shadows on the
// ground. 3D noise erodes the map's 12-block cells into rounded heaps.
// Lighting is single scattering toward the sun plus the usual
// multiple-scattering octaves (Wrenninge, "Oz: the great and volumetric";
// Hillaire, "Physically based sky, atmosphere and cloud rendering in
// Frostbite"), with sky light from above.

float ferridian_cloud_hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float ferridian_cloud_noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(ferridian_cloud_hash(i + vec3(0, 0, 0)), ferridian_cloud_hash(i + vec3(1, 0, 0)), f.x),
                   mix(ferridian_cloud_hash(i + vec3(0, 1, 0)), ferridian_cloud_hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(ferridian_cloud_hash(i + vec3(0, 0, 1)), ferridian_cloud_hash(i + vec3(1, 0, 1)), f.x),
                   mix(ferridian_cloud_hash(i + vec3(0, 1, 1)), ferridian_cloud_hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

// The layer in camera-relative heights: from a little under the game's
// layer to CLOUD_THICKNESS above it.
vec2 ferridian_cloud_layer() {
    float bottom = CloudParams.z - 6.0;
    return vec2(bottom, bottom + CLOUD_THICKNESS);
}

// Coverage of the cloud map around camera-relative `xz`, 0..1, smoothed
// over a few cells so the game's square cells become soft blobs.
float ferridian_cloud_coverage(vec2 xz) {
    vec2 size = vec2(textureSize(FerridianClouds, 0)) * 12.0;
    vec2 uv = (CloudParams.xy + xz) / size;
    vec2 texel = 1.0 / vec2(textureSize(FerridianClouds, 0));
    float c = texture(FerridianClouds, uv).a * 0.4;
    c += texture(FerridianClouds, uv + vec2(0.6, 0.2) * texel).a * 0.15;
    c += texture(FerridianClouds, uv + vec2(-0.2, 0.6) * texel).a * 0.15;
    c += texture(FerridianClouds, uv + vec2(-0.6, -0.2) * texel).a * 0.15;
    c += texture(FerridianClouds, uv + vec2(0.2, -0.6) * texel).a * 0.15;
    return c;
}

// Extinction (per block) at camera-relative `p`. `detail` turns the
// erosion noise's finer octaves on (the view ray) or off (the light ray).
float ferridian_cloud_density(vec3 p, vec2 layer, bool detail) {
    float h = (p.y - layer.x) / (layer.y - layer.x);
    if (h <= 0.0 || h >= 1.0) {
        return 0.0;
    }
    float cover = ferridian_cloud_coverage(p.xz);
    if (cover < 0.05) {
        return 0.0;
    }
    // Rain fills the gaps in; a thunderstorm piles them higher still.
    cover = mix(cover, 1.0, SkyColorRain.a * 0.6 + WorldParams.y * 0.3);
    // Denser cells pile higher: flat bases, rounded tops.
    float top = mix(0.25, 1.0, cover);
    float profile = smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(top * 0.45, top, h));
    float shape = cover * profile;
    // World-anchored noise drifting with the map.
    vec3 q = vec3(p.x + CloudParams.x, p.y, p.z + CloudParams.y) * 0.04;
    float n = ferridian_cloud_noise(q) * 0.55;
    if (detail) {
        // The finer octaves add at most 0.45: skip them where even that
        // would leave the point eroded away.
        if (shape <= (0.55 - n) * 0.62) {
            return 0.0;
        }
        n += ferridian_cloud_noise(q * 2.9 + 3.1) * 0.3 + ferridian_cloud_noise(q * 7.3 + 1.7) * 0.15;
    } else {
        n += 0.22;
    }
    // A steep ramp past the eroded edge: crisp outlines, solid cores.
    float d = (shape - (1.0 - n) * 0.62) * 3.0;
    return clamp(d, 0.0, 1.0) * CLOUD_DENSITY;
}

float ferridian_cloud_hg(float c, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// The clouds along world direction `dir` from the camera: rgb is the
// light they send toward the eye (linear, already faded into `sky` with
// distance), a the share of what is behind them they let through.
// `dither` in [0, 1) staggers the samples per pixel.
vec4 ferridian_clouds(vec3 dir, vec3 sky, float dither) {
#if VOLUMETRIC_CLOUDS == 0
    return vec4(0.0, 0.0, 0.0, 1.0);
#else
    if (CloudParams.w <= 0.0 || WorldParams.x != 0.0) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    vec2 layer = ferridian_cloud_layer();
    // Where the ray is inside the slab.
    float t0, t1;
    if (abs(dir.y) < 1e-4) {
        if (layer.x > 0.0 || layer.y < 0.0) {
            return vec4(0.0, 0.0, 0.0, 1.0);
        }
        t0 = 0.0;
        t1 = CLOUD_DISTANCE;
    } else {
        float a = layer.x / dir.y;
        float b = layer.y / dir.y;
        t0 = max(min(a, b), 0.0);
        t1 = max(a, b);
    }
    t1 = min(t1, CLOUD_DISTANCE);
    if (t1 <= t0) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    // About a sample every 2.5 blocks of the ray's path through the layer,
    // up to CLOUD_STEPS: looking up, the path is short.
    int steps = clamp(int(ceil((t1 - t0) / 2.5)), 8, CLOUD_STEPS);
    float dt = (t1 - t0) / float(steps);
    vec3 L = ShadowLightDirection.xyz;
    float c = dot(dir, L);
    // Forward and back lobes; the octaves below flatten it as light scatters
    // more times.
    float phase = mix(ferridian_cloud_hg(c, 0.75), ferridian_cloud_hg(c, -0.3), 0.45);
    float day = ferridian_day_factor();
    vec3 sun = ferridian_light_color() * CLOUD_SUN;
    // Sky light from the sky itself: the zenith on their tops, the horizon
    // on their sides and undersides, warmest toward the sun, so at dusk,
    // with the sun gone, they still take the sunset's colour from below.
    vec3 sunFlat = normalize(vec3(SunDirection.x, 0.0, SunDirection.z) + vec3(0.0, 0.0, 1e-4));
    vec3 horizonSun = ferridian_sky(normalize(sunFlat + vec3(0.0, 0.06, 0.0)));
    vec3 horizonAway = ferridian_sky(normalize(-sunFlat + vec3(0.0, 0.06, 0.0)));
    float toward = dot(normalize(vec3(dir.x, 0.0, dir.z) + vec3(0.0, 0.0, 1e-4)), sunFlat) * 0.5 + 0.5;
    vec3 ambientTop = ferridian_sky(vec3(0.0, 1.0, 0.0)) * CLOUD_AMBIENT * 1.4;
    vec3 ambientBottom = mix(horizonAway, horizonSun, toward * toward) * CLOUD_AMBIENT * 0.55;
    // Low sun: the sun's colour takes over, so evening clouds glow.
    float low = (1.0 - smoothstep(0.05, 0.35, SunDirection.y)) * day;
    sun *= 1.0 + low * 0.6;
    ambientTop *= 1.0 - low * 0.35;
    ambientBottom *= 1.0 - low * 0.2;
    // Thunderstorms: deep, dark clouds that let little through.
    float storm = WorldParams.y;
    sun *= 1.0 - storm * 0.5;
    ambientTop *= 1.0 - storm * 0.4;
    ambientBottom *= 1.0 - storm * 0.5;
    // Lightning lights the storm from inside, undersides and all.
    vec3 flash = LIGHTNING_COLOR * (LIGHTNING_FLASH * WeatherParams.x);
    ambientTop += flash * 0.9;
    ambientBottom += flash * 0.9;

    vec3 scattered = vec3(0.0);
    float transmittance = 1.0;
    float weightedT = 0.0;
    float weight = 0.0;
    for (int i = 0; i < steps; i++) {
        float t = t0 + (float(i) + dither) * dt;
        vec3 p = dir * t;
        float sigma = ferridian_cloud_density(p, layer, true);
        if (sigma <= 0.0) {
            continue;
        }
        // Optical depth toward the light, in four steps growing outward.
        float od = 0.0;
        float lt = 0.0;
        for (int j = 0; j < 4; j++) {
            float ls = 3.0 * pow(2.0, float(j));
            lt += ls;
            od += ferridian_cloud_density(p + L * (lt - ls * 0.5), layer, false) * ls;
        }
        // Multiple scattering, as octaves of shrinking extinction and phase
        // contrast.
        vec3 direct = vec3(0.0);
        float a = 1.0, b = 1.0, cc = 1.0;
        for (int k = 0; k < 3; k++) {
            float ph = mix(1.0 / 12.566371, phase, cc);
            direct += a * ph * exp(-b * od);
            a *= 0.6; b *= 0.35; cc *= 0.5;
        }
        // Sky light: brighter toward the top, where it gets in more easily.
        float h = (p.y - layer.x) / (layer.y - layer.x);
        vec3 ambient = mix(ambientBottom, ambientTop, sqrt(h)) * mix(0.6, 1.0, exp(-sigma * 4.0));
        // Light scattered toward the eye per unit extinction (albedo 1), so
        // a step adds it times the share of light the step stops.
        vec3 inScatter = sun * direct * 12.566371 * 0.5 + ambient * 0.5;
        float stepT = exp(-sigma * dt);
        scattered += transmittance * inScatter * (1.0 - stepT);
        weightedT += t * transmittance * (1.0 - stepT);
        weight += transmittance * (1.0 - stepT);
        transmittance *= stepT;
        if (transmittance < 0.01) {
            break;
        }
    }
    if (weight <= 0.0) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    // At night they read as shapes against the stars, not glow.
    scattered *= mix(0.35, 1.0, day);
    // Aerial perspective: far clouds fade into the sky behind them.
    float dist = weightedT / weight;
    float fade = smoothstep(CLOUD_DISTANCE * 0.25, CLOUD_DISTANCE, dist);
    // Fading toward `sky * (1 - T)` keeps sky * T + scattered at the sky.
    scattered = mix(scattered, sky * (1.0 - transmittance), fade);
    return vec4(scattered, transmittance);
#endif
}

// How opaque the clouds are, as one look, where a ray crosses camera-relative
// `p` in the layer's lower third: the march's shapes, near enough, for
// reflections and the shadows the clouds cast.
float ferridian_cloud_alpha(vec3 p) {
    float cover = mix(ferridian_cloud_coverage(p.xz), 1.0, SkyColorRain.a * 0.6 + WorldParams.y * 0.3);
    vec3 q = vec3(p.x + CloudParams.x, p.y, p.z + CloudParams.y) * 0.04;
    float n = ferridian_cloud_noise(q) * 0.6 + 0.25;
    return smoothstep(0.05, 0.3, cover * 0.75 - (1.0 - n) * 0.62 + 0.25) * smoothstep(0.1, 0.5, cover);
}

// `sky` seen along `dir` with the clouds in front, at the cost of one look
// at the cloud map where the ray crosses the layer's lower third: for
// reflections, where a full march would be wasted on a rippled surface.
vec3 ferridian_clouds_cheap(vec3 dir, vec3 sky) {
#if VOLUMETRIC_CLOUDS == 0
    return sky;
#else
    if (CloudParams.w <= 0.0 || WorldParams.x != 0.0) {
        return sky;
    }
    vec2 layer = ferridian_cloud_layer();
    float mid = mix(layer.x, layer.y, 0.3);
    if (dir.y * mid <= 0.0) {
        return sky;
    }
    float t = mid / dir.y;
    if (t > CLOUD_DISTANCE) {
        return sky;
    }
    float alpha = ferridian_cloud_alpha(dir * t);
    float day = ferridian_day_factor();
    vec3 lit = (ferridian_light_color() * CLOUD_SUN * 0.9 + ferridian_sky_ambient(vec3(0.0, -1.0, 0.0)) * CLOUD_AMBIENT * 0.5)
        * mix(0.5, 1.0, day);
    // Rain and thunder clouds are dark underneath, as the marched ones are.
    lit *= mix(1.0, 0.45, SkyColorRain.a) * (1.0 - WorldParams.y * 0.5);
    float fade = smoothstep(CLOUD_DISTANCE * 0.25, CLOUD_DISTANCE, t);
    return mix(sky, lit, alpha * (1.0 - fade));
#endif
}
#endif

#endif
