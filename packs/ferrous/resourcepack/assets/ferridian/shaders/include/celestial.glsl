#ifndef FERRIDIAN_CELESTIAL_GLSL
#define FERRIDIAN_CELESTIAL_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:noise.glsl>

// What sits in the sky rather than being the sky: sun and moon discs,
// stars, the aurora, and the End's sky. All return linear radiance to add
// to `ferridian_sky` before tonemapping; only the sky shader draws them
// (reflections and fog see the plain sky).

#ifdef FERRIDIAN
// Angle in radians between two unit vectors, from their cosine: exact
// enough for the few degrees a disc and its glow span, and free of acos's
// precision loss near 1.
float ferridian_small_angle(float cosine) {
    return sqrt(max(2.0 * (1.0 - cosine), 0.0));
}

// Coverage of a disc of angular radius `radius` at angle `theta` from its
// centre, its edge antialiased over about a pixel.
float ferridian_disc(float theta, float radius) {
    float pixel = max(fwidth(theta), 1e-5);
    return 1.0 - smoothstep(radius - pixel, radius + pixel, theta);
}

// How much of a body at view height `y` clears the horizon: it sets behind
// the horizon line, and the thick air just above it dims it on the way.
float ferridian_horizon_fade(float y, float radius) {
    return smoothstep(-radius, radius, y) * mix(0.35, 1.0, smoothstep(0.0, 0.12, y));
}

// Round sun and moon, each with a glow, the moon lit by its phase. The sun
// is darker toward its rim (limb darkening, the standard linear law with
// u = 0.6); its glow is the aureole the air scatters around it, falling
// off exponentially with angle.
vec3 ferridian_sun_moon(vec3 dir) {
    vec3 result = vec3(0.0);
#if SUN_MOON != 0
    float rainVisibility = 1.0 - sqrt(SkyColorRain.a);
    if (dir.y < -0.1 || rainVisibility <= 0.0) {
        return result;
    }

    float VoS = dot(dir, SunDirection.xyz);
    if (VoS > 0.9) {
        float radius = 0.06 * SUN_MOON_SIZE;
        float theta = ferridian_small_angle(VoS);
        float r = min(theta / radius, 1.0);
        float limb = 1.0 - 0.6 * (1.0 - sqrt(1.0 - r * r));
        float disc = ferridian_disc(theta, radius) * limb;
        float glare = 0.05 * exp(-theta / 0.03);
        float h = SunDirection.y;
        float low = 1.0 - smoothstep(0.0, 0.4, h);
        vec3 color = mix(vec3(1.0, 0.94, 0.86), vec3(1.0, 0.52, 0.22), low * low) * SUN_BRIGHTNESS;
        result += (disc * ferridian_horizon_fade(dir.y, radius) + glare * ferridian_horizon_fade(dir.y, 0.1))
            * color * 4.0 * SUN_INTENSITY;
    }

    vec3 M = MoonDirection.xyz;
    float VoM = dot(dir, M);
    if (VoM > 0.9) {
        float radius = 0.045 * SUN_MOON_SIZE;
        float theta = ferridian_small_angle(VoM);
        float disc = ferridian_disc(theta, radius);
        float glare = 0.012 * exp(-theta / 0.025);
        // Moon-local frame: x along the path (toward the sun), y across it,
        // z toward the viewer.
        vec3 t = normalize(cross(vec3(0.0, 0.0, 1.0), M));
        vec3 b = cross(M, t);
        vec2 xy = clamp(vec2(dot(dir, t), dot(dir, b)) / radius, -1.0, 1.0);
        vec3 n = vec3(xy, sqrt(max(1.0 - dot(xy, xy), 0.0)));
        // Phase 0 is full (lit from behind the viewer), 4 new.
        float angle = TimeParams.z * 0.785398;
        vec3 L = vec3(sin(angle), 0.0, cos(angle));
        float lit = smoothstep(-0.08, 0.08, dot(n, L));
        disc *= mix(0.04, 1.0, lit);
        float fullness = abs(TimeParams.z - 4.0) / 4.0;
        glare *= 0.25 + 0.75 * fullness;
        vec3 color = vec3(0.70, 0.80, 1.0) * 2.5;
        result += (disc * ferridian_horizon_fade(dir.y, radius) + glare * ferridian_horizon_fade(dir.y, 0.1))
            * color * MOON_INTENSITY;
    }
    result *= rainVisibility;
#endif
    return result;
}

float ferridian_star_hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 4.1414))) * 43758.5453);
}

// A 3D integer hash: PCG3D, from Jarzynski and Olano, "Hash Functions for
// GPU Rendering" (JCGT, 2020).
uvec3 ferridian_pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Point stars, turning with the sky as the game's do. The sphere of
// directions is unfolded onto an octahedron's square (no pole where cells
// pinch), cut into cells, and about three cells in a hundred hold a star at a
// random spot inside, so the field has no grid in it. Each star is a round
// dot about two pixels across whatever the resolution (its size is
// measured in screen pixels through the cell grid's derivatives),
// faded at its rim rather than cut, so it neither crawls nor aliases as the
// sky wheels. Magnitudes follow a steep power: a handful bright, most faint.
vec3 ferridian_stars(vec3 dir) {
#if STARS != 0
    float brightness = TimeParams.w; // the game's star brightness: night, clear sky
    if (brightness <= 0.0 || dir.y <= 0.0) {
        return vec3(0.0);
    }
    // Into a frame fixed to the sun's path: y is the midnight zenith, so the
    // star field wheels overhead with time of day.
    vec3 s = SunDirection.xyz;
    vec3 e = normalize(cross(vec3(0.0, 0.0, 1.0), s));
    vec3 d = vec3(dot(dir, e), -dot(dir, s), dir.z);
    // Octahedral unfold to [-1, 1]^2.
    d /= abs(d.x) + abs(d.y) + abs(d.z);
    vec2 o = d.y >= 0.0 ? d.xz : (1.0 - abs(d.zx)) * vec2(d.x >= 0.0 ? 1.0 : -1.0, d.z >= 0.0 ? 1.0 : -1.0);
    const float CELLS = 160.0; // per unit of the square: 640^2 cells over the sphere
    vec2 g = o * CELLS;
    // Cells to screen pixels: the inverse of the grid's screen-space
    // Jacobian, so a dot is round on screen however the unfold stretches.
    mat2 toCells = mat2(dFdx(g), dFdy(g));
    float det = determinant(toCells);
    if (abs(det) < 1e-10) {
        return vec3(0.0);
    }
    mat2 toPixels = inverse(toCells);
    vec3 total = vec3(0.0);
    // The dot can spill into a neighbouring cell, so look at the 2x2 cells
    // nearest this point.
    vec2 corner = floor(g - 0.5);
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            vec2 cell = corner + vec2(i, j);
            uvec3 h = ferridian_pcg3d(uvec3(ivec2(cell) + 32768, 7));
            vec3 r = vec3(h >> 8u) / 16777216.0;
            if (r.x > 0.028) {
                continue;
            }
            vec2 at = cell + 0.15 + 0.7 * vec2(r.y, fract(r.z * 31.0));
            float px = length(toPixels * (g - at));
            float dot_ = 1.0 - smoothstep(0.5, 1.5, px);
            if (dot_ <= 0.0) {
                continue;
            }
            float magnitude = 0.4 + 2.6 * pow(r.z, 6.0);
            float twinkle = 1.0 - STAR_TWINKLE * (0.5 + 0.5 * sin(TimeParams.y * (2.0 + 3.0 * r.y) + r.z * 40.0));
            vec3 tint = mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.9, 0.75), fract(r.y * 7.0));
            total += tint * (dot_ * magnitude * twinkle);
        }
    }
    total *= sqrt(sqrt(dir.y)) * brightness * 2.0;
    // Stars hide behind the moon.
    total *= smoothstep(0.997, 0.992, dot(dir, MoonDirection.xyz));
    return total * STAR_BRIGHTNESS;
#else
    return vec3(0.0);
#endif
}

// The Milky Way: a faint band of hazy light across the star field, broken
// by darker dust lanes, wheeling with the stars (the same frame as
// ferridian_stars). Shows where the stars do.
vec3 ferridian_milky_way(vec3 dir) {
    float brightness = TimeParams.w * MILKY_WAY;
    if (brightness <= 0.0 || dir.y <= 0.0) {
        return vec3(0.0);
    }
    vec3 s = SunDirection.xyz;
    vec3 e = normalize(cross(vec3(0.0, 0.0, 1.0), s));
    vec3 d = vec3(dot(dir, e), -dot(dir, s), dir.z);
    // The band's pole, tilted so it crosses the sky at an angle.
    float across = dot(d, normalize(vec3(0.45, 0.3, 0.84)));
    float band = exp(-across * across / 0.025);
    if (band < 0.01) {
        return vec3(0.0);
    }
    vec2 p = d.xz / (1.0 + max(d.y, -0.9));
    float haze = ferridian_value_noise(p * 5.0) * 0.5 + ferridian_value_noise(p * 11.0) * 0.3
        + ferridian_value_noise(p * 23.0) * 0.2;
    float dust = smoothstep(0.5, 0.8, ferridian_value_noise(p * 8.0 + 3.1) * 0.7 + ferridian_value_noise(p * 19.0) * 0.3);
    float glow = band * (0.35 + 0.9 * haze) * (1.0 - 0.75 * dust * smoothstep(0.2, 0.8, band));
    vec3 tint = mix(vec3(0.65, 0.72, 1.0), vec3(1.0, 0.92, 0.82), band * haze);
    return tint * glow * brightness * sqrt(dir.y) * 0.12;
}

// Now and then a meteor streaks across the night sky: one chance every
// ten seconds, a bright head and a fading trail along a short arc,
// gone in under a second. Shows where the stars do (clear nights).
vec3 ferridian_shooting_star(vec3 dir) {
    float brightness = TimeParams.w * SHOOTING_STARS;
    if (brightness <= 0.0 || dir.y <= 0.0) {
        return vec3(0.0);
    }
    const float SLOT = 10.0;
    const float LIFE = 0.8;
    float slot = floor(TimeParams.y / SLOT);
    float u = (TimeParams.y - slot * SLOT) / LIFE;
    float chance = ferridian_star_hash(vec2(slot, 1.7));
    if (u >= 1.0 || chance > 0.35) {
        return vec3(0.0);
    }
    float azimuth = ferridian_star_hash(vec2(slot, 4.3)) * 6.2831853;
    float elevation = mix(0.35, 1.1, ferridian_star_hash(vec2(slot, 9.1)));
    vec3 start = vec3(cos(azimuth) * cos(elevation), sin(elevation), sin(azimuth) * cos(elevation));
    float turn = azimuth + (ferridian_star_hash(vec2(slot, 2.9)) > 0.5 ? 1.5708 : -1.5708);
    vec3 across = vec3(cos(turn), 0.0, sin(turn));
    vec3 end = normalize(start + across * 0.6 - vec3(0.0, 0.25, 0.0));
    vec3 head = normalize(mix(start, end, u));
    vec3 tail = normalize(mix(start, end, max(u - 0.5, 0.0)));
    vec3 seg = head - tail;
    float t = clamp(dot(dir - tail, seg) / max(dot(seg, seg), 1e-6), 0.0, 1.0);
    float d = length(dir - (tail + seg * t));
    float width = 0.0022;
    float core = exp(-d * d / (width * width));
    // Brightest at the head, fading along the trail; flares and dies out.
    float glow = core * t * sin(3.14159 * u);
    return vec3(1.0, 0.95, 0.85) * glow * brightness * 8.0;
}

// Curtains of light at night. An aurora is light given off by the upper
// air along thin sheets that hang from a sharp lower edge: oxygen glows
// green low down and red higher up, and the sheets are streaked with
// vertical rays. Modelled as such: a slab of sky (in units of about 100 km,
// from 1 to 2.5 up) is marched along the view ray, and at each step the
// sheets are where a slowly drifting noise field crosses a level, a wavy
// line on the ground plan; noise that depends only on position across the
// ground, not height, streaks them into rays; the glow fades upward from
// the lower edge and shifts from green to violet-red. By default only in
// snowy biomes (WeatherParams.w).
float ferridian_aurora_sheet(vec2 p, float t) {
    // The sheets lie along this field's zero line.
    float f = ferridian_value_noise(p * 0.55 + vec2(t * 0.012, -t * 0.007)) * 0.65
        + ferridian_value_noise(p * 1.3 - vec2(t * 0.02, t * 0.015)) * 0.35;
    return f - 0.5;
}

vec3 ferridian_aurora(vec3 dir, float dither) {
#if AURORA != 0
    float rain = SkyColorRain.a;
    float visibility = (1.0 - ferridian_day_factor()) * (1.0 - rain) * (1.0 - rain);
#if AURORA == 1
    visibility *= WeatherParams.w;
#endif
    if (dir.y <= 0.02 || visibility <= 0.0) {
        return vec3(0.0);
    }
    const int STEPS = 12;
    const float BOTTOM = 1.0;
    const float TOP = 2.5;
    float t = TimeParams.y;
    // Where the slab is entered and left along this ray, and the step.
    float enter = BOTTOM / dir.y;
    float leave = TOP / dir.y;
    float stepLen = (leave - enter) / float(STEPS);
    // A block is a millionth of the slab's unit (100 km), but the camera's
    // own drift should still show over a long walk: scaled up from that.
    vec2 origin = CameraPositionWrapped.xz * 2e-5;
    vec3 green = vec3(0.12, 1.0, 0.45);
    vec3 red = vec3(0.55, 0.12, 0.55);
    vec3 glow = vec3(0.0);
    for (int i = 0; i < STEPS; i++) {
        float s = enter + (float(i) + dither) * stepLen;
        vec3 at = dir * s;
        float h = (at.y - BOTTOM) / (TOP - BOTTOM);
        vec2 p = origin + at.xz;
        // The sheet: a thin band either side of the level line.
        float e = 0.02;
        float c = ferridian_aurora_sheet(p, t);
        // Far from the level line (the field's slope stays under about
        // 1.5), nothing shows: skip the slope's two extra taps.
        if (abs(c) > 0.15) {
            continue;
        }
        vec2 grad = vec2(ferridian_aurora_sheet(p + vec2(e, 0.0), t) - c,
                         ferridian_aurora_sheet(p + vec2(0.0, e), t) - c) / e;
        float across = abs(c) / max(length(grad), 0.05);
        float sheet = exp(-across * across / 0.0036);
        if (sheet < 0.01) {
            continue;
        }
        // Rays: brightness varying along the sheet, constant up it.
        float rays = 0.35 + 0.65 * ferridian_value_noise(p * 22.0 + vec2(t * 0.08, 0.0));
        // A sharp lower edge, then a slow fade upward.
        float profile = smoothstep(0.0, 0.06, h) * exp(-h * 2.6);
        vec3 tint = mix(green, red, smoothstep(0.3, 0.95, h));
        glow += tint * (sheet * rays * profile);
    }
    // Per unit length marched, and fading toward the horizon, where the
    // slab is far away and seen through the thickest air.
    glow *= stepLen * 0.42 * smoothstep(0.02, 0.25, dir.y);
    return glow * visibility * AURORA_BRIGHTNESS;
#else
    return vec3(0.0);
#endif
}

// A rainbow after rain, opposite the sun: the primary bow, red outside at
// about 42 degrees from the antisolar point and violet inside at 40, while
// the air is still wet (WeatherParams.y) and the rain has stopped. Below
// the horizon there is no rain-filled sky to hold it.
vec3 ferridian_rainbow(vec3 dir) {
    float strength = clamp(WeatherParams.y - SkyColorRain.a * 1.5, 0.0, 1.0) * RAINBOW_STRENGTH;
    if (strength <= 0.0 || dir.y <= 0.0 || SunDirection.y <= 0.0) {
        return vec3(0.0);
    }
    float angle = degrees(acos(clamp(dot(dir, -SunDirection.xyz), -1.0, 1.0)));
    float t = (angle - 40.2) / 2.4;
    if (t < -0.4 || t > 1.4) {
        return vec3(0.0);
    }
    float h = (1.0 - clamp(t, 0.0, 1.0)) * 0.78;
    vec3 hue = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    float band = smoothstep(-0.4, 0.15, t) * (1.0 - smoothstep(0.85, 1.4, t));
    float fade = smoothstep(0.0, 0.1, dir.y) * smoothstep(0.0, 0.1, SunDirection.y);
    return hue * band * fade * strength * ferridian_day_factor() * ferridian_light_color() / SUN_BRIGHTNESS * 0.7;
}

#endif

#endif
