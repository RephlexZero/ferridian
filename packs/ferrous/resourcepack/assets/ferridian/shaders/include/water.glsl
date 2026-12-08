#ifndef FERRIDIAN_WATER_GLSL
#define FERRIDIAN_WATER_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:shadow.glsl>
#include <ferridian:sky.glsl>
#include <ferridian:clouds.glsl>
#include <ferridian:weather.glsl>

#ifdef FERRIDIAN
// Height field of the water surface in world XZ: eight wave trains, each
// turned by the golden angle from the last so no two run alongside, over a
// slowly drifting domain warp that bends every crest, so none runs on as a
// straight stripe. Each is exp(sin - 1): sharp crests between broad troughs,
// as wind-driven ripples have. Units are arbitrary; only its slope is used.
float ferridian_water_height(vec2 p, float t, float footprint) {
    vec2 warp = vec2(ferridian_value_noise(p * 0.21 + vec2(t * 0.03, 0.0)),
                     ferridian_value_noise(p * 0.21 + vec2(5.2, 1.3 - t * 0.03))) - 0.5;
    p += warp * 2.2;
    float h = 0.0;
    float freq = 1.3;
    float amp = 1.0;
    float speed = 1.2;
    float angle = 0.6;
    for (int i = 0; i < 8; i++) {
        // Each train fades out once its wavelength nears the pixel
        // footprint, so distant water stays smooth instead of shimmering.
        float fade = clamp(1.6 - freq * footprint * 2.0, 0.0, 1.0);
        vec2 d = vec2(cos(angle), sin(angle));
        h += exp(sin(dot(p, d) * freq + t * speed) - 1.0) * amp * fade;
        freq *= 1.37;
        amp *= 0.62;
        speed *= 1.17;
        angle += 2.39996;
    }
    return h;
}

vec3 ferridian_water_normal(vec3 world, float t, float strength, float footprint) {
    vec2 p = world.xz;
    const float e = 0.04;
    float h0 = ferridian_water_height(p, t, footprint);
    float hx = ferridian_water_height(p + vec2(e, 0.0), t, footprint);
    float hz = ferridian_water_height(p + vec2(0.0, e), t, footprint);
    return normalize(vec3(-(hx - h0) / e * strength, 1.0, -(hz - h0) / e * strength));
}

// How much of what is behind the water this fragment covers. With the scene
// copy the surface composites the bed itself, so it covers everything; the
// OIT alpha-only stages must agree with that, so they ask here too.
bool ferridian_water_from_below(vec3 faceN) {
    return CameraPositionWrapped.w == 1.0 && faceN.y < -0.5;
}

#ifdef FERRIDIAN_SCENE
float ferridian_water_coverage(vec3 faceN) {
    return ferridian_water_from_below(faceN) ? 0.92 : 1.0;
}

// View space (GbufferView * camera-relative world) to scene-texture uv; z is
// clip w (> 0 in front of the camera). The game's Vulkan viewport is not
// flipped, so uv and NDC agree (uv = ndc * 0.5 + 0.5) and the target is
// stored upside down until the final blit; gl_FragCoord / size is the same uv.
vec3 ferridian_view_to_uv(vec3 viewPos) {
    vec4 clip = GbufferProj * vec4(viewPos, 1.0);
    return vec3(clip.xy / clip.w * 0.5 + 0.5, clip.w);
}

// Distance in front of the camera (positive view-space depth) of the opaque
// scene at uv, or a huge value where only sky was drawn.
float ferridian_scene_distance(vec2 uv) {
    float depth = textureLod(FerridianSceneDepth, uv, 0.0).r;
    if (depth <= 0.0) {
        return 1e6;
    }
    vec4 view = GbufferProjInverse * vec4(uv * 2.0 - 1.0, depth, 1.0);
    return -view.z / view.w;
}

// Screen-space reflection: march the reflected ray in view space with
// geometrically growing steps, test each step against the scene's depth, and
// bisect the step that went behind something. Returns the hit's colour
// (display-encoded) and a confidence that fades out toward the screen edges;
// 0 where the ray left the screen, turned toward the camera or found nothing.
vec4 ferridian_ssr(vec3 viewPos, vec3 viewR, float dither) {
    float stepLen = 0.35;
    vec3 prev = viewPos;
    // The dither staggers the first step per pixel, so the bands between
    // steps become noise (which the post chain's TAA then averages).
    vec3 next = viewPos + viewR * stepLen * (0.25 + dither);
    for (int i = 0; i < WATER_SSR_STEPS; i++) {
        vec3 uvw = ferridian_view_to_uv(next);
        if (uvw.z <= 0.0 || any(lessThan(uvw.xy, vec2(0.0))) || any(greaterThan(uvw.xy, vec2(1.0)))) {
            break;
        }
        float behind = -next.z - ferridian_scene_distance(uvw.xy);
        if (behind > 0.0) {
            // Too far behind and it is passing behind an object, not into it.
            if (behind < stepLen * 2.0 + 0.6) {
                vec3 a = prev;
                vec3 b = next;
                for (int j = 0; j < 5; j++) {
                    vec3 mid = (a + b) * 0.5;
                    vec3 m = ferridian_view_to_uv(mid);
                    if (-mid.z > ferridian_scene_distance(m.xy)) {
                        b = mid;
                    } else {
                        a = mid;
                    }
                }
                vec2 uv = ferridian_view_to_uv(b).xy;
                vec2 edge = smoothstep(vec2(0.0), vec2(0.08), min(uv, 1.0 - uv));
                return vec4(textureLod(FerridianSceneColor, uv, 0.0).rgb, edge.x * edge.y);
            }
        }
        prev = next;
        stepLen *= 1.32;
        next += viewR * stepLen;
    }
    return vec4(0.0);
}
#endif

vec4 ferridian_water(vec3 pos, vec3 faceN, vec4 texel, vec4 vertexColor, vec2 light, vec2 fragCoord) {
    vec3 world = pos + CameraPositionWrapped.xyz;
    float dist = length(pos);
    vec3 V = -pos / dist;
    if (ferridian_water_from_below(faceN)) {
        // The surface from below. Inside Snell's window (about 49 degrees
        // from straight up) the sky comes through, dimmed; outside it, total
        // internal reflection shows the water itself.
        float footprint = length(fwidth(world.xz));
        vec3 n = ferridian_water_normal(world, TimeParams.y, WATER_WAVE_STRENGTH * 0.25, footprint);
        float up = clamp(dot(-V, n), 0.0, 1.0);
        float window = smoothstep(0.56, 0.74, up);
        vec3 fog = ferridian_to_linear(ferridian_fog_color(pos, FogColor).rgb);
        // Seen from below, the sky through the window is pale: the water's
        // own colour over a sky that has lost most of its saturation, and
        // brightest toward the sun, whose glare comes through refracted.
        vec3 refracted = refract(-V, -n, 1.33);
        float skyAccess = smoothstep(0.3, 0.9, light.y);
        vec3 sky = ferridian_sky(refracted);
        sky = mix(vec3(ferridian_luma(sky)), sky, 0.35) * UNDERWATER_TINT * 1.6;
        float sunDot = max(dot(refracted, SunDirection.xyz), 0.0);
        sky += ferridian_light_color() * (pow(sunDot, 24.0) * 0.6 + pow(sunDot, 4.0) * 0.12) * UNDERWATER_TINT;
        vec3 color = mix(fog * 0.9, sky * 0.55 * skyAccess + fog * 0.35, window);
        return vec4(ferridian_to_display(color), 0.92);
    }
    vec3 N = faceN;
    if (faceN.y > 0.5) {
        // Fade the ripples with distance, or they alias into noise.
        float footprint = length(fwidth(world.xz));
        float strength = WATER_WAVE_STRENGTH * 0.12;
        // A storm's wind roughens open water.
        strength *= 1.0 + 1.5 * WorldParams.y * smoothstep(0.3, 0.9, light.y);
        N =ferridian_water_normal(world, TimeParams.y, strength, footprint);
#if RAIN_RIPPLES != 0
        // Rain drops ringing the surface, where it is open to the sky.
        float drops = SkyColorRain.a * clamp(light.y * 16.0 - 15.0, 0.0, 1.0) * (1.0 - smoothstep(0.05, 0.25, footprint));
        if (drops > 0.0) {
            vec3 r = ferridian_rain_ripple_normal(world, drops);
            N = normalize(N + vec3(r.x, 0.0, r.z));
        }
#endif
    }
    float cosTheta = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - cosTheta, 5.0);

    vec3 R = reflect(-V, N);
    R.y = abs(R.y);
    // No sky to reflect under a roof or in a cave.
    float skyAccess = smoothstep(0.3, 0.9, light.y);
    vec3 reflection = ferridian_clouds_cheap(R, ferridian_sky(R)) * skyAccess + ferridian_block_light(light.x) * 0.1;

    vec3 L = ShadowLightDirection.xyz;
    float shadow = ShadowLightDirection.y > 0.0
        ? ferridian_shadow(pos, faceN, ferridian_ign(fragCoord)) * ferridian_cloud_shadow(pos) : 0.0;
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 400.0) * 20.0 + pow(max(dot(N, H), 0.0), 60.0) * 0.4;
    vec3 sun = ferridian_light_color() * spec * shadow * skyAccess;

    // Body colour: a deep blue-green base, nudged by the biome's water tint
    // (which is what vertex colour carries). Only nudged: the default tint
    // is a purple-blue that, at any real weight, turns open water pastel.
    vec3 tint = ferridian_to_linear(vertexColor.rgb);
    vec3 body = mix(ferridian_to_linear(WATER_COLOR), tint * 0.35, 0.2);
    // A whisper of the vanilla texture keeps the flow direction readable.
    body *= mix(1.0, ferridian_luma(texel.rgb) * 1.6, 0.25);
    vec3 indirect = ferridian_indirect(light, vec3(0.0, 1.0, 0.0), 1.0);
    vec3 diffuse = body * (indirect + ferridian_light_color() * max(dot(faceN, L), 0.0) * shadow * skyAccess * 0.25);

#ifdef FERRIDIAN_SCENE
    // Everything below is composited here rather than by alpha blending, in
    // tonemapped linear light: the scene copy is already tonemapped, so the
    // water's own HDR terms go through the tonemap on their own first.
    vec2 size = vec2(textureSize(FerridianSceneColor, 0));
    vec2 screenUv = fragCoord / size;
    vec3 viewPos = (GbufferView * vec4(pos, 1.0)).xyz;
    float surface = -viewPos.z;
    // Planar depth to path length along the view ray.
    float slant = dist / max(surface, 1e-3);

    // Refraction: the bed, seen through the waves. How far it shifts grows
    // with the water in between (a puddle barely bends anything) and
    // shrinks with distance, like any lateral offset on screen.
    float column = max(ferridian_scene_distance(screenUv) - surface, 0.0);
    vec3 bend = mat3(GbufferView) * (N - faceN);
    vec2 shift = 0.5 * vec2(GbufferProj[0][0], GbufferProj[1][1]) * bend.xy
        * WATER_REFRACTION * min(column, 4.0) / max(surface, 0.5);
    vec2 refractUv = clamp(screenUv + shift, vec2(0.0), vec2(1.0));
    float bed = ferridian_scene_distance(refractUv);
    if (bed < surface) {
        // The shifted sample landed on something in front of the water: fall
        // back to straight through.
        refractUv = screenUv;
        bed = ferridian_scene_distance(screenUv);
    }
    float path = max(bed - surface, 0.0) * slant;
    vec3 behind = ferridian_to_linear(textureLod(FerridianSceneColor, refractUv, 0.0).rgb);
    // Absorption per channel, in the proportions of real water: red goes
    // within a few blocks, green and blue last much longer, so shallows stay
    // clear, a few blocks down turns teal and deep water takes the body
    // colour. The extra quarter block keeps a trace of tint on the thinnest film.
    vec3 transmit = exp(-(path + 0.25) * WATER_ABSORPTION * vec3(2.6, 0.7, 0.55));
    vec3 refraction = behind * transmit + ferridian_tonemap(diffuse) * (1.0 - transmit);

    // Foam where the water thins against the shore: the straight-through
    // depth, made vertical, is near 0 along the walls and beaches it laps.
    if (WATER_FOAM > 0.0 && faceN.y > 0.5) {
        float depth = max(ferridian_scene_distance(screenUv) - surface, 0.0) * slant * V.y;
        float edge = 1.0 - smoothstep(0.0, 0.6 * WATER_FOAM, depth);
        float footprint = length(fwidth(world.xz));
        if (edge > 0.0 && footprint < 0.5) {
            float t = TimeParams.y;
            vec2 p = world.xz * 3.0;
            float n = ferridian_value_noise(p + vec2(t * 0.35, t * 0.22)) * 0.6
                + ferridian_value_noise(p * 2.7 - vec2(t * 0.5, -t * 0.3)) * 0.4;
            // A solid line at the very edge breaking into patches further out.
            float foam = smoothstep(0.55, 0.8, n * 0.9 + edge * 0.5) * smoothstep(0.0, 0.4, edge);
            foam *= 1.0 - smoothstep(0.15, 0.5, footprint);
            vec3 foamLight = indirect + ferridian_light_color() * max(L.y, 0.0) * shadow * skyAccess;
            refraction = mix(refraction, ferridian_tonemap(vec3(0.75) * foamLight), foam * 0.85);
        }
    }

    // Reflection: what the ray-march found, the analytic sky where it found
    // nothing.
    vec3 viewR = mat3(GbufferView) * R;
    vec4 hit = ferridian_ssr(viewPos, viewR, ferridian_ign(fragCoord));
    vec3 reflected = mix(ferridian_tonemap(reflection), ferridian_to_linear(hit.rgb), hit.a);

    vec3 color = mix(refraction, reflected, fresnel) + ferridian_tonemap(sun);
    return vec4(ferridian_to_display(color), ferridian_water_coverage(faceN));
#else
    vec3 color = mix(diffuse, reflection, fresnel) + sun;
    float alpha = mix(WATER_ALPHA, 1.0, fresnel);
    return vec4(ferridian_to_display(ferridian_tonemap(color)), alpha);
#endif
}

// Underwater caustics: the bright, wandering net of sunlight focused by the
// waves above. Projected along the light so the pattern stays put on the
// ground as the camera moves; ~1 on average, so it moves light around
// rather than adding it.
float ferridian_caustics(vec3 pos) {
    vec3 world = pos + CameraPositionWrapped.xyz;
    vec3 L = ShadowLightDirection.xyz;
    vec2 p = (world.xz - world.y * L.xz / max(L.y, 0.25)) * 0.55;
    float t = TimeParams.y * 0.6;
    vec2 q = p;
    for (int i = 0; i < 3; i++) {
        float fi = float(i);
        q += vec2(sin(q.y * 1.3 + t + fi * 2.1), cos(q.x * 1.1 - t * 0.8 + fi * 1.3)) * 0.5;
    }
    float ridge = 1.0 - abs(sin(q.x) + sin(q.y)) * 0.5;
    return 0.55 + 2.2 * pow(ridge, 7.0);
}
#endif

#endif
