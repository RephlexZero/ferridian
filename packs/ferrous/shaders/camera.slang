// camera.slang — the lens: optional camera effects over the finished frame.
//
// Everything here is something a real camera does to an image and an eye
// does not, so every one of them is off by default and each has its own
// dial (0 = off): motion blur, depth of field with autofocus, chromatic
// aberration, a lens flare toward the sun or moon, and a sharpen. With all
// dials at 0 the pass is an exact copy of `composited`, so the pack's look
// and its goldens are unchanged until someone opts in.
//
// Order follows the light path backwards from the sensor: motion blur
// (the shutter), then depth of field (the lens focus), both gathering the
// frame at offsets; then chromatic aberration and sharpen (a few taps of
// the same); then the flare, scattered light inside the lens, is added on
// top. They all read `composited`, not each other's output — one pass, so
// the later effects see the unblurred frame; at the strengths these dials
// allow that difference is invisible.
//
// The hand is drawn after this chain runs, so nothing here needs a hand
// mask: the hand is never blurred or flared.
//
// One effect here is the eye's rather than the lens's, and is on by
// default: what the eye is in (`camera.eye_in_water`). Underwater the view
// wobbles as through moving water, in lava it shimmers with heat, and in
// powder snow the frame's edges frost over. It moves where every other
// effect samples, so it runs first.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D composited;
[[vk::binding(1, 0)]]
Sampler2D game_depth;

struct Settings
{
    float motion_blur;
    float dof_strength;
    float chromatic_aberration;
    float lens_flare;
    float sharpen;
    float underwater_distortion;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

static const float DISPLAY_GAMMA = 2.2;

// Underwater, the view wobbles as if seen through a moving water surface.
// The surface is a height field of travelling plane waves, each heading a
// different way across the screen (no two parallel, so the pattern never
// settles into a grid), and each pixel is refracted along the field's
// slope: the displacement is the gradient of the sum, which is a sum of
// each wave's direction times its derivative. Measured in aspect-corrected
// screen units so the waves are round, not stretched. In lava, a slower
// and larger heat shimmer that rises. Elsewhere, `uv` unchanged.
float2 water_refraction(float2 uv, float t)
{
    uint width, height;
    composited.GetDimensions(width, height);
    float2 p = uv * float2(float(width) / float(height), 1.0);
    // (direction angle, wavenumber, angular speed, amplitude)
    static const float4 WAVES[4] = {
        float4(0.35, 23.0, 2.6, 1.0),
        float4(2.10, 37.0, 3.4, 0.6),
        float4(3.95, 52.0, 4.1, 0.4),
        float4(5.30, 81.0, 5.3, 0.25),
    };
    float2 slope = 0.0;
    for (int i = 0; i < 4; i++)
    {
        float2 dir = float2(cos(WAVES[i].x), sin(WAVES[i].x));
        float phase = dot(dir, p) * WAVES[i].y - t * WAVES[i].z;
        slope += dir * cos(phase) * WAVES[i].w;
    }
    return slope / 2.25;
}

float2 medium_distort(float2 uv, float t)
{
    float strength = settings.underwater_distortion;
    if (eye_in(EYE_IN_WATER))
        return uv + water_refraction(uv, t) * 0.0009 * strength;
    if (eye_in(EYE_IN_LAVA))
    {
        float2 wave = float2(sin(uv.y * 13.0 + t * 2.1) * 0.6, cos(uv.x * 9.0 + uv.y * 17.0 + t * 2.7));
        return uv + wave * 0.0035 * strength;
    }
    return uv;
}

// In powder snow the frame frosts over from its edges: a widening blur
// toward the corners, washed toward a cold white. The game still draws its
// own powder-snow overlay over the finished frame, after this chain.
float3 frost(float2 uv, float dither, float3 color)
{
    float2 p = uv * 2.0 - 1.0;
    float edge = saturate(dot(p, p) * 0.5);
    edge *= edge * min(settings.underwater_distortion, 2.0);
    if (edge <= 0.0)
        return color;
    float radius = edge * 0.012;
    float3 sum = color;
    float angle = dither * 6.2831853;
    for (int i = 0; i < 8; i++)
    {
        angle += 2.3999632;
        float r = sqrt((float(i) + 0.5) / 8.0) * radius;
        sum += composited.SampleLevel(saturate(uv + float2(cos(angle), sin(angle)) * r), 0.0).rgb;
    }
    float3 blurred = sum / 9.0;
    float3 ice = float3(0.86, 0.92, 1.0) * max(luma(blurred), 0.55);
    return lerp(blurred, ice, saturate(edge * 0.6));
}

// Camera motion blur: what a shutter open for part of a frame records.
// Each pixel's screen-space motion since the last frame comes from
// reprojecting it through the camera's movement (a still camera blurs
// nothing; moving mobs are not tracked). The dial is the shutter angle as
// a fraction of the frame (1 = 180 degrees, half the frame's motion), and
// the streak is capped at a tenth of the screen so a fast turn does not
// smear the whole frame. Samples are spread evenly across the exposure,
// centred on the pixel, their count growing with the streak's length in
// pixels (2 to 12), with the per-pixel dither sliding the set by up to one
// spacing so the steps blend into noise rather than banding. A tent filter
// weights the middle of the exposure most, as a shutter that opens and
// closes gradually would.
float3 motion_blur(float2 uv, float depth, float dither, float3 color)
{
    Reprojection prev = is_sky(depth) ? reproject_direction_to_previous_frame(uv)
                                      : reproject_to_previous_frame(uv, depth);
    if (!prev.valid)
        return color;
    float2 streak = (uv - prev.uv) * settings.motion_blur * 0.5;
    float len = length(streak);
    if (len < 1e-5)
        return color;
    streak *= min(len, 0.1) / len;

    uint width, height;
    composited.GetDimensions(width, height);
    float pixels = length(streak * float2(width, height));
    if (pixels < 0.5)
        return color;
    int count = clamp(int(pixels * 0.5), 2, 12);

    float3 sum = 0.0;
    float total = 0.0;
    for (int i = 0; i < count; i++)
    {
        float s = (float(i) + dither) / float(count) - 0.5; // -0.5..0.5
        float w = 1.0 - abs(s) * 1.5;
        sum += composited.SampleLevel(saturate(uv + streak * s), 0.0).rgb * w;
        total += w;
    }
    return sum / total;
}

// Circle of confusion of a thin lens focused at `focus`, for a point at
// distance `z`, as a fraction of the aperture's image: |1 - focus / z|.
// It is 0 at the focus, climbs steeply in front of it and levels off to 1
// toward infinity, as a real lens does.
float circle_of_confusion(float z, float focus)
{
    return abs(1.0 - focus / max(z, 1e-3));
}

// Depth of field with autofocus on whatever is under the crosshair. The
// focus distance is the nearest of five taps around the centre, so a thin
// fence post or grass blade under the crosshair still holds focus.
//
// The blur is a gather over concentric rings of an aperture disc (1, 6,
// 12 and 18 taps, rotated per pixel by the dither). Every tap carries its
// own circle of confusion and counts only if that circle reaches the
// centre pixel (scatter-as-gather): sharp pixels do not bleed into their
// blurred neighbours, and a blurred foreground spills over a sharp
// background, as a lens draws it. The dial scales the aperture.
float3 depth_of_field(float2 uv, float depth, float dither, float3 color)
{
    static const float2 FOCUS_TAPS[5] = {
        float2(0.0, 0.0), float2(0.01, 0.0), float2(-0.01, 0.0), float2(0.0, 0.01), float2(0.0, -0.01),
    };
    float focus = 1e9;
    for (int k = 0; k < 5; k++)
        focus = min(focus, linearize_depth(game_depth.SampleLevel(float2(0.5, 0.5) + FOCUS_TAPS[k], 0.0).r));

    uint width, height;
    composited.GetDimensions(width, height);
    float aspect = float(width) / float(height);
    // Aperture radius in screen-height units at full blur, wider for a
    // narrower field of view (a longer lens has a shallower focus).
    float max_radius = 0.006 * settings.dof_strength * (camera.projection_matrix[1][1] / 1.37);
    if (max_radius * float(height) < 0.75)
        return color;
    float centre_z = linearize_depth(depth);
    float centre_radius = circle_of_confusion(centre_z, focus) * max_radius;

    static const int RINGS = 3;
    float3 sum = color;
    float total = 1.0;
    float spin = dither * 6.2831853;
    for (int ring = 1; ring <= RINGS; ring++)
    {
        int taps = ring * 6;
        float r = float(ring) / float(RINGS);
        for (int i = 0; i < taps; i++)
        {
            float a = spin + 6.2831853 * (float(i) + 0.5 * float(ring & 1)) / float(taps);
            float2 offset = float2(cos(a), sin(a)) * r * max_radius;
            float2 tap_uv = saturate(uv + offset * float2(1.0 / aspect, 1.0));
            float tap_z = linearize_depth(game_depth.SampleLevel(tap_uv, 0.0).r);
            float tap_radius = circle_of_confusion(tap_z, focus) * max_radius;
            // Does this tap's blur disc reach the centre pixel? A tap behind
            // the centre is hidden by it, so it reaches no further than the
            // centre's own disc: a blurred background never haloes over a
            // sharp subject, but a blurred foreground does spill over it.
            if (tap_z > centre_z)
                tap_radius = min(tap_radius, centre_radius);
            float reach = r * max_radius;
            float w = saturate((tap_radius - reach) * float(height) + 1.0);
            sum += composited.SampleLevel(tap_uv, 0.0).rgb * w;
            total += w;
        }
    }
    return sum / total;
}

// Colour fringes toward the frame's edges: red and blue sampled a little
// outward and inward of green, more the further from the centre.
float3 chromatic_aberration(float2 uv, float3 color)
{
    float2 offset = (uv - 0.5) * settings.chromatic_aberration * 0.006;
    float r = composited.SampleLevel(uv + offset, 0.0).r;
    float b = composited.SampleLevel(uv - offset, 0.0).b;
    return float3(r, color.g, b);
}

// An unsharp mask on luminance: the pixel minus a blur of its 3x3
// neighbourhood (edges weighted 2, corners 1) is the detail, added back
// scaled as a grey offset, so edges sharpen without colour fringes. The
// result stays inside the neighbourhood's range, so it never rings.
float3 sharpen(float2 uv, float3 color)
{
    uint width, height;
    composited.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);
    float3 blur = 0.0;
    float3 lo = color;
    float3 hi = color;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            if (x == 0 && y == 0)
                continue;
            float3 s = composited.SampleLevel(uv + float2(x, y) * texel, 0.0).rgb;
            blur += s * ((x == 0 || y == 0) ? 2.0 : 1.0);
            lo = min(lo, s);
            hi = max(hi, s);
        }
    }
    blur /= 12.0;
    float detail = luma(color) - luma(blur);
    return clamp(color + detail * 0.3 * settings.sharpen, lo, hi);
}

// Lens flare: light from a bright source scattered inside the lens.
//
// Ghosts are images of the aperture formed by stray reflections between
// lens elements. For a symmetric lens they all lie on the line from the
// light through the optical centre, at fixed multiples `t` of the light's
// offset from it (t = 1 is the light itself, negative is across the
// centre), and each is shaped like the aperture: here a six-bladed
// iris, so a soft hexagon. A coating tints each reflection, and since the
// coating's colour depends on the angle through it, the tint is taken from
// a smooth hue wheel by `t`, with a slight fringe of red outward and blue
// inward across each ghost.
//
// The halo is the ring a wide-angle lens throws at a fixed radius around
// the centre, brightest on the side facing the light. The streak is a thin
// horizontal smear through the light itself, as from an anamorphic element
// or a scratched front glass.
//
// Everything fades as the light nears the frame's edge, and is gone once
// the light leaves the frame or is hidden by terrain.

// A soft regular hexagon of circumradius `size` around `p` (aspect units).
float hexagon(float2 p, float size)
{
    p = abs(p);
    // Distance to the nearest of the three edge normals of a flat-topped
    // hexagon (0, 1), (sqrt(3)/2, 1/2) and their mirror.
    float d = max(p.y, dot(p, float2(0.8660254, 0.5)));
    float edge = size * 0.8660254;
    return saturate(1.0 - (d - edge * 0.75) / (edge * 0.25));
}

float3 coating_tint(float t)
{
    // A slowly turning hue, pastel rather than pure.
    float3 phase = float3(0.0, 2.0943951, 4.1887902) + t * 2.7;
    return 0.55 + 0.45 * cos(phase);
}

float3 lens_flare(float2 uv)
{
    ShaftLight light = shaft_light();
    float2 light_uv;
    float visibility = shaft_visibility(light, light_uv);
    if (!(visibility > 0.0) || any(light_uv < 0.0) || any(light_uv > 1.0))
        return float3(0.0, 0.0, 0.0);
    // Blocked by terrain at the light's own pixel: no flare.
    if (!is_sky(game_depth.SampleLevel(light_uv, 0.0).r))
        return float3(0.0, 0.0, 0.0);
    uint width, height;
    composited.GetDimensions(width, height);
    float aspect = float(width) / float(height);
    // A longer lens (narrower view) draws larger ghosts.
    float zoom = camera.projection_matrix[1][1] / 1.37;
    float2 to_aspect = float2(aspect, 1.0);
    float2 offset = (light_uv - 0.5) * to_aspect; // light from centre
    float2 here = (uv - 0.5) * to_aspect;          // this pixel from centre

    // Fade in from the frame's edge, so ghosts do not pop as the light
    // crosses it.
    float2 edge = min(light_uv, 1.0 - light_uv);
    float in_frame = smoothstep(0.0, 0.12, min(edge.x, edge.y));

    // (t, size, strength)
    static const float3 GHOSTS[7] = {
        float3(-0.85, 0.11, 0.35),
        float3(-0.45, 0.05, 0.55),
        float3(-0.20, 0.08, 0.30),
        float3(0.25, 0.035, 0.60),
        float3(0.45, 0.14, 0.18),
        float3(0.65, 0.06, 0.40),
        float3(1.55, 0.20, 0.12),
    };
    float3 flare = 0.0;
    for (int i = 0; i < 7; i++)
    {
        float t = GHOSTS[i].x;
        float size = GHOSTS[i].y * zoom;
        float2 centre = offset * t;
        float2 p = here - centre;
        // Radial colour fringe: red sampled a touch further out than blue.
        float2 out_dir = normalize(centre + 1e-4);
        float3 shape = float3(
            hexagon(p - out_dir * size * 0.06, size),
            hexagon(p, size),
            hexagon(p + out_dir * size * 0.06, size));
        flare += shape * coating_tint(t) * GHOSTS[i].z;
    }
    flare *= 0.06;

    // Halo: a soft ring at a fixed radius, strongest toward the light.
    float ring_radius = 0.42 * zoom;
    float ring = exp(-pow((length(here) - ring_radius) / (0.02 * zoom), 2.0));
    float facing = saturate(dot(normalize(here + 1e-4), normalize(offset + 1e-4)));
    flare += ring * facing * facing * float3(0.35, 0.55, 0.9) * 0.08;

    // Streak: thin vertically, long horizontally, through the light.
    float2 d = abs(here - offset);
    float streak = exp(-d.y * 260.0) * exp(-d.x * 2.2);
    flare += streak * float3(0.4, 0.65, 1.0) * 0.25;

    flare *= in_frame;
    if (light.is_moon)
        flare = luma(flare) * float3(0.55, 0.65, 1.0) * 0.4;
    return flare * visibility * settings.lens_flare;
}

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float2 uv = input.uv;
    bool in_medium = settings.underwater_distortion > 0.0 && camera.eye_in_water > 0.5;
    if (in_medium)
        uv = saturate(medium_distort(uv, camera.time_seconds));
    float3 color = composited.SampleLevel(uv, 0.0).rgb;
    bool any_on = in_medium || settings.motion_blur > 0.0 || settings.dof_strength > 0.0
        || settings.chromatic_aberration > 0.0 || settings.lens_flare > 0.0 || settings.sharpen > 0.0;
    if (!any_on)
        return float4(color, 1.0);

    float depth = game_depth.SampleLevel(uv, 0.0).r;
    float dither = hash_pixel(uint2(input.position.xy));
    if (in_medium && eye_in(EYE_IN_POWDER_SNOW))
        color = frost(uv, dither, color);
    if (settings.motion_blur > 0.0)
        color = motion_blur(uv, depth, dither, color);
    if (settings.dof_strength > 0.0)
        color = depth_of_field(uv, depth, dither, color);
    if (settings.chromatic_aberration > 0.0)
        color = chromatic_aberration(uv, color);
    if (settings.sharpen > 0.0)
        color = sharpen(uv, color);
    if (settings.lens_flare > 0.0)
    {
        float3 linear = pow(max(color, 0.0), DISPLAY_GAMMA) + lens_flare(uv);
        color = pow(saturate(linear / (1.0 + max(linear - 1.0, 0.0))), 1.0 / DISPLAY_GAMMA);
    }
    return scrub_rgba(color, 1.0);
}
