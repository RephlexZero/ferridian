// composite.slang — finishing pass over an already-lit, already-tonemapped
// frame.
//
// The geometry stage (resourcepack/) lights the world, casts shadow-map
// shadows, draws the sky and tonemaps to display range, so `game_color` is
// a finished image in gamma space. What screen space adds on top is what it
// is good at: ambient occlusion in creases and corners, and a bloom of the
// brightest highlights. Both are applied in linear light — darkening and
// adding gamma-encoded values would crush shadows and wash out highlights.
// Two more terms ride on top, both mild and both off with their dial at 0:
// light shafts toward the sun or moon (`shaft_mask`/`shafts`), added in linear
// light and tinted by the light's elevation, and eye adaptation
// (`exposure`), a clamped 0.8x-1.5x exposure that only moves frames well
// outside ordinary daylight. Then a light vignette, an optional colour
// grade (off by default; see "Colour grading" below) and a dither, and
// nothing else: no second tonemap (the geometry stage owns the tone curve).
// The frame arrives already anti-aliased (`aa_fxaa`, `aa_temporal`),
// so the dither below is never fed back into any history.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D aa_history;
[[vk::binding(1, 0)]]
Sampler2D game_depth;
[[vk::binding(2, 0)]]
Sampler2D ao_history;
[[vk::binding(3, 0)]]
Sampler2D bloom;
[[vk::binding(4, 0)]]
Sampler2D shafts;
[[vk::binding(5, 0)]]
Sampler2D exposure;
// The AO chain runs at half resolution; its linear depth guides the
// upsample (`ao_upsample` in common.slang).
[[vk::binding(6, 0)]]
Sampler2D ao_depth_history;

struct Settings
{
    float ao_intensity;
    float bloom_intensity;
    float shaft_intensity;
    float exposure_adapt;
    float grade_strength;
    uint grade;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

static const float DISPLAY_GAMMA = 2.2;

// AO darkens ambient-lit surfaces; direct sunlight washes it out. Without a
// lighting buffer, brightness is the proxy: the brightest surfaces keep a
// fraction of their occlusion, so a sunlit wall's foot still darkens a
// little but noon grass doesn't turn grey.
static const float AO_HIGHLIGHT_KEEP = 0.45;

static const float VIGNETTE_STRENGTH = 0.18;
static const float VIGNETTE_START = 0.6;

// ---------------------------------------------------------------------------
// Colour grading
// ---------------------------------------------------------------------------
// A look on top of the finished frame, picked from a few presets (`grade`,
// pack.toml) and faded in by `grade_strength`. BSL-style rather than a 3D
// LUT: BSL grades by remixing the channels with a per-channel curve and a
// tint (program/composite5.glsl ColorGrading); this is the same idea in its
// standard form, an ASC CDL (slope, offset, power per channel) followed by
// a saturation around luma, then a split tone that pushes the shadows and
// the highlights toward two different hues by luma. In display space, where
// lift/gamma/gain behave as colourists expect, after the frame's own light
// (AO, exposure, shafts, bloom) and the vignette, before the dither.
//
// Preset 0 is Neutral and skips the stage altogether, so the default frame
// is bit-for-bit what it was without one.
struct Grade
{
    float3 slope;
    float3 offset;
    float3 power;
    float saturation;
    float3 shadow_tint;
    float3 highlight_tint;
};

static const uint GRADE_COUNT = 5;

Grade grade_preset(uint index)
{
    Grade g;
    g.slope = 1.0;
    g.offset = 0.0;
    g.power = 1.0;
    g.saturation = 1.0;
    g.shadow_tint = 0.0;
    g.highlight_tint = 0.0;
    switch (index)
    {
    case 1: // Warm: a golden afternoon. Red up, blue down in the highlights.
        g.slope = float3(1.06, 1.01, 0.91);
        g.power = float3(0.97, 1.0, 1.05);
        g.saturation = 1.06;
        g.highlight_tint = float3(0.03, 0.012, -0.03);
        break;
    case 2: // Cool: a crisp, clear morning. The reverse, and a touch less colour.
        g.slope = float3(0.94, 1.0, 1.07);
        g.power = float3(1.04, 1.0, 0.97);
        g.saturation = 0.96;
        g.shadow_tint = float3(-0.01, 0.0, 0.02);
        break;
    case 3: // Film: lifted, teal shadows, warm highlights, softer colour.
        g.slope = float3(0.97, 0.96, 0.95);
        g.offset = float3(0.025, 0.03, 0.035);
        g.power = float3(1.08, 1.06, 1.04);
        g.saturation = 0.88;
        g.shadow_tint = float3(-0.02, 0.01, 0.025);
        g.highlight_tint = float3(0.03, 0.015, -0.02);
        break;
    case 4: // Vivid: more contrast and colour, for screenshots.
        g.slope = 1.06;
        g.offset = -0.02;
        g.power = 1.06;
        g.saturation = 1.28;
        break;
    default:
        break;
    }
    return g;
}

float3 apply_grade(float3 display, Grade g)
{
    float3 c = pow(max(display * g.slope + g.offset, 0.0), g.power);
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    c = l + (c - l) * g.saturation;
    float shadows = 1.0 - smoothstep(0.0, 0.5, l);
    float highlights = smoothstep(0.5, 1.0, l);
    c += g.shadow_tint * shadows + g.highlight_tint * highlights;
    return saturate(c);
}

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    // The game's frame after the anti-aliasing resolve (`aa_fxaa`, then
    // `aa_temporal`; `game_color` itself, to f16 precision, at `aa_strength` 0).
    float3 display = aa_history.Sample(input.uv).rgb;
    float depth = game_depth.Sample(input.uv).r;
    float ao = is_sky(depth) ? 1.0 : ao_upsample(ao_history, ao_depth_history, input.uv, linearize_depth(depth));
    float3 glow = bloom.Sample(input.uv).rgb;

    float3 color = pow(max(display, 0.0), DISPLAY_GAMMA);

    float surface = 1.0 - sky_mask(depth);
    float brightness = saturate(luma(color) * 1.6);
    float strength = settings.ao_intensity * surface * lerp(1.0, AO_HIGHLIGHT_KEEP, brightness);
    color *= lerp(1.0, ao, strength);

    // Eye adaptation. `exposure` is one number, at texel (0, 0) (see
    // exposure.slang); `exposure_adapt` scales it in log space, so 0 is
    // exactly 1.0 and 1 is the adapted value, both inside [0.8, 1.5].
    // Darkening is a plain multiply: it cannot blow anything out. Brightening
    // goes through a shoulder that is the full gain at black and exactly 1.0
    // at luminance 1, so a cave brightens while the torch in it, or the
    // daylight at its mouth, does not clip. Applied before the bloom and its
    // roll-off, on the frame's own light only.
    uint exposure_width, exposure_height;
    exposure.GetDimensions(exposure_width, exposure_height);
    float adapted = exposure.Sample(0.5 / float2(exposure_width, exposure_height)).r;
    float gain = adapted > 0.0 ? exp2(settings.exposure_adapt * log2(adapted)) : 1.0;
    if (gain > 1.0)
        color *= gain / (1.0 + (gain - 1.0) * saturate(luma(color)));
    else
        color *= gain;

    // Light shafts: already occluded, faded and scaled for the light's
    // position and elevation by the passes that made them; here they only
    // take the light's colour and the pack's dial.
    float shaft = shafts.Sample(input.uv).r;
    color += shaft * shaft_tint(shaft_light()) * settings.shaft_intensity;

    // Bloom adds energy; roll it into the top end instead of clipping it.
    color += glow * settings.bloom_intensity;
    color = color / (1.0 + max(color - 1.0, 0.0));

    float2 texel = float2(ddx(input.uv).x, ddy(input.uv).y);
    float aspect = texel.y / max(texel.x, 1e-8);
    float2 centred = (input.uv - 0.5) * float2(aspect, 1.0);
    float radius = length(centred) / max(0.5 * sqrt(aspect * aspect + 1.0), 1e-6);
    color *= 1.0 - VIGNETTE_STRENGTH * smoothstep(VIGNETTE_START, 1.0, radius);

    color = pow(saturate(color), 1.0 / DISPLAY_GAMMA);

    float grade_strength = saturate(settings.grade_strength);
    if (settings.grade > 0 && settings.grade < GRADE_COUNT && grade_strength > 0.0)
        color = lerp(color, apply_grade(color, grade_preset(settings.grade)), grade_strength);

    float dither = (hash_pixel(uint2(input.position.xy)) - 0.5) / 255.0;
    color += dither;

    return scrub_rgba(color, 1.0);
}
