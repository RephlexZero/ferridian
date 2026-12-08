// Bright pass and first downsample: isolate what should glow, and write it
// as level 0 of the bloom pyramid (`bloom_down`, half resolution).
//
// The threshold is applied here, once, before any spreading. Every later
// level only filters what this pass let through. Thresholding again at every
// level would change the pyramid's shape and cost the knee maths six times
// over.
//
// The input is already low-dynamic-range: `game_color` is Minecraft's
// composited 8-bit-ish output, so there is no headroom above 1.0 to extract
// the way a scene-referred renderer would. The threshold therefore sits
// inside the displayable range, and the soft knee matters more than usual.
// A hard threshold on LDR input produces a visible contour around every
// bright region as it crosses the cut.
//
// ---------------------------------------------------------------------------
// THE DOWNSAMPLE
// ---------------------------------------------------------------------------
// `game_color` is full resolution and this pass runs at half (the manifest's
// `scale = "half"` on `bloom_down`), so every output texel stands for a 2x2
// block of `game_color`. This is the 13-tap downsample from pyramid.slang, with
// the Karis average switched on. A plain 2x2 average would let one
// overexposed pixel, such as a torch flame or the sun disc's rim, light its
// whole block at full strength. Every later level would then halve that
// block and grow it again, and the result is a flickering square. The Karis
// weighting (1 / (1 + luma) per box) caps how much any one box can pull the
// average up. It is only needed here, on the first step, where such isolated
// pixels still exist. pyramid.slang has the full reasoning.
//
// The `filters = { game_color = "linear" }` line in the manifest is load-bearing.
// Every one of the 13 taps relies on the bilinear filter averaging four
// texels at once. With `nearest` each tap reads a single texel, the filter
// collapses into a sparse point-sample pattern, and a bright pixel that falls
// between the taps is dropped from the bloom entirely.

#include "fullscreen.slang"
#include "common.slang"
#include "pyramid.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;

// Above this luminance a pixel contributes; the knee is the width of the
// quadratic ramp straddling it. Structural to the knee's own shape (the
// polynomial below is built around this specific pair), not an independent
// strength dial, so both stay `static const` rather than becoming declared
// constants — `bloom_intensity` in composite.slang is the pack's actual
// "how much bloom" knob.
// `game_color` is display-referred (gamma-encoded, tonemapped), so the
// threshold is applied after converting back to linear light: 0.55 linear is
// about 0.76 on screen — above a clear noon sky, below the sun, specular
// glints, torches and lava.
static const float BLOOM_THRESHOLD = 0.55;
static const float BLOOM_KNEE = 0.2;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float3 display = downsample_13(game_color, input.uv, true).rgb;
    float3 color = pow(max(display, 0.0), 2.2);
    float l = luma(color);

    // Quadratic knee: zero below threshold-knee, quadratic through the knee,
    // linear above threshold+knee, and C1 continuous at both joins.
    float soft = clamp(l - BLOOM_THRESHOLD + BLOOM_KNEE, 0.0, 2.0 * BLOOM_KNEE);
    soft = soft * soft / (4.0 * BLOOM_KNEE + 1e-5);
    float contribution = max(soft, l - BLOOM_THRESHOLD) / max(l, 1e-4);

    // Alpha: the block's unthresholded display-space luminance, the meter
    // `exposure.slang` reads once `bloom_down1..5` have averaged it down to
    // the smallest level. Nothing else reads `bloom_down`'s alpha. The Karis
    // weights above lean it slightly toward the darker boxes, but only
    // within this pass's own 4x4-texel footprint, where a large bright or
    // dark area is uniform anyway; the meter's averages are not moved by it.
    return scrub_rgba(color * contribution, luma(saturate(display)));
}
