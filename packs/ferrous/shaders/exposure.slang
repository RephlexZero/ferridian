// Eye adaptation: how bright is the frame, and what exposure should the
// composite apply, eased in over time.
//
// MEASURING. The bloom pyramid already reduces the frame. `bloom_prefilter`
// writes the frame's display-space luminance into the alpha channel of
// `bloom_down` (the colour channels carry the thresholded glow; the alpha
// was a constant 1.0 nobody read), and every `bloom_down<k>` averages alpha
// along with colour. So the smallest level, `bloom_down_mip5`, holds the
// frame's brightness averaged over 64x64-pixel blocks: 30x17 texels at
// 1080p. This pass averages that with an 8x8 grid of bilinear taps. No pass
// of its own for the reduction, and no extra read of `game_color`.
//
// Display-space (gamma-encoded) luminance, not linear: averaged in linear
// light, a little bright sky outweighs a whole dark cave and the cave never
// brightens; averaged in display space, each pixel counts roughly as bright
// as it looks.
//
// TARGET. Ordinary daylight is the look the geometry stage chose, so it is
// left alone: inside a dead band of mean display luminance
// [ADAPT_DARK_KEY, ADAPT_BRIGHT_KEY] the target exposure is exactly 1.0.
// Outside it, the target meets the frame halfway (in log terms, on screen)
// toward the band's nearer edge, and is clamped to [EXPOSURE_MIN,
// EXPOSURE_MAX]: a cave or a night gets at most 1.5x, a snowfield or a sky
// filling the view at least 0.8x. Keep it mild, not a camera auto-exposure.
//
// EASING. The result is a `history` resource: next frame reads it back as
// `prev_exposure` and moves from it toward the new target, with a rate from
// real elapsed time. The contract carries no frame time, only
// `time_seconds`, so the history keeps `frac(time_seconds)` alongside the
// exposure and the next frame takes the difference (wrapping at 1 s; a step
// longer than `ADAPT_MAX_STEP` is clamped). A paused game, or a test that
// never advances time, does not adapt at all past the first frame, which is
// exactly right. The first frame, reading the zero-cleared history, snaps
// straight to the target: there is nothing to ease from.
//
// The exposure is one number, but a pass cannot write less than a quarter
// of the frame. Only texel (0, 0) does any work; every other texel returns
// at once, a uniform branch on a GPU and so close to free. `composite`
// reads texel (0, 0) back with a nearest filter.
//
// History layout (`rgba16f`): r = exposure, rounded down to a 1/512 grid
// (always >= EXPOSURE_MIN > 0 once written, so 0 means "no history yet");
// g = frac(time_seconds) when written; b = what that rounding left over.
//
// That last channel is not fussiness. At 60 Hz one frame moves the
// exposure 1% (brightening) to 3% (darkening) of the remaining distance,
// and f16 near 1.0 resolves about 0.05%. So once the remaining distance falls
// below a few percent, every step rounds back to the value it started from
// and the ease stalls short of its target, for good. So r holds the value
// on a 1/512 grid, which f16 stores exactly anywhere in [0.5, 2), and b
// holds the remainder, below 1/512, which f16 stores to about 1e-6. (Not
// `f32tof16`: that drags the Float16 and Int16 capabilities into the
// module, which a device need not support.)

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D bloom_down_mip5;
[[vk::binding(1, 0)]]
Sampler2D prev_exposure;

static const float ADAPT_DARK_KEY = 0.3;
static const float ADAPT_BRIGHT_KEY = 0.75;
// 2.2 * 0.5: half the way to the band's edge, measured on screen.
static const float ADAPT_RESPONSE = 1.1;
static const float EXPOSURE_MIN = 0.8;
static const float EXPOSURE_MAX = 1.5;
// Time constants, in seconds. Eyes close down for glare faster than they
// open up for the dark, and so does this.
static const float ADAPT_TAU_DARKEN = 0.6;
static const float ADAPT_TAU_BRIGHTEN = 1.6;
static const float ADAPT_MAX_STEP = 0.25;
static const int METER_GRID = 8;

float2 texel_zero_uv(Sampler2D image)
{
    uint width, height;
    image.GetDimensions(width, height);
    return 0.5 / float2(width, height);
}

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    if (any(uint2(input.position.xy) != uint2(0, 0)))
        return float4(0.0, 0.0, 0.0, 1.0);

    float mean = 0.0;
    for (int y = 0; y < METER_GRID; y++)
    {
        for (int x = 0; x < METER_GRID; x++)
        {
            float2 uv = (float2(x, y) + 0.5) / float(METER_GRID);
            mean += bloom_down_mip5.Sample(uv).a;
        }
    }
    mean = max(mean / float(METER_GRID * METER_GRID), 1e-3);

    float key = clamp(mean, ADAPT_DARK_KEY, ADAPT_BRIGHT_KEY);
    float target = clamp(pow(key / mean, ADAPT_RESPONSE), EXPOSURE_MIN, EXPOSURE_MAX);

    float now = frac(camera.time_seconds);
    float4 previous = prev_exposure.Sample(texel_zero_uv(prev_exposure));
    float exposure = target;
    if (previous.r > 0.0)
    {
        float previous_exposure = previous.r + previous.b;
        float elapsed = now - previous.g;
        if (elapsed < 0.0)
            elapsed += 1.0;
        elapsed = min(elapsed, ADAPT_MAX_STEP);
        float tau = target < previous_exposure ? ADAPT_TAU_DARKEN : ADAPT_TAU_BRIGHTEN;
        float rate = 1.0 - exp(-elapsed / tau);
        exposure = exp2(lerp(log2(previous_exposure), log2(target), rate));
    }
    exposure = clamp(exposure, EXPOSURE_MIN, EXPOSURE_MAX);
    float stored = floor(exposure * 512.0) / 512.0;
    return scrub_rgba(float3(stored, now, exposure - stored), 1.0);
}
