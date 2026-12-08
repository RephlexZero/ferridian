// Light shafts, step 2 of 2: a radial blur of `shaft_mask` toward the
// light's screen position.
//
// Each pixel walks a straight line from itself to the light (the sun, or the
// moon at night; see `shaft_light` in common.slang), summing the mask along
// the way with a weight that decays per step. Open sky near the light lands
// in many pixels' walks and becomes a ray; a tree or a ridge in front of it
// is a run of zeros in those walks and becomes the dark streak between rays.
// Pixels near the light gather almost all their taps from the bright lobe;
// pixels far from it spread the same tap count over a long line and the
// decayed tail barely reaches the lobe, so the shafts thin out with distance
// on their own.
//
// The result is scaled by `shaft_visibility`: zero with the light behind the
// camera or far off axis, fading as it leaves the frame, fading at the
// horizon, and reduced for the moon. When that is zero this pass writes zero
// without marching at all.
//
// Banding: twenty taps over a long line would draw twenty visible copies of
// the lobe. The march starts at a per-pixel offset of up to one step
// (`hash_pixel`), which turns the copies into fine noise; the bilinear
// upsample in `composite` softens it further. `hash_pixel` rather than its
// per-frame sibling, for the same reason the composite's own dither uses it:
// nothing downstream accumulates this, so a time-varying offset would shimmer.
//
// Half resolution (`scale = "half"`): a ray's edges are soft, but a
// quarter-res march visibly stair-steps them when it is upsampled four times
// over. `r16_float`: a single scalar, and a smooth one that 8 bits would
// band.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D shaft_mask;

static const int SHAFT_SAMPLES = 20;
// Fraction of the way to the light the march covers. Below 1 so the walk
// stops just short of the light instead of piling its last taps on it.
static const float SHAFT_DENSITY = 0.9;
// Per-step weight decay, starting from the pixel's own end of the walk.
static const float SHAFT_DECAY = 0.95;
// Overall gain, so a pixel right beside an unoccluded light reads about 1.
static const float SHAFT_GAIN = 1.6;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    ShaftLight light = shaft_light();
    float2 light_uv;
    float visibility = shaft_visibility(light, light_uv);
    if (!(visibility > 0.0))
        return float4(0.0, 0.0, 0.0, 1.0);

    float2 step = (light_uv - input.uv) * (SHAFT_DENSITY / float(SHAFT_SAMPLES));
    float2 uv = input.uv + step * hash_pixel(uint2(input.position.xy));
    float weight = 1.0;
    float sum = 0.0;
    for (int i = 0; i < SHAFT_SAMPLES; i++)
    {
        // Taps that run off the frame (toward a light just outside it) read
        // nothing, rather than the clamped edge texel repeated.
        bool inside = all(uv >= 0.0) && all(uv <= 1.0);
        sum += inside ? shaft_mask.Sample(uv).r * weight : 0.0;
        weight *= SHAFT_DECAY;
        uv += step;
    }

    float shaft = sum * (SHAFT_GAIN / float(SHAFT_SAMPLES)) * visibility;
    return scrub_rgba(float3(shaft, shaft, shaft), 1.0);
}
