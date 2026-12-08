// Level 0 of the bloom upsample pyramid, and the glow `composite` reads:
// `bloom` (half resolution) is this level of the downsample pyramid
// (`bloom_down`) plus a tent-filtered upsample of upsample level 1
// (`bloom_mip1`), which already holds the sum of every deeper level.
//
// The sum covers all six levels, so it is divided by BLOOM_LEVELS to bring
// it back to one level's brightness. Each level of the downsample pyramid
// carries the same total energy as the bright pass (a downsample averages,
// it does not lose or add light), so the average is an energy-preserving
// blend of a sharp core and five progressively wider halos. That keeps
// `bloom_intensity` meaning roughly what it meant for the single blur this
// replaced.

#include "fullscreen.slang"
#include "common.slang"
#include "pyramid.slang"

[[vk::binding(0, 0)]]
Sampler2D bloom_down;
[[vk::binding(1, 0)]]
Sampler2D bloom_mip1;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float3 sum = bloom_down.Sample(input.uv).rgb + upsample_tent(bloom_mip1, input.uv);
    return scrub_rgba(sum / BLOOM_LEVELS, 1.0);
}
