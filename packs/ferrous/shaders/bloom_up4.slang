// Level 4 of the bloom upsample pyramid, `bloom_mip4`: this level of the
// downsample pyramid (`bloom_down_mip4`) plus a tent-filtered upsample of the
// downsample pyramid's deepest level, 5 (`bloom_down_mip5`). Run from the
// bottom up, each level carries every deeper level's halo on top of its own,
// so this level holds the sum of levels 4 and 5. pyramid.slang has the filter
// and the reasoning; this file only binds the two levels by name.

#include "fullscreen.slang"
#include "common.slang"
#include "pyramid.slang"

[[vk::binding(0, 0)]]
Sampler2D bloom_down_mip4;
[[vk::binding(1, 0)]]
Sampler2D bloom_down_mip5;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float3 sum = bloom_down_mip4.Sample(input.uv).rgb + upsample_tent(bloom_down_mip5, input.uv);
    return scrub_rgba(sum, 1.0);
}
