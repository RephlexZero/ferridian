// Level 5 of the bloom downsample pyramid: a 13-tap downsample of level 4
// (`bloom_down_mip4`) into `bloom_down_mip5`. The filter, and why the pyramid
// is built from it, is in pyramid.slang. This file exists only to bind level 4
// by name, since descriptors bind by name and a pass cannot take its level as
// a parameter. No Karis average this far down (see `downsample_13`).

#include "fullscreen.slang"
#include "common.slang"
#include "pyramid.slang"

[[vk::binding(0, 0)]]
Sampler2D bloom_down_mip4;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float4 level = downsample_13(bloom_down_mip4, input.uv, false);
    return scrub_rgba(level.rgb, level.a);
}
