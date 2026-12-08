// Horizontal half of the separable cross-bilateral AO blur. The kernel, and
// the argument for every choice in it, lives in ao_blur.slang; this file
// exists only to bind the right resources by name and pick the axis, because
// descriptors bind by name and there is no way to parameterise a pass.

#include "fullscreen.slang"
#include "common.slang"
#include "ao_blur.slang"

[[vk::binding(0, 0)]]
Sampler2D ao_mask;
// The second input is what makes this a *cross*-bilateral filter: the edge
// stopping term is read from a different image than the one being smoothed.
// Occlusion itself is a poor edge signal — two unrelated surfaces are often
// equally occluded — whereas depth says exactly where one surface stops.
// The half-resolution linear depth `ao_temporal_depth` wrote for this
// frame: the depth of the very texel each AO value is for (`ao_half_res_uv`),
// already linear, and an eighth of the full-resolution depth's bandwidth.
[[vk::binding(1, 0)]]
Sampler2D ao_depth_history;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    // uv is linear in screen space across a fullscreen triangle, so its
    // derivative is exactly one texel — and the only way this pass can learn
    // the frame's resolution, which the contract does not publish.
    float2 texel = float2(ddx(input.uv).x, ddy(input.uv).y);
    float ao = ao_bilateral_blur(ao_mask, ao_depth_history, input.uv, float2(1.0, 0.0), texel);
    return scrub_rgba(ao.xxx, 1.0);
}
