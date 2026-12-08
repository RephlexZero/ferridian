// Vertical half of the separable cross-bilateral AO blur. See ao_blur_h.slang
// — and ao_blur.slang's note on why running two 1D bilateral passes is an
// approximation of the 2D kernel rather than an exact decomposition of it.

#include "fullscreen.slang"
#include "common.slang"
#include "ao_blur.slang"

[[vk::binding(0, 0)]]
Sampler2D ao_blurred_h;
// Re-read from `ao_depth_history`, not from anything the horizontal pass produced:
// the edge signal must stay the original, unfiltered depth, or the second
// pass would be stopping on edges the first pass had already softened.
[[vk::binding(1, 0)]]
Sampler2D ao_depth_history;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float2 texel = float2(ddx(input.uv).x, ddy(input.uv).y);
    float ao = ao_bilateral_blur(ao_blurred_h, ao_depth_history, input.uv, float2(0.0, 1.0), texel);
    return scrub_rgba(ao.xxx, 1.0);
}
