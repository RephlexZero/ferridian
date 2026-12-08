// Deferred-style lighting over the intercepted frame: reconstruct a G-buffer
// (view-space position from depth, face normal via `reconstruct_normal`'s
// depth-discontinuity-guarded derivatives — see common.slang for why a plain
// ddx/ddy normal speckles black across alpha-tested foliage edges), then
// relight with a sun + sky-ambient split modulated by the shadows pass.
// Ambient is `sky_ambient` (common.slang) keyed on sun elevation, not a flat
// constant, so night has a legible coloured floor instead of near-black; a
// true material G-buffer and lightmap-aware ambient arrive with the layer's
// render-target taps.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;
[[vk::binding(1, 0)]]
Sampler2D game_depth;
[[vk::binding(2, 0)]]
Sampler2D shadow_mask;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float3 albedo = game_color.Sample(input.uv).rgb;
    // `ddx`/`ddy` of `input.uv` (not of position) are safe to use as a texel
    // step: uv is a plain linear interpolant across the fullscreen triangle
    // with no depth dependency, so unlike position it has no discontinuity
    // to hide at an alpha-tested edge.
    float2 texel = abs(float2(ddx(input.uv).x, ddy(input.uv).y));
    float3 normal = reconstruct_normal(game_depth, input.uv, texel);
    float shadow = shadow_mask.Sample(input.uv).r;

    float sun = max(dot(normal, camera.sun_direction), 0.0) * shadow;
    float3 ambient = sky_ambient(camera.sun_direction.y);
    float3 lit = albedo * (ambient + 0.75 * sun);
    return float4(lit, 1.0);
}
