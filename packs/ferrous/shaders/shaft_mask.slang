// Light shafts, step 1 of 2: the occlusion mask the radial blur smears.
//
// Screen-space "god rays" in the spirit of BSL's light shafts, and of the
// classic radial-blur post effect they descend from (GPU Gems 3, ch. 13).
// BSL marches its shadow map for true volumetric light; this pack's post
// chain has no shadow map to march (the geometry stage keeps it), so it does
// the screen-space version: find what on screen is open, bright sky near the
// light, then let `shafts.slang` blur that toward the light's screen
// position. Wherever terrain or leaves stand in front of the sky the mask is
// zero, and that gap is what turns into a shadow streak between the rays.
//
// The mask is the product of three things, per tap:
//
// * `sky_mask(game_depth)`: only sky can emit. Geometry occludes, however
//   bright it is, so a sunlit wall never throws shafts of its own.
// * a soft brightness knee on `game_color` (linear light): the sun disc and
//   the glare around it pass, a dim dusk or night sky mostly does not.
// * an angular lobe around the light: the shafts come from the light, not
//   from every bright patch of sky. Without it a bright cloud on the far
//   side of the screen would streak too, toward a sun it is nowhere near.
//
// Quarter resolution (`scale = "quarter"`): the blur that reads this is a
// smear by construction, and nothing about a shaft needs more. Each output
// texel covers a 4x4 block of the frame, so it takes four taps, one per 2x2
// quad of that block: a bilinear colour tap at the quad's centre (averaging
// all four of its texels) and a depth tap inside it. A leaf a single pixel
// across still dims its block by a quarter rather than vanishing.
//
// `r8_unorm`: a 0..1 mask, read back by a blur that averages twenty taps of
// it, so 8 bits is plenty.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;
[[vk::binding(1, 0)]]
Sampler2D game_depth;

// The brightness knee, in linear luminance. A clear noon sky in this pack's
// geometry stage sits around 0.45; the sun disc near 1.0.
static const float SHAFT_BRIGHT_LOW = 0.3;
static const float SHAFT_BRIGHT_HIGH = 0.9;
// Width of the angular lobe: `exp((cos(angle) - 1) * k)`. At k = 14, half
// strength is reached about 18 degrees from the light, and 4% at 33.
static const float SHAFT_LOBE = 14.0;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    ShaftLight light = shaft_light();
    float2 light_uv;
    if (!(shaft_visibility(light, light_uv) > 0.0))
        return float4(0.0, 0.0, 0.0, 1.0);

    uint width, height;
    game_depth.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);

    float open_bright = 0.0;
    [unroll]
    for (int i = 0; i < 4; i++)
    {
        float2 offset = float2((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0);
        float2 uv = input.uv + offset * texel;
        float3 color = pow(max(game_color.Sample(uv).rgb, 0.0), 2.2);
        // A quarter-texel nudge keeps the nearest-filtered depth tap off the
        // exact texel corner the colour tap sits on, so which of the quad's
        // four texels it reads is not left to the rasteriser's tie-break.
        float depth = game_depth.Sample(uv + texel * 0.25).r;
        open_bright += sky_mask(depth) * smoothstep(SHAFT_BRIGHT_LOW, SHAFT_BRIGHT_HIGH, luma(color));
    }
    open_bright *= 0.25;

    // This texel's view ray. `view_position` at the near plane (reversed-Z
    // depth 1.0) gives a point on it; its direction is all that is needed.
    float3 ray = normalize(view_position(input.uv, 1.0));
    float lobe = exp((dot(ray, light.view_dir) - 1.0) * SHAFT_LOBE);

    float mask = open_bright * lobe;
    return scrub_rgba(float3(mask, mask, mask), 1.0);
}
