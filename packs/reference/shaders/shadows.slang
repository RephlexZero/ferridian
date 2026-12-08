// Screen-space contact shadows: march from each pixel toward the sun and
// darken where nearer geometry occludes the ray. This produces the shadow
// term the deferred and volumetric passes consume; real cascaded shadow maps
// arrive once the layer taps the game's own shadow pass.
//
// A sky pixel has no surface, so "is this point occluded" has no meaning to
// ask in the first place — the march below is written for a real point with
// a real distance to the sun, and marching it over sky's constant clear-value
// depth is exactly the same category of mistake `volumetric.slang` made
// (README follow-up): `expectedZ` assumes the ray gets closer to the sun
// every step, which is meaningless for a plateau with nothing to march
// across, and at some sun elevations that mismatch between `expectedZ` and
// the (constant) sampled depth satisfies this loop's own occlusion test —
// discovered empirically (`crates/testkit/tests/pack_exec.rs`'s constant-
// depth sky fixture): a sun moderately below the horizon makes the *entire*
// sky spuriously self-occlude, zeroing `shadow_mask` there and, with it, the
// volumetric pass's sunlight term — the real reason the live harness showed
// solid black sky rather than the flat-beige the fog bug alone predicts.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D game_depth;

static const uint MARCH_STEPS = 12;
// March length in uv units and the view-space band in which a nearer sample
// counts as an occluder rather than unrelated geometry.
static const float MARCH_LENGTH = 0.08;
static const float THICKNESS = 0.5;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float rawDepth = game_depth.Sample(input.uv).r;
    if (is_sky_depth(rawDepth))
    {
        // No surface, so nothing to occlude: full visibility, not "found no
        // occluder along the march" (there is no march to run at all).
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    float3 origin = view_position(input.uv, rawDepth);

    // Screen-space direction toward the sun. This used to be a proxy built
    // from the world-space sun, because the contract carried nothing else:
    // first `float2(x, -z)`, which was degenerate — Minecraft's sky rotates
    // about the horizon axis, so the sun's world path lies entirely in the
    // x-y plane and `sun_direction.z` is hardcoded to exactly 0 at the
    // source, collapsing that expression to roughly `(+-1, 0)` and sending
    // the march exactly horizontal across the screen — and then `-y`, which
    // at least tilted with sun elevation. Both shared the defect that
    // actually mattered: neither depended on where the camera was looking,
    // so turning the player left the shadows marching the same way.
    //
    // The contract now publishes the sun already rotated into view space, so
    // the proxy is gone. `(x, -y)` of that vector is the real screen
    // direction toward the sun (screen +Y runs down, view +Y is up), and it
    // swings with the camera as it should.
    float2 sunScreen = float2(camera.sun_view_direction.x, -camera.sun_view_direction.y);
    float sunScreenLen = length(sunScreen);
    if (!(sunScreenLen > 1e-3))
    {
        // The sun is close enough to the view axis that its screen direction
        // is noise. There is nothing meaningful to march along, so report
        // lit rather than marching in an arbitrary direction.
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    float2 stepUv = (sunScreen / sunScreenLen) * (MARCH_LENGTH / float(MARCH_STEPS));
    // Per-step view-depth change along the ray. `linearize_depth` (and so
    // `origin.z`) is a positive distance from the camera, and `expectedZ`
    // below *subtracts* `rise`, so `rise` is the depth the ray loses per
    // step. View space looks down -Z, so a sun in front of the camera has
    // `sun_view_direction.z < 0`: the ray recedes as it marches toward it,
    // which is a negative loss, and the expression below is negative there.
    // A sun behind the camera flips it. That front/behind distinction is
    // exactly what a packed 2-component screen direction would have thrown
    // away. Clamped because the ratio diverges as the sun nears the view
    // axis, where the direction it divides by is already degenerate.
    float rise = clamp(camera.sun_view_direction.z / sunScreenLen, -4.0, 4.0) * THICKNESS;

    float visibility = 1.0;
    for (uint i = 1; i <= MARCH_STEPS; ++i)
    {
        float2 uv = input.uv + stepUv * float(i);
        if (any(uv < 0.0) || any(uv > 1.0))
            break;
        float sampleZ = linearize_depth(game_depth.Sample(uv).r);
        float expectedZ = origin.z - rise * float(i);
        if (sampleZ < expectedZ - 0.02 && expectedZ - sampleZ < THICKNESS)
        {
            visibility = 0.0;
            break;
        }
    }
    return float4(visibility.xxx, 1.0);
}
