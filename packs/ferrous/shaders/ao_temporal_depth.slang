// Stashes this frame's own linear depth into a history buffer so next
// frame's `ao_temporal.slang` can tell whether the surface it reprojects
// onto is the same one that was actually there — the depth half of
// disocclusion rejection.
//
// A separate pass, rather than a second render target on `ao_temporal`
// itself (which already writes `ao_history`): this pack's history mechanism
// (`docs/src/internals/pack-capabilities.md`'s "Temporal capability"
// section) is GPU-proven for one history resource written by a pass at a
// time (`crates/testkit/tests/pack_history.rs`); combining a history output
// with MRT is a combination nothing in this codebase exercises yet, and this
// change does not want to be the first, silent user of it. Two small passes
// are one extra fullscreen triangle, not a real cost.
//
// `game_depth` is the only input this needs — depth alone is what the
// reprojection in `ao_temporal.slang` compares against, and this pass
// carries no occlusion value of its own.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D game_depth;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    // Half resolution, at the full-resolution texel `ssao` worked on (see
    // `ao_half_res_uv`): this is the depth `ao_blur_h`/`ao_blur_v` and
    // `composite`'s upsample weigh that texel's occlusion by.
    float2 texel = float2(ddx(input.uv).x, ddy(input.uv).y);
    float depth = game_depth.Sample(ao_half_res_uv(input.uv, texel)).r;
    // Sky writes the same 0.0 "nothing real here" sentinel the engine's own
    // zero-cleared history image reads on frame one, deliberately: sky has
    // no surface to speak of, and reprojecting onto what used to be sky must
    // never look like valid history the moment real geometry appears there
    // (a real stashed linear depth is always >= near_plane, hence > 0).
    //
    // NOT run through `scrub1`/`scrub_rgba`: those clamp to `SCRUB_CEILING`
    // (64.0), which is well inside ordinary Minecraft view distances — this
    // value is a linear-depth *measurement* `ao_temporal.slang` does
    // arithmetic on, not a colour, and clamping it would silently corrupt
    // the disocclusion check for anything beyond 64 view units. NaN is still
    // guarded explicitly, the same test `scrub1` itself uses.
    float stashed = is_sky(depth) ? 0.0 : linearize_depth(depth);
    if (!(stashed >= 0.0))
        stashed = 0.0;
    return float4(stashed, stashed, stashed, 1.0);
}
