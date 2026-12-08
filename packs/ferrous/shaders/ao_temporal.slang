// Temporal accumulation of the AO estimate: the Tier 2 item
// `QUALITY-ROADMAP.md` calls "the single highest-leverage item on this
// page". Every screen-space estimate this pack makes used to be paid for in
// full, every frame, from scratch. This spreads the same (now smaller — see
// `ssao.slang`'s own retuning note) per-frame sample budget over several
// frames instead, using the history-buffer mechanism
// (`docs/src/internals/pack-capabilities.md`'s "Temporal capability"
// section) and the reprojection this pack's `common.slang` now provides
// (`reproject_to_previous_frame`).
//
// ---------------------------------------------------------------------------
// CAMERA-ONLY MOTION
// ---------------------------------------------------------------------------
// `reproject_to_previous_frame` corrects for the camera's own motion between
// frames — exactly, for rotation and translation alike, now that the
// contract publishes last frame's camera position as well as last frame's
// view-projection. It has no way to correct for anything else moving.
// An entity that walks across the frame carries no per-object motion vector
// — this engine has no G-buffer to derive one from
// (`docs/src/internals/pack-capabilities.md`) — so its occlusion history
// reprojects as if it were part of the static world and will visibly
// ghost/smear behind it for a few frames while the exponential moving
// average below catches up. This is a stated, permanent limitation of
// screen-space-only reprojection in an engine with no per-object motion
// vectors, not a bug to chase here.
//
// ---------------------------------------------------------------------------
// REJECTION
// ---------------------------------------------------------------------------
// Naive accumulation without rejection is *worse* than no accumulation: it
// smears occlusion across a disocclusion (something that just became
// visible, or something that just moved in front of — or out from behind —
// something else) for as long as the blend keeps remembering the wrong
// surface. Two independent checks, either one enough to fall back to this
// frame's own estimate alone:
//
//   1. The reprojected uv falls outside the frame, or behind the previous
//      camera (`Reprojection::valid`, computed by
//      `reproject_to_previous_frame`) — nothing sane to read.
//   2. The depth this same point is *expected* to have had last frame
//      (`Reprojection::expected_linear_depth`, computed from this frame's
//      own reconstruction) disagrees with what was *actually* there last
//      frame (`ao_temporal_depth.slang`'s stashed value, read back through
//      `prev_ao_depth_history`) by more than `ao_edge_limit` — this pack's
//      one shared "same surface" test (`common.slang`), reused rather than
//      inventing a second threshold, exactly as the task calibrating this
//      change asked for.
//
// A first frame ever — nothing written to `prev_ao_depth_history` yet, so it
// reads the engine's zero-cleared sentinel — fails check 2 outright (a real
// stashed linear depth is always > 0), so frame one degrades to exactly this
// frame's own estimate with no special-casing needed: the same code path
// that rejects a disocclusion also, for free, rejects "there is no history
// yet".
//
// ---------------------------------------------------------------------------
// THE BLEND
// ---------------------------------------------------------------------------
// A plain exponential moving average, not a bounded-history box filter: one
// blend weight, no per-pixel frame counter to maintain (this engine's
// history mechanism keeps exactly one previous value, not a ring buffer),
// and it already has the right shape — heavily weighted toward the
// long-run average once converged, responsive again immediately after a
// reject (which resets to this frame's estimate outright, carrying no
// residue of the rejected history forward).

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D ao_blurred;
[[vk::binding(1, 0)]]
Sampler2D game_depth;
[[vk::binding(2, 0)]]
Sampler2D prev_ao_history;
[[vk::binding(3, 0)]]
Sampler2D prev_ao_depth_history;

// How much of the accumulated history survives each frame. 0.9 gives an
// effective window of about nineteen independent frames
// ((1 + w) / (1 - w), the variance-equivalent length of an EMA) — enough to
// take `ssao.slang`'s six-tap-per-frame estimate to a converged quality
// competitive with a single-frame estimate an order of magnitude more
// expensive, without lagging so far behind a genuinely-changing occlusion
// (a moving player-held light, a door swinging) that it reads as sluggish.
static const float HISTORY_WEIGHT = 0.9;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    // Half resolution: depth, and so the reprojection, at the
    // full-resolution texel this texel's occlusion is for (`ao_half_res_uv`).
    float2 texel = float2(ddx(input.uv).x, ddy(input.uv).y);
    float2 uv = ao_half_res_uv(input.uv, texel);
    float depth = game_depth.Sample(uv).r;
    float current_ao = ao_blurred.Sample(input.uv).r;

    // Sky has no surface to accumulate anything about, and no depth this
    // pass could sanely reproject from — `composite` already gates AO off
    // the sky via `sky_mask`, this is just staying out of that decision's
    // way rather than feeding it a reprojected garbage value.
    if (is_sky(depth))
        return scrub_rgba(current_ao.xxx, 1.0);

    Reprojection reproj = reproject_to_previous_frame(uv, depth);

    float blended = current_ao;
    if (reproj.valid)
    {
        float prev_depth = prev_ao_depth_history.Sample(reproj.uv).r;
        // `prev_depth <= 0.0` covers two cases at once, both meaning
        // "nothing usable": the engine's zero-cleared sentinel (frame one,
        // or right after a hot reload) and `ao_temporal_depth.slang`'s own
        // sky sentinel (reprojecting onto what used to be empty sky).
        bool has_history = prev_depth > 0.0;
        float edge_limit = ao_edge_limit(reproj.expected_linear_depth);
        bool same_surface = abs(prev_depth - reproj.expected_linear_depth) <= edge_limit;
        if (has_history && same_surface)
        {
            float prev_ao = prev_ao_history.Sample(reproj.uv).r;
            blended = lerp(current_ao, prev_ao, HISTORY_WEIGHT);
        }
    }

    return scrub_rgba(blended.xxx, 1.0);
}
