// Depth-only screen-space ambient occlusion.
//
// Depth-only because there is nothing else: no G-buffer, no normal buffer,
// no material tap. The surface normal has to be reconstructed from
// `game_depth` alone, and *how* it is reconstructed is the whole difficulty
// of this pass.
//
// ---------------------------------------------------------------------------
// WHY NOT `normalize(cross(ddy(p), ddx(p)))`
// ---------------------------------------------------------------------------
// That one-liner is what the reference pack does, and it fails twice on real
// frames:
//
//   1. **Alpha-test cutouts.** Depth is discontinuous across the edge of
//      every cutout quad — leaves, grass, fences. A 2x2 derivative quad
//      straddling such an edge differences two surfaces metres apart and
//      returns a garbage normal, which is the black stipple visible all over
//      the foliage in the live harness screenshots.
//
//   2. **Constant-depth regions.** Over the sky plateau both derivatives are
//      exactly zero, so it evaluates `normalize(0,0,0)` = NaN. An f16
//      attachment carries that NaN to the screen as black. That is why the
//      reference pack renders a real Minecraft sky pure black.
//
// This pass uses a guarded scheme instead. On each axis it takes *both*
// neighbours and keeps whichever one has the smaller linear-depth delta — on
// a silhouette or cutout edge, one neighbour is on this surface and the
// other is not, and the smaller delta is the one that is. The cross product's
// length is then checked before normalising, so the degenerate case returns
// unoccluded rather than NaN.
//
// ---------------------------------------------------------------------------
// WHY THAT GUARD ALONE IS NOT ENOUGH
// ---------------------------------------------------------------------------
// Measured on the reference pack's per-pixel cutout comb, the equivalent
// guard there rejected 41% of leaf pixels while the pixels it *did*
// reconstruct came out at a leaf-luma standard deviation of exactly 0.000.
// The guard was not failing to find edges. It was giving up while usable
// information was still one texel further out, and giving up on both axes
// whenever either one ran out of candidates.
//
// Both faults are present here, so both are fixed here, the same way. A leaf
// pixel whose two immediate neighbours along one axis are both off-surface
// usually has an on-surface neighbour two or three texels out — fine foliage
// breaks the mask up at pixel scale, it does not remove the surface — and
// every widened candidate is still depth-tested against `edge_limit`, so
// looking further can only find information the narrow search discarded. And
// losing the horizontal axis does not destroy the vertical one: a
// one-pixel-wide sliver of leaf, which widening genuinely cannot rescue,
// still has good neighbours above and below, and one tangent pins the normal
// to everything perpendicular to it.
//
// This pass was always less damaged by the fault than the reference pack's
// deferred lighting was, and it is worth being clear why: rejecting here
// returns *unoccluded*, and AO is a gain normalised to 1.0 in the open, so a
// rejected pixel lands on the value an unoccluded pixel would have had
// anyway. The reference pack instead substituted a fabricated view-ray normal
// and relit the pixel through it, which is a different shading function from
// the one its neighbours got. Same defect, quieter symptom — but a rejected
// pixel sitting at 1.0 among neighbours that are genuinely occluded is still
// a seam, so the search is worth widening here too.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D game_depth;

// `ao_radius` and `ao_strength` are pack-declared constants (`pack.toml`'s
// `[[constant]]` entries of the same name) rather than `static const`: both
// are purely cosmetic strength dials with an obvious default and an obvious
// safe range — "how big a crease has to be to register" and "how dark
// occlusion gets" — exactly what a future quality-settings surface would
// want to expose. See pack.toml's "Pack-declared constants" section for
// which of this pass's other constants stayed static and why (loop bounds
// and the edge-detection threshold shared with the AO blur did not qualify).
struct Settings
{
    float ao_radius;
    float ao_strength;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

// Halved from this pass's original 12. A twelve-tap single-frame estimate
// used to be the whole budget, spent fresh every frame; now `ao_temporal.slang`
// accumulates it, so the per-frame cost only has to be good enough to
// converge from, not good enough to stand alone. An exponential moving
// average with `HISTORY_WEIGHT = 0.9` (`ao_temporal.slang`) has an effective
// window of about nineteen independent draws once converged
// ((1+w)/(1-w) for the variance of an EMA), so six taps a frame settles
// toward roughly the noise level ~114 taps would give in one shot — a
// materially better converged estimate than the old twelve-tap frame ever
// was, for half the per-frame cost. See `crates/testkit/tests/pack_ferrous.rs`'s
// `ferrous_ao_temporal_accumulation_reduces_noise` for the measured before/
// after.
static const uint AO_SAMPLES = 6;

// ...but bounded in screen space at both ends, because every tap is a
// full-resolution fetch of `game_depth`, so a near-surface radius allowed to
// grow without limit would be both slow and undersampled. The engine's mip
// chains could now hold a depth pyramid to sample wide radii from, but this
// pack does not build one: hierarchical-depth AO would be a rewrite of this
// pass, not a retune of it.
//
// These stay `static const`: they bound `settings.ao_radius`'s own projection
// below, so if the declared constant's `max` (1.0) ever changes, these two
// are the values that would need re-deriving against it, not values a user
// would want to reach for independently.
//
// `AO_MAX_UV` widened from 0.05 to 0.075 (+50%) alongside the sample-count
// cut above: a wider radius with the old fixed tap budget would have looked
// visibly worse (the same twelve taps spread over more area is a sparser,
// noisier estimate), which is exactly why it was capped this tight in the
// first place. With accumulation absorbing the extra per-frame noise, the
// wider radius is now affordable and catches more of the ambient-occlusion
// creases a narrow radius simply cannot reach regardless of tap count.
static const float AO_MIN_UV = 0.004;
static const float AO_MAX_UV = 0.075;

// What counts as a different surface — `AO_EDGE_RELATIVE`/`AO_EDGE_ABSOLUTE`
// and the `ao_edge_limit` that combines them — lives in common.slang, because
// the AO blur that follows this pass has to make the identical judgement.
// Deliberately NOT a declared constant despite reading like one — see
// pack.toml's "Pack-declared constants" section for why.

// How far out to look for an on-surface neighbour before giving up on an
// axis. Three is where the returns stop on the reference pack's cutout comb;
// every tap it adds is still depth-tested, so a larger value would be safe
// but wasteful. Sizes a loop bound below (compile-time structural), not a
// value a range-checked default would help with, so this stays static too.
static const int AO_SEARCH_STEPS = 3;

// Occlusion below this angle is self-shadowing from reconstruction noise
// rather than real geometry — a small numerical bias tied to the
// reconstruction's own noise floor, not an independent look a pack author
// would tune, so it stays static alongside the search-step count above.
static const float AO_BIAS = 0.04;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    // One texel of this pass's own (half-resolution) target, exactly: uv is
    // linear in screen space across a fullscreen triangle, so its derivative
    // is the texel size. This is also how the pass learns the frame's
    // resolution — there is no resolution uniform in the contract.
    float2 texel = float2(ddx(input.uv).x, ddy(input.uv).y);
    // This pass runs at half resolution (pack.toml), and works on the
    // top-left full-resolution texel of its 2x2 block (`ao_half_res_uv`), so
    // every depth read below, the search's included, lands on a texel centre
    // and `ao_depth_history` describes the same point the occlusion is for.
    float2 uv = ao_half_res_uv(input.uv, texel);

    float depth = game_depth.Sample(uv).r;
    // Sky has no surface to occlude, and its constant-depth plateau is
    // exactly where the naive reconstruction produces NaN. Out first.
    if (is_sky(depth))
        return scrub_rgba(float3(1.0, 1.0, 1.0), 1.0);

    float3 origin = view_position(uv, depth);
    // A positive forward *distance*, not `origin.z` (which is negative —
    // `view_position` is now real, camera-looks-down-Z view space). See
    // `view_position`'s own doc for why this is `linearize_depth` directly
    // rather than `-origin.z`, though the two are identical.
    float centre_z = linearize_depth(depth);
    float edge_limit = ao_edge_limit(centre_z);

    // Guarded neighbour selection, one axis at a time, widening outward until
    // a candidate is on-surface. Both candidates are oriented the same way
    // (+x, +y) at every step so the cross product's sign does not depend on
    // which was chosen. The steps are full-resolution texels (half of this
    // pass's own): the nearest neighbours of the texel being reconstructed,
    // as they were when this pass ran at full resolution.
    float2 dx_uv = float2(0.5 * texel.x, 0.0);
    float2 dy_uv = float2(0.0, 0.5 * texel.y);

    float3 dx_vec = float3(0.0, 0.0, 0.0);
    float3 dy_vec = float3(0.0, 0.0, 0.0);
    bool have_dx = false;
    bool have_dy = false;

    for (int step = 1; step <= AO_SEARCH_STEPS; ++step)
    {
        float2 offset = dx_uv * float(step);
        float neg_d = game_depth.Sample(uv - offset).r;
        float pos_d = game_depth.Sample(uv + offset).r;
        float neg_delta = abs(linearize_depth(neg_d) - centre_z);
        float pos_delta = abs(linearize_depth(pos_d) - centre_z);
        bool use_neg = neg_delta < pos_delta;
        if (min(neg_delta, pos_delta) <= edge_limit)
        {
            dx_vec = use_neg ? (origin - view_position(uv - offset, neg_d))
                             : (view_position(uv + offset, pos_d) - origin);
            have_dx = true;
            break;
        }
    }

    for (int step = 1; step <= AO_SEARCH_STEPS; ++step)
    {
        float2 offset = dy_uv * float(step);
        float neg_d = game_depth.Sample(uv - offset).r;
        float pos_d = game_depth.Sample(uv + offset).r;
        float neg_delta = abs(linearize_depth(neg_d) - centre_z);
        float pos_delta = abs(linearize_depth(pos_d) - centre_z);
        bool use_neg = neg_delta < pos_delta;
        if (min(neg_delta, pos_delta) <= edge_limit)
        {
            dy_vec = use_neg ? (origin - view_position(uv - offset, neg_d))
                             : (view_position(uv + offset, pos_d) - origin);
            have_dy = true;
            break;
        }
    }

    // Both axes came back empty at every step out: this pixel sits on a
    // silhouette or a cutout edge and has no reconstructable normal at all.
    // Return unoccluded rather than inventing one.
    if (!have_dx && !have_dy)
        return scrub_rgba(float3(1.0, 1.0, 1.0), 1.0);

    float3 normal;
    if (have_dx && have_dy)
    {
        normal = cross(dy_vec, dx_vec);
    }
    else
    {
        // One axis survived. The normal is then only constrained to be
        // perpendicular to that tangent; of that family take the member
        // closest to the view axis, which is the same neutral assumption the
        // total rejection makes but with the direction we do know removed
        // from it rather than thrown away.
        float3 tangent = have_dx ? dx_vec : dy_vec;
        float tangent2 = dot(tangent, tangent);
        if (!(tangent2 > 1e-24))
            return scrub_rgba(float3(1.0, 1.0, 1.0), 1.0);
        // The camera looks down -Z (real view space, see `view_position`), so
        // a surface roughly facing the camera has a guessed normal roughly
        // pointing back along +Z.
        float3 view_axis = float3(0.0, 0.0, 1.0);
        normal = view_axis - tangent * (dot(view_axis, tangent) / tangent2);
    }

    float normal_len = length(normal);
    // `!(x > eps)` is true for NaN as well as for a zero-length cross
    // product, so this catches both degenerate cases in one test.
    if (!(normal_len > 1e-12))
        return scrub_rgba(float3(1.0, 1.0, 1.0), 1.0);
    normal /= normal_len;
    // Face the viewer. `origin` points from the eye to the surface, so a
    // front-facing normal opposes it.
    if (dot(normal, origin) > 0.0)
        normal = -normal;

    // Project the view-space radius into uv, using the camera's real
    // vertical focal length rather than the assumed-1.0 unit-focal proxy this
    // used to be. `camera.projection_matrix[1][1]` is exactly that focal term
    // (`f` in `ferridian_contract::perspective_reversed_z`'s derivation): for
    // a view-space offset `r` at forward distance `z`, the NDC offset is
    // `r * focal_y / z`, hence `r * focal_y / (2z)` in uv. This is exact for
    // the vertical axis and reused for the horizontal one too (as the old
    // proxy also did): the spiral below is a circle in uv space regardless,
    // which is itself an ellipse in view space whenever the aspect ratio
    // isn't 1:1 — a pre-existing approximation this pass has always made and
    // this change does not touch, only the magnitude that was wrong before.
    float focal_y = camera.projection_matrix[1][1];
    float radius_uv = clamp(settings.ao_radius * focal_y / (2.0 * centre_z), AO_MIN_UV, AO_MAX_UV);

    // Golden-angle spiral, rotated per pixel *and per frame*: a fixed spiral
    // produces visible pinwheel banding, and a pack cannot ship a blue-noise
    // texture to do better.
    //
    // The per-frame half of the rotation is the point of this whole change.
    // Rotating per pixel alone (the old behaviour) trades banding for
    // per-pixel noise that is IDENTICAL every single frame — accumulating
    // that in `ao_temporal.slang` would average ten copies of the exact same
    // six-tap estimate and converge on nothing, because there is no new
    // information in frame two that wasn't already in frame one. Folding a
    // frame-varying salt into the hash (`hash_pixel_frame`) makes each
    // frame's noise an independent draw, which is what accumulation needs to
    // have anything to average.
    //
    // `camera.time_seconds` is the only quantity in the contract that
    // changes from frame to frame in real play (there is no frame index or
    // seed — see `docs/src/internals/pack-capabilities.md`'s "What a pack
    // categorically cannot know"). Minecraft's world clock advances it
    // roughly once a tick, so truncating to whole milliseconds changes the
    // salt on essentially every rendered frame without a float-precision
    // coincidence deciding it, while still being an exact function of frame
    // state (not real wall-clock time) — replaying the same `time_seconds`
    // reproduces the same salt and the same frame, preserving this pack's
    // "same input, same output" determinism (see `pack_ferrous.rs`'s
    // `ferrous_pack_executes_end_to_end_on_a_real_device`, which re-executes
    // the identical camera twice and asserts bit-identical frames).
    uint frame_salt = uint(camera.time_seconds * 1000.0);
    float rotation = hash_pixel_frame(uint2(input.position.xy), frame_salt) * 6.2831853;

    float occlusion = 0.0;
    for (uint i = 0; i < AO_SAMPLES; ++i)
    {
        float angle = rotation + float(i) * 2.39996323;
        float r = sqrt((float(i) + 0.5) / float(AO_SAMPLES));
        float2 sample_uv = uv + float2(cos(angle), sin(angle)) * r * radius_uv;
        if (any(sample_uv < 0.0) || any(sample_uv > 1.0))
            continue;

        float sample_depth = game_depth.Sample(sample_uv).r;
        if (is_sky(sample_depth))
            continue; // sky is not an occluder

        float3 delta = view_position(sample_uv, sample_depth) - origin;
        float dist = length(delta);
        if (!(dist > 1e-5))
            continue;

        float cosine = dot(normal, delta / dist) - AO_BIAS;
        if (cosine <= 0.0)
            continue;

        // Range check: geometry far outside the radius is a different part
        // of the scene, not a crease. Falls off rather than cutting, so a
        // surface sliding past the radius does not pop.
        float range = saturate(settings.ao_radius / max(dist, settings.ao_radius));
        occlusion += cosine * range * range;
    }

    float ao = 1.0 - saturate(occlusion / float(AO_SAMPLES) * settings.ao_strength);
    return scrub_rgba(ao.xxx, 1.0);
}
