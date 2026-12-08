// The cross-bilateral kernel shared by the two AO blur passes.
//
// ---------------------------------------------------------------------------
// WHY THIS PASS STILL EXISTS NOW THAT AO IS TEMPORALLY ACCUMULATED
// ---------------------------------------------------------------------------
// `ao_temporal.slang` (later in the graph) now averages this pass's output
// across several frames, which is a second denoiser sitting downstream of
// this one — and paying for two denoisers of the same noise is exactly the
// kind of redundancy worth cutting. This one was not cut, on purpose,
// because the two cover different pixels:
//
//   * A pixel with valid history gets both this filter *and* several frames
//     of accumulation. That pixel's spatial filtering is genuinely
//     redundant with the temporal one, which is why `AO_BLUR_RADIUS` below
//     was shrunk rather than left alone.
//   * A pixel with NO valid history — its first frame ever, the frame right
//     after a disocclusion, right after a camera cut, right after a pack
//     reload — gets exactly this filter and nothing else. `ao_temporal.slang`
//     falls back to that frame's own estimate whole-cloth for exactly these
//     pixels (see its own doc), so removing this pass would mean shipping
//     the raw six-tap spiral, unfiltered, on every single one of them. That
//     is a real, frequently-hit population (every frame has *a* leading
//     edge, even under a slow-panning camera), not a rare corner case worth
//     ignoring.
//
// So: shrink, don't remove. `AO_BLUR_RADIUS` is smaller than it was because
// the steady-state (has-history) case no longer needs this pass to do the
// whole job alone, but it stays large enough to still clean up the
// no-history case on its own — see that constant's own comment for the
// specific number and what it was checked against.
//
// ---------------------------------------------------------------------------
// WHY THIS PASS EXISTS AT ALL
// ---------------------------------------------------------------------------
// `ssao.slang` estimates occlusion from a golden-angle spiral whose rotation
// is a per-pixel, per-frame hash. A handful of taps is not a converged
// estimate of anything on its own; the rotation is what stops the error from
// organising itself into pinwheel banding, and what it turns it into instead
// is noise. That noise is the *intended* output of the pass — the bargain
// only pays off if something downstream averages it away. This pass is one
// of the two things that now do that (the other is `ao_temporal.slang`).
// Without either, the spiral's variance lands in the final image: measured
// on the pack's cutout-comb fixture before either existed, within-row luma
// spread across the comb sat at 0.98 with `ao_mask` reaching `composite` raw.
//
// ---------------------------------------------------------------------------
// WHY BILATERAL AND NOT A GAUSSIAN
// ---------------------------------------------------------------------------
// A plain Gaussian would smooth the noise perfectly well and would also drag
// occlusion across every silhouette and cutout edge in the frame, producing a
// dark halo on the near side of each one. That is precisely the artefact
// `ssao.slang`'s guarded normal reconstruction exists to avoid, and it would
// be perverse to spend that effort in one pass and then hand it back in the
// next. So each tap is weighted by how well its linearised depth agrees with
// the centre's, using `ao_edge_limit` from common.slang — the *same*
// relative-plus-absolute edge model `ssao.slang` uses to decide whether a
// neighbour can furnish a tangent. The two passes therefore agree, by
// construction rather than by coincidence, about where a surface ends.
//
// The weight falls linearly to exactly zero at `ao_edge_limit`, so the set of
// taps this blur is willing to average is exactly the set `ssao.slang` was
// willing to reconstruct from. A tap beyond it contributes nothing at all,
// not a little.
//
// ---------------------------------------------------------------------------
// SEPARABILITY: AN APPROXIMATION, STATED
// ---------------------------------------------------------------------------
// A bilateral kernel is NOT separable. Its weights depend on the centre
// pixel, so running a 1D pass horizontally and then vertically does not
// reproduce the 2D kernel: the vertical pass averages values that are
// themselves horizontal averages taken about a *different* centre, and near a
// corner of two discontinuities it can therefore pull in a little energy the
// true 2D kernel would have excluded. Separable bilateral is nevertheless
// standard practice for SSAO filtering, and it is what this pack does, for
// the usual reason: a 2D kernel of radius R costs R^2 taps and two 1D ones
// cost 2R. The bloom's other way of buying radius, a mip pyramid, does not
// apply here: every level of a pyramid averages across exactly the depth
// edges this filter exists not to cross. The error is bounded by the depth
// weight in both passes — the leak can only happen between pixels that both
// already agreed on depth with their own centre — and it is worth naming
// rather than implying the decomposition is exact.
//
// This pass does NOT run at a reduced scale, unlike the bloom pyramid
// (bloom_prefilter.slang and the passes after it), even though the engine
// now supports per-pass resolution scaling. `ao_blur_h`/`ao_blur_v` read
// `game_depth` at its native resolution as the edge-stopping signal, and the
// bilateral weight in `ao_blur_tap` below compares that depth against the
// centre's at texel precision — scaling `ao_mask` down would force either an
// interpolated (and therefore blurred-across-surfaces) depth compare, or a
// mismatched-resolution sampler pair, either of which would loosen exactly
// the edge guarantee `ferrous_ao_blur_does_not_bleed_across_a_silhouette` in
// `pack_ferrous.rs` proves. Bloom has no such cross-resource precision
// dependency — every input across its whole chain is another bloom-chain
// image — which is why it was the pass this engine's scale change was
// aimed at first.
//
// ---------------------------------------------------------------------------
// WHY THERE IS NO LINEAR-SAMPLING TRICK HERE
// ---------------------------------------------------------------------------
// The bloom pyramid's filters (pyramid.slang) cover several texels per fetch
// by placing each fetch between texels and letting the hardware's linear
// filter return their blend. That trick does not transfer. It works only
// because the bloom filters' weights are fixed constants, so the texels'
// combined contribution can be folded into one fetch ahead of time. Here
// every weight depends on the tap's own depth, which is not known until the tap is taken, and a linear
// fetch would blend two texels' *occlusion* before either one's depth had
// been consulted — quietly reintroducing the bleed the whole pass exists to
// prevent. Taps are 1:1 with texels, and these passes must be declared with a
// nearest filter (the manifest's default) for the same reason.
//
// Two separate shader files wrap this one because the manifest binds
// descriptors by name and the two passes read differently-named resources, so
// the direction cannot be a parameter of one shared module: even with
// pack-declared constants now available, a manifest constant carries one
// value into every pass that reads it, and what differs between these two
// passes is which named resource is bound, not a shader-visible number. Same
// idiom as the bloom pyramid's one-file-per-level passes; the kernel itself
// lives here so there is one copy.

// Three texels either side, seven taps per pass — shrunk from four/nine now
// that `ao_temporal.slang` shares the denoising job (see that file's own
// header comment for the reasoning on keeping this pass at all rather than
// dropping it). This pass still runs on *every* frame, including a pixel's
// first frame with no history to blend (a disocclusion, a camera cut, a
// pack reload), so it cannot shrink to nothing: those pixels get exactly one
// frame's worth of spatial filtering and nothing else, and the fresh
// six-tap spiral (`ssao.slang`, halved alongside this change) is noisier per
// frame than the old twelve-tap one was. Seven taps is chosen to still
// comfortably clear that single-frame case — measured on this pack's cutout
// comb, see `ferrous_pack_executes_end_to_end_on_a_real_device`'s
// `comb_stddev` assertion for the number — while no longer paying for the
// steady-state cleanup that accumulation now does for free over many frames.
//
// Since the AO chain moved to half resolution, a texel here is two pixels
// on screen, so the kernel is counted in half the texels: two either side
// (five taps), sigma 1, the same reach on screen (about four pixels, sigma
// two) as the full-resolution kernel of three and sigma 2 it replaces. Kept
// at three texels and sigma 2, it smeared the crease at the foot of a wall
// twice as far up the wall and lifted the crease itself; measured on the
// cutout-comb fixture's block, its darkest row came out at 147.9 instead of
// 140.3 (of 160) in an AO-only render.
static const int AO_BLUR_RADIUS = 2;

// Sigma 1.0 puts the radius at two standard deviations, where the spatial
// weight has fallen to 0.135 — far enough out to be worth fetching, close
// enough in that truncating there costs nothing visible.
static const float AO_BLUR_SIGMA = 1.0;

float ao_blur_spatial(float offset)
{
    return exp(-0.5 * offset * offset / (AO_BLUR_SIGMA * AO_BLUR_SIGMA));
}

// One tap. Accumulates nothing at all unless the tap is in frame, is not sky,
// and agrees on depth with the centre.
void ao_blur_tap(
    Sampler2D source,
    Sampler2D linear_depth,
    float2 uv,
    float spatial,
    float centre_z,
    float edge_limit,
    inout float sum,
    inout float total)
{
    // Off-frame taps are clamped by the sampler, which would silently
    // duplicate the edge texel and weight it as if it were a real neighbour.
    // Drop them instead, exactly as `ssao.slang` drops off-frame spiral taps.
    if (any(uv < 0.0) || any(uv > 1.0))
        return;

    float tap_z = linear_depth.Sample(uv).r;
    // Sky carries the unoccluded 1.0 and no surface (`ao_temporal_depth`
    // writes it as 0). The depth weight below would reject it anyway — 0 is
    // a whole `centre_z` away, past `edge_limit` for any real geometry — but
    // test it outright, so no amount of tuning `AO_EDGE_*` can ever start
    // bleeding sky into a silhouette.
    if (!(tap_z > 0.0))
        return;

    float delta = abs(tap_z - centre_z);
    float weight = spatial * saturate(1.0 - delta / edge_limit);
    // `!(w > 0)` rather than `w <= 0` so a NaN depth is dropped too.
    if (!(weight > 0.0))
        return;

    sum += source.Sample(uv).r * weight;
    total += weight;
}

// `direction` is (1,0) or (0,1); `texel` is one texel in uv units. Returns
// the filtered occlusion scalar (the AO mask is a scalar replicated across
// rgb; only `.r` is ever read).
float ao_bilateral_blur(Sampler2D source, Sampler2D linear_depth, float2 uv, float2 direction, float2 texel)
{
    float centre_z = linear_depth.Sample(uv).r;
    // Sky must come out EXACTLY 1.0, not approximately. `composite` gates
    // occlusion on `sky_mask`, but the pixels immediately inside a silhouette
    // are not sky and do read this value, so any drift here would appear as a
    // bright or dark fringe tracing every horizon in the frame. Returning the
    // constant — rather than a normalised average that happens to be near 1 —
    // makes that impossible.
    if (!(centre_z > 0.0))
        return 1.0;

    float edge_limit = ao_edge_limit(centre_z);

    // The centre tap is unconditional and carries spatial weight 1, so
    // `total` is never zero and a pixel whose every neighbour is across an
    // edge simply keeps its own unfiltered value. That is the correct
    // degenerate answer: a one-pixel sliver has no same-surface neighbours to
    // borrow from, and inventing some is what a plain blur does.
    float sum = source.Sample(uv).r;
    float total = 1.0;

    for (int i = 1; i <= AO_BLUR_RADIUS; ++i)
    {
        float spatial = ao_blur_spatial(float(i));
        float2 step = direction * texel * float(i);
        ao_blur_tap(source, linear_depth, uv + step, spatial, centre_z, edge_limit, sum, total);
        ao_blur_tap(source, linear_depth, uv - step, spatial, centre_z, edge_limit, sum, total);
    }

    return sum / total;
}
