// Temporal anti-aliasing, as a resolve: the second half of this pack's edge
// treatment, after `aa_fxaa.slang`. It blends this frame's (FXAA'd) colour
// with last frame's result, reprojected for the camera's motion, clipped to
// what this frame's neighbourhood allows, and rejected outright where depth
// says the surface underneath is not the one that was there.
//
// ---------------------------------------------------------------------------
// WHAT THIS CAN AND CANNOT RESOLVE
// ---------------------------------------------------------------------------
// Without jitter (`camera.jitter` zero: the shim's TAA_JITTER off, or a
// loader with no geometry stage) the game rasterises every frame at pixel
// centres, and for a still camera this pass adds nothing — history and
// current hold the same samples, and the output is exactly the current frame
// (see "THE SNAP" below for "exactly"). The static staircase is then FXAA's
// job. With jitter, see "JITTER" below: a still frame converges too.
//
// A moving camera is different, and it is the case that shimmers. Each
// frame the game samples the world at a new sub-pixel offset, so a thin
// branch or a grass blade's edge lands on different pixel centres frame to
// frame — that is the crawl. Reprojecting last frame's result onto this
// frame's pixels lines those samples back up on the same surface point, and
// the exponential blend averages them: under motion the camera *is* the
// jitter, and the history converges toward a supersampled image of the
// scene instead of a point-sampled one. `pack_ferrous.rs` measures it.
//
// Reprojection is camera-only (`reproject_to_previous_frame`, `common.slang`)
// — exact for rotation and translation, blind to anything that moves on its
// own. Each pixel is reprojected with the NEAREST depth in its 3x3
// neighbourhood, not its own: an anti-aliased edge pixel is a blend of the
// foreground and what lies behind it, and that blend moves with the
// foreground. Where the whole neighbourhood is sky there is no depth to
// reproject from, and the ray is used instead
// (`reproject_direction_to_previous_frame`). Leaves against the sky are this
// pass's commonest edge; `pack_ferrous.rs` steps the camera by whole pixels
// and checks the history lands exactly on it.
//
// What this does not fix without jitter: a wire thinner than a pixel that
// rasterisation misses at one pixel this frame and hits there next frame is,
// to depth, a surface appearing out of the sky — indistinguishable from a
// disocclusion, and rejected as one. So sub-pixel wires come out continuous
// but fainter than a supersampled render, and the history is reset in their
// gaps. Wider features accumulate normally.
//
// ---------------------------------------------------------------------------
// JITTER
// ---------------------------------------------------------------------------
// The shim can nudge the world's projection by a sub-pixel offset each frame
// (`TemporalJitter`, the first eight Halton (2, 3) points) and says which in
// `camera.jitter`: this frame's sample at pixel centre `c` saw the scene at
// `c - jitter`. The camera matrices stay unjittered, so reprojection is
// unchanged and a still camera has no motion. Fed eight offsets in turn,
// the history averages eight points spread over each pixel: a box-filtered,
// supersampled still frame. That takes three changes here, and one before.
//
//   * NO RECONSTRUCTION. The jittered sample is blended in as it is, not
//     resampled back to the pixel centre: the spread of the samples over the
//     pixel *is* the box filter a supersampled frame has, and a resampling
//     filter on top only blurs it. (A Gaussian re-centring, exp(-3 d^2) over
//     the 3x3, was tried: 2.6 times the error against a supersampled frame
//     and a quarter of its edge contrast, in `pack_ferrous.rs`.) For the
//     same reason `aa_fxaa` steps aside while jittered: FXAA's ramp averaged
//     over the jitter is a second blur.
//
//   * A LONGER, LOOSER HISTORY. Each raw jittered frame differs from the
//     converged one by up to a whole edge, so the clip box is widened to two
//     standard deviations (still inside the neighbourhood's own min/max) and
//     the history kept longer (`JITTERED_HISTORY_WEIGHT`, about 24 frames,
//     three jitter cycles), or the clip and the newest sample would drag the
//     average around with the cycle.
//
//   * DEPTH. A jittered silhouette pixel flips between foreground and
//     background from frame to frame. Judged on its own depth, that is a
//     disocclusion every other frame and the history never builds. So,
//     jittered, guard 1 below compares the neighbourhood's whole depth range
//     (nearest to farthest, sky included) with the history footprint's
//     instead: the pixel is the same surface if the two overlap. A real
//     disocclusion still fails it, since everything revealed lies outside
//     the range the footprint held.
//
// With `camera.jitter` zero all of this is skipped, and the pass is bit-for-bit
// the unjittered resolve (`pack_ferrous.rs` pins it).
//
// ---------------------------------------------------------------------------
// WHAT KEEPS IT FROM GHOSTING
// ---------------------------------------------------------------------------
// Two independent guards, because each misses what the other catches.
//
//   1. DEPTH. History is only taken from the texels the history fetch
//      actually draws on (the bilinear footprint around the reprojected
//      point) if the depth this pixel is expected to have had last frame
//      lies inside the range those texels held, widened by this pack's one
//      same-surface tolerance (`ao_edge_limit`). A range, not a single
//      nearest texel: at a silhouette under motion the reprojected point
//      sits between a near texel and a far one, and either may be the right
//      one. Disocclusion — the ground revealed behind a mob that walked
//      away — fails it: every texel in the footprint held the mob, nearer
//      than the ground by far more than the tolerance. Sky counts as
//      infinitely far: a sky pixel needs some sky in the footprint (sky
//      revealed from behind a leaf is a disocclusion like any other), a
//      surface pixel some surface. A texel last frame never wrote (the
//      zero-cleared first frame) rejects the lot. The test uses this pixel's
//      OWN depth even though the fetch position came from the nearest one,
//      so wall uncovered beside a mob is not waved through on the mob's.
//      The depth is carried in this pass's own history alpha (linear depth,
//      or -1 for sky; 0 is "never written"), so no second history resource
//      is needed.
//
//   2. COLOUR. Whatever survives the depth test is clipped to a box around
//      this frame's 3x3 neighbourhood, in YCoCg (luma and two opponent
//      chroma axes, so the box is tight where the eye is sharp): the
//      neighbourhood's mean plus or minus one standard deviation per axis
//      (Salvi's variance clip), cut down to the neighbourhood's own min/max
//      and widened to always include this pixel's own value. The clip runs
//      along the line from this pixel's colour to the history, so the result
//      is always a blend of the two and never a colour neither held. This is
//      what catches what depth cannot: a moving entity over a surface at its
//      own depth, a texture animating, a light switching on. Without motion
//      vectors, it is also the only thing standing between a *moving* mob's
//      interior and a smear: its depth matches last frame's, so guard 1 lets
//      it through, and the clip bounds what comes along.
//
// `pack_ferrous.rs` sabotages each guard and shows a test failing.
//
// ---------------------------------------------------------------------------
// THE BLEND
// ---------------------------------------------------------------------------
// An exponential moving average keeping `HISTORY_WEIGHT` of the clipped
// history: 0.88, an effective window of about sixteen frames
// ((1 + w) / (1 - w)). The history is fetched with a 12-tap Catmull-Rom
// filter built from texel loads (`sample_history_catmull_rom`): a plain
// bilinear fetch at a fractional reprojected position blurs a little every
// frame, and an accumulator compounds that blur for as long as the camera
// moves. At a texel centre (a still camera) the Catmull-Rom weights are
// exactly 1 on that texel, so it costs nothing in sharpness when nothing
// moves.
//
// Catmull-Rom still loses a little high frequency at a fractional offset,
// most at half a texel, and the accumulator compounds that for as long as
// the camera moves: block textures near a turning camera kept only 53-58%
// of a still frame's gradient energy. So the history weight drops with how
// far the reprojection lands from a texel centre, by up to a cut at half a
// texel on either axis (4 f (1 - f), 0 at a whole-pixel offset and for a
// still camera).
//
// Unjittered, `MOTION_HISTORY_CUT` 0.25: in `pack_ferrous.rs`'s wire drift
// the error against a supersampled render falls 7-12% at three speeds while
// the crawl holds (3.71 to 3.61 at the test's speed, 2.13 to 2.17 at the
// slowest). Jittered, the long history is what keeps the jitter cycle from
// shimmering, and 0.25 brings crawl back (+16% at the test's speed, +32% at
// the slowest), so `JITTERED_MOTION_HISTORY_CUT` is 0.1: crawl 3.48 to
// 3.49, 2.14 to 2.35, and the error down 7-15%. In game (jittered), a frame
// panned 0.25 degrees a frame keeps 63-66% of the still frame's gradient
// energy and lands at 0.76 mean dE from it instead of 0.88 (8.8% of pixels
// visibly off, not 11.3%). A deeper jittered cut is sharper (0.25: 70-74%,
// 0.66 dE) at the cost of that crawl: a judgement about the look.
//
// THE SNAP. History is `rgba16f`, and an f16 EMA stalls: once the remaining
// gap times `1 - w` is under an f16 step, every update lands back where it
// started (`exposure.slang` hits the same wall). In [0.5, 1) an f16 step is
// 4.9e-4, and on the reference device (lavapipe) the write rounds toward
// zero rather than to nearest, so a gap from above stalls anywhere under
// 4.9e-4 / (1 - w) = 4.1e-3 — measured as sky pixels beside a wire parked
// one code dark for good on a still frame. So a result within `SNAP`
// (4.5e-3, just over one 8-bit display step's worth of 1/255 = 3.9e-3) of
// this frame's own colour *is* this frame's colour. A still frame then
// converges to the current frame exactly, and stays there bit-for-bit,
// rather than parking a code away from it.
//
// `aa_strength` (pack.toml) scales the history weight; at 0 this pass
// writes the current colour untouched and only keeps its depth tag up to
// date, so turning it back on starts from valid history.

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D aa_fxaa;
[[vk::binding(1, 0)]]
Sampler2D game_depth;
[[vk::binding(2, 0)]]
Sampler2D prev_aa_history;

struct Settings
{
    float aa_strength;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

static const float HISTORY_WEIGHT = 0.88;
// Standard deviations either side of the neighbourhood mean.
static const float CLIP_GAMMA = 1.0;
// Jittered (see "JITTER" in the header): a longer history, a looser clip.
static const float JITTERED_HISTORY_WEIGHT = 0.92;
static const float JITTERED_CLIP_GAMMA = 2.0;
static const float SNAP = 4.5e-3;
// History weight lost at a half-texel reprojection (see THE BLEND).
static const float MOTION_HISTORY_CUT = 0.25;
// Jittered, less: the longer history is what keeps the jitter cycle from
// shimmering, and cutting it as deep brings the crawl back.
static const float JITTERED_MOTION_HISTORY_CUT = 0.1;
// History alpha: linear depth (> 0) for a surface, this for sky, 0 unwritten.
static const float SKY_TAG = -1.0;
// A footprint texel with less bilinear weight than this does not reach the
// history fetch enough to vote on it. At a still camera's exact texel
// centre only the centre texel passes, so a stationary pixel next to a
// silhouette is judged by its own texel and not its neighbour's.
static const float FOOTPRINT_MIN_WEIGHT = 1.0 / 16.0;
static const float FAR_AWAY = 1.0e30;
// Pixels of motion per axis below which a reprojection counts as still.
static const float MOTION_SNAP = 1.0 / 64.0;

float3 rgb_to_ycocg(float3 c)
{
    return float3(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

float3 ycocg_to_rgb(float3 c)
{
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// The point on the segment from `from` (inside the box) toward `to` where it
// leaves the box `[lo, hi]`, or `to` itself if it never does.
float3 clip_segment(float3 lo, float3 hi, float3 from, float3 to)
{
    float3 v = to - from;
    float t = 1.0;
    for (int axis = 0; axis < 3; axis++)
    {
        if (v[axis] > 0.0)
            t = min(t, (hi[axis] - from[axis]) / v[axis]);
        else if (v[axis] < 0.0)
            t = min(t, (lo[axis] - from[axis]) / v[axis]);
    }
    return from + v * saturate(t);
}

// Catmull-Rom over the 4x4 texels around `uv`, minus the four corners
// (which carry almost no weight), renormalised for the dropped corners.
//
// Twelve `Load`s with the weights applied here, not the usual five
// bilinear taps with the weights folded into their positions. The folded
// form leans on the sampler's fixed-point sub-texel weights (8 bits on the
// pinned lavapipe, often fewer on hardware), so even a still camera, whose
// reprojection lands a hair off each texel centre, reads 1/256 of the
// neighbouring texel into every pixel. A one-off 1/256 is invisible; but
// this is a feedback loop, and at `HISTORY_WEIGHT` 0.88 a per-frame bias
// settles at about 0.88 / 0.12 = 7x itself — a full code of darkening
// beside every wire, measured, which never converged away. Computed here in
// f32, the off-centre weights are ~1e-6 and the still frame converges
// exactly.
float3 sample_history_catmull_rom(float2 uv, float2 size)
{
    float2 sample_pos = uv * size - 0.5;
    float2 base = floor(sample_pos);
    float2 f = sample_pos - base;

    float2 w[4];
    w[0] = f * (-0.5 + f * (1.0 - 0.5 * f));
    w[1] = 1.0 + f * f * (-2.5 + 1.5 * f);
    w[2] = f * (0.5 + f * (2.0 - 1.5 * f));
    w[3] = f * f * (-0.5 + 0.5 * f);

    int2 last = int2(size) - 1;
    float3 result = 0.0;
    float total = 0.0;
    for (int j = 0; j < 4; j++)
    {
        for (int i = 0; i < 4; i++)
        {
            if ((i == 0 || i == 3) && (j == 0 || j == 3))
                continue;
            float weight = w[i].x * w[j].y;
            int2 texel = clamp(int2(base) + int2(i - 1, j - 1), int2(0, 0), last);
            result += prev_aa_history.Load(int3(texel, 0)).rgb * weight;
            total += weight;
        }
    }
    return result / total;
}

// Guard 1 (see the header): does last frame's depth, over the texels the
// history fetch draws on, admit this pixel's surface? `want_sky` and
// `want_surface` say what this pixel may be (one or the other unjittered;
// either, at a jittered silhouette), and `[near, far]` the linear depths it
// is expected to have had last frame (one depth, unjittered).
bool history_is_same_surface(
    Reprojection reproj, bool want_sky, bool want_surface, float near, float far, float2 size)
{
    float2 pos = reproj.uv * size - 0.5;
    float2 base = floor(pos);
    float2 f = pos - base;
    int2 last = int2(size) - 1;

    bool any_sky = false;
    bool any_surface = false;
    float nearest = FAR_AWAY;
    float farthest = 0.0;
    for (int j = 0; j < 2; j++)
    {
        for (int i = 0; i < 2; i++)
        {
            float weight = (i == 0 ? 1.0 - f.x : f.x) * (j == 0 ? 1.0 - f.y : f.y);
            if (weight < FOOTPRINT_MIN_WEIGHT)
                continue;
            int2 texel = clamp(int2(base) + int2(i, j), int2(0, 0), last);
            float tag = prev_aa_history.Load(int3(texel, 0)).a;
            if (tag > 0.0)
            {
                any_surface = true;
                nearest = min(nearest, tag);
                farthest = max(farthest, tag);
            }
            else if (tag < 0.0)
            {
                any_sky = true;
            }
            else
            {
                // Never written (or NaN): no history here at all.
                return false;
            }
        }
    }

    // Sky is infinitely far: a sky pixel needs some sky in the footprint (sky
    // revealed from behind a surface is a disocclusion like any other), and
    // a surface pixel some surface (a surface cannot have hidden behind sky).
    if (want_sky && any_sky)
        return true;
    if (!want_surface || !any_surface)
        return false;
    float upper = any_sky ? FAR_AWAY : farthest;
    return far >= nearest - ao_edge_limit(far) && near <= upper + ao_edge_limit(near);
}

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float2 uv = input.uv;
    float3 current = aa_fxaa.SampleLevel(uv, 0.0).rgb;
    float depth = game_depth.SampleLevel(uv, 0.0).r;
    bool sky = is_sky(depth);

    // NOT scrubbed: a linear-depth measurement, not a colour, and well past
    // `SCRUB_CEILING` at ordinary view distances (see
    // `ao_temporal_depth.slang`). NaN still becomes "unwritten".
    float tag = sky ? SKY_TAG : linearize_depth(depth);
    if (!(tag == tag))
        tag = 0.0;

    float strength = saturate(settings.aa_strength);
    if (!(strength > 0.0))
        return float4(current, tag);

    uint width, height;
    prev_aa_history.GetDimensions(width, height);
    float2 size = float2(width, height);
    float2 texel = 1.0 / size;

    // Where to fetch history from: reprojected with the NEAREST depth in the
    // 3x3 neighbourhood, not this pixel's own. An anti-aliased edge pixel is
    // a blend of the foreground and what lies behind it, and the blend moves
    // with the foreground: the sky pixel FXAA darkened beside a leaf was
    // darkened *by the leaf*, and last frame that darkening sat where the
    // leaf was. Reprojected by its own (sky) depth it would fetch last
    // frame's plain sky instead and lose the edge. Whether the history is
    // admissible is still judged on this pixel's own depth (guard 1), so the
    // wall uncovered beside a mob is not waved through on the mob's depth.
    int2 pixel = int2(uv * size);
    int2 last = int2(size) - 1;
    float nearest_depth = depth;
    // The farthest surface in the neighbourhood, and whether any of it is
    // sky: what a jittered silhouette pixel may have sampled last frame.
    float farthest_depth = sky ? 1.0 : depth;
    bool any_sky = sky;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            int2 at = clamp(pixel + int2(x, y), int2(0, 0), last);
            float d = game_depth.Load(int3(at, 0)).r;
            // Reversed-Z: nearer is larger.
            nearest_depth = max(nearest_depth, d);
            if (is_sky(d))
                any_sky = true;
            else
                farthest_depth = min(farthest_depth, d);
        }
    }
    Reprojection reproj = is_sky(nearest_depth)
        ? reproject_direction_to_previous_frame(uv)
        : reproject_to_previous_frame(uv, nearest_depth);
    if (!sky && nearest_depth != depth)
        reproj.expected_linear_depth = reproject_to_previous_frame(uv, depth).expected_linear_depth;

    // What last frame may have held here. Unjittered, exactly this pixel's
    // own surface. Jittered (see "JITTER" in the header), a silhouette pixel
    // samples the near side one frame and the far side the next, and judged
    // by its own depth alone it would read as a disocclusion every time the
    // sample crossed the edge, resetting the history on exactly the pixels
    // the jitter is for. So it may match anything its 3x3 neighbourhood
    // holds, shifted by this pixel's own change in depth (the camera's
    // translation along the view). The colour clip still bounds what comes
    // through.
    float2 jitter = camera.jitter;
    bool jittered = any(jitter != 0.0);
    bool want_sky = sky;
    bool want_surface = !sky;
    float near_expected = reproj.expected_linear_depth;
    float far_expected = near_expected;
    if (jittered)
    {
        float shift = sky ? 0.0 : reproj.expected_linear_depth - linearize_depth(depth);
        want_sky = any_sky;
        want_surface = !is_sky(nearest_depth);
        near_expected = linearize_depth(nearest_depth) + shift;
        far_expected = linearize_depth(farthest_depth) + shift;
    }
    // Motion below `MOTION_SNAP` pixels on an axis is the reprojection's own
    // rounding (an unproject/reproject round trip through a reversed-Z
    // projection with a 1e4 far/near ratio), not camera motion: snapped to
    // exactly none. Left in, it reads a sliver of each neighbour into the
    // history every frame, and the feedback loop multiplies that by seven
    // (see `sample_history_catmull_rom`) — measured as a code of darkening
    // beside every thin wire in a perfectly still frame.
    float2 motion = (reproj.uv - uv) * size;
    if (abs(motion.x) < MOTION_SNAP)
        motion.x = 0.0;
    if (abs(motion.y) < MOTION_SNAP)
        motion.y = 0.0;
    reproj.uv = uv + motion / size;

    // The neighbourhood: guard 2's box, in YCoCg.
    float3 m1 = 0.0;
    float3 m2 = 0.0;
    float3 box_min = FAR_AWAY;
    float3 box_max = -FAR_AWAY;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            float3 rgb = aa_fxaa.SampleLevel(uv + float2(x, y) * texel, 0.0).rgb;
            float3 c = rgb_to_ycocg(rgb);
            m1 += c;
            m2 += c * c;
            box_min = min(box_min, c);
            box_max = max(box_max, c);
        }
    }
    if (!reproj.valid
        || !history_is_same_surface(reproj, want_sky, want_surface, near_expected, far_expected, size))
        return float4(scrub(current), tag);

    // Guard 2: the neighbourhood box, in YCoCg.
    float3 current_ycocg = rgb_to_ycocg(current);
    box_min = min(box_min, current_ycocg);
    box_max = max(box_max, current_ycocg);
    float3 mean = m1 / 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - mean * mean, 0.0));
    float clip_gamma = jittered ? JITTERED_CLIP_GAMMA : CLIP_GAMMA;
    float3 lo = min(max(box_min, mean - clip_gamma * sigma), current_ycocg);
    float3 hi = max(min(box_max, mean + clip_gamma * sigma), current_ycocg);

    float3 history = rgb_to_ycocg(sample_history_catmull_rom(reproj.uv, size));
    float3 clipped = ycocg_to_rgb(clip_segment(lo, hi, current_ycocg, history));

    float history_weight = jittered ? JITTERED_HISTORY_WEIGHT : HISTORY_WEIGHT;
    // Less history the further the fetch lands from a texel centre, where
    // Catmull-Rom blurs most (see THE BLEND).
    float2 offset = motion - floor(motion);
    float2 resample_blur = 4.0 * offset * (1.0 - offset);
    float cut = jittered ? JITTERED_MOTION_HISTORY_CUT : MOTION_HISTORY_CUT;
    history_weight *= 1.0 - cut * max(resample_blur.x, resample_blur.y);
    float3 resolved = current + (clipped - current) * (history_weight * strength);
    float3 gap = abs(resolved - current);
    if (max(gap.r, max(gap.g, gap.b)) < SNAP)
        resolved = current;
    return float4(scrub(resolved), tag);
}
