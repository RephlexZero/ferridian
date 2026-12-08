// The two filters ferrous's bloom pyramid is built from, shared by every
// level's pass: a 13-tap downsample on the way down and a 3x3 tent on the
// way back up. This is the shape of the bloom in Jimenez's "Next Generation
// Post Processing in Call of Duty: Advanced Warfare" (SIGGRAPH 2014), which
// is the reference most real-time bloom since has followed.
//
// WHY A PYRAMID AND NOT A WIDE BLUR
// ---------------------------------
// The bloom this replaced was one wide separable Gaussian at half
// resolution: 49 fetches per pixel per axis buying a ~96-screen-pixel
// radius at 1080p, and a hard edge where that kernel was truncated. A glow
// wants a long, soft, roughly exponential tail, which no single
// fixed-radius kernel gives at any affordable tap count.
//
// A mip chain gives it nearly for free. Each level down halves the
// resolution, so a fixed small filter at level k reaches 2^k times as far
// in screen space as the same filter at level 0. Summing every level's
// contribution back up stacks a sharp core (level 0) on progressively wider
// halos (the deep levels), which is the long tail. Every pass is a 13- or
// 9-tap filter, and all of the levels together cost about a third more
// than level 0 alone (1 + 1/4 + 1/16 + ...).
//
// WHY THESE TWO FILTERS
// ---------------------
// Downsample: averaging 2x2 blocks (one bilinear tap per output texel) is
// cheap but aliases badly when an image is halved six times in a row. A
// bright thing smaller than a block either survives whole or vanishes,
// depending on where it lands, and the bloom flickers as the camera moves.
// The 13-tap filter is five overlapping 2x2 box averages (each one bilinear
// tap's worth of texels) weighted 0.5 for the centre box and 0.125 for each
// corner box. It is a wider, smoother low-pass, so the result moves smoothly
// as features cross texel boundaries.
//
// Upsample: a 3x3 tent (1-2-1 weights, separable, nine bilinear taps) over
// the smaller level. Bilinear magnification alone would show the
// low-resolution level's texel grid as a diamond pattern once it is
// magnified 2^k times; the tent is the cheapest filter that hides it.
//
// Both filters size their taps from the *source* image's own dimensions
// (`GetDimensions`), never from this pass's derivatives. Each level is a
// physically different size, and the source of a downsample is twice the
// size of the pass reading it while the source of an upsample is half.
// `ddx(uv)` would give this pass's own texel, which is right for neither.

// Include after common.slang (for `luma`); like every other shared header in
// this pack it has no include guard of its own.

// One texel of `source`, in uv units.
float2 source_texel(Sampler2D source)
{
    uint width, height;
    source.GetDimensions(width, height);
    return 1.0 / float2(width, height);
}

// 13-tap downsample of `source` at `uv`. With `karis`, each of the five
// box averages is weighted by 1 / (1 + luma) before they are combined (the
// "Karis average"). That limits how much one very bright texel can pull up
// its whole neighbourhood. Without it, a single overexposed pixel becomes a
// flickering square that grows with every level. It is only needed on the
// first downsample, where those isolated pixels still exist; by level 1
// they have already been averaged away.
//
// All four channels are filtered, alpha with the same weights as colour.
// The colour channels carry the glow; `bloom_down`'s alpha carries the
// frame's display-space luminance for `exposure.slang` to meter, and
// downsampling it here is what reduces it toward one number (see
// `bloom_prefilter.slang`).
float4 downsample_13(Sampler2D source, float2 uv, bool karis)
{
    float2 t = source_texel(source);
    float4 a = source.Sample(uv + t * float2(-2.0, -2.0));
    float4 b = source.Sample(uv + t * float2(0.0, -2.0));
    float4 c = source.Sample(uv + t * float2(2.0, -2.0));
    float4 d = source.Sample(uv + t * float2(-1.0, -1.0));
    float4 e = source.Sample(uv + t * float2(1.0, -1.0));
    float4 f = source.Sample(uv + t * float2(-2.0, 0.0));
    float4 g = source.Sample(uv);
    float4 h = source.Sample(uv + t * float2(2.0, 0.0));
    float4 i = source.Sample(uv + t * float2(-1.0, 1.0));
    float4 j = source.Sample(uv + t * float2(1.0, 1.0));
    float4 k = source.Sample(uv + t * float2(-2.0, 2.0));
    float4 l = source.Sample(uv + t * float2(0.0, 2.0));
    float4 m = source.Sample(uv + t * float2(2.0, 2.0));

    // The five overlapping boxes.
    float4 centre = (d + e + i + j) * 0.25;
    float4 top_left = (a + b + f + g) * 0.25;
    float4 top_right = (b + c + g + h) * 0.25;
    float4 bottom_left = (f + g + k + l) * 0.25;
    float4 bottom_right = (g + h + l + m) * 0.25;

    float w_centre = 0.5;
    float w_tl = 0.125;
    float w_tr = 0.125;
    float w_bl = 0.125;
    float w_br = 0.125;
    if (karis)
    {
        w_centre /= 1.0 + luma(centre.rgb);
        w_tl /= 1.0 + luma(top_left.rgb);
        w_tr /= 1.0 + luma(top_right.rgb);
        w_bl /= 1.0 + luma(bottom_left.rgb);
        w_br /= 1.0 + luma(bottom_right.rgb);
    }
    float4 sum = centre * w_centre + top_left * w_tl + top_right * w_tr + bottom_left * w_bl
        + bottom_right * w_br;
    return sum / (w_centre + w_tl + w_tr + w_bl + w_br);
}

// 3x3 tent upsample of `source` (the smaller level) at `uv`.
float3 upsample_tent(Sampler2D source, float2 uv)
{
    float2 t = source_texel(source);
    float3 sum = source.Sample(uv).rgb * 4.0;
    sum += source.Sample(uv + t * float2(-1.0, 0.0)).rgb * 2.0;
    sum += source.Sample(uv + t * float2(1.0, 0.0)).rgb * 2.0;
    sum += source.Sample(uv + t * float2(0.0, -1.0)).rgb * 2.0;
    sum += source.Sample(uv + t * float2(0.0, 1.0)).rgb * 2.0;
    sum += source.Sample(uv + t * float2(-1.0, -1.0)).rgb;
    sum += source.Sample(uv + t * float2(1.0, -1.0)).rgb;
    sum += source.Sample(uv + t * float2(-1.0, 1.0)).rgb;
    sum += source.Sample(uv + t * float2(1.0, 1.0)).rgb;
    return sum / 16.0;
}

// How many levels the downsample chain has: `bloom_down`'s
// `mips = { bloom_down = 6 }` in pack.toml must match this. The upsample
// chain has one fewer (its deepest level is built from the downsample
// chain's deepest), and its level 0 divides by this to turn a sum of six
// levels back into one level's brightness. Six levels at half resolution
// put the deepest at 1/64 of the frame (30x16 at 1080p, 2x2 for the test
// fixture's 128x128), and need a frame at least 64 pixels on its longer
// side. The executor refuses smaller frames with `MipChainTooDeep` rather
// than create an image the device would reject.
static const float BLOOM_LEVELS = 6.0;
