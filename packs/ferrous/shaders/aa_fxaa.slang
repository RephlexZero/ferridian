// Spatial anti-aliasing: FXAA 3.11, the "quality" (PC) variant, over the
// game's finished frame. The first half of this pack's edge resolve; the
// second half is `aa_temporal.slang`, which reads this pass's output.
//
// ---------------------------------------------------------------------------
// WHY A SPATIAL PASS AT ALL, WHEN THE NEXT ONE IS TEMPORAL
// ---------------------------------------------------------------------------
// The game does not jitter its projection, and nothing in a post chain can
// make it: `game_color` holds exactly one point sample per pixel, taken at
// the pixel centre, every frame. So a temporal accumulator over a *still*
// camera re-reads the same samples forever and resolves nothing — a static
// staircase stays a staircase. (Jittering this chain's own reads would not
// change that: it resamples the same point samples, and the average of a
// jittered resample is just a fixed blur, which removes no more aliasing
// than the same blur applied once.) What does reach a static frame is a
// spatial filter that infers the edge's direction from the neighbourhood and
// blends across it — FXAA. Under a *moving* camera the situation reverses:
// the game's own rasterisation samples the world at a new sub-pixel offset
// every frame, which is real new information, and `aa_temporal` reprojects
// and accumulates it. That is where shimmer lives, so that is where the
// temporal pass earns its cost.
//
// FXAA runs first so the temporal pass both accumulates and clamps against
// already-softened edges: its neighbourhood box then spans an edge's
// in-between values rather than only its two extremes, which keeps a thin
// line's partially covered history from being clipped away frame to frame.
//
// ---------------------------------------------------------------------------
// THE ALGORITHM
// ---------------------------------------------------------------------------
// Timothy Lottes' FXAA 3.11 quality path, transcribed step for step (the
// variable names follow the original so it can be checked against it):
// early-out on low local contrast; pick the edge's orientation from a 3x3
// second-difference; walk along the edge in both directions, on the
// half-pixel line between the edge's two rows so every bilinear tap
// averages them, until the luma leaves the edge's mean; then shift the
// sample across the edge by how far this pixel sits from the nearer end of
// the span. A separate sub-pixel term blends one-pixel features (a lone
// lit pixel of a thin line) toward their neighbourhood — exactly the
// feature that flickers on and off as foliage and wires crawl.
//
// Preset 29 ("high quality": twelve search steps reaching 31 pixels), the
// "high quality" thresholds (edge 0.125, floor 0.0625) and the default 0.75
// sub-pixel amount. Luma is taken from the gamma-encoded `game_color` as
// it arrives, which is the perceptual space FXAA's thresholds assume.
//
// `aa_strength` (pack.toml) scales the final shift: 0 returns the centre
// texel untouched, so the pass is an exact copy of `game_color`. So does a
// jittered frame (`camera.jitter` non-zero): the temporal resolve's
// accumulated jitter is the anti-aliasing then, and FXAA's ramp averaged
// over the jitter would only blur it (see "JITTER" in `aa_temporal.slang`).

#include "fullscreen.slang"
#include "common.slang"

[[vk::binding(0, 0)]]
Sampler2D game_color;

struct Settings
{
    float aa_strength;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

static const float FXAA_EDGE_THRESHOLD = 0.125;
static const float FXAA_EDGE_THRESHOLD_MIN = 0.0625;
static const float FXAA_SUBPIX = 0.75;

// Preset 29's search steps, in pixels per step.
static const int FXAA_STEPS = 12;
static const float FXAA_STEP_SIZE[12] = { 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0 };

float luma_at(float2 uv)
{
    return luma(game_color.SampleLevel(uv, 0.0).rgb);
}

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float2 posM = input.uv;
    float3 rgbM = game_color.SampleLevel(posM, 0.0).rgb;
    if (!(settings.aa_strength > 0.0) || any(camera.jitter != 0.0))
        return float4(rgbM, 1.0);

    uint width, height;
    game_color.GetDimensions(width, height);
    float2 rcpFrame = 1.0 / float2(width, height);

    float lumaM = luma(rgbM);
    float lumaS = luma_at(posM + float2(0.0, 1.0) * rcpFrame);
    float lumaE = luma_at(posM + float2(1.0, 0.0) * rcpFrame);
    float lumaN = luma_at(posM + float2(0.0, -1.0) * rcpFrame);
    float lumaW = luma_at(posM + float2(-1.0, 0.0) * rcpFrame);

    float maxSM = max(lumaS, lumaM);
    float minSM = min(lumaS, lumaM);
    float maxESM = max(lumaE, maxSM);
    float minESM = min(lumaE, minSM);
    float maxWN = max(lumaN, lumaW);
    float minWN = min(lumaN, lumaW);
    float rangeMax = max(maxWN, maxESM);
    float rangeMin = min(minWN, minESM);
    float rangeMaxScaled = rangeMax * FXAA_EDGE_THRESHOLD;
    float range = rangeMax - rangeMin;
    float rangeMaxClamped = max(FXAA_EDGE_THRESHOLD_MIN, rangeMaxScaled);
    if (range < rangeMaxClamped)
        return float4(rgbM, 1.0);

    float lumaNW = luma_at(posM + float2(-1.0, -1.0) * rcpFrame);
    float lumaSE = luma_at(posM + float2(1.0, 1.0) * rcpFrame);
    float lumaNE = luma_at(posM + float2(1.0, -1.0) * rcpFrame);
    float lumaSW = luma_at(posM + float2(-1.0, 1.0) * rcpFrame);

    float lumaNS = lumaN + lumaS;
    float lumaWE = lumaW + lumaE;
    float subpixRcpRange = 1.0 / range;
    float subpixNSWE = lumaNS + lumaWE;
    float edgeHorz1 = (-2.0 * lumaM) + lumaNS;
    float edgeVert1 = (-2.0 * lumaM) + lumaWE;

    float lumaNESE = lumaNE + lumaSE;
    float lumaNWNE = lumaNW + lumaNE;
    float edgeHorz2 = (-2.0 * lumaE) + lumaNESE;
    float edgeVert2 = (-2.0 * lumaN) + lumaNWNE;

    float lumaNWSW = lumaNW + lumaSW;
    float lumaSWSE = lumaSW + lumaSE;
    float edgeHorz4 = (abs(edgeHorz1) * 2.0) + abs(edgeHorz2);
    float edgeVert4 = (abs(edgeVert1) * 2.0) + abs(edgeVert2);
    float edgeHorz3 = (-2.0 * lumaW) + lumaNWSW;
    float edgeVert3 = (-2.0 * lumaS) + lumaSWSE;
    float edgeHorz = abs(edgeHorz3) + edgeHorz4;
    float edgeVert = abs(edgeVert3) + edgeVert4;

    float subpixNWSWNESE = lumaNWSW + lumaNESE;
    float lengthSign = rcpFrame.x;
    bool horzSpan = edgeHorz >= edgeVert;
    float subpixA = subpixNSWE * 2.0 + subpixNWSWNESE;

    if (!horzSpan)
        lumaN = lumaW;
    if (!horzSpan)
        lumaS = lumaE;
    if (horzSpan)
        lengthSign = rcpFrame.y;
    float subpixB = (subpixA * (1.0 / 12.0)) - lumaM;

    float gradientN = lumaN - lumaM;
    float gradientS = lumaS - lumaM;
    float lumaNN = lumaN + lumaM;
    float lumaSS = lumaS + lumaM;
    bool pairN = abs(gradientN) >= abs(gradientS);
    float gradient = max(abs(gradientN), abs(gradientS));
    if (pairN)
        lengthSign = -lengthSign;
    float subpixC = saturate(abs(subpixB) * subpixRcpRange);

    float2 posB = posM;
    float2 offNP;
    offNP.x = (!horzSpan) ? 0.0 : rcpFrame.x;
    offNP.y = (horzSpan) ? 0.0 : rcpFrame.y;
    if (!horzSpan)
        posB.x += lengthSign * 0.5;
    if (horzSpan)
        posB.y += lengthSign * 0.5;

    float2 posN = posB - offNP * FXAA_STEP_SIZE[0];
    float2 posP = posB + offNP * FXAA_STEP_SIZE[0];
    float subpixD = ((-2.0) * subpixC) + 3.0;
    float lumaEndN = luma_at(posN);
    float subpixE = subpixC * subpixC;
    float lumaEndP = luma_at(posP);

    if (!pairN)
        lumaNN = lumaSS;
    float gradientScaled = gradient * 1.0 / 4.0;
    float lumaMM = lumaM - lumaNN * 0.5;
    float subpixF = subpixD * subpixE;
    bool lumaMLTZero = lumaMM < 0.0;

    lumaEndN -= lumaNN * 0.5;
    lumaEndP -= lumaNN * 0.5;
    bool doneN = abs(lumaEndN) >= gradientScaled;
    bool doneP = abs(lumaEndP) >= gradientScaled;
    if (!doneN)
        posN -= offNP * FXAA_STEP_SIZE[1];
    if (!doneP)
        posP += offNP * FXAA_STEP_SIZE[1];

    // The original unrolls this as nested `if (doneNP)` blocks; a loop with
    // an early break is the same walk.
    for (int step = 2; step < FXAA_STEPS; step++)
    {
        if (doneN && doneP)
            break;
        if (!doneN)
            lumaEndN = luma_at(posN) - lumaNN * 0.5;
        if (!doneP)
            lumaEndP = luma_at(posP) - lumaNN * 0.5;
        doneN = abs(lumaEndN) >= gradientScaled;
        doneP = abs(lumaEndP) >= gradientScaled;
        if (!doneN)
            posN -= offNP * FXAA_STEP_SIZE[step];
        if (!doneP)
            posP += offNP * FXAA_STEP_SIZE[step];
    }

    float dstN = posM.x - posN.x;
    float dstP = posP.x - posM.x;
    if (!horzSpan)
        dstN = posM.y - posN.y;
    if (!horzSpan)
        dstP = posP.y - posM.y;

    bool goodSpanN = (lumaEndN < 0.0) != lumaMLTZero;
    float spanLength = (dstP + dstN);
    bool goodSpanP = (lumaEndP < 0.0) != lumaMLTZero;
    float spanLengthRcp = 1.0 / spanLength;

    bool directionN = dstN < dstP;
    float dst = min(dstN, dstP);
    bool goodSpan = directionN ? goodSpanN : goodSpanP;
    float subpixG = subpixF * subpixF;
    float pixelOffset = (dst * (-spanLengthRcp)) + 0.5;
    float subpixH = subpixG * FXAA_SUBPIX;

    float pixelOffsetGood = goodSpan ? pixelOffset : 0.0;
    float pixelOffsetSubpix = max(pixelOffsetGood, subpixH) * saturate(settings.aa_strength);
    if (!horzSpan)
        posM.x += pixelOffsetSubpix * lengthSign;
    if (horzSpan)
        posM.y += pixelOffsetSubpix * lengthSign;

    return float4(scrub(game_color.SampleLevel(posM, 0.0).rgb), 1.0);
}
