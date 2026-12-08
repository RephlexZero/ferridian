// A game-shaped synthetic scene for layer↔executor tests: color is a
// warm-left / cool-right albedo split, depth is two plateaus written through
// SV_Depth — near geometry in the top half, the far plane in the bottom.
// Hardware depth is hyperbolic under the reference pack's placeholder camera
// (NEAR 0.05, FAR 512), so a smooth ramp would collapse almost the whole far
// field into one quantization step; plateaus are what actually exercise the
// fog march.
//
// Reversed-Z, matching Minecraft 26.2's real Vulkan backend and
// `common.slang`'s `linearize_depth` (README follow-ups): 1.0 at the near
// plane, 0.0 at the far plane/empty-sky clear.
//
// The far plateau is deliberately NOT 0.0. Exactly 0.0 is the depth *clear*
// — the value a pixel keeps when the game drew nothing there — and the pack
// now correctly refuses to march fog through it (`is_sky_depth`, added when
// the reference pack was found rendering real skies as a flat wash). A far
// plateau written at 0.0 is therefore sky, not distant geometry, and the fog
// assertion downstream had quietly lost the only surface it was measuring:
// both plateaus came back identical. This value sits far enough out to still
// saturate the march (~253 view units against the near plateau's ~0.07) while
// being unambiguously above the sky sentinel.

// Distant geometry, not the sky clear — see the reversed-Z note above.
static const float FAR_GEOMETRY_DEPTH = 1e-4;

struct VsOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vs_main(uint vertexId: SV_VertexID)
{
    // Fullscreen triangle from the vertex id; no vertex buffer needed.
    VsOut output;
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    output.uv = uv;
    return output;
}

struct FsOut
{
    float4 color : SV_Target;
    float depth : SV_Depth;
};

[shader("fragment")]
FsOut fs_main(VsOut input)
{
    FsOut output;
    float3 albedo = input.uv.x < 0.5
        ? float3(200.0, 140.0, 80.0) / 255.0
        : float3(80.0, 120.0, 200.0) / 255.0;
    output.color = float4(albedo, 1.0);
    output.depth = input.uv.y < 0.5 ? 178.0 / 255.0 : FAR_GEOMETRY_DEPTH;
    return output;
}
