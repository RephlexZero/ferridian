// The fullscreen-triangle vertex stage shared by every *graphics* pass in
// ferrous. Split from common.slang so a compute pass could include the
// camera and helpers without dragging a vertex entry point into its module
// (ferrous has no compute pass today; the split costs nothing and keeps the
// two files honest about what they are).
//
// Every graphics pass in this engine is a hardcoded 3-vertex draw with no
// vertex input state (see docs/src/internals/pack-capabilities.md) — there
// is no other shape a graphics pass can take.

struct VsOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vs_main(uint vertexId: SV_VertexID)
{
    VsOut output;
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    output.uv = uv;
    return output;
}
