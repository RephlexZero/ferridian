// The vertex stage every graphics pass shares: one triangle covering the
// screen, no vertex buffers. Include it, then write `fs_main`.

struct VsOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0; // 0,0 top-left to 1,1 bottom-right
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
