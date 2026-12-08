// The `grade` pass (pack.toml): contrast and a vignette over the frame.
// Save while `ferridian dev` runs and the game swaps it in; a compile error
// shows in game, and the old chain keeps running.

#include "fullscreen.slang"

// Inputs bind by NAME: this must be called what pack.toml's `inputs` says.
[[vk::binding(0, 0)]]
Sampler2D game_color;

// pack.toml's [[constant]]s, matched by member name.
struct Settings
{
    float contrast;
    float vignette;
};

[[vk::push_constant]]
ConstantBuffer<Settings> settings;

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{
    float3 color = game_color.Sample(input.uv).rgb;
    color = saturate((color - 0.5) * settings.contrast + 0.5);
    float2 fromCentre = input.uv - 0.5;
    color *= 1.0 - settings.vignette * dot(fromCentre, fromCentre) * 2.0;
    return float4(color, 1.0);
}
