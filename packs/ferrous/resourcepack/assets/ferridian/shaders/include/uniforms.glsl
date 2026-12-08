#ifndef FERRIDIAN_UNIFORMS_GLSL
#define FERRIDIAN_UNIFORMS_GLSL

// Everything the shim publishes each frame. Only present when the pipeline
// was extended (the shim defines FERRIDIAN), so guard every use.
//
// Spaces: "camera-relative world" = world space translated so the camera is
// at the origin (what terrain's `pos` already is). ShadowView takes that to
// light space in blocks (+Z toward the light); ShadowProj takes light space
// to the shadow map's clip space before distortion.
#ifdef FERRIDIAN
layout(std140) uniform FerridianUniforms {
    mat4 ShadowView;
    mat4 ShadowProj;
    mat4 GbufferView;
    mat4 GbufferProj;
    mat4 GbufferViewInverse;
    mat4 GbufferProjInverse;
    mat4 PrevGbufferView;
    mat4 PrevGbufferProj;
    vec4 SunDirection;          // world, w = sun height
    vec4 MoonDirection;         // world, w = moon height
    vec4 ShadowLightDirection;  // whichever casts shadows; w = 1 sun, 0 moon; in the End a fixed light high in its sky
    vec4 SkyColorRain;          // vanilla sky colour, a = rain strength
    vec4 FogColorEnd;           // vanilla fog colour, a = render-distance fog end
    vec4 CameraPositionWrapped; // camera world position mod 4096, w = eye in water (1 water, 2 lava, 3 snow)
    vec4 CameraDeltaFrameTime;  // camera movement since last frame, w = frame time (s)
    vec4 TimeParams;            // x = day time ticks, y = seconds (wraps hourly), z = moon phase, w = star brightness
    vec4 ShadowParams;          // x = half extent (blocks), y = resolution, z = distortion, w = enabled
    vec4 ViewParams;            // x = width, y = height, z = near, w = far
    vec4 WorldParams;           // x = dimension (0 overworld, -1 nether, 1 end), y = thunder, z = night vision, w = darkness
    vec4 SunriseColor;          // vanilla sunrise/sunset tint
    vec4 HeldLight;             // x = main hand, y = off hand: emitted light 0..1; z = sky light at the camera, eased (cave fog); w = held light colour, 5-6-5 packed, 0 default
    vec4 CloudParams;           // vanilla clouds: xy = camera on FerridianClouds (blocks), z = layer bottom - camera y, w = opacity (0 none)
    vec4 WeatherParams;         // x = lightning flash 0..1 (0 with Hide Lightning Flashes); y = wetness (dries over a minute after rain); z = ground wetness here; w = 1 in a biome cold enough to snow
};
uniform sampler2D ShadowMap;
// Coloured shadows: depth of the nearest translucent caster (stained glass,
// ice; never water) and the colour it lets through, white where none.
uniform sampler2D ShadowMapTranslucent;
uniform sampler2D ShadowColor;
// The vanilla cloud texture (repeat, linear): one texel per 12-block cell,
// alpha marks cloud. Look up at (CloudParams.xy + pos.xz) / (12 * size).
uniform sampler2D FerridianClouds;

// Translucent terrain only: the main target's colour and depth as they were
// just before translucent terrain was drawn (sky, opaque and cutout terrain,
// solid entities). Colour is display-encoded, like the target; depth is the
// game's reversed-Z device depth (1 near, 0 far / sky).
#ifdef FERRIDIAN_SCENE
uniform sampler2D FerridianSceneColor;
uniform sampler2D FerridianSceneDepth;
#endif

// Terrain only: the resource pack's labPBR normal (`_n`) and specular (`_s`)
// maps, laid out like the block atlas, so they share terrain's UV. Flat
// normal and all-zero specular where a sprite has none.
// Terrain only: the light-emitting blocks around the camera, one column
// each: row 0 x and z, row 1 y (16 bits each, low byte first, the block
// centre wrapped to 4096 blocks in sixteenths, like CameraPositionWrapped)
// and the light level * 17 in b; row 2 the light's colour, alpha 0 past
// the last one.
#ifdef FERRIDIAN_LIGHTS
uniform sampler2D FerridianLights;
#endif

#ifdef FERRIDIAN_PBR
uniform sampler2D FerridianNormals;
uniform sampler2D FerridianSpecular;
#endif
#endif

#endif
