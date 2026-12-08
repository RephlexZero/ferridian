//! The geometry stage's half of the contract: what the shim hands a pack's
//! GLSL core-shader overrides.
//!
//! The post chain's `Camera` block is [`crate::CameraUniforms`]; this module
//! describes the *other* surface a pack author writes against — the
//! `FerridianUniforms` block the shim fills every frame
//! (`FerridianRenderer.writeUniforms`), the shadow-map sampler, the material
//! ids stamped into terrain's `UV2` (`Materials.java`), and the defines a
//! core shader can be compiled with.
//!
//! These tables are the single description the toolchain renders from: the
//! `ferridian` CLI emits a pack's `uniforms.glsl`/`material.glsl` and the
//! editor reference (`ferridian.d.glsl`) from them, and its contract-sync
//! tests hold the hand-written Java (`FerridianRenderer`, `Materials`) and
//! the house pack's includes to them. Change the shim, change this table, and
//! the tests point at every file that now disagrees.

/// A member type of the std140 `FerridianUniforms` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlslType {
    Mat4,
    Vec4,
}

impl GlslType {
    pub fn as_glsl(self) -> &'static str {
        match self {
            GlslType::Mat4 => "mat4",
            GlslType::Vec4 => "vec4",
        }
    }

    /// std140 size; both types are already 16-byte aligned.
    pub fn std140_size(self) -> usize {
        match self {
            GlslType::Mat4 => 64,
            GlslType::Vec4 => 16,
        }
    }
}

/// One member of `FerridianUniforms`, in declaration (= upload) order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformField {
    pub name: &'static str,
    pub ty: GlslType,
    pub doc: &'static str,
}

/// The block's GLSL name; the shim binds it by this name.
pub const UNIFORM_BLOCK: &str = "FerridianUniforms";

/// `FerridianUniforms`, in the order `FerridianRenderer.writeUniforms`
/// uploads it.
#[rustfmt::skip]
pub const UNIFORMS: &[UniformField] = &[
    UniformField { name: "ShadowView", ty: GlslType::Mat4, doc: "camera-relative world -> light space, in blocks (+Z toward the light)" },
    UniformField { name: "ShadowProj", ty: GlslType::Mat4, doc: "light space -> shadow-map clip space, before distortion" },
    UniformField { name: "GbufferView", ty: GlslType::Mat4, doc: "camera-relative world -> view" },
    UniformField { name: "GbufferProj", ty: GlslType::Mat4, doc: "view -> clip" },
    UniformField { name: "GbufferViewInverse", ty: GlslType::Mat4, doc: "view -> camera-relative world" },
    UniformField { name: "GbufferProjInverse", ty: GlslType::Mat4, doc: "clip -> view" },
    UniformField { name: "PrevGbufferView", ty: GlslType::Mat4, doc: "last frame's GbufferView" },
    UniformField { name: "PrevGbufferProj", ty: GlslType::Mat4, doc: "last frame's GbufferProj" },
    UniformField { name: "SunDirection", ty: GlslType::Vec4, doc: "world, w = sun height" },
    UniformField { name: "MoonDirection", ty: GlslType::Vec4, doc: "world, w = moon height" },
    UniformField { name: "ShadowLightDirection", ty: GlslType::Vec4, doc: "whichever casts shadows; w = 1 sun, 0 moon. In the End a fixed light high in the sky (w = 1); none in the Nether" },
    UniformField { name: "SkyColorRain", ty: GlslType::Vec4, doc: "vanilla sky colour, a = rain strength" },
    UniformField { name: "FogColorEnd", ty: GlslType::Vec4, doc: "vanilla fog colour, a = render-distance fog end" },
    UniformField { name: "CameraPositionWrapped", ty: GlslType::Vec4, doc: "camera world position mod 4096, w = eye in water (1 water, 2 lava, 3 snow)" },
    UniformField { name: "CameraDeltaFrameTime", ty: GlslType::Vec4, doc: "camera movement since last frame, w = frame time (s)" },
    UniformField { name: "TimeParams", ty: GlslType::Vec4, doc: "x = day time ticks, y = seconds (wraps hourly), z = moon phase, w = star brightness" },
    UniformField { name: "ShadowParams", ty: GlslType::Vec4, doc: "x = half extent (blocks), y = resolution, z = distortion, w = enabled" },
    UniformField { name: "ViewParams", ty: GlslType::Vec4, doc: "x = width, y = height, z = near, w = far" },
    UniformField { name: "WorldParams", ty: GlslType::Vec4, doc: "x = dimension (0 overworld, -1 nether, 1 end), y = thunder, z = night vision, w = darkness" },
    UniformField { name: "SunriseColor", ty: GlslType::Vec4, doc: "vanilla sunrise/sunset tint" },
    UniformField { name: "HeldLight", ty: GlslType::Vec4, doc: "x = main hand, y = off hand: emitted light 0..1; z = sky light at the camera, 0..1, eased over about a second (cave fog); w = the brighter hand's light colour, 5-6-5 bits of r, g, b packed in an integer, 0 for the default warm" },
    UniformField { name: "CloudParams", ty: GlslType::Vec4, doc: "vanilla clouds: xy = where the camera (world x, z) sits on FerridianClouds, in blocks (12 per texel, wrapped), z = cloud layer bottom relative to the camera (blocks), w = opacity (0 when no clouds are drawn)" },
    UniformField { name: "WeatherParams", ty: GlslType::Vec4, doc: "x = lightning flash, 1 while the sky flashes and fading over about a tenth of a second (0 with the game's Hide Lightning Flashes on); y = wetness, 0..1: rises with rain over a few seconds and dries over about a minute after it stops; z = how wet open ground is: the rain falling at the camera (0 in biomes where it snows or never rains), and as it dries about half of y; w = 1 where the camera's biome is cold enough to snow, 0 elsewhere, eased over a few seconds" },
];

/// std140 size of the whole block.
pub fn uniform_block_size() -> usize {
    UNIFORMS.iter().map(|field| field.ty.std140_size()).sum()
}

/// Samplers the shim binds next to the block.
pub const SAMPLERS: &[(&str, &str)] = &[
    (
        "ShadowMap",
        "sun/moon shadow map depth (reversed-Z); look up with ShadowView, ShadowProj and the pack's distortion",
    ),
    (
        "ShadowMapTranslucent",
        "depth of the nearest translucent shadow caster (stained glass, ice; never water), same projection as ShadowMap",
    ),
    (
        "ShadowColor",
        "colour light keeps through that translucent caster; white where there is none",
    ),
    (
        "FerridianClouds",
        "the vanilla cloud texture, repeat-wrapped and linear: one texel per 12-block cell, alpha marks cloud; look up at (CloudParams.xy + pos.xz) / (12 * size)",
    ),
    (
        "FerridianSceneColor",
        "FERRIDIAN_SCENE only: the main target's colour just before translucent terrain, display-encoded",
    ),
    (
        "FerridianSceneDepth",
        "FERRIDIAN_SCENE only: the main target's reversed-Z depth just before translucent terrain",
    ),
    (
        "FerridianLights",
        "FERRIDIAN_LIGHTS only: the light-emitting blocks within 24 blocks of the camera, nearest first, one column each (64 x 3, RGBA8): row 0 x and z, row 1 y (16 bits each, low byte first: the block centre wrapped to 4096 blocks, in sixteenths, like CameraPositionWrapped) and b = light level * 17; row 2 the light's linear colour, alpha 0 past the last light",
    ),
    (
        "FerridianNormals",
        "FERRIDIAN_PBR only: the resource pack's labPBR `_n` maps laid out like the block atlas (same UV as Sampler0); flat (128, 128, 255, 255) where a sprite has none",
    ),
    (
        "FerridianSpecular",
        "FERRIDIAN_PBR only: the resource pack's labPBR `_s` maps laid out like the block atlas; all zero where a sprite has none (a real all-zero texel is stored with alpha 255)",
    ),
];

/// A material id the shim stamps into terrain `UV2.x >> 8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialId {
    /// Upper snake case, as in `Materials.java`; GLSL spells it `MAT_<name>`.
    pub name: &'static str,
    pub id: u32,
    pub doc: &'static str,
}

#[rustfmt::skip]
pub const MATERIALS: &[MaterialId] = &[
    MaterialId { name: "DEFAULT", id: 0, doc: "everything else (and every id while no terrain override is mounted)" },
    MaterialId { name: "LEAVES", id: 1, doc: "leaves" },
    MaterialId { name: "PLANT", id: 2, doc: "grass, flowers, crops: single-block vegetation" },
    MaterialId { name: "TALL_LOWER", id: 3, doc: "lower half of a two-block plant" },
    MaterialId { name: "TALL_UPPER", id: 4, doc: "upper half of a two-block plant" },
    MaterialId { name: "WATER", id: 5, doc: "water (the fluid)" },
    MaterialId { name: "GLASS", id: 6, doc: "glass and other transparent blocks" },
    MaterialId { name: "LAVA", id: 7, doc: "lava (the fluid)" },
    MaterialId { name: "EMISSIVE", id: 8, doc: "any other light-emitting block" },
    MaterialId { name: "TORCH", id: 9, doc: "torches, lanterns, candles, end rods (lit)" },
    MaterialId { name: "VINE", id: 10, doc: "vines, roots, lichen" },
    MaterialId { name: "LILY", id: 11, doc: "lily pads" },
    MaterialId { name: "ICE", id: 12, doc: "ice" },
    MaterialId { name: "METAL", id: 13, doc: "iron, gold, copper and netherite blocks" },
    MaterialId { name: "FIRE", id: 14, doc: "fire and campfires" },
    MaterialId { name: "PORTAL", id: 15, doc: "nether portal, end portal and gateway" },
    MaterialId { name: "POLISHED", id: 16, doc: "polished, smooth and glazed stone: a dull sheen" },
    MaterialId { name: "ORE", id: 17, doc: "overworld ores (for packs with glowing ores)" },
    MaterialId { name: "NETHER_ORE", id: 18, doc: "nether ores: the ore is the bright part, the netherrack is not" },
    MaterialId { name: "SNOW", id: 19, doc: "snow layers, snow blocks and powder snow" },
];

/// How the shim packs a material and flags into terrain's `UV2`.
pub const MATERIAL_ENCODING: &str = "UV2.x = block light | material << 8; UV2.y = sky light | flags << 8 (bit 0: vertex at the top of its plant)";

/// A preprocessor define a core shader may be compiled with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderDefine {
    pub name: &'static str,
    pub doc: &'static str,
}

/// Defines the shim itself adds.
pub const SHIM_DEFINES: &[ShaderDefine] = &[
    ShaderDefine {
        name: "FERRIDIAN",
        doc: "set on every world pipeline the shim extends: FerridianUniforms and ShadowMap exist. Guard every use, so the same file still compiles without the shim",
    },
    ShaderDefine {
        name: "FERRIDIAN_SCENE",
        doc: "translucent terrain only, alongside FERRIDIAN: FerridianSceneColor and FerridianSceneDepth exist (off with FERRIDIAN_WATER_SSR=0)",
    },
    ShaderDefine {
        name: "FERRIDIAN_END_SKY",
        doc: "core/position_tex_color on the End's sky box only, alongside FERRIDIAN (the GUI shares that shader): paint the End sky; the box is 100 blocks out, camera-relative",
    },
    ShaderDefine {
        name: "FERRIDIAN_WEATHER",
        doc: "core/particle on the rain and snow pipelines (minecraft:pipeline/weather and its OIT set) only, alongside FERRIDIAN (every particle shares that shader): Sampler0 is the rain or snow texture",
    },
    ShaderDefine {
        name: "FERRIDIAN_PBR",
        doc: "every terrain pipeline, alongside FERRIDIAN: FerridianNormals and FerridianSpecular exist (off with FERRIDIAN_PBR=0)",
    },
    ShaderDefine {
        name: "FERRIDIAN_LIGHTS",
        doc: "every terrain pipeline and core/entity, core/item and core/block, alongside FERRIDIAN: FerridianLights exists (off with FERRIDIAN_LIGHTS=0)",
    },
    ShaderDefine {
        name: "TRANSLUCENT_SHADOW",
        doc: "core/ferridian_shadow only: the translucent caster pass, writing the colour light keeps into ShadowColor",
    },
];

/// Variant defines the game compiles core shaders with (the matrix
/// `ferridian check` walks lives in `tools/shader-variants.toml`).
#[rustfmt::skip]
pub const GAME_DEFINES: &[ShaderDefine] = &[
    ShaderDefine { name: "ALPHA_CUTOUT", doc: "alpha-test threshold (0.1 or 0.5); discard below it" },
    ShaderDefine { name: "MULTIDRAW_TERRAIN", doc: "terrain drawn with multi-draw-indirect: chunk offsets come from vertex inputs, not ChunkSection" },
    ShaderDefine { name: "OIT", doc: "order-independent transparency is on for this pipeline" },
    ShaderDefine { name: "OIT_ACCUMULATE", doc: "OIT accumulation phase" },
    ShaderDefine { name: "OIT_ALPHA_ONLY", doc: "OIT alpha-only phase (no colour output)" },
    ShaderDefine { name: "OIT_DEPTH_BOUNDS", doc: "OIT depth-bounds phase" },
    ShaderDefine { name: "OIT_TRANSMITTANCE", doc: "OIT transmittance phase" },
    ShaderDefine { name: "OIT_ADDITIVE", doc: "additive OIT blending" },
    ShaderDefine { name: "PER_FACE_LIGHTING", doc: "entity lighting per face, not per vertex" },
    ShaderDefine { name: "EMISSIVE", doc: "entity layer ignores the lightmap" },
    ShaderDefine { name: "NO_OVERLAY", doc: "no hurt/white overlay texture" },
    ShaderDefine { name: "NO_CARDINAL_LIGHTING", doc: "no directional entity shading" },
    ShaderDefine { name: "APPLY_TEXTURE_MATRIX", doc: "UVs go through TextureMat" },
    ShaderDefine { name: "GLINT", doc: "enchantment glint layer" },
    ShaderDefine { name: "GLINT_SPECIAL", doc: "special glint (tridents, items in GUI)" },
    ShaderDefine { name: "DISSOLVE", doc: "dissolve effect (e.g. creaking)" },
    ShaderDefine { name: "RENDERPEARL_DEPTH_IS_ZERO_TO_ONE", doc: "the backend's clip depth is [0, 1] (always on Vulkan)" },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_size_matches_the_shims_upload() {
        // FerridianRenderer.UBO_SIZE = 8 * 64 + 15 * 16.
        assert_eq!(uniform_block_size(), 8 * 64 + 15 * 16);
    }

    #[test]
    fn material_ids_are_dense_and_ordered() {
        for (index, material) in MATERIALS.iter().enumerate() {
            assert_eq!(material.id as usize, index, "{}", material.name);
        }
    }
}
