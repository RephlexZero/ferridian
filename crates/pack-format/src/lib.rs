//! Pack manifest schema and artifact reflection types.
//!
//! Types only: parsing from strings, structural validation, serde. No file
//! I/O lives here — that keeps the whole crate runnable under Miri and makes
//! the manifest parser a clean fuzz target (`fuzz/fuzz_targets/pack_manifest.rs`),
//! since pack manifests are untrusted input. SPIR-V reflection lives here for
//! the same reason: it is part of the artifact format, both the compiler
//! (producing `reflection.toml`) and the engine (re-reflecting loaded modules
//! to wire descriptors) parse it, and its input is equally untrusted.

pub mod reflection;
pub mod texture;

pub use reflection::{
    BindingReflection, EntryPointReflection, PushConstantBlockReflection, PushConstantMember,
    ShaderReflection, reflect_spirv,
};
pub use texture::{
    ColorSpace, DecodedTexture, MAX_TEXTURE_BYTES, MAX_TEXTURE_DIMENSION, TextureDecl, TextureError,
};

use std::collections::BTreeMap;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

/// Resources the engine provides to every pack; passes may read these without
/// any pack having written them. Mirrors `ferridian_engine::BUILTIN_RESOURCES`.
pub const BUILTIN_RESOURCES: [&str; 3] = ["game_color", "game_depth", "swapchain"];

/// The naming convention for reading a history resource's *previous* frame
/// value: a pass declares `history = ["ao_accum"]` on the output that should
/// persist, and any pass (including the same one) may then list
/// `prev_ao_accum` in its own `inputs` to sample what `ao_accum` held last
/// frame.
///
/// This prefix, plus the `history` flag being attached to the *declaration*
/// that produces a resource rather than to the read site, is the whole
/// mechanism that keeps a history read from ever looking like a same-frame
/// cycle to [`ferridian_engine`]'s pass graph (`crates/engine/src/lib.rs`):
/// the write name (`ao_accum`) and the read name (`prev_ao_accum`) are
/// always textually distinct resources, so `graph_from_manifest`
/// (`crates/engine/src/pack.rs`) can register `prev_ao_accum` as an
/// *external* input — exactly like a builtin or a pack texture, available
/// unconditionally, satisfied by nothing in this frame's own schedule —
/// without teaching the DAG's cycle/multiple-writer detection a new concept
/// at all. The alternative this project considered and rejected was a
/// single shared name read and written by the same pass (the most direct
/// spelling of "give me what I wrote last frame"), but that requires the
/// graph to special-case "a self-read of a resource this same pass writes is
/// not a cycle, provided it's flagged as history" — a carve-out inside the
/// one piece of validation this codebase most wants to stay simple and
/// exhaustively correct. Two distinct names cost a pack author one extra
/// `prev_` keystroke and buy a strictly simpler, unmodified graph.
///
/// The prefix is reserved: [`PackManifest::validate`] rejects any pass
/// output or texture name that starts with it, so `prev_<name>` can never be
/// ambiguous between "the engine's derived history-read pseudo-resource" and
/// "a resource a pack actually declared under that literal name."
pub const HISTORY_PREFIX: &str = "prev_";

/// The input name a pass declares to read `name`'s previous-frame value.
pub fn history_read_name(name: &str) -> String {
    format!("{HISTORY_PREFIX}{name}")
}

/// The infix that names one level of a mip chain: level `k` (for `k >= 1`)
/// of a chain declared as `mips = { bloom = 6 }` is the resource
/// `bloom_mip<k>` — `bloom_mip1` through `bloom_mip5`. Level 0 has exactly
/// one spelling, the chain's own name (`bloom`), so that a pass reading a
/// chain's base level is indistinguishable from a pass reading any ordinary
/// intermediate.
///
/// This is the same move [`HISTORY_PREFIX`] makes, for the same reason. A
/// downsample pyramid is several passes writing *one image*, each reading
/// the level the previous one wrote — which, spelled as one resource name,
/// is a resource with many writers, read and written by the same passes:
/// both things `ferridian_engine`'s pass graph exists to reject. Giving
/// every level its own name makes each one an ordinary single-writer node
/// in that graph, so a pyramid's whole schedule (level `k` strictly after
/// level `k-1`, every consumer after the level it reads) falls out of the
/// existing, unmodified dependency sort, and the executor is the only layer
/// that knows the levels share one `VkImage`.
///
/// Every name ending in `_mip<digits>` or [`MIP_CHAIN_SUFFIX`] is reserved
/// for this mechanism: [`PackManifest::validate`] accepts one only when it
/// names a level or the whole chain of a resource some pass actually
/// declares `mips` for.
pub const MIP_LEVEL_INFIX: &str = "_mip";

/// The suffix that names a whole mip chain as one sampled binding:
/// `bloom_mips` is a view of every level of `bloom` at once, for a shader
/// that picks its level itself (`SampleLevel(uv, lod)`). A pass reading it
/// is scheduled after the writer of *every* level, not just level 0.
pub const MIP_CHAIN_SUFFIX: &str = "_mips";

/// The most levels a chain may declare: a full chain for a 32768-texel
/// dimension, which is past any image a Vulkan device will create. The real
/// ceiling is the frame — a chain can never have more levels than its own
/// level-0 extent supports, which is only known once the frame size is, so
/// the executor checks that against the real extent
/// (`ferridian_vk_rt::exec::ExecError::MipChainTooDeep`).
pub const MAX_MIP_LEVELS: u32 = 16;

/// The resource name of level `level` of the chain `name` — `name` itself
/// for level 0 (see [`MIP_LEVEL_INFIX`] for why level 0 has no suffix).
pub fn mip_level_name(name: &str, level: u32) -> String {
    if level == 0 {
        name.to_owned()
    } else {
        format!("{name}{MIP_LEVEL_INFIX}{level}")
    }
}

/// The input name that samples every level of the chain `name` at once.
pub fn mip_chain_name(name: &str) -> String {
    format!("{name}{MIP_CHAIN_SUFFIX}")
}

/// Which part of a mip chain a resource name addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MipView {
    /// One level, through a single-level image view. Every ordinary
    /// (non-chain) resource is always `Level(0)`.
    Level(u32),
    /// Every level, through one view spanning the whole chain.
    Chain,
}

/// The syntactic shape of a mip-reserved name, before anything checks it
/// against a declared chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MipName<'a> {
    /// `<base>_mip<digits>`. `digits` is kept as written so validation can
    /// reject a non-canonical spelling (`_mip01`, `_mip0`) instead of
    /// silently aliasing it.
    Level { base: &'a str, digits: &'a str },
    /// `<base>_mips`.
    Chain { base: &'a str },
}

impl<'a> MipName<'a> {
    pub fn base(self) -> &'a str {
        match self {
            MipName::Level { base, .. } | MipName::Chain { base } => base,
        }
    }

    /// The level this name canonically addresses, if it is a well-formed
    /// level name: decimal, no leading zero, at least 1.
    pub fn canonical_level(self) -> Option<u32> {
        match self {
            MipName::Level { digits, .. } => {
                let level: u32 = digits.parse().ok()?;
                (level >= 1 && level.to_string() == digits).then_some(level)
            }
            MipName::Chain { .. } => None,
        }
    }
}

/// Split a name into its mip-reserved shape, if it has one. Purely
/// syntactic: `foo_mip3` parses whether or not `foo` is a declared chain.
pub fn parse_mip_name(name: &str) -> Option<MipName<'_>> {
    if let Some(base) = name.strip_suffix(MIP_CHAIN_SUFFIX)
        && !base.is_empty()
    {
        return Some(MipName::Chain { base });
    }
    let at = name.rfind(MIP_LEVEL_INFIX)?;
    let (base, rest) = (&name[..at], &name[at + MIP_LEVEL_INFIX.len()..]);
    (!base.is_empty() && !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        .then_some(MipName::Level { base, digits: rest })
}

/// Resolve a resource name from a *validated* manifest to the resource it
/// belongs to and the part of it it addresses: `bloom_mip2` is
/// `("bloom", Level(2))`, `bloom_mips` is `("bloom", Chain)`, and anything
/// that isn't mip-shaped is itself at `Level(0)`. Only meaningful after
/// [`PackManifest::validate`], which is what guarantees every mip-shaped
/// name here is canonical and names a declared chain.
pub fn mip_ref(name: &str) -> (&str, MipView) {
    match parse_mip_name(name) {
        Some(MipName::Chain { base }) => (base, MipView::Chain),
        Some(parsed @ MipName::Level { base, .. }) => match parsed.canonical_level() {
            Some(level) => (base, MipView::Level(level)),
            None => (name, MipView::Level(0)),
        },
        None => (name, MipView::Level(0)),
    }
}

/// Every mip chain a manifest declares, by base name, with its level count.
/// Order-independent across passes, for the same reason history
/// declarations are: a level write or chain read anywhere in the manifest
/// names a chain by its declaration, never by schedule position.
pub fn declared_mip_chains(manifest: &PackManifest) -> BTreeMap<&str, u32> {
    manifest
        .passes
        .iter()
        .flat_map(|pass| {
            pass.mips
                .iter()
                .map(|(name, &levels)| (name.as_str(), levels))
        })
        .collect()
}

// `constants` carries `f64` defaults/bounds (see `ConstantValue`), and `f64`
// has no total order, so `PackManifest` gives up `Eq` (kept: `PartialEq`,
// which is all `assert_eq!`/tests need — nothing in the tree stores a
// manifest as a map key or in a hash-based set).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackManifest {
    pub pack: PackInfo,
    #[serde(default)]
    pub requirements: Requirements,
    /// Texture assets the pack ships itself (noise, LUTs, sky gradients) —
    /// available to every pass's `inputs` by name, exactly like a builtin.
    /// Declared before passes in the manifest but validated as a resource
    /// namespace, not a schedule position: nothing writes a texture, so it
    /// never appears in a pass's `outputs`.
    #[serde(rename = "texture", default)]
    pub textures: Vec<TextureDecl>,
    #[serde(rename = "pass", default)]
    pub passes: Vec<PassDecl>,
    /// Named constants a pack declares, independent of any one pass. A
    /// pass's shader opts in to some subset by declaring a
    /// `[[vk::push_constant]]` struct whose member names match entries here;
    /// the engine checks the reflected member types against these
    /// declarations at load time (`ferridian_engine::exec`), the same
    /// "mismatch is a load-time error" posture as named resource binding.
    #[serde(rename = "constant", default)]
    pub constants: Vec<ConstantDecl>,
    /// Named presets for the in-game options menu (`[[profile]]`, e.g. Low /
    /// Medium / High / Ultra): each sets some of the pack's knobs, either a
    /// `[[constant]]` here or a geometry `#define` in the resource pack's
    /// `settings.glsl`. Only the constants are checked here (shape and
    /// range); define names live in GLSL, which the shim reads, not packc.
    #[serde(rename = "profile", default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<ProfileDecl>,
}

/// One `[[profile]]` preset: a name and the knob values it sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileDecl {
    pub name: String,
    #[serde(default)]
    pub values: BTreeMap<String, ConstantValue>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackInfo {
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub authors: Vec<String>,
    /// One or two sentences for the in-game pack list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Capability tier a pack requires (§3.3 of the project plan).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierRequirement {
    /// Vulkan 1.3 core + portability-subset clean (MoltenVK-safe).
    #[default]
    Baseline,
    /// May use mesh shading / ray query where present.
    Enhanced,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Requirements {
    #[serde(default)]
    pub tier: TierRequirement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassKind {
    Graphics,
    Compute,
}

/// How a pass's sampled input is filtered. Nearest is the default: every
/// same-extent read at texel centers is filter-invariant, and nearest is the
/// only mode universally legal on depth formats (linear filtering of depth
/// is an optional format feature).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Filter {
    #[default]
    Nearest,
    Linear,
}

/// How large a pass's own output images are, relative to the frame's own
/// extent. A named set rather than an arbitrary multiplier: a float invites
/// disagreement about rounding between whoever picks 0.37 and whoever has to
/// implement it, and it would also cost this type its derived `Eq` (no float
/// type implements it), which `PackManifest`'s own round-trip tests rely on
/// for every field. [`Scale::scale_dim`] is the one place the rounding rule
/// lives, and it is unit-tested directly rather than left implicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    #[default]
    Full,
    Half,
    Quarter,
}

impl Scale {
    /// The integer divisor this scale applies (1, 2, 4).
    pub fn divisor(self) -> u32 {
        match self {
            Scale::Full => 1,
            Scale::Half => 2,
            Scale::Quarter => 4,
        }
    }

    /// Scale one dimension, rounding up. A 1359px-wide frame at half scale is
    /// `680`, not the unrepresentable `679.5` or a silently-truncated `679`:
    /// ceiling division is the only rounding rule under which every full-res
    /// texel maps into *some* half-res texel, so a full-res read of this
    /// image (the whole point of a scaled intermediate — e.g. half-res bloom
    /// sampled back into the full-res composite) never samples past its far
    /// edge. Floored to a minimum of 1 so a pathological 1px frame dimension
    /// can never produce a zero-sized image.
    pub fn scale_dim(self, dim: u32) -> u32 {
        dim.div_ceil(self.divisor()).max(1)
    }
}

/// The pixel format of a pass's own output images, chosen from a small named
/// set rather than a raw Vulkan format. Exposing `vk::Format` directly here
/// would make an arbitrary enum from another crate's ABI something this
/// format-agnostic crate owed compatibility to forever; a small closed set
/// keeps the manifest surface stable while still covering what the quality
/// roadmap actually needs. None of these are assumed universally supported —
/// the executor checks each one against `vkGetPhysicalDeviceFormatProperties`
/// for the usage it actually needs before ever creating an image from it, and
/// rejects the pack cleanly (an `ExecError`, not a driver crash) if the
/// device disagrees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntermediateFormat {
    /// 4x16-bit float. The engine's original, unconditional default: passes
    /// exchange scene-referred values that exceed `[0,1]`, and this holds
    /// them everywhere at 64 bits per pixel.
    #[default]
    Rgba16Float,
    /// 1x16-bit float, at a quarter of the default's bandwidth. For a single
    /// scene-referred channel that still needs to exceed `[0,1]` — a fog
    /// density, a pre-tonemap luminance.
    R16Float,
    /// 1x8-bit unorm, at an eighth of the default's bandwidth. For a single
    /// already-`[0,1]` channel — an AO mask, a shadow term.
    R8Unorm,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassDecl {
    pub name: String,
    pub kind: PassKind,
    /// Path to the Slang source, relative to the manifest.
    pub shader: String,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
    /// Sampler filter per input (`filters = { game_color = "linear" }`);
    /// unlisted inputs get [`Filter::Nearest`]. Keys must name declared
    /// inputs of this pass.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub filters: BTreeMap<String, Filter>,
    /// Resolution of every image this pass writes, relative to the frame
    /// (`scale = "half"`). Applies uniformly to all of a pass's outputs —
    /// they already share one extent today (one framebuffer, one dispatch
    /// grid), so a per-output override would be a manifest field with no
    /// executor behaviour behind it. Must stay [`Scale::Full`] for a pass
    /// that writes `swapchain`: rejected at load time by
    /// [`PackManifest::validate`], because the frame's own resolution is not
    /// a pass's to change.
    #[serde(default)]
    pub scale: Scale,
    /// Pixel format of every image this pass writes (`format = "r8_unorm"`).
    /// Same uniformity rule and the same swapchain restriction as `scale`.
    #[serde(default)]
    pub format: IntermediateFormat,
    /// Which of this pass's own `outputs` should persist across frames
    /// rather than being freshly (re)allocated every execution — a subset of
    /// `outputs`, checked in [`PackManifest::validate`]. Declaring a name
    /// here is what makes [`history_read_name`] of it (`prev_<name>`) a
    /// legal `inputs` entry anywhere in the manifest; see [`HISTORY_PREFIX`]
    /// for the full reasoning behind expressing history this way instead of
    /// one name read and written by the same pass. Never legal for
    /// `swapchain` — the game's own presented image has no "last frame" a
    /// pack gets to keep, only the game does.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<String>,
    /// Which of this pass's own `outputs` are mip chains, and how many
    /// levels each has (`mips = { bloom = 6 }`, level 0 included). This pass
    /// writes level 0, at this pass's own `scale`/`format`; every other level
    /// is written by its own pass, named [`mip_level_name`] (`bloom_mip1`
    /// ...), sized by halving the previous level the way Vulkan does
    /// (`max(1, floor(extent / 2))` per level) and stored in the chain's
    /// format. A count, never "as many as fit": each level needs a pass that
    /// writes it, and a manifest can only name a fixed number of passes, so
    /// a resolution-dependent level count would leave the deepest levels
    /// either unwritten or needing a loop construct this manifest does not
    /// have. Never legal for `swapchain` or a `history` resource.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mips: BTreeMap<String, u32>,
}

/// The Vulkan spec's guaranteed minimum `maxPushConstantsSize` (§41.2's
/// device-limit table — every conformant implementation supports at least
/// this much, many support more, but targeting the guaranteed floor means a
/// pack never depends on a limit only some devices honor). A pack's *entire*
/// named-constants catalog is capped at this many bytes: in the common case
/// a pack shares one push-constant block across most of its passes, and even
/// when it doesn't, capping the catalog this way means any subset a single
/// pass draws from trivially fits too, with no per-pass reflection-time
/// arithmetic needed to prove it.
pub const PUSH_CONSTANT_BUDGET_BYTES: u32 = 128;

/// The basic shapes a pack-declared constant may take, and the shapes a
/// push-constant member's reflected SPIR-V type is checked against.
///
/// Deliberately small: floats, 32-bit integers, a shader-side boolean
/// convention, and `f32` vectors up to 4 components. Matrices, arrays,
/// doubles, and nested structs are out of scope — nothing among
/// `packs/ferrous`'s tunables (`AO_RADIUS`, `AO_STRENGTH`, `BLOOM_INTENSITY`, the
/// bloom thresholds) needs more than this, and a manifest declaring an
/// exotic type is refused at load time rather than accepted and
/// mishandled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstantType {
    F32,
    I32,
    U32,
    /// SPIR-V has no legal boolean representation inside a push-constant
    /// block (`OpTypeBool` may not back an `Offset`-decorated struct
    /// member per the SPIR-V spec) — this is the ordinary shader convention
    /// of a `uint` field holding 0 or 1. A pack author writes `uint` in the
    /// shader's push-constant struct and `type = "bool"` in the manifest;
    /// [`ConstantType::compatible_with_reflected`] is where that mapping is
    /// enforced.
    Bool,
    Vec2,
    Vec3,
    Vec4,
}

impl ConstantType {
    /// Size in bytes of this type's SPIR-V representation.
    pub fn size(self) -> u32 {
        match self {
            ConstantType::F32 | ConstantType::I32 | ConstantType::U32 | ConstantType::Bool => 4,
            ConstantType::Vec2 => 8,
            ConstantType::Vec3 => 12,
            ConstantType::Vec4 => 16,
        }
    }

    /// Number of scalar components (vectors > 1, everything else 1).
    pub fn components(self) -> usize {
        match self {
            ConstantType::Vec2 => 2,
            ConstantType::Vec3 => 3,
            ConstantType::Vec4 => 4,
            ConstantType::F32 | ConstantType::I32 | ConstantType::U32 | ConstantType::Bool => 1,
        }
    }

    /// Whether a push-constant member reflected as `reflected` (always one
    /// of `F32`/`I32`/`U32`/`Vec2`/`Vec3`/`Vec4` — reflection never produces
    /// `Bool`, since SPIR-V can't express one in a block) satisfies a
    /// manifest declaration of `self`.
    pub fn compatible_with_reflected(self, reflected: ConstantType) -> bool {
        match self {
            ConstantType::Bool => reflected == ConstantType::U32,
            other => other == reflected,
        }
    }
}

/// A constant's default/min/max, shaped by its declared [`ConstantType`].
/// `f64` throughout regardless of the target type's precision — this is
/// manifest-side bookkeeping, not the GPU encoding (see
/// `ferridian_engine::exec::PushConstantsPlan`, which holds the final
/// little-endian bytes).
///
/// `Serialize`/`Deserialize` are hand-written rather than `#[serde(untagged)]`
/// over `{Bool, Number(f64), Vector(Vec<f64>)}`: untagged enums pick a
/// variant by which one *parses*, and `f64`'s own `Deserialize` impl doesn't
/// accept a bare TOML integer (`default = 2`) on every format — going
/// through `toml::Value` first accepts both `Integer` and `Float` uniformly,
/// which is what a pack author writing a whole-number default expects to
/// just work.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstantValue {
    Bool(bool),
    Number(f64),
    Vector(Vec<f64>),
}

impl<'de> Deserialize<'de> for ConstantValue {
    fn deserialize<D>(deserializer: D) -> Result<ConstantValue, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = toml::Value::deserialize(deserializer)?;
        let as_f64 = |value: &toml::Value| -> Option<f64> {
            match value {
                toml::Value::Integer(i) => Some(*i as f64),
                toml::Value::Float(f) => Some(*f),
                _ => None,
            }
        };
        match &value {
            toml::Value::Boolean(b) => Ok(ConstantValue::Bool(*b)),
            toml::Value::Integer(_) | toml::Value::Float(_) => Ok(ConstantValue::Number(
                as_f64(&value).expect("matched Integer/Float above"),
            )),
            toml::Value::Array(items) => items
                .iter()
                .map(|item| {
                    as_f64(item).ok_or_else(|| {
                        serde::de::Error::custom(
                            "constant vector default elements must all be numbers",
                        )
                    })
                })
                .collect::<Result<Vec<f64>, D::Error>>()
                .map(ConstantValue::Vector),
            _ => Err(serde::de::Error::custom(
                "constant default must be a bool, a number, or an array of numbers",
            )),
        }
    }
}

impl Serialize for ConstantValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            ConstantValue::Bool(b) => serializer.serialize_bool(*b),
            ConstantValue::Number(n) => serializer.serialize_f64(*n),
            ConstantValue::Vector(v) => v.serialize(serializer),
        }
    }
}

impl ConstantValue {
    /// The value's components as plain numbers, `bool` mapped to `1.0`/`0.0`
    /// so range checks and GPU encoding apply uniformly.
    fn components(&self) -> Vec<f64> {
        match self {
            ConstantValue::Bool(b) => vec![if *b { 1.0 } else { 0.0 }],
            ConstantValue::Number(n) => vec![*n],
            ConstantValue::Vector(v) => v.clone(),
        }
    }

    /// Whether this value's shape (scalar, bool, or vector of the right
    /// length) matches `ty`. Doesn't check numeric range — that's
    /// [`PackManifest::validate`]'s job, against the declared `min`/`max`.
    fn matches_shape(&self, ty: ConstantType) -> bool {
        match (self, ty) {
            (ConstantValue::Bool(_), ConstantType::Bool) => true,
            (
                ConstantValue::Number(_),
                ConstantType::F32 | ConstantType::I32 | ConstantType::U32,
            ) => true,
            (ConstantValue::Vector(v), ConstantType::Vec2) => v.len() == 2,
            (ConstantValue::Vector(v), ConstantType::Vec3) => v.len() == 3,
            (ConstantValue::Vector(v), ConstantType::Vec4) => v.len() == 4,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConstantDecl {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: ConstantType,
    pub default: ConstantValue,
    /// Inclusive bound, checked component-wise against `default` (and, once
    /// a settings UI exists, against any future user override — the whole
    /// point of declaring one now). Absent means unbounded on that side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// In-game options menu only: the slider's label (default: the name,
    /// title-cased), its tooltip, and the options screen it sits on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<String>,
    /// In-game options menu only: names for an integer constant's values,
    /// `min` first, one per whole number up to `max`. The menu shows a
    /// button that cycles through them instead of a slider (a preset
    /// picker). Empty: a slider.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
}

impl ConstantDecl {
    /// Encode `default` as the little-endian bytes a shader member of this
    /// constant's type will read: one `f32`/`i32`/`u32` (bool packed as
    /// `u32` 0/1), or `components()` consecutive `f32`s for a vector.
    ///
    /// Assumes `PackManifest::validate` already confirmed `default` matches
    /// `ty`'s shape (every real load path calls it). A mismatch here — only
    /// reachable by constructing a `PackManifest` by hand and skipping
    /// validation — degrades to zero bytes per missing component rather
    /// than panicking, because encoding is not the enforcement point.
    pub fn encode_default(&self) -> Vec<u8> {
        self.encode(&self.default.components())
    }

    /// Encode a live override (the options menu's value) the way
    /// [`ConstantDecl::encode_default`] encodes the default: missing
    /// components are zero, each component is clamped to `[min, max]` (an
    /// override can never take a constant outside the range its pack
    /// declared), and integer types round to the nearest whole number.
    pub fn encode_override(&self, components: &[f64]) -> Vec<u8> {
        let clamped: Vec<f64> = components
            .iter()
            .map(|&value| {
                let value = if value.is_nan() { 0.0 } else { value };
                let value = self.min.map_or(value, |min| value.max(min));
                let value = self.max.map_or(value, |max| value.min(max));
                match self.ty {
                    ConstantType::I32 | ConstantType::U32 | ConstantType::Bool => value.round(),
                    _ => value,
                }
            })
            .collect();
        self.encode(&clamped)
    }

    fn encode(&self, components: &[f64]) -> Vec<u8> {
        let at = |i: usize| components.get(i).copied().unwrap_or(0.0);
        match self.ty {
            ConstantType::F32 => (at(0) as f32).to_le_bytes().to_vec(),
            ConstantType::I32 => (at(0) as i32).to_le_bytes().to_vec(),
            ConstantType::U32 | ConstantType::Bool => (at(0) as u32).to_le_bytes().to_vec(),
            ConstantType::Vec2 | ConstantType::Vec3 | ConstantType::Vec4 => {
                (0..self.ty.components())
                    .flat_map(|i| (at(i) as f32).to_le_bytes())
                    .collect()
            }
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ManifestError {
    #[error("manifest is not valid TOML: {0}")]
    Toml(String),
    #[error("pack declares no passes")]
    NoPasses,
    #[error("duplicate pass name: {0}")]
    DuplicatePass(String),
    #[error("pass {pass} input {input:?} is not produced by an earlier pass and is not a builtin")]
    UnknownInput { pass: String, input: String },
    #[error("pass {pass} has an empty shader path")]
    EmptyShaderPath { pass: String },
    #[error(
        "invalid pass name {0:?}: pass names become artifact file names, only [A-Za-z0-9_-] is allowed"
    )]
    InvalidPassName(String),
    #[error("pass {pass} sets a filter for {input:?}, which is not one of its inputs")]
    FilterWithoutInput { pass: String, input: String },
    #[error(
        "pass {pass} writes swapchain but declares a non-default scale; the frame's own resolution is not a pass's to change"
    )]
    ScaledSwapchainWrite { pass: String },
    #[error(
        "pass {pass} writes swapchain but declares a non-default format; the frame's own pixel format is not a pass's to change"
    )]
    ReformattedSwapchainWrite { pass: String },
    #[error("invalid constant name {0:?}: only [A-Za-z0-9_] is allowed, and it must not be empty")]
    InvalidConstantName(String),
    #[error("duplicate constant name: {0}")]
    DuplicateConstant(String),
    #[error(
        "constant {0:?} collides with the engine-owned {CAMERA:?} uniform block; pack constants and the camera share one namespace pack authors read from"
    )]
    ConstantNameReserved(String),
    #[error("constant {name:?} declares type {ty:?} but its default value doesn't have that shape")]
    ConstantDefaultTypeMismatch { name: String, ty: ConstantType },
    #[error(
        "constant {name:?} is type {ty:?}, which takes only integer values, but its default is not integral"
    )]
    ConstantDefaultNotIntegral { name: String, ty: ConstantType },
    #[error("constant {name:?} has min {min} > max {max}")]
    ConstantRangeInverted { name: String, min: f64, max: f64 },
    #[error("constant {name:?}'s default is outside its declared [min, max] range")]
    ConstantDefaultOutOfRange { name: String },
    #[error(
        "constant {name:?} names choices, so it must be i32 or u32 with min and max, and one choice per whole number from min to max"
    )]
    ConstantChoicesMismatch { name: String },
    #[error("profile {profile:?}: {reason}")]
    InvalidProfile { profile: String, reason: String },
    #[error(
        "pack declares {total} bytes of constants across {count} entries, over the {budget}-byte push-constant budget (Vulkan's guaranteed minimum maxPushConstantsSize)"
    )]
    ConstantsTooLarge {
        total: u32,
        count: usize,
        budget: u32,
    },
    #[error(
        "invalid texture name {0:?}: texture names become resource identifiers, only [A-Za-z0-9_-] is allowed"
    )]
    InvalidTextureName(String),
    #[error("duplicate texture name: {0}")]
    DuplicateTexture(String),
    #[error("texture {0:?} reuses the name of a builtin resource")]
    TextureNameReservedByBuiltin(String),
    #[error("texture {name} has an empty file path")]
    EmptyTextureFile { name: String },
    #[error("texture {name} file path {path:?} escapes the pack directory")]
    TexturePathEscapesPack { name: String, path: String },
    #[error(
        "pass {pass} declares {name:?} as history, but it is not one of this pass's own outputs"
    )]
    HistoryNotAnOutput { pass: String, name: String },
    #[error(
        "pass {pass} declares {SWAPCHAIN:?} as history; the game's own presented image has no previous frame a pack gets to keep"
    )]
    HistoryOnSwapchain { pass: String },
    #[error(
        "{kind} name {name:?} starts with the reserved {HISTORY_PREFIX:?} prefix, which names a history resource's previous-frame read"
    )]
    ReservedHistoryPrefix { kind: &'static str, name: String },
    #[error("pass {pass} declares mips for {name:?}, which is not one of this pass's own outputs")]
    MipsNotAnOutput { pass: String, name: String },
    #[error(
        "pass {pass} declares mips for {SWAPCHAIN:?}; the game's own presented image is not a pass's to reshape"
    )]
    MipsOnSwapchain { pass: String },
    #[error(
        "pass {pass} declares {levels} mip levels for {name:?}; a chain has between 2 and {MAX_MIP_LEVELS} (level 0 included)"
    )]
    InvalidMipCount {
        pass: String,
        name: String,
        levels: u32,
    },
    #[error(
        "pass {pass}: {name:?} is both a mip chain and history; history resources are single-level"
    )]
    MipChainWithHistory { pass: String, name: String },
    #[error(
        "{kind} name {name:?} ends in a reserved mip suffix ({MIP_LEVEL_INFIX:?}<level> or {MIP_CHAIN_SUFFIX:?}), which names a level or the whole of a mip chain"
    )]
    ReservedMipName { kind: &'static str, name: String },
    #[error(
        "pass {pass} names {name:?}, but no pass declares mips for {base:?}, so it has no levels to address"
    )]
    UnknownMipChain {
        pass: String,
        name: String,
        base: String,
    },
    #[error(
        "pass {pass} names {name:?}, which is not a level of {base:?}: its levels are {base:?} (level 0) and {base:?}{MIP_LEVEL_INFIX}1 through {MIP_LEVEL_INFIX}{last}, spelled without leading zeros"
    )]
    BadMipLevel {
        pass: String,
        name: String,
        base: String,
        last: u32,
    },
    #[error(
        "pass {pass} lists {name:?} as an output; a whole chain is read as one view, but each level is written by its own pass"
    )]
    MipChainAsOutput { pass: String, name: String },
    #[error(
        "pass {pass} writes mip level {name:?} alongside other outputs; a level write must be its pass's only output, since its extent is the level's, not the pass's"
    )]
    MipLevelWriteWithOtherOutputs { pass: String, name: String },
    #[error(
        "pass {pass} writes mip level {name:?} but declares its own scale or format; a level's extent and format are its chain's, set on the pass that writes level 0"
    )]
    MipLevelWriteDeclaresShape { pass: String, name: String },
    #[error(
        "mip level {name:?} is never written by any pass; every declared level needs a writer, or a whole-chain read would sample undefined contents"
    )]
    MipLevelNeverWritten { name: String },
}

/// The one output name history can never apply to — duplicated as a literal
/// (rather than importing `ferridian_engine::exec::SWAPCHAIN`) because
/// `pack-format` sits below `engine` in the crate graph, the same reasoning
/// as [`CAMERA`] below.
const SWAPCHAIN: &str = "swapchain";

/// The engine-owned uniform block's binding name (`ferridian_engine::exec::CAMERA`).
/// Duplicated here as a literal rather than a dependency (`pack-format` sits
/// below `engine` in the crate graph) — a pack-declared constant sharing this
/// name would be indistinguishable from the camera block to a pack author
/// reading the manifest, so it's reserved right where constant names are
/// otherwise validated.
const CAMERA: &str = "camera";

impl PackManifest {
    /// Parse and structurally validate a manifest from TOML text.
    pub fn from_toml_str(text: &str) -> Result<PackManifest, ManifestError> {
        let manifest: PackManifest =
            toml::from_str(text).map_err(|e| ManifestError::Toml(e.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn to_toml_string(&self) -> String {
        toml::to_string_pretty(self).expect("manifest types always serialize")
    }

    /// Structural checks that need no I/O: pass name uniqueness and that every
    /// input is a builtin or the output of an *earlier* pass (declaration
    /// order is execution order at the manifest level; the engine re-derives
    /// the real schedule from the dependency graph).
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.passes.is_empty() {
            return Err(ManifestError::NoPasses);
        }
        let mut produced: Vec<&str> = BUILTIN_RESOURCES.to_vec();
        let mut texture_names: Vec<&str> = Vec::new();
        for texture in &self.textures {
            // Texture names name resource identifiers other passes sample
            // by name, so they get the same benign-token rule as pass
            // names — no separators, no path tricks hiding in the name
            // itself (the *file* field gets its own check below).
            if texture.name.is_empty()
                || !texture
                    .name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(ManifestError::InvalidTextureName(texture.name.clone()));
            }
            if BUILTIN_RESOURCES.contains(&texture.name.as_str()) {
                return Err(ManifestError::TextureNameReservedByBuiltin(
                    texture.name.clone(),
                ));
            }
            if texture.name.starts_with(HISTORY_PREFIX) {
                return Err(ManifestError::ReservedHistoryPrefix {
                    kind: "texture",
                    name: texture.name.clone(),
                });
            }
            if parse_mip_name(&texture.name).is_some() {
                return Err(ManifestError::ReservedMipName {
                    kind: "texture",
                    name: texture.name.clone(),
                });
            }
            if texture_names.contains(&texture.name.as_str()) {
                return Err(ManifestError::DuplicateTexture(texture.name.clone()));
            }
            texture_names.push(&texture.name);
            if texture.file.trim().is_empty() {
                return Err(ManifestError::EmptyTextureFile {
                    name: texture.name.clone(),
                });
            }
            // String-shaped traversal checks only — no filesystem access in
            // this crate (see the module doc comment). A pack is a
            // directory someone downloaded, so `../`, an absolute path, or
            // a Windows-style drive/UNC prefix all get rejected here;
            // `ferridian-pack-compiler` does the filesystem-level
            // canonicalize-and-prefix check a symlink escape needs.
            let path = Path::new(&texture.file);
            let escapes = path.is_absolute()
                || texture.file.contains('\\')
                || path.components().any(|component| {
                    matches!(
                        component,
                        Component::ParentDir | Component::RootDir | Component::Prefix(_)
                    )
                });
            if escapes {
                return Err(ManifestError::TexturePathEscapesPack {
                    name: texture.name.clone(),
                    path: texture.file.clone(),
                });
            }
        }
        produced.extend(texture_names.iter().copied());

        // Collected up front, in one pass over every `PassDecl`, independent
        // of declaration order — a history read (`prev_<name>`) has to be
        // usable by *any* pass regardless of whether it appears before or
        // after the pass that writes `<name>`, since it's never this frame's
        // schedule the read depends on. Each entry is checked against its
        // own pass's `outputs` right here (a self-contained, order-
        // independent check), before it's folded into the `produced`
        // resource namespace the per-pass input-checking loop below reads.
        let mut history_names: Vec<&str> = Vec::new();
        for pass in &self.passes {
            for name in &pass.history {
                if name == SWAPCHAIN {
                    return Err(ManifestError::HistoryOnSwapchain {
                        pass: pass.name.clone(),
                    });
                }
                if !pass.outputs.iter().any(|output| output == name) {
                    return Err(ManifestError::HistoryNotAnOutput {
                        pass: pass.name.clone(),
                        name: name.clone(),
                    });
                }
                // History is one image per parity; a chain is one image
                // with many levels. Composing them (a ping-pong pair of
                // pyramids) is a real feature, not a free combination, so it
                // is refused rather than half-supported — and that covers a
                // level of a chain (`bloom_mip1`) as much as its base.
                if pass.mips.contains_key(name) || parse_mip_name(name).is_some() {
                    return Err(ManifestError::MipChainWithHistory {
                        pass: pass.name.clone(),
                        name: name.clone(),
                    });
                }
                history_names.push(name.as_str());
            }
        }

        // Mip chains, collected up front and order-independent for the same
        // reason as history: a level write or a chain read names the chain
        // by its declaration, so where that declaration sits in the manifest
        // must not matter to whether the name resolves. Ordering between a
        // level's writer and its readers is still enforced, by the ordinary
        // "produced by an earlier pass" check below.
        for pass in &self.passes {
            for (name, &levels) in &pass.mips {
                if name == SWAPCHAIN {
                    return Err(ManifestError::MipsOnSwapchain {
                        pass: pass.name.clone(),
                    });
                }
                if !pass.outputs.iter().any(|output| output == name) {
                    return Err(ManifestError::MipsNotAnOutput {
                        pass: pass.name.clone(),
                        name: name.clone(),
                    });
                }
                if !(2..=MAX_MIP_LEVELS).contains(&levels) {
                    return Err(ManifestError::InvalidMipCount {
                        pass: pass.name.clone(),
                        name: name.clone(),
                        levels,
                    });
                }
            }
        }
        let chains = declared_mip_chains(self);
        // A mip-reserved name, checked against the declared chains: `None`
        // for an ordinary name, the `(base, view)` it addresses otherwise,
        // or an error naming exactly what is wrong with it.
        let resolve_mip =
            |pass: &PassDecl, name: &str| -> Result<Option<(String, MipView)>, ManifestError> {
                let Some(parsed) = parse_mip_name(name) else {
                    return Ok(None);
                };
                let base = parsed.base();
                let Some(&levels) = chains.get(base) else {
                    return Err(ManifestError::UnknownMipChain {
                        pass: pass.name.clone(),
                        name: name.to_owned(),
                        base: base.to_owned(),
                    });
                };
                let view = match parsed {
                    MipName::Chain { .. } => MipView::Chain,
                    MipName::Level { .. } => match parsed.canonical_level() {
                        Some(level) if level < levels => MipView::Level(level),
                        _ => {
                            return Err(ManifestError::BadMipLevel {
                                pass: pass.name.clone(),
                                name: name.to_owned(),
                                base: base.to_owned(),
                                last: levels - 1,
                            });
                        }
                    },
                };
                Ok(Some((base.to_owned(), view)))
            };
        let history_reads: Vec<String> = history_names
            .iter()
            .map(|name| history_read_name(name))
            .collect();
        produced.extend(history_reads.iter().map(String::as_str));

        let mut names: Vec<&str> = Vec::new();
        for pass in &self.passes {
            // Pass names name artifact files (`<name>.spv`) and manifests are
            // untrusted, so a name must be a single benign path component —
            // no separators, no "..", no empty string.
            if pass.name.is_empty()
                || !pass
                    .name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(ManifestError::InvalidPassName(pass.name.clone()));
            }
            if names.contains(&pass.name.as_str()) {
                return Err(ManifestError::DuplicatePass(pass.name.clone()));
            }
            names.push(&pass.name);
            if pass.shader.trim().is_empty() {
                return Err(ManifestError::EmptyShaderPath {
                    pass: pass.name.clone(),
                });
            }
            for input in &pass.inputs {
                // A whole-chain read is available only once *every* level is:
                // it is one view over all of them, so a level still to be
                // written later in the frame would be sampled undefined.
                let available = match resolve_mip(pass, input)? {
                    Some((base, MipView::Chain)) => {
                        let levels = chains[base.as_str()];
                        (0..levels)
                            .all(|level| produced.contains(&mip_level_name(&base, level).as_str()))
                    }
                    _ => produced.contains(&input.as_str()),
                };
                if !available {
                    return Err(ManifestError::UnknownInput {
                        pass: pass.name.clone(),
                        input: input.clone(),
                    });
                }
            }
            for filtered in pass.filters.keys() {
                if !pass.inputs.contains(filtered) {
                    return Err(ManifestError::FilterWithoutInput {
                        pass: pass.name.clone(),
                        input: filtered.clone(),
                    });
                }
            }
            if pass.outputs.iter().any(|output| output == "swapchain") {
                if pass.scale != Scale::default() {
                    return Err(ManifestError::ScaledSwapchainWrite {
                        pass: pass.name.clone(),
                    });
                }
                if pass.format != IntermediateFormat::default() {
                    return Err(ManifestError::ReformattedSwapchainWrite {
                        pass: pass.name.clone(),
                    });
                }
            }
            for output in &pass.outputs {
                // An output literally named `prev_x` would be indistinguishable
                // from the engine's own derived history-read pseudo-resource
                // for some other resource `x` — reserved outright rather than
                // merely discouraged, so `HISTORY_PREFIX` unambiguously always
                // means "a history read" everywhere in the resource namespace.
                if output.starts_with(HISTORY_PREFIX) {
                    return Err(ManifestError::ReservedHistoryPrefix {
                        kind: "pass output",
                        name: output.clone(),
                    });
                }
                match resolve_mip(pass, output)? {
                    None => {}
                    Some((_, MipView::Chain)) => {
                        return Err(ManifestError::MipChainAsOutput {
                            pass: pass.name.clone(),
                            name: output.clone(),
                        });
                    }
                    // `resolve_mip` only ever yields `Level(k)` for k >= 1:
                    // level 0 has no suffixed spelling.
                    Some((_, MipView::Level(_))) => {
                        if pass.outputs.len() != 1 {
                            return Err(ManifestError::MipLevelWriteWithOtherOutputs {
                                pass: pass.name.clone(),
                                name: output.clone(),
                            });
                        }
                        if pass.scale != Scale::default()
                            || pass.format != IntermediateFormat::default()
                        {
                            return Err(ManifestError::MipLevelWriteDeclaresShape {
                                pass: pass.name.clone(),
                                name: output.clone(),
                            });
                        }
                    }
                }
            }
            produced.extend(pass.outputs.iter().map(String::as_str));
        }

        // Every declared level must have a writer. An unwritten level is
        // not merely wasted memory: it stays in `UNDEFINED` layout, and a
        // whole-chain read (or a deeper level's downsample) would sample it.
        for (base, &levels) in &chains {
            for level in 1..levels {
                let name = mip_level_name(base, level);
                if !produced.contains(&name.as_str()) {
                    return Err(ManifestError::MipLevelNeverWritten { name });
                }
            }
        }

        let mut constant_names: Vec<&str> = Vec::new();
        let mut constants_total_size: u32 = 0;
        for constant in &self.constants {
            if constant.name.is_empty()
                || !constant
                    .name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                return Err(ManifestError::InvalidConstantName(constant.name.clone()));
            }
            if constant.name == CAMERA {
                return Err(ManifestError::ConstantNameReserved(constant.name.clone()));
            }
            if constant_names.contains(&constant.name.as_str()) {
                return Err(ManifestError::DuplicateConstant(constant.name.clone()));
            }
            constant_names.push(&constant.name);

            if !constant.default.matches_shape(constant.ty) {
                return Err(ManifestError::ConstantDefaultTypeMismatch {
                    name: constant.name.clone(),
                    ty: constant.ty,
                });
            }
            if matches!(constant.ty, ConstantType::I32 | ConstantType::U32)
                && constant
                    .default
                    .components()
                    .iter()
                    .any(|v| v.fract() != 0.0)
            {
                return Err(ManifestError::ConstantDefaultNotIntegral {
                    name: constant.name.clone(),
                    ty: constant.ty,
                });
            }
            if let (Some(min), Some(max)) = (constant.min, constant.max)
                && min > max
            {
                return Err(ManifestError::ConstantRangeInverted {
                    name: constant.name.clone(),
                    min,
                    max,
                });
            }
            let out_of_range = constant.default.components().into_iter().any(|value| {
                constant.min.is_some_and(|min| value < min)
                    || constant.max.is_some_and(|max| value > max)
            });
            if out_of_range {
                return Err(ManifestError::ConstantDefaultOutOfRange {
                    name: constant.name.clone(),
                });
            }
            if !constant.choices.is_empty() {
                let integer = matches!(constant.ty, ConstantType::I32 | ConstantType::U32);
                let span = match (constant.min, constant.max) {
                    (Some(min), Some(max)) if min.fract() == 0.0 && max.fract() == 0.0 => {
                        Some(max - min + 1.0)
                    }
                    _ => None,
                };
                if !integer || span != Some(constant.choices.len() as f64) {
                    return Err(ManifestError::ConstantChoicesMismatch {
                        name: constant.name.clone(),
                    });
                }
            }

            constants_total_size += constant.ty.size();
        }
        if constants_total_size > PUSH_CONSTANT_BUDGET_BYTES {
            return Err(ManifestError::ConstantsTooLarge {
                total: constants_total_size,
                count: self.constants.len(),
                budget: PUSH_CONSTANT_BUDGET_BYTES,
            });
        }

        let mut profile_names: Vec<&str> = Vec::new();
        for profile in &self.profiles {
            if profile.name.trim().is_empty() || profile_names.contains(&profile.name.as_str()) {
                return Err(ManifestError::InvalidProfile {
                    profile: profile.name.clone(),
                    reason: "profile names must be non-empty and unique".to_owned(),
                });
            }
            profile_names.push(&profile.name);
            for (name, value) in &profile.values {
                let Some(constant) = self.constants.iter().find(|c| &c.name == name) else {
                    // A geometry `#define`, which only the shim can check.
                    continue;
                };
                let in_range = value.components().into_iter().all(|v| {
                    constant.min.is_none_or(|min| v >= min)
                        && constant.max.is_none_or(|max| v <= max)
                });
                if !value.matches_shape(constant.ty) || !in_range {
                    return Err(ManifestError::InvalidProfile {
                        profile: profile.name.clone(),
                        reason: format!(
                            "{name} must be a {:?} within the constant's [min, max]",
                            constant.ty
                        ),
                    });
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
        [pack]
        name = "reference"
        version = "0.1.0"
        authors = ["Ferridian contributors"]

        [requirements]
        tier = "baseline"

        [[pass]]
        name = "composite"
        kind = "graphics"
        shader = "shaders/composite.slang"
        inputs = ["game_color"]
        outputs = ["swapchain"]
    "#;

    #[test]
    fn parses_minimal_manifest() {
        let manifest = PackManifest::from_toml_str(MINIMAL).unwrap();
        assert_eq!(manifest.pack.name, "reference");
        assert_eq!(manifest.requirements.tier, TierRequirement::Baseline);
        assert_eq!(manifest.passes.len(), 1);
    }

    #[test]
    fn round_trips() {
        let manifest = PackManifest::from_toml_str(MINIMAL).unwrap();
        let text = manifest.to_toml_string();
        assert_eq!(PackManifest::from_toml_str(&text).unwrap(), manifest);
    }

    #[test]
    fn rejects_unknown_input() {
        let bad = MINIMAL.replace("game_color", "nonexistent");
        assert!(matches!(
            PackManifest::from_toml_str(&bad),
            Err(ManifestError::UnknownInput { .. })
        ));
    }

    #[test]
    fn rejects_duplicate_pass() {
        let manifest = PackManifest::from_toml_str(MINIMAL).unwrap();
        let mut dup = manifest.clone();
        dup.passes.push(manifest.passes[0].clone());
        assert_eq!(
            dup.validate(),
            Err(ManifestError::DuplicatePass("composite".to_owned()))
        );
    }

    #[test]
    fn rejects_path_traversal_pass_names() {
        for hostile in ["../evil", "a/b", "a\\b", "", ".."] {
            let mut manifest = PackManifest::from_toml_str(MINIMAL).unwrap();
            manifest.passes[0].name = hostile.to_owned();
            assert_eq!(
                manifest.validate(),
                Err(ManifestError::InvalidPassName(hostile.to_owned())),
                "pass name {hostile:?} must be rejected"
            );
        }
    }

    #[test]
    fn parses_filters_and_rejects_ones_naming_no_input() {
        let filtered = MINIMAL.replace(
            "inputs = [\"game_color\"]",
            "inputs = [\"game_color\"]\nfilters = { game_color = \"linear\" }",
        );
        let manifest = PackManifest::from_toml_str(&filtered).unwrap();
        assert_eq!(
            manifest.passes[0].filters.get("game_color"),
            Some(&Filter::Linear)
        );
        // Round-trips through serialization like every other field.
        let text = manifest.to_toml_string();
        assert_eq!(PackManifest::from_toml_str(&text).unwrap(), manifest);

        let dangling = MINIMAL.replace(
            "inputs = [\"game_color\"]",
            "inputs = [\"game_color\"]\nfilters = { game_depth = \"nearest\" }",
        );
        assert_eq!(
            PackManifest::from_toml_str(&dangling),
            Err(ManifestError::FilterWithoutInput {
                pass: "composite".to_owned(),
                input: "game_depth".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_unknown_fields() {
        let bad = format!("{MINIMAL}\n[surprise]\nkey = 1\n");
        assert!(matches!(
            PackManifest::from_toml_str(&bad),
            Err(ManifestError::Toml(_))
        ));
    }

    #[test]
    fn allows_pass_reading_earlier_output() {
        let two = format!(
            "{MINIMAL}\n[[pass]]\nname = \"post\"\nkind = \"graphics\"\nshader = \"shaders/post.slang\"\ninputs = [\"swapchain\"]\noutputs = []\n"
        );
        PackManifest::from_toml_str(&two).unwrap();
    }

    /// The rounding rule in isolation, including the odd-extent case from
    /// the roadmap's own example (a 1359px-wide frame at half scale).
    #[test]
    fn scale_dim_rounds_up_and_never_hits_zero() {
        assert_eq!(Scale::Full.scale_dim(1359), 1359);
        assert_eq!(Scale::Half.scale_dim(1359), 680, "ceil(679.5) == 680");
        assert_eq!(Scale::Quarter.scale_dim(1359), 340, "ceil(339.75) == 340");
        // Even extents: exact division, no rounding involved.
        assert_eq!(Scale::Half.scale_dim(1080), 540);
        assert_eq!(Scale::Quarter.scale_dim(1080), 270);
        // A 1px dimension must never scale to 0.
        assert_eq!(Scale::Half.scale_dim(1), 1);
        assert_eq!(Scale::Quarter.scale_dim(1), 1);
        // A 3px dimension at quarter scale: ceil(0.75) == 1, not 0.
        assert_eq!(Scale::Quarter.scale_dim(3), 1);
    }

    /// A pack declaring a non-default scale or format on an intermediate
    /// pass: allowed, and round-trips through TOML like every other field.
    #[test]
    fn parses_scale_and_format_on_an_intermediate_pass() {
        let scaled = format!(
            "{MINIMAL}\n[[pass]]\nname = \"bloom\"\nkind = \"graphics\"\n\
             shader = \"shaders/bloom.slang\"\ninputs = [\"game_color\"]\n\
             outputs = [\"bloom_mask\"]\nscale = \"half\"\nformat = \"r16_float\"\n"
        );
        let manifest = PackManifest::from_toml_str(&scaled).unwrap();
        let bloom = manifest
            .passes
            .iter()
            .find(|pass| pass.name == "bloom")
            .expect("bloom pass parsed");
        assert_eq!(bloom.scale, Scale::Half);
        assert_eq!(bloom.format, IntermediateFormat::R16Float);
        // The swapchain-writing pass keeps the defaults implicitly.
        assert_eq!(manifest.passes[0].scale, Scale::Full);
        assert_eq!(manifest.passes[0].format, IntermediateFormat::Rgba16Float);

        let text = manifest.to_toml_string();
        assert_eq!(PackManifest::from_toml_str(&text).unwrap(), manifest);
    }

    #[test]
    fn rejects_a_scaled_or_reformatted_swapchain_write() {
        let scaled = MINIMAL.replace(
            "outputs = [\"swapchain\"]",
            "outputs = [\"swapchain\"]\nscale = \"half\"",
        );
        assert_eq!(
            PackManifest::from_toml_str(&scaled),
            Err(ManifestError::ScaledSwapchainWrite {
                pass: "composite".to_owned(),
            })
        );

        let reformatted = MINIMAL.replace(
            "outputs = [\"swapchain\"]",
            "outputs = [\"swapchain\"]\nformat = \"r8_unorm\"",
        );
        assert_eq!(
            PackManifest::from_toml_str(&reformatted),
            Err(ManifestError::ReformattedSwapchainWrite {
                pass: "composite".to_owned(),
            })
        );
    }

    #[test]
    fn parses_every_constant_shape_and_round_trips() {
        let with_constants = format!(
            "{MINIMAL}\n\
             [[constant]]\nname = \"ao_strength\"\ntype = \"f32\"\ndefault = 1.0\nmin = 0.0\nmax = 4.0\n\
             [[constant]]\nname = \"quality\"\ntype = \"i32\"\ndefault = 2\nmin = 0\nmax = 3\n\
             [[constant]]\nname = \"sample_count\"\ntype = \"u32\"\ndefault = 8\n\
             [[constant]]\nname = \"enable_fog\"\ntype = \"bool\"\ndefault = true\n\
             [[constant]]\nname = \"tint\"\ntype = \"vec3\"\ndefault = [1.0, 1.0, 1.0]\nmin = 0.0\nmax = 1.0\n"
        );
        let manifest = PackManifest::from_toml_str(&with_constants).unwrap();
        assert_eq!(manifest.constants.len(), 5);
        assert_eq!(manifest.constants[0].ty, ConstantType::F32);
        assert_eq!(manifest.constants[0].default, ConstantValue::Number(1.0));
        assert_eq!(manifest.constants[1].default, ConstantValue::Number(2.0));
        assert_eq!(manifest.constants[3].default, ConstantValue::Bool(true));
        assert_eq!(
            manifest.constants[4].default,
            ConstantValue::Vector(vec![1.0, 1.0, 1.0])
        );
        let text = manifest.to_toml_string();
        assert_eq!(PackManifest::from_toml_str(&text).unwrap(), manifest);
    }

    #[test]
    fn rejects_invalid_and_duplicate_constant_names() {
        for bad_name in ["", "has space", "has-dash"] {
            let manifest = format!(
                "{MINIMAL}\n[[constant]]\nname = {bad_name:?}\ntype = \"f32\"\ndefault = 1.0\n"
            );
            assert!(
                matches!(
                    PackManifest::from_toml_str(&manifest),
                    Err(ManifestError::InvalidConstantName(_))
                ),
                "name {bad_name:?} should be rejected"
            );
        }

        let duplicate = format!(
            "{MINIMAL}\n\
             [[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 1.0\n\
             [[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 2.0\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&duplicate),
            Err(ManifestError::DuplicateConstant("strength".to_owned()))
        );
    }

    fn with_texture(extra_pass_input: &str) -> String {
        format!(
            "{MINIMAL}\n\
             [[texture]]\n\
             name = \"blue_noise\"\n\
             file = \"textures/blue_noise.png\"\n\
             color_space = \"linear\"\n\
             {extra_pass_input}"
        )
    }

    #[test]
    fn parses_a_texture_declaration_and_wires_it_as_a_pass_input() {
        let text = with_texture(
            "[[pass]]\nname = \"dither\"\nkind = \"graphics\"\nshader = \"shaders/dither.slang\"\n\
             inputs = [\"blue_noise\"]\noutputs = []\n",
        );
        let manifest = PackManifest::from_toml_str(&text).unwrap();
        assert_eq!(manifest.textures.len(), 1);
        assert_eq!(manifest.textures[0].name, "blue_noise");
        assert_eq!(manifest.textures[0].color_space, ColorSpace::Linear);
        // Round-trips like every other field.
        let round = manifest.to_toml_string();
        assert_eq!(PackManifest::from_toml_str(&round).unwrap(), manifest);
    }

    #[test]
    fn color_space_has_no_default_and_must_be_stated() {
        let text = MINIMAL.to_owned()
            + "\n[[texture]]\nname = \"blue_noise\"\nfile = \"textures/blue_noise.png\"\n";
        assert!(matches!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::Toml(_))
        ));
    }

    #[test]
    fn rejects_invalid_or_duplicate_or_reserved_texture_names() {
        for hostile in ["../evil", "a/b", "a\\b", "", "game_color"] {
            let text = format!(
                "{MINIMAL}\n[[texture]]\nname = {hostile:?}\nfile = \"t.png\"\ncolor_space = \"linear\"\n"
            );
            let error = PackManifest::from_toml_str(&text).unwrap_err();
            assert!(
                matches!(
                    error,
                    ManifestError::InvalidTextureName(_)
                        | ManifestError::TextureNameReservedByBuiltin(_)
                ),
                "texture name {hostile:?} must be rejected, got {error:?}"
            );
        }

        let dup = format!(
            "{MINIMAL}\n\
             [[texture]]\nname = \"blue_noise\"\nfile = \"a.png\"\ncolor_space = \"linear\"\n\
             [[texture]]\nname = \"blue_noise\"\nfile = \"b.png\"\ncolor_space = \"srgb\"\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&dup),
            Err(ManifestError::DuplicateTexture("blue_noise".to_owned()))
        );
    }

    #[test]
    fn parses_menu_metadata_and_profiles_and_checks_profile_constants() {
        let toml = format!(
            "{MINIMAL}\n[[constant]]\nname = \"bloom\"\ntype = \"f32\"\ndefault = 0.5\nmin = 0.0\nmax = 2.0\n\
             label = \"Bloom\"\ndescription = \"Glow\"\nscreen = \"Post\"\n\
             [[profile]]\nname = \"Low\"\nvalues = {{ bloom = 0.0, SHADOWS = 0 }}\n"
        );
        let manifest = PackManifest::from_toml_str(&toml).unwrap();
        assert_eq!(manifest.constants[0].screen.as_deref(), Some("Post"));
        assert!(manifest.constants[0].choices.is_empty());
        assert_eq!(manifest.profiles[0].name, "Low");
        assert_eq!(manifest.profiles[0].values.len(), 2);
        let out_of_range = toml.replace("bloom = 0.0", "bloom = 9.0");
        assert!(matches!(
            PackManifest::from_toml_str(&out_of_range),
            Err(ManifestError::InvalidProfile { .. })
        ));
        // Overrides are clamped to the declared range.
        assert_eq!(
            manifest.constants[0].encode_override(&[9.0]),
            2.0f32.to_le_bytes().to_vec()
        );
    }

    #[test]
    fn an_integer_constant_can_name_its_values_as_choices() {
        let grade =
            "[[constant]]\nname = \"grade\"\ntype = \"u32\"\ndefault = 1\nmin = 0\nmax = 2\n";
        let named = format!("{MINIMAL}\n{grade}choices = [\"Neutral\", \"Warm\", \"Cool\"]\n");
        let manifest = PackManifest::from_toml_str(&named).unwrap();
        assert_eq!(manifest.constants[0].choices, ["Neutral", "Warm", "Cool"]);
        // One name short of min..=max, a float constant, and no max: all refused.
        for bad in [
            format!("{MINIMAL}\n{grade}choices = [\"Neutral\", \"Warm\"]\n"),
            named.replace("type = \"u32\"", "type = \"f32\""),
            named.replace("max = 2\n", ""),
        ] {
            assert_eq!(
                PackManifest::from_toml_str(&bad),
                Err(ManifestError::ConstantChoicesMismatch {
                    name: "grade".to_owned()
                })
            );
        }
    }

    #[test]
    fn rejects_a_constant_named_camera() {
        let manifest =
            format!("{MINIMAL}\n[[constant]]\nname = \"camera\"\ntype = \"f32\"\ndefault = 1.0\n");
        assert_eq!(
            PackManifest::from_toml_str(&manifest),
            Err(ManifestError::ConstantNameReserved("camera".to_owned()))
        );
    }

    #[test]
    fn rejects_a_default_whose_shape_does_not_match_its_type() {
        // A bool default for a numeric type.
        let bad = format!(
            "{MINIMAL}\n[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = true\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&bad),
            Err(ManifestError::ConstantDefaultTypeMismatch {
                name: "strength".to_owned(),
                ty: ConstantType::F32,
            })
        );

        // A 2-vector default for a vec3 constant.
        let wrong_length = format!(
            "{MINIMAL}\n[[constant]]\nname = \"tint\"\ntype = \"vec3\"\ndefault = [1.0, 1.0]\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&wrong_length),
            Err(ManifestError::ConstantDefaultTypeMismatch {
                name: "tint".to_owned(),
                ty: ConstantType::Vec3,
            })
        );
    }

    #[test]
    fn rejects_a_fractional_default_for_an_integer_constant() {
        let manifest =
            format!("{MINIMAL}\n[[constant]]\nname = \"quality\"\ntype = \"i32\"\ndefault = 1.5\n");
        assert_eq!(
            PackManifest::from_toml_str(&manifest),
            Err(ManifestError::ConstantDefaultNotIntegral {
                name: "quality".to_owned(),
                ty: ConstantType::I32,
            })
        );
    }

    #[test]
    fn rejects_an_inverted_range() {
        let manifest = format!(
            "{MINIMAL}\n[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 1.0\nmin = 4.0\nmax = 0.0\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&manifest),
            Err(ManifestError::ConstantRangeInverted {
                name: "strength".to_owned(),
                min: 4.0,
                max: 0.0,
            })
        );
    }

    #[test]
    fn rejects_a_default_outside_its_own_range() {
        let manifest = format!(
            "{MINIMAL}\n[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 9.0\nmin = 0.0\nmax = 4.0\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&manifest),
            Err(ManifestError::ConstantDefaultOutOfRange {
                name: "strength".to_owned(),
            })
        );

        // Out of range in a vector component, not just a scalar.
        let vector = format!(
            "{MINIMAL}\n[[constant]]\nname = \"tint\"\ntype = \"vec3\"\ndefault = [0.5, 2.0, 0.5]\nmin = 0.0\nmax = 1.0\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&vector),
            Err(ManifestError::ConstantDefaultOutOfRange {
                name: "tint".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_a_pack_whose_constants_exceed_the_push_constant_budget() {
        // 9 vec4s = 144 bytes > the 128-byte budget.
        let mut manifest = MINIMAL.to_owned();
        for i in 0..9 {
            manifest.push_str(&format!(
                "[[constant]]\nname = \"c{i}\"\ntype = \"vec4\"\ndefault = [0.0, 0.0, 0.0, 0.0]\n"
            ));
        }
        assert_eq!(
            PackManifest::from_toml_str(&manifest),
            Err(ManifestError::ConstantsTooLarge {
                total: 144,
                count: 9,
                budget: PUSH_CONSTANT_BUDGET_BYTES,
            })
        );
    }

    #[test]
    fn rejects_texture_paths_that_escape_the_pack_directory() {
        for hostile in ["../outside.png", "/etc/passwd", "a\\b.png", "../../x.png"] {
            let text = format!(
                "{MINIMAL}\n[[texture]]\nname = \"blue_noise\"\nfile = {hostile:?}\ncolor_space = \"linear\"\n"
            );
            assert_eq!(
                PackManifest::from_toml_str(&text),
                Err(ManifestError::TexturePathEscapesPack {
                    name: "blue_noise".to_owned(),
                    path: hostile.to_owned(),
                }),
                "texture file {hostile:?} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_empty_texture_file() {
        let text = format!(
            "{MINIMAL}\n[[texture]]\nname = \"blue_noise\"\nfile = \"\"\ncolor_space = \"linear\"\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::EmptyTextureFile {
                name: "blue_noise".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_pass_input_naming_an_undeclared_texture() {
        let text = format!(
            "{MINIMAL}\n[[pass]]\nname = \"dither\"\nkind = \"graphics\"\nshader = \"shaders/dither.slang\"\n\
             inputs = [\"blue_noise\"]\noutputs = []\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::UnknownInput {
                pass: "dither".to_owned(),
                input: "blue_noise".to_owned(),
            })
        );
    }

    /// A pass declares `ao_accum` as history and reads its own previous
    /// frame's value back — the shape every history test below shares.
    /// `prev_ao_accum` is legal even though nothing in this single-pass
    /// manifest "produces" it in the ordinary sense: it's satisfied by the
    /// `history` declaration alone, order-independent.
    fn with_history() -> String {
        format!(
            "{MINIMAL}\n\
             [[pass]]\nname = \"accum\"\nkind = \"graphics\"\nshader = \"shaders/accum.slang\"\n\
             inputs = [\"game_color\", \"prev_ao_accum\"]\noutputs = [\"ao_accum\"]\n\
             history = [\"ao_accum\"]\n"
        )
    }

    #[test]
    fn parses_a_history_declaration_and_its_prev_read_and_round_trips() {
        let manifest = PackManifest::from_toml_str(&with_history()).unwrap();
        let accum = manifest
            .passes
            .iter()
            .find(|pass| pass.name == "accum")
            .expect("accum pass parsed");
        assert_eq!(accum.history, vec!["ao_accum".to_owned()]);
        assert!(accum.inputs.contains(&"prev_ao_accum".to_owned()));
        let text = manifest.to_toml_string();
        assert_eq!(PackManifest::from_toml_str(&text).unwrap(), manifest);
    }

    #[test]
    fn a_history_read_is_legal_from_a_pass_declared_before_its_writer() {
        // "reader" is declared *first* in the manifest, before "accum" even
        // exists — legal, because a history read is satisfied by the
        // `history` declaration itself, not by manifest or schedule order
        // (unlike an ordinary same-frame input).
        let text = format!(
            "{MINIMAL}\n\
             [[pass]]\nname = \"reader\"\nkind = \"graphics\"\nshader = \"shaders/reader.slang\"\n\
             inputs = [\"prev_ao_accum\"]\noutputs = []\n\
             [[pass]]\nname = \"accum\"\nkind = \"graphics\"\nshader = \"shaders/accum.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"ao_accum\"]\nhistory = [\"ao_accum\"]\n"
        );
        PackManifest::from_toml_str(&text).unwrap();
    }

    #[test]
    fn rejects_history_naming_something_that_is_not_this_pass_output() {
        let text = format!(
            "{MINIMAL}\n\
             [[pass]]\nname = \"accum\"\nkind = \"graphics\"\nshader = \"shaders/accum.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"ao_accum\"]\nhistory = [\"not_an_output\"]\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::HistoryNotAnOutput {
                pass: "accum".to_owned(),
                name: "not_an_output".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_history_on_swapchain() {
        let text = format!(
            "{MINIMAL}\n\
             [[pass]]\nname = \"final\"\nkind = \"graphics\"\nshader = \"shaders/final.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"swapchain\"]\nhistory = [\"swapchain\"]\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::HistoryOnSwapchain {
                pass: "final".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_an_undeclared_history_read() {
        // `prev_ao_accum` is used, but no pass ever declares `ao_accum` as
        // history — this must fail exactly like any other unknown resource
        // name, not silently resolve to something.
        let text = format!(
            "{MINIMAL}\n\
             [[pass]]\nname = \"reader\"\nkind = \"graphics\"\nshader = \"shaders/reader.slang\"\n\
             inputs = [\"prev_ao_accum\"]\noutputs = []\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::UnknownInput {
                pass: "reader".to_owned(),
                input: "prev_ao_accum".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_the_reserved_prev_prefix_on_outputs_and_textures() {
        let output = format!(
            "{MINIMAL}\n\
             [[pass]]\nname = \"sneaky\"\nkind = \"graphics\"\nshader = \"shaders/s.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"prev_ao_accum\"]\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&output),
            Err(ManifestError::ReservedHistoryPrefix {
                kind: "pass output",
                name: "prev_ao_accum".to_owned(),
            })
        );

        let texture = format!(
            "{MINIMAL}\n[[texture]]\nname = \"prev_blue_noise\"\nfile = \"t.png\"\ncolor_space = \"linear\"\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&texture),
            Err(ManifestError::ReservedHistoryPrefix {
                kind: "texture",
                name: "prev_blue_noise".to_owned(),
            })
        );
    }

    #[test]
    fn history_read_name_applies_the_reserved_prefix() {
        assert_eq!(history_read_name("ao_accum"), "prev_ao_accum");
    }

    /// A three-level pyramid: `down0` writes level 0 at half scale and
    /// declares the chain, `down1`/`down2` each write one deeper level from
    /// the one above, and `use` samples the whole chain at once.
    const PYRAMID: &str = "\
        [[pass]]\nname = \"down0\"\nkind = \"graphics\"\nshader = \"d0.slang\"\n\
        inputs = [\"game_color\"]\noutputs = [\"pyr\"]\nscale = \"half\"\nmips = { pyr = 3 }\n\
        [[pass]]\nname = \"down1\"\nkind = \"graphics\"\nshader = \"d1.slang\"\n\
        inputs = [\"pyr\"]\noutputs = [\"pyr_mip1\"]\nfilters = { pyr = \"linear\" }\n\
        [[pass]]\nname = \"down2\"\nkind = \"compute\"\nshader = \"d2.slang\"\n\
        inputs = [\"pyr_mip1\"]\noutputs = [\"pyr_mip2\"]\n\
        [[pass]]\nname = \"use\"\nkind = \"graphics\"\nshader = \"u.slang\"\n\
        inputs = [\"pyr_mips\", \"pyr_mip2\"]\noutputs = [\"used\"]\n";

    fn pyramid() -> String {
        format!("{MINIMAL}\n{PYRAMID}")
    }

    fn pyramid_with(from: &str, to: &str) -> String {
        let text = pyramid();
        assert!(text.contains(from), "fixture edit {from:?} must apply");
        text.replacen(from, to, 1)
    }

    #[test]
    fn mip_names_are_spelled_one_way() {
        assert_eq!(mip_level_name("bloom", 0), "bloom");
        assert_eq!(mip_level_name("bloom", 3), "bloom_mip3");
        assert_eq!(mip_chain_name("bloom"), "bloom_mips");
        assert_eq!(mip_ref("bloom_mip3"), ("bloom", MipView::Level(3)));
        assert_eq!(mip_ref("bloom_mips"), ("bloom", MipView::Chain));
        assert_eq!(mip_ref("bloom"), ("bloom", MipView::Level(0)));
        // A base that itself contains the infix still splits at the last one.
        assert_eq!(mip_ref("a_mipmap_mip2"), ("a_mipmap", MipView::Level(2)));
        // Not mip-shaped at all.
        for plain in ["bloom", "a_mipmap", "mip1", "_mip1x", "bloom_mipx", "_mips"] {
            assert_eq!(parse_mip_name(plain), None, "{plain:?} is an ordinary name");
        }
        // Mip-shaped but not canonical: parsed (so it is reserved) but not
        // a level anything can address.
        for odd in ["bloom_mip0", "bloom_mip01", "bloom_mip99999999999"] {
            let parsed = parse_mip_name(odd).expect("mip-shaped");
            assert_eq!(parsed.canonical_level(), None, "{odd:?}");
        }
    }

    #[test]
    fn parses_a_mip_chain_and_round_trips() {
        let manifest = PackManifest::from_toml_str(&pyramid()).unwrap();
        let down0 = manifest
            .passes
            .iter()
            .find(|pass| pass.name == "down0")
            .unwrap();
        assert_eq!(down0.mips, BTreeMap::from([("pyr".to_owned(), 3)]));
        assert_eq!(declared_mip_chains(&manifest), BTreeMap::from([("pyr", 3)]));
        let text = manifest.to_toml_string();
        assert_eq!(PackManifest::from_toml_str(&text).unwrap(), manifest);
        // A pass without mips serializes without the field at all.
        assert!(
            !PackManifest::from_toml_str(MINIMAL)
                .unwrap()
                .to_toml_string()
                .contains("mips")
        );
    }

    #[test]
    fn rejects_mips_on_something_that_is_not_this_pass_output() {
        assert_eq!(
            PackManifest::from_toml_str(&pyramid_with(
                "mips = { pyr = 3 }",
                "mips = { elsewhere = 3 }"
            )),
            Err(ManifestError::MipsNotAnOutput {
                pass: "down0".to_owned(),
                name: "elsewhere".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_mips_on_the_swapchain() {
        let text = MINIMAL.replace(
            "outputs = [\"swapchain\"]",
            "outputs = [\"swapchain\"]\nmips = { swapchain = 2 }",
        );
        assert_eq!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::MipsOnSwapchain {
                pass: "composite".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_a_level_count_outside_two_to_the_maximum() {
        for levels in [0, 1, MAX_MIP_LEVELS + 1] {
            assert_eq!(
                PackManifest::from_toml_str(&pyramid_with(
                    "mips = { pyr = 3 }",
                    &format!("mips = {{ pyr = {levels} }}")
                )),
                Err(ManifestError::InvalidMipCount {
                    pass: "down0".to_owned(),
                    name: "pyr".to_owned(),
                    levels,
                }),
                "{levels} levels"
            );
        }
    }

    #[test]
    fn rejects_a_chain_that_is_also_history() {
        assert_eq!(
            PackManifest::from_toml_str(&pyramid_with(
                "mips = { pyr = 3 }",
                "mips = { pyr = 3 }\nhistory = [\"pyr\"]"
            )),
            Err(ManifestError::MipChainWithHistory {
                pass: "down0".to_owned(),
                name: "pyr".to_owned(),
            })
        );
        assert_eq!(
            PackManifest::from_toml_str(&pyramid_with(
                "outputs = [\"pyr_mip1\"]",
                "outputs = [\"pyr_mip1\"]\nhistory = [\"pyr_mip1\"]"
            )),
            Err(ManifestError::MipChainWithHistory {
                pass: "down1".to_owned(),
                name: "pyr_mip1".to_owned(),
            })
        );
    }

    #[test]
    fn reserves_mip_shaped_names_for_declared_chains() {
        // An output that looks like a level of a chain nobody declared.
        let stray = format!(
            "{MINIMAL}\n[[pass]]\nname = \"p\"\nkind = \"graphics\"\nshader = \"p.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"glow_mip1\"]\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&stray),
            Err(ManifestError::UnknownMipChain {
                pass: "p".to_owned(),
                name: "glow_mip1".to_owned(),
                base: "glow".to_owned(),
            })
        );
        // A texture can never be one.
        let texture = format!(
            "{MINIMAL}\n[[texture]]\nname = \"noise_mips\"\nfile = \"t.png\"\ncolor_space = \"linear\"\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&texture),
            Err(ManifestError::ReservedMipName {
                kind: "texture",
                name: "noise_mips".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_a_level_past_the_end_or_spelled_non_canonically() {
        for bad in ["pyr_mip3", "pyr_mip0", "pyr_mip01"] {
            assert_eq!(
                PackManifest::from_toml_str(&pyramid_with(
                    "inputs = [\"pyr_mips\", \"pyr_mip2\"]",
                    &format!("inputs = [\"pyr_mips\", \"{bad}\"]")
                )),
                Err(ManifestError::BadMipLevel {
                    pass: "use".to_owned(),
                    name: bad.to_owned(),
                    base: "pyr".to_owned(),
                    last: 2,
                }),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn rejects_writing_the_whole_chain_as_one_output() {
        assert_eq!(
            PackManifest::from_toml_str(&pyramid_with(
                "outputs = [\"used\"]",
                "outputs = [\"pyr_mips\"]"
            )),
            Err(ManifestError::MipChainAsOutput {
                pass: "use".to_owned(),
                name: "pyr_mips".to_owned(),
            })
        );
    }

    #[test]
    fn a_level_write_is_its_pass_only_output_and_inherits_the_chain_shape() {
        assert_eq!(
            PackManifest::from_toml_str(&pyramid_with(
                "outputs = [\"pyr_mip1\"]",
                "outputs = [\"pyr_mip1\", \"extra\"]"
            )),
            Err(ManifestError::MipLevelWriteWithOtherOutputs {
                pass: "down1".to_owned(),
                name: "pyr_mip1".to_owned(),
            })
        );
        for shape in ["scale = \"quarter\"", "format = \"r8_unorm\""] {
            assert_eq!(
                PackManifest::from_toml_str(&pyramid_with(
                    "outputs = [\"pyr_mip1\"]",
                    &format!("outputs = [\"pyr_mip1\"]\n{shape}")
                )),
                Err(ManifestError::MipLevelWriteDeclaresShape {
                    pass: "down1".to_owned(),
                    name: "pyr_mip1".to_owned(),
                }),
                "{shape}"
            );
        }
    }

    #[test]
    fn every_declared_level_needs_a_writer() {
        // Four levels declared, three written, and nothing reads the chain
        // as a whole (which would fail earlier, as an unavailable input).
        let text = pyramid_with("mips = { pyr = 3 }", "mips = { pyr = 4 }").replacen(
            "inputs = [\"pyr_mips\", \"pyr_mip2\"]",
            "inputs = [\"pyr_mip2\"]",
            1,
        );
        assert_eq!(
            PackManifest::from_toml_str(&text),
            Err(ManifestError::MipLevelNeverWritten {
                name: "pyr_mip3".to_owned(),
            })
        );
    }

    #[test]
    fn a_whole_chain_read_waits_for_every_level() {
        // `use` moved ahead of `down2`: level 2 is not yet produced when the
        // chain is read, so the chain is not available, even though `pyr`
        // and `pyr_mip1` already are.
        let reordered = format!(
            "{MINIMAL}\n\
             [[pass]]\nname = \"down0\"\nkind = \"graphics\"\nshader = \"d0.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"pyr\"]\nmips = {{ pyr = 3 }}\n\
             [[pass]]\nname = \"down1\"\nkind = \"graphics\"\nshader = \"d1.slang\"\n\
             inputs = [\"pyr\"]\noutputs = [\"pyr_mip1\"]\n\
             [[pass]]\nname = \"use\"\nkind = \"graphics\"\nshader = \"u.slang\"\n\
             inputs = [\"pyr_mips\"]\noutputs = [\"used\"]\n\
             [[pass]]\nname = \"down2\"\nkind = \"graphics\"\nshader = \"d2.slang\"\n\
             inputs = [\"pyr_mip1\"]\noutputs = [\"pyr_mip2\"]\n"
        );
        assert_eq!(
            PackManifest::from_toml_str(&reordered),
            Err(ManifestError::UnknownInput {
                pass: "use".to_owned(),
                input: "pyr_mips".to_owned(),
            })
        );
    }
}
