//! Wiring a loaded pack for execution: which resource feeds each shader
//! binding, and what a device executor must create (M4 seam).
//!
//! The correspondence is by *name*: a pass binds its declared inputs as
//! `Sampler2D <input name>` (see `packs/reference`), and the manifest is the
//! contract. A binding naming anything other than a declared input is an
//! error; so is a declared input the shader never binds — it would put false
//! edges in the pass graph. Modules are re-reflected here rather than
//! trusting the artifact's `reflection.toml`, which could disagree with the
//! SPIR-V it sits next to.
//!
//! Pure logic, no Vulkan: the device half is `ferridian-vk-rt`'s executor.

use std::collections::{BTreeMap, BTreeSet};

/// Re-exported so executors take the filter, scale, format, colour space and
/// constant types from the same module as the plan.
pub use ferridian_pack_format::{ColorSpace, ConstantType, MipView, PUSH_CONSTANT_BUDGET_BYTES};
use ferridian_pack_format::{
    EntryPointReflection, HISTORY_PREFIX, PackManifest, PassKind as ManifestPassKind,
    ShaderReflection, mip_ref, reflect_spirv,
};
pub use ferridian_pack_format::{Filter, IntermediateFormat, Scale};

use crate::ResourceId;
use crate::pack::{LoadedPack, PassModules};

/// The final render target every executable pack must write.
pub const SWAPCHAIN: &str = "swapchain";

/// Builtins a pack may read but the executor never creates — the engine
/// captures them from the game.
pub const EXTERNAL_INPUTS: [&str; 2] = ["game_color", "game_depth"];

/// The one uniform block packs may bind: the contract's per-frame camera
/// (`ferridian_contract::CameraUniforms`, std140). It is engine state, not a
/// graph resource — passes bind it as `ConstantBuffer<Camera> camera` without
/// declaring it in `inputs`, and the executor owns the buffer.
pub const CAMERA: &str = "camera";

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum WireError {
    #[error("pass {pass}: module failed reflection: {message}")]
    Reflection { pass: String, message: String },
    #[error("pass {pass}: no reflection supplied")]
    MissingReflection { pass: String },
    #[error(
        "pass {pass}: compute passes cannot write {SWAPCHAIN:?} (the game's image lacks storage usage); write an intermediate and composite it with a graphics pass"
    )]
    ComputeSwapchainWrite { pass: String },
    #[error(
        "pass {pass}: compute entry point declares no workgroup size (OpExecutionMode LocalSize)"
    )]
    MissingWorkgroupSize { pass: String },
    #[error("pass {pass}: never binds its output {resource:?} as a storage image")]
    ComputeOutputUnbound { pass: String, resource: String },
    #[error(
        "pass {pass}: binds storage image {name:?}, but only its output {output:?} is writable"
    )]
    StorageImageNotOutput {
        pass: String,
        name: String,
        output: String,
    },
    #[error("pass {pass}: binds storage image {name:?}; graphics passes write through attachments")]
    StorageImageOutsideCompute { pass: String, name: String },
    #[error("pass {pass}: binds its output as a storage image twice")]
    DuplicateOutputBinding { pass: String },
    #[error("pass {pass}: declares no outputs; every pass must write something")]
    NoOutputs { pass: String },
    #[error("pass {pass}: compute passes write exactly one output, this one declares {count}")]
    ComputeOutputCount { pass: String, count: usize },
    #[error(
        "pass {pass}: writes {SWAPCHAIN:?} alongside other outputs; the game's image must be its pass's only target"
    )]
    SwapchainWithOtherOutputs { pass: String },
    #[error(
        "pass {pass}: declares {declared} output(s) but the fragment entry writes locations {locations:?}; outputs map to locations 0..{declared} in manifest order"
    )]
    FragmentOutputMismatch {
        pass: String,
        declared: usize,
        locations: Vec<u32>,
    },
    #[error("pass {pass}: writes {resource:?}, a builtin the game owns")]
    WritesReadOnlyBuiltin { pass: String, resource: String },
    #[error("pass {pass}: writes {resource:?}, a texture asset the pack itself ships")]
    WritesPackTexture { pass: String, resource: String },
    #[error("no pass writes {SWAPCHAIN:?}; the pack would render nothing")]
    NoSwapchainWriter,
    #[error("pass {pass}: reads {SWAPCHAIN:?}, which packs can only write")]
    SwapchainRead { pass: String },
    #[error("pass {pass}: expected exactly one {stage} entry point, found {count}")]
    StageEntryPoints {
        pass: String,
        stage: &'static str,
        count: usize,
    },
    #[error("pass {pass}: binding {binding} has no name to wire by")]
    UnnamedBinding { pass: String, binding: u32 },
    #[error("pass {pass}: binding {name:?} uses descriptor set {set}; only set 0 is supported")]
    UnsupportedSet {
        pass: String,
        name: String,
        set: u32,
    },
    #[error(
        "pass {pass}: binding {name:?} is {storage_class}; only combined image samplers (UniformConstant) and the {CAMERA:?} uniform block are wireable yet"
    )]
    UnsupportedStorageClass {
        pass: String,
        name: String,
        storage_class: String,
    },
    #[error(
        "pass {pass}: uniform block {name:?} is not a builtin; only the contract {CAMERA:?} block is wireable yet"
    )]
    UnknownUniformBlock { pass: String, name: String },
    #[error("pass {pass}: the {CAMERA:?} block is bound twice")]
    DuplicateCameraBinding { pass: String },
    #[error("pass {pass}: descriptor slot {binding} is bound twice")]
    DuplicateBindingSlot { pass: String, binding: u32 },
    #[error("pass {pass}: binding {name:?} matches none of the pass's declared inputs")]
    UnknownBindingResource { pass: String, name: String },
    #[error("pass {pass}: declared input {resource:?} is never bound by the shader")]
    UnboundInput { pass: String, resource: String },
    #[error(
        "pass {pass}: vertex and fragment stages declare different push-constant blocks; both stages must agree on one shape"
    )]
    ConflictingPushConstantBlocks { pass: String },
    #[error(
        "pass {pass}: push-constant block is {size} bytes, over the {PUSH_CONSTANT_BUDGET_BYTES}-byte budget"
    )]
    PushConstantBlockTooLarge { pass: String, size: u32 },
    #[error("pass {pass}: push-constant member at byte offset {offset} has no name to wire by")]
    UnnamedPushConstantMember { pass: String, offset: u32 },
    #[error("pass {pass}: push-constant member {name:?} appears twice in the block")]
    DuplicatePushConstantMember { pass: String, name: String },
    #[error(
        "pass {pass}: push-constant member {name:?} names no constant the pack declares (add a [[constant]] entry, or fix the shader's field name)"
    )]
    UnknownConstant { pass: String, name: String },
    #[error(
        "pass {pass}: push-constant member {name:?} has a SPIR-V type this engine doesn't recognize as a constant (matrices, arrays, and nested structs aren't supported)"
    )]
    UnsupportedConstantType { pass: String, name: String },
    #[error(
        "pass {pass}: constant {name:?} is declared as {declared:?} but the shader's push-constant member reflects as {reflected:?}"
    )]
    ConstantTypeMismatch {
        pass: String,
        name: String,
        declared: ConstantType,
        reflected: ConstantType,
    },
    #[error(
        "pass {pass}: push-constant member {name:?} at offset {offset} runs past the end of its {block_size}-byte block"
    )]
    PushConstantMemberOutOfBounds {
        pass: String,
        name: String,
        offset: u32,
        block_size: u32,
    },
}

/// One descriptor of a pass, resolved to the resource that feeds it.
/// Set is always 0 (enforced during planning).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingPlan {
    pub binding: u32,
    /// The plain resource name — never `prev_`-prefixed, even when `history`
    /// is true. A pass that reads the previous frame's `ao_accum` and a pass
    /// that reads *this* frame's freshly-written `ao_accum` both carry
    /// `resource: ResourceId("ao_accum")`; `history` is what tells the
    /// executor which of the two physical ping-pong buffers to resolve that
    /// name against (see `ferridian_vk_rt::exec`'s history-buffer doc
    /// comment for the executor-side half of this).
    pub resource: ResourceId,
    /// How the executor's sampler filters this input (from the manifest's
    /// per-pass `filters` table; nearest when unlisted).
    pub filter: Filter,
    /// Whether this binding names `resource`'s *previous* frame value (the
    /// manifest declared it as `prev_<resource>`, per
    /// [`ferridian_pack_format::HISTORY_PREFIX`]) rather than this frame's.
    pub history: bool,
    /// Which part of `resource` the binding samples. Always `Level(0)` for a
    /// resource without a mip chain. For a chain, `resource` is the chain's
    /// base name whichever level the manifest named — `bloom_mip2` arrives
    /// here as `resource: "bloom", mip: Level(2)`, and `bloom_mips` as
    /// `mip: Chain` — so the executor resolves every level against the one
    /// image it created for `bloom`.
    pub mip: MipView,
}

/// How a pass runs on the device: a fullscreen-triangle graphics pipeline or
/// a compute dispatch covering the frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StagePlan {
    Graphics {
        vertex_entry: String,
        fragment_entry: String,
    },
    Compute {
        entry: String,
        /// `OpExecutionMode LocalSize` — the executor dispatches
        /// `ceil(extent / workgroup_size)` groups.
        workgroup_size: [u32; 3],
    },
}

/// A pass's push-constant block, resolved and ready to push: every declared
/// member checked against the pack's `[[constant]]` catalog and encoded to
/// its default value's bytes at the member's reflected offset. The in-game
/// options menu changes a value live through [`ExecutionPlan::set_constant`],
/// which rewrites the member's bytes in place (the executor then re-copies
/// them); nothing is re-wired or recompiled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushConstantsPlan {
    /// The `vk::PushConstantRange`'s size, and the length of `bytes`.
    pub size: u32,
    /// The whole block's default bytes, little-endian, ready for
    /// `vkCmdPushConstants` verbatim — each declared member's default was
    /// written at its own reflected offset, so gaps a compiler leaves for
    /// alignment (e.g. before a `float3`) are zero.
    pub bytes: Vec<u8>,
    /// Each member's name and reflected byte offset, so a live override
    /// lands exactly where the default did.
    pub members: Vec<(String, u32)>,
}

/// Everything the executor needs to run one pass: entry points, wired
/// descriptors, and the targets it writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassPlan {
    pub name: String,
    pub stage: StagePlan,
    /// Sampled inputs, sorted by binding slot.
    pub bindings: Vec<BindingPlan>,
    /// Descriptor slot of the [`CAMERA`] uniform block, when the pass binds
    /// it. Never collides with any other slot of the pass.
    pub camera_binding: Option<u32>,
    /// Compute only: the descriptor slot where the single output is bound as
    /// a storage image (graphics passes write through attachments instead).
    pub output_binding: Option<u32>,
    /// What the pass writes, in manifest order. For a graphics pass, index =
    /// color attachment location (checked against the fragment entry's
    /// reflected output locations); a pass writing [`SWAPCHAIN`] writes
    /// nothing else, and a compute pass has exactly one output. A pass
    /// writing a deeper level of a mip chain names the chain's *base*
    /// resource here (its one output), with the level in
    /// `output_mip_level`.
    pub outputs: Vec<ResourceId>,
    /// The mip level of `outputs` this pass renders into: 0 for every
    /// ordinary pass (and for the pass that declares a chain, which writes
    /// its level 0), `k` for the pass whose manifest output is
    /// `<chain>_mip<k>`. The executor renders at that level's extent,
    /// through a view of that level alone.
    pub output_mip_level: u32,
    /// Resolution of every image this pass writes, relative to the frame.
    /// Always [`Scale::Full`] for the pass writing [`SWAPCHAIN`] (manifest
    /// validation rejects anything else before wiring ever sees it). For a
    /// pass writing a deeper mip level this is the *chain's* scale — the
    /// level-0 extent — inherited from the pass that declared the chain;
    /// the executor shrinks it by `output_mip_level`.
    pub scale: Scale,
    /// Pixel format of every image this pass writes. Same swapchain
    /// restriction as `scale`.
    pub format: IntermediateFormat,
    /// The pass's push-constant block, when its shader declares one. `None`
    /// for a pass that binds no `[[vk::push_constant]]` struct at all —
    /// most passes, since this is opt-in per pass, not per pack.
    pub push_constants: Option<PushConstantsPlan>,
}

/// One resource the executor must create: its name, and the scale/format
/// declared by the pass that writes it. Never a builtin — single-writer is
/// already guaranteed by the graph, so "the pass that writes it" is
/// unambiguous.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntermediateDecl {
    pub resource: ResourceId,
    pub scale: Scale,
    pub format: IntermediateFormat,
    /// Whether the pass writing this resource declared it in its own
    /// `history` list. A history resource costs the executor two physical
    /// images instead of one (a ping-pong pair) rather than a single
    /// intermediate — see `docs/src/internals/pack-capabilities.md`'s
    /// history section and `ferridian_vk_rt::exec`'s `HistoryBuffer` for the
    /// device-side mechanism this flag drives.
    pub history: bool,
    /// How many mip levels the image has: 1 for an ordinary intermediate,
    /// the `mips` count its writing pass declared for a chain. Only level 0
    /// gets a decl of its own — the passes writing deeper levels write into
    /// this same image, so they never add one.
    pub mip_levels: u32,
}

/// A wired, executable schedule derived from a [`LoadedPack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    /// Passes in execution order (writers before readers).
    pub passes: Vec<PassPlan>,
    /// Resources the executor must create, in first-write order.
    pub intermediates: Vec<IntermediateDecl>,
    /// Builtins the pack samples — the caller must supply these images.
    pub external_inputs: Vec<ResourceId>,
    /// The pack's own declared texture assets that some pass actually
    /// samples — a subset of `manifest.textures` in name order. Unlike
    /// `external_inputs` (supplied by the caller from the game's own frame)
    /// these come from the loaded artifact itself
    /// ([`crate::pack::LoadedPack::textures`]); the executor creates and
    /// uploads them once, the same way it creates intermediates, just
    /// without a writing pass.
    pub pack_textures: Vec<ResourceId>,
}

impl ExecutionPlan {
    /// Overwrite every pass's push-constant member called `name` with
    /// `bytes` (already encoded for its type, e.g. by
    /// `ConstantDecl::encode_override`). Returns whether any pass reads it.
    /// A value that would not fit the member's slot is ignored: wiring
    /// already proved the default fits, and an override has the same type.
    pub fn set_constant(&mut self, name: &str, bytes: &[u8]) -> bool {
        let mut found = false;
        for plan in self
            .passes
            .iter_mut()
            .filter_map(|pass| pass.push_constants.as_mut())
        {
            for (member, offset) in &plan.members {
                let start = *offset as usize;
                if member == name && start + bytes.len() <= plan.bytes.len() {
                    plan.bytes[start..start + bytes.len()].copy_from_slice(bytes);
                    found = true;
                }
            }
        }
        found
    }
}

/// Reflect every module of a loaded pack and wire it for execution. Each
/// pass's stage modules are reflected separately (they're compiled and
/// shipped as isolated single-entry-point `VkShaderModule`s) and merged into
/// one [`ShaderReflection`] — the same shape the wiring rules below have
/// always assumed a pass's module carries.
pub fn plan_execution(pack: &LoadedPack) -> Result<ExecutionPlan, WireError> {
    let mut reflections = BTreeMap::new();
    for (name, modules) in &pack.modules {
        let reflect = |words: &[u32]| {
            reflect_spirv(words).map_err(|message| WireError::Reflection {
                pass: name.clone(),
                message,
            })
        };
        let reflection = match modules {
            PassModules::Graphics { vertex, fragment } => {
                merge_stage_reflections(reflect(vertex)?, reflect(fragment)?, name)?
            }
            PassModules::Compute { compute } => reflect(compute)?,
        };
        reflections.insert(name.clone(), reflection);
    }
    plan_with_reflections(&pack.manifest, &pack.execution_order, &reflections)
}

/// Combine two stage modules' reflections into the shape wiring expects:
/// entry points concatenated, bindings unioned (a resource bound identically
/// in both stages, e.g. the camera block, must not look like a slot clash).
/// A push-constant block declared in both stages must be the identical
/// shape (packs share one header for this, in practice) — declared in only
/// one, that one wins.
fn merge_stage_reflections(
    a: ShaderReflection,
    b: ShaderReflection,
    pass: &str,
) -> Result<ShaderReflection, WireError> {
    let mut entry_points = a.entry_points;
    entry_points.extend(b.entry_points);
    entry_points.sort();
    let mut bindings = a.bindings;
    bindings.extend(b.bindings);
    bindings.sort();
    bindings.dedup();
    let push_constants = match (a.push_constants, b.push_constants) {
        (Some(x), Some(y)) if x == y => Some(x),
        (Some(_), Some(_)) => {
            return Err(WireError::ConflictingPushConstantBlocks {
                pass: pass.to_owned(),
            });
        }
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    };
    Ok(ShaderReflection {
        entry_points,
        bindings,
        push_constants,
    })
}

/// Wire a manifest against per-pass reflections. Split out from
/// [`plan_execution`] so the wiring rules are testable without SPIR-V.
pub fn plan_with_reflections(
    manifest: &PackManifest,
    execution_order: &[usize],
    reflections: &BTreeMap<String, ShaderReflection>,
) -> Result<ExecutionPlan, WireError> {
    let mut passes = Vec::with_capacity(execution_order.len());
    let mut intermediates = Vec::new();
    let mut external_inputs = BTreeSet::new();
    let mut pack_textures = BTreeSet::new();
    let mut writes_swapchain = false;
    let texture_names: BTreeSet<&str> = manifest
        .textures
        .iter()
        .map(|texture| texture.name.as_str())
        .collect();
    // Every resource name some pass declared `history` for, across the whole
    // manifest — order-independent, the same reasoning as
    // `ferridian_engine::pack::graph_from_manifest`'s registration of
    // `prev_<name>` as an external. `PackManifest::validate` already
    // guarantees each entry is one of its own pass's `outputs`, so this is a
    // trusted set by the time wiring sees it.
    let history_names: BTreeSet<&str> = manifest
        .passes
        .iter()
        .flat_map(|pass| pass.history.iter().map(String::as_str))
        .collect();
    // Every declared mip chain, with the shape its deeper levels inherit:
    // the declaring pass's scale and format. Order-independent for the same
    // reason as `history_names`; validation guarantees a level writer
    // declares no shape of its own, so this is the only shape it can have.
    let chain_shapes: BTreeMap<&str, (Scale, IntermediateFormat)> = manifest
        .passes
        .iter()
        .flat_map(|pass| {
            pass.mips
                .keys()
                .map(move |name| (name.as_str(), (pass.scale, pass.format)))
        })
        .collect();

    for &index in execution_order {
        let pass = &manifest.passes[index];
        let err_pass = || pass.name.clone();
        let is_compute = pass.kind == ManifestPassKind::Compute;
        if pass.inputs.iter().any(|input| input == SWAPCHAIN) {
            return Err(WireError::SwapchainRead { pass: err_pass() });
        }
        if pass.outputs.is_empty() {
            return Err(WireError::NoOutputs { pass: err_pass() });
        }
        if is_compute && pass.outputs.len() != 1 {
            return Err(WireError::ComputeOutputCount {
                pass: err_pass(),
                count: pass.outputs.len(),
            });
        }
        if pass.outputs.iter().any(|output| output == SWAPCHAIN) && pass.outputs.len() != 1 {
            return Err(WireError::SwapchainWithOtherOutputs { pass: err_pass() });
        }
        for output in &pass.outputs {
            if output == SWAPCHAIN {
                if is_compute {
                    return Err(WireError::ComputeSwapchainWrite { pass: err_pass() });
                }
                writes_swapchain = true;
            } else if EXTERNAL_INPUTS.contains(&output.as_str()) {
                return Err(WireError::WritesReadOnlyBuiltin {
                    pass: err_pass(),
                    resource: output.clone(),
                });
            } else if texture_names.contains(output.as_str()) {
                return Err(WireError::WritesPackTexture {
                    pass: err_pass(),
                    resource: output.clone(),
                });
            } else if let (_, MipView::Level(1..)) = mip_ref(output) {
                // A deeper level of a chain: it lives in the image the
                // chain's level-0 writer gets a decl for, wherever that pass
                // sits in the schedule (an executor creates every
                // intermediate before recording any pass, so a level written
                // before level 0 — an upsample pyramid built from the bottom
                // up — needs nothing different). Nothing new to allocate.
            } else {
                intermediates.push(IntermediateDecl {
                    resource: ResourceId(output.clone()),
                    scale: pass.scale,
                    format: pass.format,
                    history: pass.history.iter().any(|name| name == output),
                    mip_levels: pass.mips.get(output).copied().unwrap_or(1),
                });
            }
        }
        // Validation allows a level write only as a pass's sole output, so
        // the first output alone decides where the pass renders.
        let (output_base, output_mip_level, scale, format) = match mip_ref(&pass.outputs[0]) {
            (base, MipView::Level(level @ 1..)) => {
                let &(scale, format) = chain_shapes
                    .get(base)
                    .expect("validation resolved every level write to a declared chain");
                (Some(base), level, scale, format)
            }
            _ => (None, 0, pass.scale, pass.format),
        };
        // The compute output (bound as a storage image below); unused for
        // graphics, whose outputs are attachments in manifest order.
        let output = pass.outputs[0].as_str();

        let reflection = reflections
            .get(&pass.name)
            .ok_or_else(|| WireError::MissingReflection { pass: err_pass() })?;
        let stage = if is_compute {
            let entry = single_stage_entry(reflection, "GLCompute", &pass.name)?;
            let workgroup_size = entry
                .workgroup_size
                .filter(|size| size.iter().all(|&n| n > 0))
                .ok_or_else(|| WireError::MissingWorkgroupSize { pass: err_pass() })?;
            StagePlan::Compute {
                entry: entry.name.clone(),
                workgroup_size,
            }
        } else {
            let fragment = single_stage_entry(reflection, "Fragment", &pass.name)?;
            // The fragment entry must write attachment locations 0..N —
            // manifest order is the location assignment, and an output the
            // shader never writes would silently stay black.
            let declared: Vec<u32> = (0..pass.outputs.len() as u32).collect();
            if fragment.output_locations != declared {
                return Err(WireError::FragmentOutputMismatch {
                    pass: err_pass(),
                    declared: pass.outputs.len(),
                    locations: fragment.output_locations.clone(),
                });
            }
            StagePlan::Graphics {
                vertex_entry: single_stage_entry(reflection, "Vertex", &pass.name)?
                    .name
                    .clone(),
                fragment_entry: fragment.name.clone(),
            }
        };

        let mut bindings = Vec::with_capacity(reflection.bindings.len());
        let mut camera_binding = None;
        let mut output_binding = None;
        let mut used_slots = BTreeSet::new();
        let mut bound_inputs = BTreeSet::new();
        for reflected in &reflection.bindings {
            let name = reflected
                .name
                .as_deref()
                .ok_or_else(|| WireError::UnnamedBinding {
                    pass: err_pass(),
                    binding: reflected.binding,
                })?;
            if reflected.set != 0 {
                return Err(WireError::UnsupportedSet {
                    pass: err_pass(),
                    name: name.to_owned(),
                    set: reflected.set,
                });
            }
            match reflected.storage_class.as_str() {
                // A storage image: the only writable binding, and only a
                // compute pass's declared output may be one — it bypasses
                // the declared-inputs check below.
                "UniformConstant" if reflected.storage_image => {
                    if !is_compute {
                        return Err(WireError::StorageImageOutsideCompute {
                            pass: err_pass(),
                            name: name.to_owned(),
                        });
                    }
                    if name != output {
                        return Err(WireError::StorageImageNotOutput {
                            pass: err_pass(),
                            name: name.to_owned(),
                            output: output.to_owned(),
                        });
                    }
                    if output_binding.is_some() {
                        return Err(WireError::DuplicateOutputBinding { pass: err_pass() });
                    }
                    if !used_slots.insert(reflected.binding) {
                        return Err(WireError::DuplicateBindingSlot {
                            pass: err_pass(),
                            binding: reflected.binding,
                        });
                    }
                    output_binding = Some(reflected.binding);
                    continue;
                }
                "UniformConstant" => {}
                // A uniform block: engine state, not a graph resource — only
                // the contract camera exists, and it bypasses the
                // declared-inputs check below.
                "Uniform" => {
                    if name != CAMERA {
                        return Err(WireError::UnknownUniformBlock {
                            pass: err_pass(),
                            name: name.to_owned(),
                        });
                    }
                    if camera_binding.is_some() {
                        return Err(WireError::DuplicateCameraBinding { pass: err_pass() });
                    }
                    if !used_slots.insert(reflected.binding) {
                        return Err(WireError::DuplicateBindingSlot {
                            pass: err_pass(),
                            binding: reflected.binding,
                        });
                    }
                    camera_binding = Some(reflected.binding);
                    continue;
                }
                _ => {
                    return Err(WireError::UnsupportedStorageClass {
                        pass: err_pass(),
                        name: name.to_owned(),
                        storage_class: reflected.storage_class.clone(),
                    });
                }
            }
            if !used_slots.insert(reflected.binding) {
                return Err(WireError::DuplicateBindingSlot {
                    pass: err_pass(),
                    binding: reflected.binding,
                });
            }
            if !pass.inputs.iter().any(|input| input == name) {
                return Err(WireError::UnknownBindingResource {
                    pass: err_pass(),
                    name: name.to_owned(),
                });
            }
            bound_inputs.insert(name.to_owned());
            // `prev_<x>` names `x`'s previous-frame value, never a resource
            // in its own right — `PackManifest::validate` already confirmed
            // `x` is declared as some pass's `history` before this manifest
            // ever reached wiring (the same "trust the manifest's own
            // structural checks" posture `pass.filters`/`pass.history`
            // already get elsewhere in this function), so this only ever
            // strips a prefix that's known-legal, never introduces a new
            // rejection path.
            let (resource_name, wants_history) = match name.strip_prefix(HISTORY_PREFIX) {
                Some(base) => (base, true),
                None => (name, false),
            };
            // Validation keeps history and mip chains disjoint, so only a
            // plain (this-frame) name can be a mip level or a whole chain.
            let (resource_name, mip) = if wants_history {
                (resource_name, MipView::Level(0))
            } else {
                mip_ref(resource_name)
            };
            debug_assert!(
                !wants_history || history_names.contains(resource_name),
                "manifest validation should have rejected prev_{resource_name} \
                 ({resource_name:?} is never declared as history)"
            );
            if EXTERNAL_INPUTS.contains(&resource_name) {
                external_inputs.insert(resource_name.to_owned());
            } else if texture_names.contains(resource_name) {
                pack_textures.insert(resource_name.to_owned());
            }
            bindings.push(BindingPlan {
                binding: reflected.binding,
                resource: ResourceId(resource_name.to_owned()),
                filter: pass.filters.get(name).copied().unwrap_or_default(),
                history: wants_history,
                mip,
            });
        }
        for input in &pass.inputs {
            if !bound_inputs.contains(input) {
                return Err(WireError::UnboundInput {
                    pass: err_pass(),
                    resource: input.clone(),
                });
            }
        }
        if is_compute && output_binding.is_none() {
            return Err(WireError::ComputeOutputUnbound {
                pass: err_pass(),
                resource: output.to_owned(),
            });
        }
        bindings.sort_by_key(|binding| binding.binding);

        // Push constants: unlike sampled/uniform bindings above, these carry
        // no set/binding decoration at all (they're not descriptors), so
        // `reflect_spirv` surfaces them separately as `push_constants`
        // rather than through `reflection.bindings`. Wiring them is a
        // by-name check against the pack's `[[constant]]` catalog, the same
        // "mismatch is a load-time error" posture as everything above, and
        // then baking each member's manifest default into the block's byte
        // buffer at its reflected offset.
        let push_constants = match &reflection.push_constants {
            None => None,
            Some(block) => {
                if block.size > PUSH_CONSTANT_BUDGET_BYTES {
                    return Err(WireError::PushConstantBlockTooLarge {
                        pass: err_pass(),
                        size: block.size,
                    });
                }
                let mut bytes = vec![0u8; block.size as usize];
                let mut members = Vec::with_capacity(block.members.len());
                let mut seen_members = BTreeSet::new();
                for member in &block.members {
                    let name = member.name.as_deref().ok_or_else(|| {
                        WireError::UnnamedPushConstantMember {
                            pass: err_pass(),
                            offset: member.offset,
                        }
                    })?;
                    if !seen_members.insert(name) {
                        return Err(WireError::DuplicatePushConstantMember {
                            pass: err_pass(),
                            name: name.to_owned(),
                        });
                    }
                    let declared = manifest
                        .constants
                        .iter()
                        .find(|constant| constant.name == name)
                        .ok_or_else(|| WireError::UnknownConstant {
                            pass: err_pass(),
                            name: name.to_owned(),
                        })?;
                    let reflected_ty =
                        member
                            .ty
                            .ok_or_else(|| WireError::UnsupportedConstantType {
                                pass: err_pass(),
                                name: name.to_owned(),
                            })?;
                    if !declared.ty.compatible_with_reflected(reflected_ty) {
                        return Err(WireError::ConstantTypeMismatch {
                            pass: err_pass(),
                            name: name.to_owned(),
                            declared: declared.ty,
                            reflected: reflected_ty,
                        });
                    }
                    let encoded = declared.encode_default();
                    let start = member.offset as usize;
                    let end = start + encoded.len();
                    if end > bytes.len() {
                        return Err(WireError::PushConstantMemberOutOfBounds {
                            pass: err_pass(),
                            name: name.to_owned(),
                            offset: member.offset,
                            block_size: block.size,
                        });
                    }
                    bytes[start..end].copy_from_slice(&encoded);
                    members.push((name.to_owned(), member.offset));
                }
                Some(PushConstantsPlan {
                    size: block.size,
                    bytes,
                    members,
                })
            }
        };

        passes.push(PassPlan {
            name: pass.name.clone(),
            stage,
            bindings,
            camera_binding,
            output_binding,
            outputs: match output_base {
                Some(base) => vec![ResourceId(base.to_owned())],
                None => pass.outputs.iter().cloned().map(ResourceId).collect(),
            },
            output_mip_level,
            scale,
            format,
            push_constants,
        });
    }

    if !writes_swapchain {
        return Err(WireError::NoSwapchainWriter);
    }
    Ok(ExecutionPlan {
        passes,
        intermediates,
        external_inputs: external_inputs.into_iter().map(ResourceId).collect(),
        pack_textures: pack_textures.into_iter().map(ResourceId).collect(),
    })
}

fn single_stage_entry<'a>(
    reflection: &'a ShaderReflection,
    stage: &'static str,
    pass: &str,
) -> Result<&'a EntryPointReflection, WireError> {
    let matches: Vec<&EntryPointReflection> = reflection
        .entry_points
        .iter()
        .filter(|entry| entry.stage == stage)
        .collect();
    match matches.as_slice() {
        [only] => Ok(only),
        _ => Err(WireError::StageEntryPoints {
            pass: pass.to_owned(),
            stage,
            count: matches.len(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferridian_pack_format::{
        BindingReflection, EntryPointReflection, PushConstantBlockReflection, PushConstantMember,
    };

    fn manifest(passes: &str) -> PackManifest {
        PackManifest::from_toml_str(&format!(
            "[pack]\nname = \"t\"\nversion = \"0.1.0\"\n{passes}"
        ))
        .expect("test manifest is valid")
    }

    /// A reference-shaped manifest: shadows -> deferred -> composite.
    fn reference_shaped() -> PackManifest {
        manifest(
            "[[pass]]\nname = \"shadows\"\nkind = \"graphics\"\nshader = \"s.slang\"\n\
             inputs = [\"game_depth\"]\noutputs = [\"shadow_mask\"]\n\
             [[pass]]\nname = \"deferred\"\nkind = \"graphics\"\nshader = \"d.slang\"\n\
             inputs = [\"game_color\", \"game_depth\", \"shadow_mask\"]\noutputs = [\"lit\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"lit\"]\noutputs = [\"swapchain\"]\n",
        )
    }

    /// Vertex + fragment entries, the fragment writing `locations`.
    fn stages_writing(locations: &[u32]) -> Vec<EntryPointReflection> {
        vec![
            EntryPointReflection {
                name: "vs_main".to_owned(),
                stage: "Vertex".to_owned(),
                workgroup_size: None,
                output_locations: vec![],
            },
            EntryPointReflection {
                name: "fs_main".to_owned(),
                stage: "Fragment".to_owned(),
                workgroup_size: None,
                output_locations: locations.to_vec(),
            },
        ]
    }

    fn stages() -> Vec<EntryPointReflection> {
        stages_writing(&[0])
    }

    fn compute_stage(workgroup_size: Option<[u32; 3]>) -> Vec<EntryPointReflection> {
        vec![EntryPointReflection {
            name: "cs_main".to_owned(),
            stage: "GLCompute".to_owned(),
            workgroup_size,
            output_locations: vec![],
        }]
    }

    fn sampler(set: u32, binding: u32, name: &str) -> BindingReflection {
        BindingReflection {
            set,
            binding,
            storage_class: "UniformConstant".to_owned(),
            storage_image: false,
            name: Some(name.to_owned()),
        }
    }

    fn storage_image(binding: u32, name: &str) -> BindingReflection {
        BindingReflection {
            storage_image: true,
            ..sampler(0, binding, name)
        }
    }

    fn uniform(binding: u32, name: &str) -> BindingReflection {
        BindingReflection {
            set: 0,
            binding,
            storage_class: "Uniform".to_owned(),
            storage_image: false,
            name: Some(name.to_owned()),
        }
    }

    fn reflection(bindings: Vec<BindingReflection>) -> ShaderReflection {
        ShaderReflection {
            entry_points: stages(),
            bindings,
            push_constants: None,
        }
    }

    fn compute_reflection(bindings: Vec<BindingReflection>) -> ShaderReflection {
        ShaderReflection {
            entry_points: compute_stage(Some([8, 8, 1])),
            bindings,
            push_constants: None,
        }
    }

    /// The reference pack's shape after the volumetric conversion: graphics,
    /// then a compute pass writing an intermediate, then graphics composite.
    fn compute_shaped() -> PackManifest {
        manifest(
            "[[pass]]\nname = \"deferred\"\nkind = \"graphics\"\nshader = \"d.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"lit\"]\n\
             [[pass]]\nname = \"volumetric\"\nkind = \"compute\"\nshader = \"v.slang\"\n\
             inputs = [\"game_depth\"]\noutputs = [\"fog\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"lit\", \"fog\"]\noutputs = [\"swapchain\"]\n",
        )
    }

    fn compute_shaped_reflections() -> BTreeMap<String, ShaderReflection> {
        BTreeMap::from([
            (
                "deferred".to_owned(),
                reflection(vec![sampler(0, 0, "game_color")]),
            ),
            (
                "volumetric".to_owned(),
                compute_reflection(vec![
                    sampler(0, 0, "game_depth"),
                    storage_image(1, "fog"),
                    uniform(7, "camera"),
                ]),
            ),
            (
                "composite".to_owned(),
                reflection(vec![sampler(0, 0, "lit"), sampler(0, 1, "fog")]),
            ),
        ])
    }

    fn reference_reflections() -> BTreeMap<String, ShaderReflection> {
        BTreeMap::from([
            (
                "shadows".to_owned(),
                reflection(vec![sampler(0, 0, "game_depth")]),
            ),
            (
                "deferred".to_owned(),
                reflection(vec![
                    sampler(0, 0, "game_color"),
                    sampler(0, 1, "game_depth"),
                    sampler(0, 2, "shadow_mask"),
                ]),
            ),
            (
                "composite".to_owned(),
                reflection(vec![sampler(0, 0, "lit")]),
            ),
        ])
    }

    fn plan(
        manifest: &PackManifest,
        reflections: &BTreeMap<String, ShaderReflection>,
    ) -> Result<ExecutionPlan, WireError> {
        let order: Vec<usize> = (0..manifest.passes.len()).collect();
        plan_with_reflections(manifest, &order, reflections)
    }

    #[test]
    fn wires_a_reference_shaped_pack() {
        let plan = plan(&reference_shaped(), &reference_reflections()).unwrap();
        assert_eq!(plan.passes.len(), 3);
        assert_eq!(
            plan.intermediates
                .iter()
                .map(|decl| decl.resource.clone())
                .collect::<Vec<_>>(),
            vec![ResourceId("shadow_mask".into()), ResourceId("lit".into())]
        );
        // No pass in this fixture declares scale/format, so every
        // intermediate keeps the defaults.
        assert!(plan.intermediates.iter().all(
            |decl| decl.scale == Scale::Full && decl.format == IntermediateFormat::Rgba16Float
        ));
        assert_eq!(
            plan.external_inputs,
            vec![
                ResourceId("game_color".into()),
                ResourceId("game_depth".into())
            ]
        );
        let deferred = &plan.passes[1];
        assert_eq!(
            deferred.stage,
            StagePlan::Graphics {
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: "fs_main".to_owned(),
            }
        );
        assert_eq!(
            deferred
                .bindings
                .iter()
                .map(|b| (b.binding, b.resource.0.as_str()))
                .collect::<Vec<_>>(),
            vec![(0, "game_color"), (1, "game_depth"), (2, "shadow_mask")]
        );
        assert_eq!(plan.passes[2].outputs, vec![ResourceId("swapchain".into())]);
    }

    #[test]
    fn wires_declared_filters_and_defaults_to_nearest() {
        let filtered = manifest(
            "[[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"game_color\", \"game_depth\"]\noutputs = [\"swapchain\"]\n\
             filters = { game_color = \"linear\" }\n",
        );
        let reflections = BTreeMap::from([(
            "composite".to_owned(),
            reflection(vec![
                sampler(0, 0, "game_color"),
                sampler(0, 1, "game_depth"),
            ]),
        )]);
        let plan = plan(&filtered, &reflections).unwrap();
        assert_eq!(
            plan.passes[0]
                .bindings
                .iter()
                .map(|binding| (binding.resource.0.as_str(), binding.filter))
                .collect::<Vec<_>>(),
            vec![
                ("game_color", Filter::Linear),
                ("game_depth", Filter::Nearest)
            ]
        );
    }

    #[test]
    fn wires_the_camera_block_without_declaring_it_as_an_input() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "shadows".to_owned(),
            reflection(vec![sampler(0, 0, "game_depth"), uniform(7, "camera")]),
        );
        let plan = plan(&reference_shaped(), &reflections).unwrap();
        assert_eq!(plan.passes[0].camera_binding, Some(7));
        // Passes that don't bind it stay camera-free.
        assert_eq!(plan.passes[1].camera_binding, None);
        // The camera never appears as a wired image resource.
        assert!(
            plan.passes[0]
                .bindings
                .iter()
                .all(|binding| binding.resource.0 != CAMERA)
        );
    }

    #[test]
    fn rejects_uniform_blocks_that_are_not_the_camera() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "shadows".to_owned(),
            reflection(vec![
                sampler(0, 0, "game_depth"),
                uniform(7, "scene_uniforms"),
            ]),
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::UnknownUniformBlock {
                pass: "shadows".to_owned(),
                name: "scene_uniforms".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_camera_bound_twice_or_on_a_taken_slot() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "shadows".to_owned(),
            reflection(vec![
                sampler(0, 0, "game_depth"),
                uniform(6, "camera"),
                uniform(7, "camera"),
            ]),
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::DuplicateCameraBinding {
                pass: "shadows".to_owned(),
            })
        );

        let mut reflections = reference_reflections();
        reflections.insert(
            "shadows".to_owned(),
            reflection(vec![sampler(0, 0, "game_depth"), uniform(0, "camera")]),
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::DuplicateBindingSlot {
                pass: "shadows".to_owned(),
                binding: 0,
            })
        );
    }

    /// A single-pass manifest (`post`, sampling `game_color` into
    /// `swapchain`) with `constants_toml` spliced in above it — the shape
    /// every push-constant wiring test below shares.
    fn push_constant_manifest(constants_toml: &str) -> PackManifest {
        manifest(&format!(
            "{constants_toml}\n[[pass]]\nname = \"post\"\nkind = \"graphics\"\nshader = \"p.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"swapchain\"]\n"
        ))
    }

    fn pc_member(name: Option<&str>, offset: u32, ty: Option<ConstantType>) -> PushConstantMember {
        PushConstantMember {
            name: name.map(str::to_owned),
            offset,
            ty,
        }
    }

    fn post_reflection(push_constants: Option<PushConstantBlockReflection>) -> ShaderReflection {
        ShaderReflection {
            entry_points: stages(),
            bindings: vec![sampler(0, 0, "game_color")],
            push_constants,
        }
    }

    #[test]
    fn wires_a_push_constant_block_from_the_pack_declared_catalog() {
        let manifest = push_constant_manifest(
            "[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 2.5\nmin = 0.0\nmax = 4.0\n",
        );
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(Some("strength"), 0, Some(ConstantType::F32))],
            })),
        )]);
        let plan = plan(&manifest, &reflections).unwrap();
        let pc = plan.passes[0]
            .push_constants
            .as_ref()
            .expect("the pass's push-constant block wired");
        assert_eq!(pc.size, 4);
        assert_eq!(pc.bytes, 2.5f32.to_le_bytes().to_vec());
    }

    #[test]
    fn wires_only_the_members_a_pass_declares_out_of_a_larger_catalog() {
        // The catalog has two constants; this pass's shader only declares a
        // push-constant struct with one of them — the other is dead in this
        // pass, which is fine (no `UnboundInput`-style symmetry requirement
        // for constants, unlike graph resources).
        let manifest = push_constant_manifest(
            "[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 1.0\n\
             [[constant]]\nname = \"unused\"\ntype = \"f32\"\ndefault = 0.0\n",
        );
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(Some("strength"), 0, Some(ConstantType::F32))],
            })),
        )]);
        assert!(plan(&manifest, &reflections).is_ok());
    }

    #[test]
    fn rejects_a_push_constant_member_naming_no_declared_constant() {
        let manifest = push_constant_manifest("");
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(Some("strength"), 0, Some(ConstantType::F32))],
            })),
        )]);
        assert_eq!(
            plan(&manifest, &reflections),
            Err(WireError::UnknownConstant {
                pass: "post".to_owned(),
                name: "strength".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_a_push_constant_type_mismatch() {
        let manifest = push_constant_manifest(
            "[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 1.0\n",
        );
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(Some("strength"), 0, Some(ConstantType::I32))],
            })),
        )]);
        assert_eq!(
            plan(&manifest, &reflections),
            Err(WireError::ConstantTypeMismatch {
                pass: "post".to_owned(),
                name: "strength".to_owned(),
                declared: ConstantType::F32,
                reflected: ConstantType::I32,
            })
        );
    }

    #[test]
    fn accepts_a_manifest_bool_against_a_reflected_uint_member() {
        // SPIR-V has no legal `bool` inside a push-constant block, so a
        // manifest `type = "bool"` is checked against a reflected `u32`
        // member — the shader-side 0/1 convention.
        let manifest = push_constant_manifest(
            "[[constant]]\nname = \"enable_fog\"\ntype = \"bool\"\ndefault = true\n",
        );
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(Some("enable_fog"), 0, Some(ConstantType::U32))],
            })),
        )]);
        let plan = plan(&manifest, &reflections).unwrap();
        let pc = plan.passes[0].push_constants.as_ref().unwrap();
        assert_eq!(pc.bytes, 1u32.to_le_bytes().to_vec());
    }

    #[test]
    fn rejects_an_unnamed_push_constant_member() {
        let manifest = push_constant_manifest("");
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(None, 0, Some(ConstantType::F32))],
            })),
        )]);
        assert_eq!(
            plan(&manifest, &reflections),
            Err(WireError::UnnamedPushConstantMember {
                pass: "post".to_owned(),
                offset: 0,
            })
        );
    }

    #[test]
    fn rejects_a_push_constant_member_with_an_unresolved_spirv_type() {
        let manifest = push_constant_manifest(
            "[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 1.0\n",
        );
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 4,
                // `ty: None` is what reflection produces for a matrix, array,
                // or other type this engine doesn't understand as a constant.
                members: vec![pc_member(Some("strength"), 0, None)],
            })),
        )]);
        assert_eq!(
            plan(&manifest, &reflections),
            Err(WireError::UnsupportedConstantType {
                pass: "post".to_owned(),
                name: "strength".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_a_push_constant_member_repeated_in_the_same_block() {
        let manifest = push_constant_manifest(
            "[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 1.0\n",
        );
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: 8,
                members: vec![
                    pc_member(Some("strength"), 0, Some(ConstantType::F32)),
                    pc_member(Some("strength"), 4, Some(ConstantType::F32)),
                ],
            })),
        )]);
        assert_eq!(
            plan(&manifest, &reflections),
            Err(WireError::DuplicatePushConstantMember {
                pass: "post".to_owned(),
                name: "strength".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_a_push_constant_block_over_the_vulkan_guaranteed_budget() {
        let manifest = push_constant_manifest("");
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                size: PUSH_CONSTANT_BUDGET_BYTES + 4,
                members: vec![],
            })),
        )]);
        assert_eq!(
            plan(&manifest, &reflections),
            Err(WireError::PushConstantBlockTooLarge {
                pass: "post".to_owned(),
                size: PUSH_CONSTANT_BUDGET_BYTES + 4,
            })
        );
    }

    #[test]
    fn rejects_a_member_offset_that_overruns_its_own_block() {
        let manifest = push_constant_manifest(
            "[[constant]]\nname = \"strength\"\ntype = \"f32\"\ndefault = 1.0\n",
        );
        let reflections = BTreeMap::from([(
            "post".to_owned(),
            post_reflection(Some(PushConstantBlockReflection {
                // The block claims to be 2 bytes, but the one f32 member
                // needs 4 starting at offset 0 — a hostile or corrupt
                // reflection.toml/artifact shape, not something a real
                // compiler emits.
                size: 2,
                members: vec![pc_member(Some("strength"), 0, Some(ConstantType::F32))],
            })),
        )]);
        assert_eq!(
            plan(&manifest, &reflections),
            Err(WireError::PushConstantMemberOutOfBounds {
                pass: "post".to_owned(),
                name: "strength".to_owned(),
                offset: 0,
                block_size: 2,
            })
        );
    }

    #[test]
    fn merge_rejects_conflicting_push_constant_blocks_between_stages() {
        let block = |name: &str| {
            Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(Some(name), 0, Some(ConstantType::F32))],
            })
        };
        let a = ShaderReflection {
            entry_points: vec![],
            bindings: vec![],
            push_constants: block("a"),
        };
        let b = ShaderReflection {
            entry_points: vec![],
            bindings: vec![],
            push_constants: block("b"),
        };
        assert_eq!(
            merge_stage_reflections(a, b, "post"),
            Err(WireError::ConflictingPushConstantBlocks {
                pass: "post".to_owned(),
            })
        );
    }

    #[test]
    fn merge_accepts_an_identical_push_constant_block_declared_in_both_stages() {
        let block = || {
            Some(PushConstantBlockReflection {
                size: 4,
                members: vec![pc_member(Some("strength"), 0, Some(ConstantType::F32))],
            })
        };
        let a = ShaderReflection {
            entry_points: vec![],
            bindings: vec![],
            push_constants: block(),
        };
        let b = ShaderReflection {
            entry_points: vec![],
            bindings: vec![],
            push_constants: block(),
        };
        let merged = merge_stage_reflections(a, b, "post").unwrap();
        assert_eq!(merged.push_constants, block());
    }

    #[test]
    fn rejects_binding_names_outside_declared_inputs() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "shadows".to_owned(),
            reflection(vec![sampler(0, 0, "game_color")]),
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::UnknownBindingResource {
                pass: "shadows".to_owned(),
                name: "game_color".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_declared_inputs_the_shader_never_binds() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "deferred".to_owned(),
            reflection(vec![
                sampler(0, 0, "game_color"),
                sampler(0, 2, "shadow_mask"),
            ]),
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::UnboundInput {
                pass: "deferred".to_owned(),
                resource: "game_depth".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_hostile_binding_shapes() {
        let base = reference_shaped();
        for (bad, expected) in [
            (
                BindingReflection {
                    name: None,
                    ..sampler(0, 0, "")
                },
                WireError::UnnamedBinding {
                    pass: "shadows".to_owned(),
                    binding: 0,
                },
            ),
            (
                sampler(1, 0, "game_depth"),
                WireError::UnsupportedSet {
                    pass: "shadows".to_owned(),
                    name: "game_depth".to_owned(),
                    set: 1,
                },
            ),
            (
                BindingReflection {
                    storage_class: "StorageBuffer".to_owned(),
                    ..sampler(0, 0, "game_depth")
                },
                WireError::UnsupportedStorageClass {
                    pass: "shadows".to_owned(),
                    name: "game_depth".to_owned(),
                    storage_class: "StorageBuffer".to_owned(),
                },
            ),
        ] {
            let mut reflections = reference_reflections();
            reflections.insert("shadows".to_owned(), reflection(vec![bad]));
            assert_eq!(plan(&base, &reflections), Err(expected));
        }
    }

    #[test]
    fn rejects_duplicate_descriptor_slots() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "deferred".to_owned(),
            reflection(vec![
                sampler(0, 0, "game_color"),
                sampler(0, 0, "game_depth"),
                sampler(0, 2, "shadow_mask"),
            ]),
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::DuplicateBindingSlot {
                pass: "deferred".to_owned(),
                binding: 0,
            })
        );
    }

    #[test]
    fn rejects_modules_without_both_stages() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "composite".to_owned(),
            ShaderReflection {
                entry_points: vec![EntryPointReflection {
                    name: "vs_main".to_owned(),
                    stage: "Vertex".to_owned(),
                    workgroup_size: None,
                    output_locations: vec![],
                }],
                bindings: vec![sampler(0, 0, "lit")],
                push_constants: None,
            },
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::StageEntryPoints {
                pass: "composite".to_owned(),
                stage: "Fragment",
                count: 0,
            })
        );
    }

    /// A gbuffer-shaped pack: one pass writes two targets, the composite
    /// consumes both.
    fn mrt_shaped() -> PackManifest {
        manifest(
            "[[pass]]\nname = \"gbuffer\"\nkind = \"graphics\"\nshader = \"g.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"albedo\", \"normal\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"albedo\", \"normal\"]\noutputs = [\"swapchain\"]\n",
        )
    }

    fn mrt_reflections() -> BTreeMap<String, ShaderReflection> {
        BTreeMap::from([
            (
                "gbuffer".to_owned(),
                ShaderReflection {
                    entry_points: stages_writing(&[0, 1]),
                    bindings: vec![sampler(0, 0, "game_color")],
                    push_constants: None,
                },
            ),
            (
                "composite".to_owned(),
                reflection(vec![sampler(0, 0, "albedo"), sampler(0, 1, "normal")]),
            ),
        ])
    }

    #[test]
    fn wires_multiple_render_targets_in_manifest_order() {
        let plan = plan(&mrt_shaped(), &mrt_reflections()).unwrap();
        assert_eq!(
            plan.passes[0].outputs,
            vec![ResourceId("albedo".into()), ResourceId("normal".into())]
        );
        assert_eq!(plan.passes[0].output_binding, None);
        assert_eq!(
            plan.intermediates
                .iter()
                .map(|decl| decl.resource.clone())
                .collect::<Vec<_>>(),
            vec![ResourceId("albedo".into()), ResourceId("normal".into())]
        );
    }

    /// A pass declaring `scale`/`format` carries them onto its `PassPlan`
    /// and onto every resource it writes — the seam the executor reads to
    /// size and format the actual image.
    #[test]
    fn wires_declared_scale_and_format_onto_the_writing_pass_and_its_outputs() {
        let scaled = manifest(
            "[[pass]]\nname = \"mask\"\nkind = \"graphics\"\nshader = \"m.slang\"\n\
             inputs = [\"game_depth\"]\noutputs = [\"ao_mask\"]\n\
             scale = \"half\"\nformat = \"r8_unorm\"\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"ao_mask\"]\noutputs = [\"swapchain\"]\n",
        );
        let reflections = BTreeMap::from([
            (
                "mask".to_owned(),
                reflection(vec![sampler(0, 0, "game_depth")]),
            ),
            (
                "composite".to_owned(),
                reflection(vec![sampler(0, 0, "ao_mask")]),
            ),
        ]);
        let plan = plan(&scaled, &reflections).unwrap();
        assert_eq!(plan.passes[0].scale, Scale::Half);
        assert_eq!(plan.passes[0].format, IntermediateFormat::R8Unorm);
        // The pass writing swapchain never inherits the upstream pass's
        // scale/format — it keeps its own (validated-at-load-time) defaults.
        assert_eq!(plan.passes[1].scale, Scale::Full);
        assert_eq!(plan.passes[1].format, IntermediateFormat::Rgba16Float);
        assert_eq!(
            plan.intermediates,
            vec![IntermediateDecl {
                resource: ResourceId("ao_mask".into()),
                scale: Scale::Half,
                format: IntermediateFormat::R8Unorm,
                history: false,
                mip_levels: 1,
            }]
        );
    }

    #[test]
    fn rejects_malformed_output_declarations() {
        // The fragment entry writes fewer locations than the pass declares —
        // "normal" would silently stay black.
        let mut reflections = mrt_reflections();
        reflections.insert(
            "gbuffer".to_owned(),
            reflection(vec![sampler(0, 0, "game_color")]),
        );
        assert_eq!(
            plan(&mrt_shaped(), &reflections),
            Err(WireError::FragmentOutputMismatch {
                pass: "gbuffer".to_owned(),
                declared: 2,
                locations: vec![0],
            })
        );

        // And the reverse: a location the pass never declares an output for.
        let mut reflections = reference_reflections();
        reflections.insert(
            "shadows".to_owned(),
            ShaderReflection {
                entry_points: stages_writing(&[0, 1]),
                bindings: vec![sampler(0, 0, "game_depth")],
                push_constants: None,
            },
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::FragmentOutputMismatch {
                pass: "shadows".to_owned(),
                declared: 1,
                locations: vec![0, 1],
            })
        );

        // No outputs at all.
        let headless = manifest(
            "[[pass]]\nname = \"sink\"\nkind = \"graphics\"\nshader = \"s.slang\"\n\
             inputs = [\"game_color\"]\noutputs = []\n",
        );
        assert_eq!(
            plan(&headless, &BTreeMap::new()),
            Err(WireError::NoOutputs {
                pass: "sink".to_owned(),
            })
        );

        // The swapchain sharing a pass with other outputs.
        let greedy = manifest(
            "[[pass]]\nname = \"final\"\nkind = \"graphics\"\nshader = \"f.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"swapchain\", \"extra\"]\n",
        );
        assert_eq!(
            plan(&greedy, &BTreeMap::new()),
            Err(WireError::SwapchainWithOtherOutputs {
                pass: "final".to_owned(),
            })
        );

        // A compute pass declaring two outputs.
        let wide = manifest(
            "[[pass]]\nname = \"split\"\nkind = \"compute\"\nshader = \"s.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"a\", \"b\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"a\", \"b\"]\noutputs = [\"swapchain\"]\n",
        );
        assert_eq!(
            plan(&wide, &BTreeMap::new()),
            Err(WireError::ComputeOutputCount {
                pass: "split".to_owned(),
                count: 2,
            })
        );
    }

    #[test]
    fn wires_a_compute_pass_mid_graph() {
        let plan = plan(&compute_shaped(), &compute_shaped_reflections()).unwrap();
        let volumetric = &plan.passes[1];
        assert_eq!(
            volumetric.stage,
            StagePlan::Compute {
                entry: "cs_main".to_owned(),
                workgroup_size: [8, 8, 1],
            }
        );
        // The storage-image output and the camera are wired by slot, not as
        // sampled inputs.
        assert_eq!(volumetric.output_binding, Some(1));
        assert_eq!(volumetric.camera_binding, Some(7));
        assert_eq!(
            volumetric
                .bindings
                .iter()
                .map(|b| (b.binding, b.resource.0.as_str()))
                .collect::<Vec<_>>(),
            vec![(0, "game_depth")]
        );
        // Graphics passes never carry an output binding.
        assert_eq!(plan.passes[0].output_binding, None);
        assert_eq!(
            plan.external_inputs
                .iter()
                .map(|resource| resource.0.as_str())
                .collect::<Vec<_>>(),
            vec!["game_color", "game_depth"]
        );
    }

    #[test]
    fn rejects_malformed_compute_passes() {
        // Writing the swapchain from compute.
        let to_swapchain = manifest(
            "[[pass]]\nname = \"lighting\"\nkind = \"compute\"\nshader = \"l.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"swapchain\"]\n",
        );
        assert_eq!(
            plan(&to_swapchain, &BTreeMap::new()),
            Err(WireError::ComputeSwapchainWrite {
                pass: "lighting".to_owned(),
            })
        );

        // No workgroup size on the compute entry.
        let mut reflections = compute_shaped_reflections();
        reflections.insert(
            "volumetric".to_owned(),
            ShaderReflection {
                entry_points: compute_stage(None),
                bindings: vec![sampler(0, 0, "game_depth"), storage_image(1, "fog")],
                push_constants: None,
            },
        );
        assert_eq!(
            plan(&compute_shaped(), &reflections),
            Err(WireError::MissingWorkgroupSize {
                pass: "volumetric".to_owned(),
            })
        );

        // The output never bound as a storage image.
        let mut reflections = compute_shaped_reflections();
        reflections.insert(
            "volumetric".to_owned(),
            compute_reflection(vec![sampler(0, 0, "game_depth")]),
        );
        assert_eq!(
            plan(&compute_shaped(), &reflections),
            Err(WireError::ComputeOutputUnbound {
                pass: "volumetric".to_owned(),
                resource: "fog".to_owned(),
            })
        );

        // A storage image that is not the declared output.
        let mut reflections = compute_shaped_reflections();
        reflections.insert(
            "volumetric".to_owned(),
            compute_reflection(vec![
                sampler(0, 0, "game_depth"),
                storage_image(1, "fog"),
                storage_image(2, "scratch"),
            ]),
        );
        assert_eq!(
            plan(&compute_shaped(), &reflections),
            Err(WireError::StorageImageNotOutput {
                pass: "volumetric".to_owned(),
                name: "scratch".to_owned(),
                output: "fog".to_owned(),
            })
        );

        // The output bound as a storage image twice.
        let mut reflections = compute_shaped_reflections();
        reflections.insert(
            "volumetric".to_owned(),
            compute_reflection(vec![
                sampler(0, 0, "game_depth"),
                storage_image(1, "fog"),
                storage_image(2, "fog"),
            ]),
        );
        assert_eq!(
            plan(&compute_shaped(), &reflections),
            Err(WireError::DuplicateOutputBinding {
                pass: "volumetric".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_storage_images_in_graphics_passes() {
        let mut reflections = reference_reflections();
        reflections.insert(
            "shadows".to_owned(),
            reflection(vec![
                sampler(0, 0, "game_depth"),
                storage_image(1, "shadow_mask"),
            ]),
        );
        assert_eq!(
            plan(&reference_shaped(), &reflections),
            Err(WireError::StorageImageOutsideCompute {
                pass: "shadows".to_owned(),
                name: "shadow_mask".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_unexecutable_manifest_shapes() {
        // Nothing writes the swapchain.
        let headless = manifest(
            "[[pass]]\nname = \"shadows\"\nkind = \"graphics\"\nshader = \"s.slang\"\n\
             inputs = [\"game_depth\"]\noutputs = [\"shadow_mask\"]\n",
        );
        let reflections = BTreeMap::from([(
            "shadows".to_owned(),
            reflection(vec![sampler(0, 0, "game_depth")]),
        )]);
        assert_eq!(
            plan(&headless, &reflections),
            Err(WireError::NoSwapchainWriter)
        );

        // Reading the swapchain.
        let feedback = manifest(
            "[[pass]]\nname = \"echo\"\nkind = \"graphics\"\nshader = \"e.slang\"\n\
             inputs = [\"swapchain\"]\noutputs = [\"swapchain\"]\n",
        );
        assert!(matches!(
            plan(&feedback, &BTreeMap::new()),
            Err(WireError::SwapchainRead { .. })
        ));
    }

    /// A pack that declares its own texture and samples it in the composite
    /// pass, exactly as it would sample game_color — the manifest surface
    /// added for pack-supplied texture assets.
    fn textured() -> PackManifest {
        manifest(
            "[[texture]]\nname = \"blue_noise\"\nfile = \"t.png\"\ncolor_space = \"linear\"\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"game_color\", \"blue_noise\"]\noutputs = [\"swapchain\"]\n",
        )
    }

    #[test]
    fn wires_a_pack_texture_like_a_builtin_but_keeps_it_out_of_intermediates() {
        let reflections = BTreeMap::from([(
            "composite".to_owned(),
            reflection(vec![
                sampler(0, 0, "game_color"),
                sampler(0, 1, "blue_noise"),
            ]),
        )]);
        let plan = plan(&textured(), &reflections).unwrap();
        assert_eq!(plan.pack_textures, vec![ResourceId("blue_noise".into())]);
        assert!(plan.intermediates.is_empty());
        assert_eq!(
            plan.passes[0]
                .bindings
                .iter()
                .map(|b| (b.binding, b.resource.0.as_str()))
                .collect::<Vec<_>>(),
            vec![(0, "game_color"), (1, "blue_noise")]
        );
    }

    #[test]
    fn a_declared_but_unsampled_texture_never_appears_in_the_plan() {
        // Same manifest, but the shader only actually binds game_color —
        // `blue_noise` would be an UnboundInput failure (declared inputs the
        // shader never binds are already rejected), so this exercises the
        // narrower claim: pack_textures mirrors what's *bound*, not what's
        // merely declared, the same way external_inputs does.
        let mut only_texture = textured();
        only_texture.passes[0].inputs = vec!["blue_noise".to_owned()];
        let reflections = BTreeMap::from([(
            "composite".to_owned(),
            reflection(vec![sampler(0, 0, "blue_noise")]),
        )]);
        let plan = plan(&only_texture, &reflections).unwrap();
        assert_eq!(plan.pack_textures, vec![ResourceId("blue_noise".into())]);
        assert!(plan.external_inputs.is_empty());
    }

    #[test]
    fn rejects_a_pass_writing_a_pack_texture() {
        let writer = manifest(
            "[[texture]]\nname = \"blue_noise\"\nfile = \"t.png\"\ncolor_space = \"linear\"\n\
             [[pass]]\nname = \"sneaky\"\nkind = \"graphics\"\nshader = \"s.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"blue_noise\"]\n",
        );
        assert_eq!(
            plan(&writer, &BTreeMap::new()),
            Err(WireError::WritesPackTexture {
                pass: "sneaky".to_owned(),
                resource: "blue_noise".to_owned(),
            })
        );
    }

    /// A pack that accumulates into `ao_accum`: `accum` writes it (declared
    /// `history`) and reads its own previous value back through
    /// `prev_ao_accum`, and `composite` reads *this* frame's freshly-written
    /// value through the plain `ao_accum` name — the two-different-names-
    /// same-underlying-resource shape the whole history mechanism rests on.
    fn history_shaped() -> PackManifest {
        manifest(
            "[[pass]]\nname = \"accum\"\nkind = \"graphics\"\nshader = \"a.slang\"\n\
             inputs = [\"game_color\", \"prev_ao_accum\"]\noutputs = [\"ao_accum\"]\n\
             history = [\"ao_accum\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"ao_accum\"]\noutputs = [\"swapchain\"]\n",
        )
    }

    fn history_reflections() -> BTreeMap<String, ShaderReflection> {
        BTreeMap::from([
            (
                "accum".to_owned(),
                reflection(vec![
                    sampler(0, 0, "game_color"),
                    sampler(0, 1, "prev_ao_accum"),
                ]),
            ),
            (
                "composite".to_owned(),
                reflection(vec![sampler(0, 0, "ao_accum")]),
            ),
        ])
    }

    #[test]
    fn wires_a_history_output_and_its_previous_frame_read() {
        let plan = plan(&history_shaped(), &history_reflections()).unwrap();
        // The written resource is flagged history on its IntermediateDecl...
        assert_eq!(
            plan.intermediates,
            vec![IntermediateDecl {
                resource: ResourceId("ao_accum".into()),
                scale: Scale::Full,
                format: IntermediateFormat::Rgba16Float,
                history: true,
                mip_levels: 1,
            }]
        );
        // ...and the `prev_ao_accum` binding resolves to the *same* plain
        // resource name, tagged `history: true` rather than carrying the
        // `prev_` prefix through into the plan.
        let accum = &plan.passes[0];
        assert_eq!(
            accum
                .bindings
                .iter()
                .map(|b| (b.binding, b.resource.0.as_str(), b.history))
                .collect::<Vec<_>>(),
            vec![(0, "game_color", false), (1, "ao_accum", true)]
        );
        // The composite pass reads the same plain name, but *without* the
        // history flag — this frame's freshly written value, not last
        // frame's.
        assert_eq!(
            plan.passes[1].bindings,
            vec![BindingPlan {
                binding: 0,
                resource: ResourceId("ao_accum".into()),
                filter: Filter::Nearest,
                history: false,
                mip: MipView::Level(0),
            }]
        );
        // A history read is neither an external (builtin) input nor a pack
        // texture — it's the executor's own ping-pong mechanism.
        assert_eq!(plan.external_inputs, vec![ResourceId("game_color".into())]);
        assert!(plan.pack_textures.is_empty());
    }

    /// A three-level pyramid: level 0 declared at quarter scale in R8, level
    /// 1 by a graphics pass, level 2 by a compute pass, then a composite
    /// sampling one level by name and the whole chain at once.
    fn pyramid_shaped() -> PackManifest {
        manifest(
            "[[pass]]\nname = \"down0\"\nkind = \"graphics\"\nshader = \"d.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"pyr\"]\n\
             scale = \"quarter\"\nformat = \"r8_unorm\"\nmips = { pyr = 3 }\n\
             [[pass]]\nname = \"down1\"\nkind = \"graphics\"\nshader = \"d.slang\"\n\
             inputs = [\"pyr\"]\noutputs = [\"pyr_mip1\"]\nfilters = { pyr = \"linear\" }\n\
             [[pass]]\nname = \"down2\"\nkind = \"compute\"\nshader = \"d.slang\"\n\
             inputs = [\"pyr_mip1\"]\noutputs = [\"pyr_mip2\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"pyr_mips\", \"pyr_mip2\"]\noutputs = [\"swapchain\"]\n\
             filters = { pyr_mips = \"linear\" }\n",
        )
    }

    fn pyramid_reflections() -> BTreeMap<String, ShaderReflection> {
        BTreeMap::from([
            (
                "down0".to_owned(),
                reflection(vec![sampler(0, 0, "game_color")]),
            ),
            ("down1".to_owned(), reflection(vec![sampler(0, 0, "pyr")])),
            (
                "down2".to_owned(),
                compute_reflection(vec![
                    sampler(0, 0, "pyr_mip1"),
                    storage_image(1, "pyr_mip2"),
                ]),
            ),
            (
                "composite".to_owned(),
                reflection(vec![sampler(0, 0, "pyr_mips"), sampler(0, 1, "pyr_mip2")]),
            ),
        ])
    }

    #[test]
    fn wires_a_mip_chain_as_one_image_written_level_by_level() {
        let plan = plan(&pyramid_shaped(), &pyramid_reflections()).unwrap();
        // One image, created by the level-0 writer, carrying the level count.
        assert_eq!(
            plan.intermediates,
            vec![IntermediateDecl {
                resource: ResourceId("pyr".into()),
                scale: Scale::Quarter,
                format: IntermediateFormat::R8Unorm,
                history: false,
                mip_levels: 3,
            }]
        );
        // Every writer targets that image by its base name, at its own level,
        // with the chain's shape (the level writers declared none).
        assert_eq!(
            plan.passes
                .iter()
                .map(|pass| (
                    pass.name.as_str(),
                    pass.outputs.clone(),
                    pass.output_mip_level,
                    pass.scale,
                    pass.format
                ))
                .collect::<Vec<_>>()[..3],
            [
                (
                    "down0",
                    vec![ResourceId("pyr".into())],
                    0,
                    Scale::Quarter,
                    IntermediateFormat::R8Unorm
                ),
                (
                    "down1",
                    vec![ResourceId("pyr".into())],
                    1,
                    Scale::Quarter,
                    IntermediateFormat::R8Unorm
                ),
                (
                    "down2",
                    vec![ResourceId("pyr".into())],
                    2,
                    Scale::Quarter,
                    IntermediateFormat::R8Unorm
                ),
            ]
        );
        assert_eq!(plan.passes[3].output_mip_level, 0);
        // The compute level writer still binds its storage image by the
        // manifest's level name.
        assert_eq!(plan.passes[2].output_binding, Some(1));
        // Reads resolve to the base resource plus the part they address,
        // and keep their filter from the name the manifest used.
        let reads = |index: usize| {
            plan.passes[index]
                .bindings
                .iter()
                .map(|b| (b.resource.0.clone(), b.mip, b.filter))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            reads(1),
            [("pyr".to_owned(), MipView::Level(0), Filter::Linear)]
        );
        assert_eq!(
            reads(2),
            [("pyr".to_owned(), MipView::Level(1), Filter::Nearest)]
        );
        assert_eq!(
            reads(3),
            [
                ("pyr".to_owned(), MipView::Chain, Filter::Linear),
                ("pyr".to_owned(), MipView::Level(2), Filter::Nearest),
            ]
        );
    }
}
