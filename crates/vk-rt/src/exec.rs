//! Pack execution on a device: where `ferridian-engine`'s pure
//! [`ExecutionPlan`] meets real Vulkan objects (M4).
//!
//! [`PackExecutor::new`] creates everything a wired plan needs — one
//! RGBA16F image per intermediate resource, a descriptor set per pass wired
//! binding-slot → resource view, and one pipeline per pass (a
//! fullscreen-triangle graphics pipeline, or a compute pipeline dispatched
//! over the frame) — and [`PackExecutor::record`] replays the schedule into
//! a command buffer, writers before readers. Graphics writes become sampleable
//! through each render pass's final layout and an external subpass
//! dependency; compute writes go through explicit `GENERAL` ↔
//! `SHADER_READ_ONLY` image barriers around each dispatch.
//!
//! This is runtime code (it will run inside someone's game), so nothing here
//! panics: every Vulkan failure is an [`ExecError`], and a half-built
//! executor tears down what it created before returning the error. Memory
//! comes from a shared `gpu-allocator` instance (owned by whoever builds the
//! [`ExecContext`]) rather than one dedicated allocation per image — the
//! reload-churny pack lifecycle can create and destroy a lot of these.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex};

use ash::vk;
use ferridian_contract::CameraUniforms;
use ferridian_engine::exec::{
    BindingPlan, ColorSpace, ExecutionPlan, Filter, IntermediateFormat, MipView, PassPlan,
    SWAPCHAIN, Scale, StagePlan,
};
use ferridian_engine::pack::{DecodedTexture, PassModules};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

/// Format of an executor-created intermediate resource that never declared
/// one — the manifest default, unconditionally attachment+sampled capable on
/// the portability floor (unlike the smaller formats [`IntermediateFormat`]
/// also exposes, which [`required_format_features`] checks against the real
/// device rather than assuming).
pub const INTERMEDIATE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// How long a fence wait gives the device before reporting
/// `VK_TIMEOUT`: 10 seconds, or `FERRIDIAN_FENCE_TIMEOUT_S` seconds when
/// that is set (read once). Ten seconds is ample for any real frame and
/// short enough that a hung submission fails a test instead of stalling CI;
/// the override is for instrumented runs (GPU-assisted validation on
/// lavapipe) that are legitimately tens of times slower.
pub fn fence_timeout_ns() -> u64 {
    static TIMEOUT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        std::env::var("FERRIDIAN_FENCE_TIMEOUT_S")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .map_or(10_000_000_000, |s| s.saturating_mul(1_000_000_000))
    })
}

/// Map a pack-declared [`IntermediateFormat`] to the concrete Vulkan format
/// the executor allocates. A small explicit table rather than a transparent
/// wrapper — see the manifest type's own doc comment for why the pack-facing
/// surface stays a named set instead of `vk::Format` itself.
fn vk_format(format: IntermediateFormat) -> vk::Format {
    match format {
        IntermediateFormat::Rgba16Float => INTERMEDIATE_FORMAT,
        IntermediateFormat::R16Float => vk::Format::R16_SFLOAT,
        IntermediateFormat::R8Unorm => vk::Format::R8_UNORM,
    }
}

/// The format features an intermediate needs for how it's actually used:
/// every intermediate is sampled by something downstream (or it wouldn't be
/// in the graph), plus attachment or storage capability depending on which
/// kind of pass writes it. Checked against the device's real
/// `vkGetPhysicalDeviceFormatProperties` rather than assumed — rgba16f
/// happens to be universal on the portability floor, but `r16_float` and
/// `r8_unorm` are not guaranteed by the spec's mandatory-support table for
/// every usage on every device (storage-image support in particular varies),
/// so a pack that asks for one the device can't actually back gets a clean
/// [`ExecError`] here rather than a driver-dependent failure or silent
/// corruption further down.
fn required_format_features(write_usage: vk::ImageUsageFlags) -> vk::FormatFeatureFlags {
    let mut required = vk::FormatFeatureFlags::SAMPLED_IMAGE;
    if write_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        required |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
    }
    if write_usage.contains(vk::ImageUsageFlags::STORAGE) {
        required |= vk::FormatFeatureFlags::STORAGE_IMAGE;
    }
    required
}

/// Scale one frame extent by a manifest [`Scale`] — [`Scale::scale_dim`]
/// applied to both dimensions.
fn scale_extent(extent: vk::Extent2D, scale: Scale) -> vk::Extent2D {
    vk::Extent2D {
        width: scale.scale_dim(extent.width),
        height: scale.scale_dim(extent.height),
    }
}

/// The extent of mip level `level` of an image whose level 0 is `base` —
/// Vulkan's own rule (`max(1, floor(dim >> level))`, per dimension), not
/// [`Scale::scale_dim`]'s round-up. The two disagree on every odd
/// dimension, and only this one matches the subresource the device actually
/// allocated: a level's framebuffer, viewport and dispatch grid sized any
/// other way either render past the level (a validation error) or leave its
/// last row/column unwritten.
fn mip_extent(base: vk::Extent2D, level: u32) -> vk::Extent2D {
    vk::Extent2D {
        width: (base.width >> level).max(1),
        height: (base.height >> level).max(1),
    }
}

/// How many levels a full chain over `extent` has: `floor(log2(max(w, h))) +
/// 1`, the most `vkCreateImage` accepts (`VUID-VkImageCreateInfo-mipLevels-00958`).
fn max_mip_levels(extent: vk::Extent2D) -> u32 {
    u32::BITS - extent.width.max(extent.height).max(1).leading_zeros()
}

/// Whether `pass`'s own output is one of `history` — the pass that would
/// write it this frame, which is the specific case
/// [`PackExecutor::build_graphics_pipeline`]'s entry subpass dependency
/// needs broadening for (see that method's doc comment). A pass that only
/// *reads* `prev_<name>` doesn't write anything history-shaped itself, so
/// this is narrower than [`pass_touches_history`].
fn pass_writes_history(pass: &PassPlan, history: &[HistoryBuffer]) -> bool {
    pass.outputs
        .iter()
        .any(|resource| history.iter().any(|buffer| buffer.name == resource.0))
}

/// Whether any of `pass`'s inputs or outputs is one of `history`, even via
/// the *plain* (non-`prev_`) name — that name still means "whichever
/// physical image is 'current' right now," which is exactly what differs
/// between parities. This is the exact predicate that decides whether a
/// pass needs a second, other-parity descriptor set / framebuffer / compute
/// dispatch (`PackExecutor::build_pass`'s `pass_uses_history`) and how many
/// descriptor sets it will ever allocate from the pool
/// ([`pass_set_count`]) — a pass with no such binding or output resolves
/// identically regardless of parity, so paying for a second variant would
/// be pure waste. This is what keeps that cost scoped to packs that
/// actually declare history.
fn pass_touches_history(pass: &PassPlan, history: &[HistoryBuffer]) -> bool {
    pass_writes_history(pass, history)
        || pass.bindings.iter().any(|binding| {
            history
                .iter()
                .any(|buffer| buffer.name == binding.resource.0)
        })
}

/// How many descriptor sets [`PackExecutor::build_pass`] allocates for
/// `pass`: two when it touches history (one per parity), one otherwise.
/// Pool sizing in [`PackExecutor::build`] must count every set the pool
/// will ever hand out, cumulative over the pool's whole lifetime — a
/// `VkDescriptorPool`'s sizes are a one-time capacity, not a per-allocation
/// limit, so under-counting here would make a later `vkAllocateDescriptorSets`
/// fail with `ERROR_OUT_OF_POOL_MEMORY` instead of a validation-time error.
fn pass_set_count(pass: &PassPlan, history: &[HistoryBuffer]) -> u32 {
    if pass_touches_history(pass, history) {
        2
    } else {
        1
    }
}

/// The device-side handles execution needs. Deliberately a plain struct of
/// borrowed/copied handles rather than [`crate::VkRuntime`]: inside the layer
/// these come from the intercepted application's device, not our own.
pub struct ExecContext<'a> {
    pub device: &'a ash::Device,
    pub queue: vk::Queue,
    pub queue_family_index: u32,
    /// Shared across every executor/compositor on this device; an `Arc` so
    /// it can outlive this borrowed context (executors keep it for their own
    /// teardown, without needing a context passed back in later).
    pub allocator: Arc<Mutex<Allocator>>,
    /// Needed only to validate a pack-chosen [`IntermediateFormat`] against
    /// `vkGetPhysicalDeviceFormatProperties` before an image is ever created
    /// from it (see [`required_format_features`]) — everything else routes
    /// through `device`.
    pub instance: &'a ash::Instance,
    pub physical_device: vk::PhysicalDevice,
}

/// Where the pass writing `swapchain` lands. The caller owns the image; the
/// executor's last render pass leaves it in `final_layout`, visible to any
/// later stage (the exit dependency is deliberately broad).
pub struct OutputTarget {
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub final_layout: vk::ImageLayout,
}

#[derive(Debug, thiserror::Error)]
pub enum ExecError {
    #[error("{what} failed: {result}")]
    Vk {
        what: &'static str,
        result: vk::Result,
    },
    #[error("plan samples {0:?} but no such external input was supplied")]
    MissingExternalInput(String),
    #[error(
        "plan samples pack texture {0:?} but the loaded pack has no decoded texture data for it"
    )]
    MissingPackTexture(String),
    #[error("plan schedules pass {0:?} but no module of that name was supplied")]
    MissingModule(String),
    #[error("pass {0:?} is planned as {1} but its supplied modules are shaped for the other kind")]
    ModuleKindMismatch(String, &'static str),
    #[error(transparent)]
    Allocation(#[from] gpu_allocator::AllocationError),
    #[error("entry point name {0:?} has an interior NUL byte")]
    BadEntryPointName(String),
    #[error("pass {0:?} binds the camera but no camera buffer was created")]
    CameraMissing(String),
    #[error("camera buffer allocation is not host-mapped")]
    CameraNotMapped,
    #[error(
        "resource {resource:?} wants format {format:?}, but this device's optimal-tiling \
         features for it are {available:?} — missing {missing:?}"
    )]
    UnsupportedIntermediateFormat {
        resource: String,
        format: vk::Format,
        available: vk::FormatFeatureFlags,
        missing: vk::FormatFeatureFlags,
    },
    #[error("pack texture {0:?} staging buffer allocation is not host-mapped")]
    PackTextureStagingNotMapped(String),
    #[error(
        "resource {resource:?} declares {levels} mip levels, but at this frame size its level 0 \
         is {extent:?}, which has only {max} (a {levels}-level chain needs a level 0 at least \
         {needed} texels on its longer side)"
    )]
    MipChainTooDeep {
        resource: String,
        levels: u32,
        extent: vk::Extent2D,
        max: u32,
        needed: u32,
    },
}

pub(crate) fn vk_err(what: &'static str) -> impl FnOnce(vk::Result) -> ExecError {
    move |result| ExecError::Vk { what, result }
}

/// The contract camera uniform block, one buffer shared by every pass that
/// binds it (host-visible, persistently mapped by gpu-allocator). Rewritten
/// from the host via [`PackExecutor::update_camera`] when nothing is in
/// flight, or inside a command buffer via
/// [`PackExecutor::record_camera_update`] when frames overlap.
struct CameraBuffer {
    buffer: vk::Buffer,
    allocation: Allocation,
    /// The shader stages of every pass that reads it, as pipeline stages.
    readers: vk::PipelineStageFlags,
}

/// One executor-owned image (an intermediate pass resource).
struct Intermediate {
    name: String,
    image: vk::Image,
    allocation: Allocation,
    /// A view of level 0 alone: what every ordinary read and write uses, and
    /// what a chain's base name (`bloom`, never `bloom_mip0`) resolves to.
    view: vk::ImageView,
    /// For a mip chain, `mip_views[k - 1]` is a view of level `k` alone —
    /// the attachment or storage image of the pass writing it, and the
    /// sampled view of a `<name>_mip<k>` read. Empty for an ordinary
    /// single-level image.
    mip_views: Vec<vk::ImageView>,
    /// For a mip chain, one view over every level — what a `<name>_mips`
    /// read samples, picking its level in the shader. Null otherwise.
    chain_view: vk::ImageView,
    mip_levels: u32,
    /// The real device extent and format this image was created at — the
    /// resolved product of the resource's declared `scale`/`format` and the
    /// executor's own frame extent, kept alongside the handles so
    /// [`PackExecutor::intermediate_image_info`] can hand it back without
    /// re-deriving it from the plan (which wouldn't prove anything: the
    /// plan's enums are exactly what a test needs to prove actually reached
    /// image creation, not re-read from).
    extent: vk::Extent2D,
    format: vk::Format,
}

/// Two physical images backing one manifest-declared history resource
/// (`IntermediateDecl::history`). Exactly one of the pair is ever this
/// frame's write target ("current"); the other holds last frame's write and
/// is what any `prev_<name>` binding samples ("previous"). Which is which
/// alternates every call to [`PackExecutor::record`] — see
/// [`PackExecutor::history_current`] — never mid-`record()`, so one replay
/// of the schedule always sees one consistent pairing.
///
/// # Why two images, not one
///
/// A history resource is read and written in the *same frame's* schedule
/// only when a later pass samples `resource` (this frame's value, already
/// covered by the ordinary [`Intermediate`] machinery once it's written);
/// `prev_<resource>` specifically means *last* frame's value, which by
/// definition can't live in the same physical image this frame is about to
/// overwrite — the whole point is that it survives the overwrite. Ping-pong
/// is the standard, minimal way to make "last frame's value" and "this
/// frame's value" both simultaneously resident and distinctly addressable.
///
/// # First frame
///
/// Both images are cleared to `(0, 0, 0, 0)` once, at creation
/// (`PackExecutor::clear_history_pair`), *before* either has ever been
/// written by a pass. Zero is a defined, reproducible value chosen because
/// it doubles as a sentinel a pack can test for: a pack that always writes
/// alpha = 1 on every real update can treat `prev_<name>.a == 0` as "no
/// history yet" and skip blending on frame one, rather than fading in from
/// black. This is a convention the engine makes possible, not one it
/// enforces — a pack storing meaningful data at alpha = 0 needs its own
/// sentinel channel.
struct HistoryBuffer {
    name: String,
    buffers: [Intermediate; 2],
}

/// One executor-owned image the pack ships itself: unlike an [`Intermediate`],
/// nothing ever writes it — it's uploaded once, at build time, from the
/// loaded pack's own decoded pixel data, and only ever sampled afterwards.
struct PackTextureImage {
    name: String,
    image: vk::Image,
    allocation: Allocation,
    view: vk::ImageView,
}

/// The Vulkan format a decoded texture's bytes should be interpreted as:
/// `SRGB` tells the sampler to linearize on read (the hardware EOTF), while
/// `UNORM` samples the bytes as already-linear values. The stored bytes are
/// identical either way — this tag is the entire mechanism, no shader-side
/// conversion needed.
fn texture_format(color_space: ColorSpace) -> vk::Format {
    match color_space {
        ColorSpace::Srgb => vk::Format::R8G8B8A8_SRGB,
        ColorSpace::Linear => vk::Format::R8G8B8A8_UNORM,
    }
}

/// A compute pass's dispatch parameters: how many groups cover the frame,
/// and the written image [`PackExecutor::record`] must barrier between
/// `GENERAL` (dispatch) and `SHADER_READ_ONLY_OPTIMAL` (consumers).
struct ComputeDispatch {
    group_counts: [u32; 3],
    output_image: vk::Image,
    /// The one mip level of `output_image` the dispatch writes — 0 except
    /// for a pass writing a deeper level of a chain. Both barriers name
    /// exactly this level: the other levels are other passes' outputs, in
    /// `SHADER_READ_ONLY_OPTIMAL` (or not yet written), and transitioning
    /// them from `UNDEFINED` here would discard what those passes wrote.
    output_level: u32,
}

/// A profiler's hook into [`PackExecutor::record_timed`] (and
/// [`crate::PackCompositor::record_over_timed`]): called around each pass,
/// outside any render pass instance, on the command buffer being recorded.
/// The layer's `FERRIDIAN_GPU_TIMING` writes a timestamp query at each.
pub trait PassTimer {
    fn pass_begin(&mut self, command_buffer: vk::CommandBuffer, name: &str);
    fn pass_end(&mut self, command_buffer: vk::CommandBuffer);
}

/// Per-pass device objects, in the order [`PackExecutor::record`] replays.
/// `render_pass`/`framebuffer` stay null for compute passes; `compute` is
/// `None` for graphics passes.
struct PassResources {
    /// The manifest's pass name, for [`PassTimer`].
    name: String,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    /// Exactly one `VkShaderModule` per stage the pass actually has: graphics
    /// fills `vertex_module`/`fragment_module` and leaves `compute_module`
    /// null, compute is the reverse. Never one module shared across stages —
    /// that's the shape GPU-assisted validation can't instrument.
    vertex_module: vk::ShaderModule,
    fragment_module: vk::ShaderModule,
    compute_module: vk::ShaderModule,
    pipeline: vk::Pipeline,
    /// Freed with the pool. The "even-parity" descriptor set — used every
    /// frame when this pass touches no history resource, or when
    /// [`PackExecutor::history_current`] is 0.
    descriptor_set: vk::DescriptorSet,
    /// A second descriptor set for the *other* parity, only allocated when
    /// this pass actually needs one — i.e. it has a binding whose resolved
    /// view differs by parity (a `prev_<name>` read, or an ordinary read of
    /// a resource that is itself a history output) or its compute output is
    /// a history resource. `None` means `descriptor_set` is correct for
    /// both parities, which is true for every pass a pack that declares no
    /// history ever has — the whole point of scoping this cost to history
    /// resources rather than paying it everywhere.
    descriptor_set_odd: Option<vk::DescriptorSet>,
    /// One clear per color attachment (empty for compute passes) — the
    /// render pass begin must supply exactly as many as it declared.
    clear_values: Vec<vk::ClearValue>,
    compute: Option<ComputeDispatch>,
    /// The other-parity dispatch, mirroring `descriptor_set_odd`: `Some`
    /// only when this compute pass's own output is a history resource (so
    /// `output_image` differs by parity), `None` otherwise (including for
    /// every graphics pass, which never populates `compute` either).
    compute_odd: Option<ComputeDispatch>,
    /// This pass's own extent (the frame's extent scaled by its declared
    /// [`Scale`]) — the framebuffer and viewport were sized to this, so
    /// [`PackExecutor::record`] must begin its render pass with exactly this
    /// render area, not the frame's own (possibly larger) extent.
    extent: vk::Extent2D,
    /// The pass's push-constant block, when it has one: the stage flags its
    /// `vk::PushConstantRange` was created with (must match exactly what
    /// `cmd_push_constants` is called with) and the bytes to push — the
    /// plan's pre-encoded manifest defaults, or a live override copied in by
    /// [`PackExecutor::refresh_push_constants`]. Recorded by value into each
    /// frame's command buffer, so changing them needs no GPU sync.
    push_constants: Option<(vk::ShaderStageFlags, Vec<u8>)>,
    /// The even-parity framebuffer (graphics only; null for compute).
    framebuffer: vk::Framebuffer,
    /// A second framebuffer for the other parity, only built when at least
    /// one of this pass's own outputs is a history resource (its attachment
    /// view then differs by parity) — mirrors `descriptor_set_odd`.
    framebuffer_odd: Option<vk::Framebuffer>,
}

/// A plan instantiated on a device, reusable across frames until destroyed.
pub struct PackExecutor {
    extent: vk::Extent2D,
    /// Cloned from the [`ExecContext`] that built this executor, so
    /// [`PackExecutor::destroy`] can free every allocation without needing a
    /// context passed back in.
    allocator: Arc<Mutex<Allocator>>,
    sampler_nearest: vk::Sampler,
    sampler_linear: vk::Sampler,
    /// The two samplers a whole-chain (`<name>_mips`) binding uses: the
    /// same filters, plus a matching mipmap mode and no LOD clamp. The
    /// ordinary samplers keep `max_lod = 0`, which clamps every lookup to a
    /// view's base level — harmless for single-level views, but it would
    /// silently turn a chain read's `SampleLevel(uv, k)` into a read of
    /// level 0.
    sampler_chain_nearest: vk::Sampler,
    sampler_chain_linear: vk::Sampler,
    camera: Option<CameraBuffer>,
    intermediates: Vec<Intermediate>,
    /// One entry per manifest-declared history resource (`IntermediateDecl
    /// { history: true, .. }`). Disjoint from `intermediates` — a history
    /// resource is never also an ordinary single-image intermediate.
    history: Vec<HistoryBuffer>,
    /// Which physical buffer of *every* history resource is "current" this
    /// replay of the schedule: `buffers[history_current]` is the write
    /// target (an attachment or storage image), `buffers[1 -
    /// history_current]` is what any `prev_<name>` binding samples. One
    /// index shared by every history resource, not one per resource,
    /// because they all advance in lockstep with the same notion of "a
    /// frame" — one call to [`PackExecutor::record`]. Flipped at the very
    /// end of `record()`, unconditionally (a no-op when `history` is
    /// empty) — see that method's doc comment for why flipping there,
    /// rather than gated on a fence wait, is still correct.
    history_current: usize,
    pack_texture_images: Vec<PackTextureImage>,
    descriptor_pool: vk::DescriptorPool,
    passes: Vec<PassResources>,
    command_pool: vk::CommandPool,
    fence: vk::Fence,
}

impl PackExecutor {
    /// Instantiate `plan` on the device. `modules` are the loaded pack's
    /// SPIR-V words per pass; `external_inputs` must contain a view per
    /// resource in `plan.external_inputs`, already in
    /// `SHADER_READ_ONLY_OPTIMAL` and visible to fragment sampling;
    /// `pack_textures` must contain the decoded pixel data
    /// ([`ferridian_engine::pack::LoadedPack::textures`]) for every resource
    /// in `plan.pack_textures` — the executor creates the GPU image and
    /// uploads it itself (it owns that image's whole lifetime, unlike an
    /// external input); `camera` is the initial value of the contract camera
    /// block (updated later via [`PackExecutor::update_camera`]) — ignored
    /// if no pass binds it.
    #[expect(
        clippy::too_many_arguments,
        reason = "one parameter per distinct kind of thing the plan needs; a builder would just \
                  move the same count into method calls"
    )]
    pub fn new(
        ctx: &ExecContext<'_>,
        plan: &ExecutionPlan,
        modules: &BTreeMap<String, PassModules>,
        extent: vk::Extent2D,
        external_inputs: &BTreeMap<String, vk::ImageView>,
        pack_textures: &BTreeMap<String, DecodedTexture>,
        camera: &CameraUniforms,
        output: &OutputTarget,
    ) -> Result<PackExecutor, ExecError> {
        let mut executor = PackExecutor {
            extent,
            allocator: ctx.allocator.clone(),
            sampler_nearest: vk::Sampler::null(),
            sampler_linear: vk::Sampler::null(),
            sampler_chain_nearest: vk::Sampler::null(),
            sampler_chain_linear: vk::Sampler::null(),
            camera: None,
            intermediates: Vec::new(),
            history: Vec::new(),
            history_current: 0,
            pack_texture_images: Vec::new(),
            descriptor_pool: vk::DescriptorPool::null(),
            passes: Vec::new(),
            command_pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
        };
        match executor.build(
            ctx,
            plan,
            modules,
            external_inputs,
            pack_textures,
            camera,
            output,
        ) {
            Ok(()) => Ok(executor),
            Err(error) => {
                // SAFETY: nothing has been submitted yet, so no in-flight
                // work references the partially built objects.
                unsafe { executor.destroy(ctx.device) };
                Err(error)
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "private continuation of new(), not an API"
    )]
    fn build(
        &mut self,
        ctx: &ExecContext<'_>,
        plan: &ExecutionPlan,
        modules: &BTreeMap<String, PassModules>,
        external_inputs: &BTreeMap<String, vk::ImageView>,
        pack_textures: &BTreeMap<String, DecodedTexture>,
        camera: &CameraUniforms,
        output: &OutputTarget,
    ) -> Result<(), ExecError> {
        let device = ctx.device;

        // One sampler per manifest filter mode, shared by every binding that
        // asks for it. NEAREST is the default (same-extent reads at texel
        // centers are filter-invariant, and depth-format taps are legal to
        // sample NEAREST everywhere, while linear filtering of depth is an
        // optional format feature); LINEAR is opt-in per binding via the
        // pass's `filters` table.
        let sampler_info = |filter: vk::Filter| {
            vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        };
        // SAFETY: create infos below only borrow locals that outlive the
        // call they are passed to; every created handle is stored in `self`,
        // whose destroy() pairs each with the matching destroy call.
        self.sampler_nearest =
            unsafe { device.create_sampler(&sampler_info(vk::Filter::NEAREST), None) }
                .map_err(vk_err("create nearest sampler"))?;
        // SAFETY: as above.
        self.sampler_linear =
            unsafe { device.create_sampler(&sampler_info(vk::Filter::LINEAR), None) }
                .map_err(vk_err("create linear sampler"))?;
        // A chain read picks its own level, so its sampler must not clamp
        // the LOD to 0 (see `sampler_chain_nearest`'s doc comment). The
        // mipmap mode follows the filter: a nearest read of a fractional
        // LOD snaps to one level, a linear one blends the two around it.
        let chain_sampler_info = |filter: vk::Filter, mipmap_mode: vk::SamplerMipmapMode| {
            sampler_info(filter)
                .mipmap_mode(mipmap_mode)
                .min_lod(0.0)
                .max_lod(vk::LOD_CLAMP_NONE)
        };
        // SAFETY: as above.
        self.sampler_chain_nearest = unsafe {
            device.create_sampler(
                &chain_sampler_info(vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST),
                None,
            )
        }
        .map_err(vk_err("create nearest chain sampler"))?;
        // SAFETY: as above.
        self.sampler_chain_linear = unsafe {
            device.create_sampler(
                &chain_sampler_info(vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR),
                None,
            )
        }
        .map_err(vk_err("create linear chain sampler"))?;

        // Command pool + fence are created early (rather than at the very
        // end, as originally) because uploading a pack's own texture assets
        // below needs a one-time submission of its own, before any pass
        // object exists — `execute()` resets this same pool before its own
        // first use, so reusing it here costs nothing.
        let pool_info =
            vk::CommandPoolCreateInfo::default().queue_family_index(ctx.queue_family_index);
        // SAFETY: see the block comment on sampler creation.
        self.command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(vk_err("create command pool"))?;
        // SAFETY: see the block comment on sampler creation.
        self.fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(vk_err("create fence"))?;

        // How an intermediate is written decides its usage: compute outputs
        // are storage images, graphics outputs are color attachments. The
        // graph guarantees one writer per *resource name*, but a mip chain
        // is several names sharing one image — each level its own writer,
        // which may be a mix of graphics and compute passes — so the usage
        // is the union over every pass that writes any level of it (the
        // plan names every level writer's output by the chain's base name).
        let mut write_usages: BTreeMap<&str, vk::ImageUsageFlags> = BTreeMap::new();
        for pass in &plan.passes {
            let usage = match pass.stage {
                StagePlan::Compute { .. } => vk::ImageUsageFlags::STORAGE,
                StagePlan::Graphics { .. } => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            };
            for output in &pass.outputs {
                *write_usages.entry(output.0.as_str()).or_default() |= usage;
            }
        }
        for resource in &plan.intermediates {
            let write_usage = write_usages
                .get(resource.resource.0.as_str())
                .copied()
                .unwrap_or(vk::ImageUsageFlags::COLOR_ATTACHMENT);
            let format = vk_format(resource.format);
            // Checked against the real device rather than assumed — see
            // `required_format_features`'s doc comment for why this can't
            // just trust the manifest.
            let required = required_format_features(write_usage);
            // SAFETY: `ctx.instance`/`ctx.physical_device` are valid for the
            // whole call (guaranteed by `ExecContext`'s caller).
            let available = unsafe {
                ctx.instance
                    .get_physical_device_format_properties(ctx.physical_device, format)
            }
            .optimal_tiling_features;
            if !available.contains(required) {
                return Err(ExecError::UnsupportedIntermediateFormat {
                    resource: resource.resource.0.clone(),
                    format,
                    available,
                    missing: required & !available,
                });
            }
            let extent = scale_extent(self.extent, resource.scale);
            // A chain deeper than its level 0 allows is invalid image
            // creation, and the level-0 extent depends on the frame — so
            // this is the first point the declaration can be checked at.
            let max = max_mip_levels(extent);
            if resource.mip_levels > max {
                return Err(ExecError::MipChainTooDeep {
                    resource: resource.resource.0.clone(),
                    levels: resource.mip_levels,
                    extent,
                    max,
                    needed: 1 << (resource.mip_levels - 1),
                });
            }
            if resource.history {
                // Two physical images instead of one — see `HistoryBuffer`'s
                // doc comment for why, and `clear_history_pair` for how each
                // starts life at a defined value instead of `UNDEFINED`
                // garbage (which needs `TRANSFER_DST`, on top of the usual
                // attachment/storage usage — see that method's doc comment).
                let history_usage = write_usage | vk::ImageUsageFlags::TRANSFER_DST;
                let buffers = [
                    self.create_backing_image(
                        device,
                        format,
                        history_usage,
                        extent,
                        1,
                        &resource.resource.0,
                        &format!("ferridian history {}#0", resource.resource.0),
                    )?,
                    self.create_backing_image(
                        device,
                        format,
                        history_usage,
                        extent,
                        1,
                        &resource.resource.0,
                        &format!("ferridian history {}#1", resource.resource.0),
                    )?,
                ];
                self.clear_history_pair(ctx, &buffers)?;
                self.history.push(HistoryBuffer {
                    name: resource.resource.0.clone(),
                    buffers,
                });
            } else {
                let intermediate = self.create_backing_image(
                    device,
                    format,
                    write_usage,
                    extent,
                    resource.mip_levels,
                    &resource.resource.0,
                    &format!("ferridian intermediate {}", resource.resource.0),
                )?;
                self.intermediates.push(intermediate);
            }
        }

        // The pack's own texture assets: created once here and uploaded
        // immediately (a one-time staging-buffer submission per texture),
        // never written again — unlike an `Intermediate`, no pass ever
        // targets one of these as an output (the planner rejects that,
        // `WireError::WritesPackTexture`).
        for resource in &plan.pack_textures {
            let decoded = pack_textures
                .get(resource.0.as_str())
                .ok_or_else(|| ExecError::MissingPackTexture(resource.0.clone()))?;
            self.upload_pack_texture(ctx, resource.0.clone(), decoded)?;
        }

        // Resource name -> sampled view, for descriptor writes. Owns its
        // keys so it doesn't hold a borrow of `self.intermediates`.
        let mut views: BTreeMap<String, vk::ImageView> = self
            .intermediates
            .iter()
            .map(|i| (i.name.clone(), i.view))
            .collect();
        for (name, &view) in external_inputs {
            views.insert(name.clone(), view);
        }
        for texture in &self.pack_texture_images {
            views.insert(texture.name.clone(), texture.view);
        }
        // Resource name -> image, for compute passes' dispatch barriers.
        let images: BTreeMap<String, vk::Image> = self
            .intermediates
            .iter()
            .map(|i| (i.name.clone(), i.image))
            .collect();

        // One camera buffer serves every pass that binds the block. Counted
        // per descriptor *set* the pool must back (see `pass_set_count`),
        // not per pass, since a history-touching pass with a camera binding
        // allocates two sets and writes the camera descriptor into both.
        let camera_bindings: u32 = plan
            .passes
            .iter()
            .filter(|pass| pass.camera_binding.is_some())
            .map(|pass| pass_set_count(pass, &self.history))
            .sum();
        if camera_bindings > 0 {
            let buffer_info = vk::BufferCreateInfo::default()
                .size(CameraUniforms::STD140_SIZE as u64)
                // TRANSFER_DST: `record_camera_update` writes it in-stream.
                .usage(vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST);
            let readers = plan
                .passes
                .iter()
                .filter(|pass| pass.camera_binding.is_some())
                .fold(vk::PipelineStageFlags::empty(), |stages, pass| {
                    stages
                        | match pass.stage {
                            // The binding is declared for both (see the
                            // descriptor set layouts below).
                            StagePlan::Graphics { .. } => {
                                vk::PipelineStageFlags::VERTEX_SHADER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                            }
                            StagePlan::Compute { .. } => vk::PipelineStageFlags::COMPUTE_SHADER,
                        }
                });
            // Slot-first like the intermediates: destroy() reaches whatever
            // was created if a later step fails.
            self.camera = Some(CameraBuffer {
                buffer: vk::Buffer::null(),
                allocation: Allocation::default(),
                readers,
            });
            let Some(slot) = self.camera.as_mut() else {
                unreachable!("assigned above");
            };
            // SAFETY: see the block comment on sampler creation.
            unsafe {
                slot.buffer = device
                    .create_buffer(&buffer_info, None)
                    .map_err(vk_err("create camera buffer"))?;
                let requirements = device.get_buffer_memory_requirements(slot.buffer);
                // CpuToGpu: rewritten from the CPU each camera update, read as
                // a 32-byte uniform block — device-local placement buys
                // nothing at this size, and gpu-allocator persistently maps
                // host-visible allocations for us.
                slot.allocation = self
                    .allocator
                    .lock()
                    .expect("allocator poisoned")
                    .allocate(&AllocationCreateDesc {
                        name: "ferridian camera uniform buffer",
                        requirements,
                        location: MemoryLocation::CpuToGpu,
                        linear: true,
                        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                    })?;
                device
                    .bind_buffer_memory(
                        slot.buffer,
                        slot.allocation.memory(),
                        slot.allocation.offset(),
                    )
                    .map_err(vk_err("bind camera memory"))?;
                // Nothing is submitted yet, so the initial write is safe.
                self.update_camera(camera)?;
            }
        }

        // Same doubling as `camera_bindings` above: a history-touching pass
        // writes its whole binding set into two descriptor sets, not one.
        let total_bindings: u32 = plan
            .passes
            .iter()
            .map(|pass| pass.bindings.len() as u32 * pass_set_count(pass, &self.history))
            .sum();
        let mut pool_sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(total_bindings.max(1)),
        ];
        if camera_bindings > 0 {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(camera_bindings),
            );
        }
        // One storage-image descriptor per compute pass's output set — again
        // doubled for a history-touching pass (two sets, two writes).
        let storage_bindings: u32 = plan
            .passes
            .iter()
            .filter(|pass| pass.output_binding.is_some())
            .map(|pass| pass_set_count(pass, &self.history))
            .sum();
        if storage_bindings > 0 {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(storage_bindings),
            );
        }
        // Total sets the pool will ever hand out: one per pass, two for a
        // history-touching one (`pass_set_count`).
        let max_sets: u32 = plan
            .passes
            .iter()
            .map(|pass| pass_set_count(pass, &self.history))
            .sum::<u32>()
            .max(1);
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(&pool_sizes);
        // SAFETY: see the block comment on sampler creation.
        self.descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(vk_err("create descriptor pool"))?;

        for pass in &plan.passes {
            let resources = self.build_pass(ctx, pass, modules, &views, &images, output)?;
            self.passes.push(resources);
        }

        Ok(())
    }

    /// Create one backing image (create, allocate, bind, view) — shared by
    /// an ordinary [`Intermediate`] and each half of a [`HistoryBuffer`]
    /// pair, since both are "one 2D image the executor owns and something
    /// samples." Self-contained failure handling: unlike the
    /// push-null-then-fill dance elsewhere in `build()` (needed because that
    /// code fills a slot that's already reachable from `self`), this method
    /// returns nothing to `self` on success or failure — a failure past
    /// image creation destroys the image itself before returning, so the
    /// caller never needs to pre-register a placeholder for `destroy()` to
    /// reach. With `mip_levels > 1` it also makes one view per level and
    /// one over the whole chain (see [`Intermediate::mip_views`]), and a
    /// failure partway through those destroys the views already made.
    #[expect(
        clippy::too_many_arguments,
        reason = "private helper; each parameter is one independent property of the image"
    )]
    fn create_backing_image(
        &self,
        device: &ash::Device,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        extent: vk::Extent2D,
        mip_levels: u32,
        name: &str,
        debug_name: &str,
    ) -> Result<Intermediate, ExecError> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent.into())
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage | vk::ImageUsageFlags::SAMPLED)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the create info only borrows locals that outlive this
        // call; on any failure past image creation the image is destroyed
        // before the error propagates, so nothing here can leak.
        unsafe {
            let image = device
                .create_image(&image_info, None)
                .map_err(vk_err("create intermediate image"))?;
            // Views are collected as they're made so a failure partway
            // through a chain's views still destroys the ones before it.
            let mut made_views: Vec<vk::ImageView> = Vec::new();
            let mut build = || -> Result<Allocation, ExecError> {
                let requirements = device.get_image_memory_requirements(image);
                let allocation = self
                    .allocator
                    .lock()
                    .expect("allocator poisoned")
                    .allocate(&AllocationCreateDesc {
                        name: debug_name,
                        requirements,
                        location: MemoryLocation::GpuOnly,
                        linear: false,
                        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                    })?;
                let bound = device
                    .bind_image_memory(image, allocation.memory(), allocation.offset())
                    .map_err(vk_err("bind intermediate memory"));
                if let Err(error) = bound {
                    let _ = self
                        .allocator
                        .lock()
                        .expect("allocator poisoned")
                        .free(allocation);
                    return Err(error);
                }
                // One single-level view per level (level 0 first), then, for
                // a chain, one view over all of them.
                let ranges = (0..mip_levels)
                    .map(|level| (level, 1))
                    .chain((mip_levels > 1).then_some((0, mip_levels)));
                for (base_mip_level, level_count) in ranges {
                    let view_info = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .base_mip_level(base_mip_level)
                                .level_count(level_count)
                                .layer_count(1),
                        );
                    match device.create_image_view(&view_info, None) {
                        Ok(view) => made_views.push(view),
                        Err(result) => {
                            let _ = self
                                .allocator
                                .lock()
                                .expect("allocator poisoned")
                                .free(allocation);
                            return Err(vk_err("create intermediate view")(result));
                        }
                    }
                }
                Ok(allocation)
            };
            match build() {
                Ok(allocation) => {
                    let chain_view = if mip_levels > 1 {
                        made_views.pop().unwrap_or_default()
                    } else {
                        vk::ImageView::null()
                    };
                    let mut levels = made_views.into_iter();
                    let view = levels.next().unwrap_or_default();
                    Ok(Intermediate {
                        name: name.to_owned(),
                        image,
                        allocation,
                        view,
                        mip_views: levels.collect(),
                        chain_view,
                        mip_levels,
                        extent,
                        format,
                    })
                }
                Err(error) => {
                    for view in made_views {
                        device.destroy_image_view(view, None);
                    }
                    device.destroy_image(image, None);
                    Err(error)
                }
            }
        }
    }

    /// One-time submission that clears both of a history resource's images
    /// to `(0, 0, 0, 0)` and leaves them in `SHADER_READ_ONLY_OPTIMAL` —
    /// see [`HistoryBuffer`]'s doc comment for why a defined first-frame
    /// value matters and why zero specifically. Mirrors
    /// [`PackExecutor::upload_pack_texture`]'s one-time-submit shape (reset
    /// pool, record, submit, fence-wait, reset fence) and is safe to call
    /// once per history resource during `build()`: each call fully drains
    /// its own submission before returning, so reusing `command_pool`/
    /// `fence` repeatedly never races a previous call's work.
    ///
    /// Both images need `TRANSFER_DST` usage for the clear command, on top
    /// of whichever usage their role (attachment or storage) already needs
    /// — added only here, not in the ordinary-intermediate path, since nothing
    /// else in this executor ever transfers into a non-history intermediate.
    /// Every format this executor validates already guarantees
    /// `SAMPLED_IMAGE` format-feature support (`required_format_features`),
    /// and the Vulkan spec guarantees `TRANSFER_SRC`/`TRANSFER_DST` format
    /// features wherever `SAMPLED_IMAGE` is supported, so this never needs
    /// its own device query.
    fn clear_history_pair(
        &mut self,
        ctx: &ExecContext<'_>,
        buffers: &[Intermediate; 2],
    ) -> Result<(), ExecError> {
        let device = ctx.device;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        // SAFETY: one linear create-clear-submit-wait sequence against a
        // live device, mirroring `upload_pack_texture`'s own pattern; every
        // create info borrows only locals that outlive the call it's passed
        // to, and the command buffer is implicitly freed by the pool reset
        // on the executor's next one-time submission.
        unsafe {
            device
                .reset_command_pool(self.command_pool, vk::CommandPoolResetFlags::empty())
                .map_err(vk_err("reset command pool for history clear"))?;
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = device
                .allocate_command_buffers(&alloc_info)
                .map_err(vk_err("allocate history clear command buffer"))?[0];
            device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(vk_err("begin history clear command buffer"))?;
            for buffer in buffers {
                let to_transfer = vk::ImageMemoryBarrier::default()
                    .image(buffer.image)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .subresource_range(range);
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_transfer],
                );
                device.cmd_clear_color_image(
                    command_buffer,
                    buffer.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: [0.0; 4] },
                    &[range],
                );
                let to_sampled = vk::ImageMemoryBarrier::default()
                    .image(buffer.image)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .subresource_range(range);
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_sampled],
                );
            }
            device
                .end_command_buffer(command_buffer)
                .map_err(vk_err("end history clear command buffer"))?;
            let command_buffers = [command_buffer];
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
            device
                .queue_submit(ctx.queue, &[submit], self.fence)
                .map_err(vk_err("submit history clear"))?;
            device
                .wait_for_fences(&[self.fence], true, fence_timeout_ns())
                .map_err(vk_err("wait for history clear"))?;
            device
                .reset_fences(&[self.fence])
                .map_err(vk_err("reset fence after history clear"))?;
        }
        Ok(())
    }

    /// Create one GPU image for a pack's own texture asset and upload its
    /// decoded pixels, leaving it in `SHADER_READ_ONLY_OPTIMAL`. Format is
    /// chosen from `decoded.color_space` (see [`texture_format`]) — the
    /// entire mechanism for sRGB-vs-linear sampling, no shader-side
    /// conversion needed. Memory comes from the shared `gpu-allocator`
    /// instance, the same as every other image this executor owns.
    fn upload_pack_texture(
        &mut self,
        ctx: &ExecContext<'_>,
        name: String,
        decoded: &DecodedTexture,
    ) -> Result<(), ExecError> {
        let device = ctx.device;
        let format = texture_format(decoded.color_space);
        // Slot pushed first with null handles, as with `Intermediate` above:
        // a mid-function failure still leaves everything destroy()-reachable.
        self.pack_texture_images.push(PackTextureImage {
            name,
            image: vk::Image::null(),
            allocation: Allocation::default(),
            view: vk::ImageView::null(),
        });
        let Some(slot) = self.pack_texture_images.last_mut() else {
            unreachable!("pushed above");
        };
        let extent = vk::Extent2D {
            width: decoded.width,
            height: decoded.height,
        };
        // SAFETY: create infos below only borrow locals that outlive the
        // call they are passed to; every created handle lands in `slot`,
        // reachable by destroy() the moment it's pushed above.
        unsafe {
            let image_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(extent.into())
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            slot.image = device
                .create_image(&image_info, None)
                .map_err(vk_err("create pack texture image"))?;
            let requirements = device.get_image_memory_requirements(slot.image);
            slot.allocation = self
                .allocator
                .lock()
                .expect("allocator poisoned")
                .allocate(&AllocationCreateDesc {
                    name: &format!("ferridian pack texture {}", slot.name),
                    requirements,
                    location: MemoryLocation::GpuOnly,
                    linear: false,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })?;
            device
                .bind_image_memory(
                    slot.image,
                    slot.allocation.memory(),
                    slot.allocation.offset(),
                )
                .map_err(vk_err("bind pack texture memory"))?;
            let view_info = vk::ImageViewCreateInfo::default()
                .image(slot.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                );
            slot.view = device
                .create_image_view(&view_info, None)
                .map_err(vk_err("create pack texture view"))?;
        }
        let image = slot.image;

        // Upload: a host-visible staging buffer, one immediate copy
        // submission on `self.command_pool`/`self.fence` (both already
        // created before any pack texture is processed), then the staging
        // buffer is freed — the decoded bytes never need to live past this
        // call.
        // SAFETY: one linear create-copy-submit-wait-destroy sequence
        // against a live device; every create info borrows locals that
        // outlive the call it's passed to, and the staging buffer/memory are
        // destroyed only after the fence wait proves the copy has completed.
        unsafe {
            let staging_info = vk::BufferCreateInfo::default()
                .size(decoded.pixels.len() as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC);
            let staging = device
                .create_buffer(&staging_info, None)
                .map_err(vk_err("create pack texture staging buffer"))?;
            let requirements = device.get_buffer_memory_requirements(staging);
            let staging_allocation = self
                .allocator
                .lock()
                .expect("allocator poisoned")
                .allocate(&AllocationCreateDesc {
                    name: &format!("ferridian pack texture staging {}", slot.name),
                    requirements,
                    location: MemoryLocation::CpuToGpu,
                    linear: true,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })?;
            device
                .bind_buffer_memory(
                    staging,
                    staging_allocation.memory(),
                    staging_allocation.offset(),
                )
                .map_err(vk_err("bind pack texture staging memory"))?;
            let ptr = staging_allocation
                .mapped_ptr()
                .ok_or_else(|| ExecError::PackTextureStagingNotMapped(slot.name.clone()))?;
            std::ptr::copy_nonoverlapping(
                decoded.pixels.as_ptr(),
                ptr.as_ptr().cast::<u8>(),
                decoded.pixels.len(),
            );

            device
                .reset_command_pool(self.command_pool, vk::CommandPoolResetFlags::empty())
                .map_err(vk_err("reset command pool for pack texture upload"))?;
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = device
                .allocate_command_buffers(&alloc_info)
                .map_err(vk_err("allocate pack texture upload command buffer"))?[0];
            device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(vk_err("begin pack texture upload command buffer"))?;

            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let to_transfer = vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(range);
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_transfer],
            );
            let copy = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(extent.into());
            device.cmd_copy_buffer_to_image(
                command_buffer,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            let to_sampled = vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(range);
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_sampled],
            );
            device
                .end_command_buffer(command_buffer)
                .map_err(vk_err("end pack texture upload command buffer"))?;

            let command_buffers = [command_buffer];
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
            device
                .queue_submit(ctx.queue, &[submit], self.fence)
                .map_err(vk_err("submit pack texture upload"))?;
            device
                .wait_for_fences(&[self.fence], true, fence_timeout_ns())
                .map_err(vk_err("wait for pack texture upload"))?;
            device
                .reset_fences(&[self.fence])
                .map_err(vk_err("reset fence after pack texture upload"))?;

            device.destroy_buffer(staging, None);
            let _ = self
                .allocator
                .lock()
                .expect("allocator poisoned")
                .free(staging_allocation);
        }
        Ok(())
    }

    /// Resolve a plain resource name to the view a binding or output should
    /// use for one parity of history state. `wants_previous` is
    /// `BindingPlan::history` for an input binding (a `prev_<name>` read)
    /// and always `false` for an output (an output never asks for
    /// "previous" — only a read can). A resource that isn't in
    /// `self.history` ignores `parity`/`wants_previous` entirely and falls
    /// through to the ordinary `views` map, so this is a safe drop-in
    /// replacement for every former `views.get(name)` call site in
    /// `build_pass`.
    fn history_or_view(
        &self,
        name: &str,
        wants_previous: bool,
        parity: usize,
        views: &BTreeMap<String, vk::ImageView>,
    ) -> Option<vk::ImageView> {
        match self.history.iter().find(|buffer| buffer.name == name) {
            Some(buffer) => {
                let index = if wants_previous { 1 - parity } else { parity };
                Some(buffer.buffers[index].view)
            }
            None => views.get(name).copied(),
        }
    }

    /// As [`PackExecutor::history_or_view`], for a compute pass's output
    /// image (never a `prev_` read — a pass never dispatches into its own
    /// history, only ever its own current-frame buffer).
    fn history_or_image(
        &self,
        name: &str,
        parity: usize,
        images: &BTreeMap<String, vk::Image>,
    ) -> Option<vk::Image> {
        match self.history.iter().find(|buffer| buffer.name == name) {
            Some(buffer) => Some(buffer.buffers[parity].image),
            None => images.get(name).copied(),
        }
    }

    /// The single-level view of level `level` of the executor-owned image
    /// `name` — `None` when there's no such image or no such level.
    /// Level 0 of any intermediate is its ordinary `view`; this only exists
    /// for the deeper levels, which no `views` map entry can name (they
    /// share their resource name with level 0).
    fn level_view(&self, name: &str, level: u32) -> Option<vk::ImageView> {
        let intermediate = self.intermediates.iter().find(|i| i.name == name)?;
        match level {
            0 => Some(intermediate.view),
            k => intermediate.mip_views.get(k as usize - 1).copied(),
        }
    }

    /// The view and sampler one input binding samples: an ordinary or
    /// history read goes through [`PackExecutor::history_or_view`] as it
    /// always has; a read of one deeper level gets that level's view; a
    /// whole-chain read gets the all-levels view and a sampler that doesn't
    /// clamp the LOD to its base level.
    fn sampled_view(
        &self,
        binding: &BindingPlan,
        parity: usize,
        views: &BTreeMap<String, vk::ImageView>,
    ) -> Option<(vk::ImageView, vk::Sampler)> {
        let resource = binding.resource.0.as_str();
        // This is where a differently-scaled input actually gets resampled,
        // not just filtered: a half-res bloom pass's output is a physically
        // smaller image than the full-res pass reading it back, so every
        // read here is a magnifying sample, not a same-extent texel-center
        // lookup. `Filter::Linear` is what turns that into a smooth upscale
        // instead of blocky nearest-neighbour magnification — load-bearing
        // for the resolution-scaling capability, not cosmetic.
        let level_sampler = match binding.filter {
            Filter::Nearest => self.sampler_nearest,
            Filter::Linear => self.sampler_linear,
        };
        match binding.mip {
            MipView::Level(0) => Some((
                self.history_or_view(resource, binding.history, parity, views)?,
                level_sampler,
            )),
            MipView::Level(level) => Some((self.level_view(resource, level)?, level_sampler)),
            MipView::Chain => {
                let intermediate = self.intermediates.iter().find(|i| i.name == resource)?;
                let sampler = match binding.filter {
                    Filter::Nearest => self.sampler_chain_nearest,
                    Filter::Linear => self.sampler_chain_linear,
                };
                (intermediate.chain_view != vk::ImageView::null())
                    .then_some((intermediate.chain_view, sampler))
            }
        }
    }

    /// Create one framebuffer over `views` — split out of
    /// [`PackExecutor::build_graphics_pipeline`] because a history-touching
    /// pass needs two (one per parity of its output), while the render pass
    /// and pipeline they share are parity-invariant (a `VkFramebuffer`, not
    /// a `VkRenderPass`, is what actually names concrete image views).
    fn create_framebuffer(
        &self,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        views: &[vk::ImageView],
        extent: vk::Extent2D,
    ) -> Result<vk::Framebuffer, ExecError> {
        let framebuffer_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(views)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        // SAFETY: the create info only borrows `views`, which outlives this
        // call; the returned handle is stored in `PassResources` and
        // destroyed by `PackExecutor::destroy`.
        unsafe { device.create_framebuffer(&framebuffer_info, None) }
            .map_err(vk_err("create framebuffer"))
    }

    fn build_pass(
        &mut self,
        ctx: &ExecContext<'_>,
        pass: &PassPlan,
        modules: &BTreeMap<String, PassModules>,
        views: &BTreeMap<String, vk::ImageView>,
        images: &BTreeMap<String, vk::Image>,
        output: &OutputTarget,
    ) -> Result<PassResources, ExecError> {
        let device = ctx.device;
        let writes_swapchain = pass.outputs.iter().any(|resource| resource.0 == SWAPCHAIN);
        // Every output this pass writes shares one extent — one framebuffer,
        // or one dispatch grid — sized by this pass's own declared scale.
        // Validated at manifest load: a swapchain writer's scale is always
        // `Full`, so this is exactly `self.extent` for that pass, matching
        // the real (caller-owned) swapchain image size.
        // A pass writing a deeper level of a chain renders at that level's
        // extent: `pass.scale` is the chain's (level 0's), and the level is
        // that halved `output_mip_level` times, Vulkan's way.
        let pass_extent = mip_extent(scale_extent(self.extent, pass.scale), pass.output_mip_level);
        // Whether this pass needs a second, other-parity variant of its
        // descriptor set / framebuffer / dispatch at all: true when any
        // input binding or output touches a resource in `self.history`,
        // even via the *plain* (non-`prev_`) name — that name still means
        // "whichever physical image is 'current' right now," which is
        // exactly what differs between parities. A pass with no such
        // binding or output resolves identically regardless of
        // `history_current`, so paying for a second variant would be pure
        // waste — this is what keeps that cost scoped to packs that
        // actually declare history (see `descriptor_set_odd`'s doc
        // comment).
        let pass_uses_history = pass_touches_history(pass, &self.history);
        // Narrower than `pass_uses_history`: true only when this pass's own
        // output is a history resource, i.e. it is the writer whose entry
        // barrier needs broadening below (see `build_graphics_pipeline`'s
        // `pass_writes_history` doc comment) — a pass that only *reads*
        // `prev_<name>` doesn't write anything history-shaped itself.
        let pass_writes_history = pass_writes_history(pass, &self.history);
        // One (view, format) per output — the color attachments of a
        // graphics pass, in the plan's location order. The planner keeps the
        // swapchain writer single-output, so mixed formats never happen; a
        // pass's non-swapchain outputs all share this pass's own declared
        // format (see `PassDecl::format`'s doc comment). Resolved once for
        // parity 0 always, and again for parity 1 only when
        // `pass_uses_history` — an ordinary pack that declares no history
        // never resolves a second time.
        let resolve_targets =
            |parity: usize| -> Result<Vec<(vk::ImageView, vk::Format)>, ExecError> {
                pass.outputs
                    .iter()
                    .map(|resource| {
                        if resource.0 == SWAPCHAIN {
                            return Ok((output.view, output.format));
                        }
                        let view = match pass.output_mip_level {
                            0 => self.history_or_view(resource.0.as_str(), false, parity, views),
                            level => self.level_view(resource.0.as_str(), level),
                        };
                        view
                            // Unreachable for a plan from `plan_execution` (every
                            // intermediate or history pair was just created),
                            // kept as an error because this is runtime code.
                            .ok_or_else(|| ExecError::MissingExternalInput(resource.0.clone()))
                            .map(|view| (view, vk_format(pass.format)))
                    })
                    .collect()
            };
        let targets = resolve_targets(0)?;
        let targets_odd = pass_uses_history.then(|| resolve_targets(1)).transpose()?;
        let shader_stages = match pass.stage {
            StagePlan::Graphics { .. } => vk::ShaderStageFlags::FRAGMENT,
            StagePlan::Compute { .. } => vk::ShaderStageFlags::COMPUTE,
        };

        let mut resources = PassResources {
            name: pass.name.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            render_pass: vk::RenderPass::null(),
            framebuffer: vk::Framebuffer::null(),
            vertex_module: vk::ShaderModule::null(),
            fragment_module: vk::ShaderModule::null(),
            compute_module: vk::ShaderModule::null(),
            pipeline: vk::Pipeline::null(),
            descriptor_set: vk::DescriptorSet::null(),
            descriptor_set_odd: None,
            clear_values: Vec::new(),
            compute: None,
            compute_odd: None,
            extent: pass_extent,
            push_constants: None,
            framebuffer_odd: None,
        };
        // On failure, hand the partial resources to `self` so destroy()
        // reaches them; a closure-based try block keeps that in one place.
        let result = (|| {
            let mut layout_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = pass
                .bindings
                .iter()
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding.binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(shader_stages)
                })
                .collect();
            if let Some(slot) = pass.camera_binding {
                let camera_stages = match pass.stage {
                    // Fragment-only today, but vertex access is free to
                    // declare and packs will want it.
                    StagePlan::Graphics { .. } => {
                        vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX
                    }
                    StagePlan::Compute { .. } => vk::ShaderStageFlags::COMPUTE,
                };
                layout_bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(slot)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(camera_stages),
                );
            }
            if let Some(slot) = pass.output_binding {
                layout_bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(slot)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                );
            }
            let set_layout_info =
                vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
            // SAFETY: one linear sequence of creates against a live device;
            // create infos only borrow locals that outlive each call, and
            // every handle lands in `resources`, destroyed by destroy().
            unsafe {
                resources.set_layout = device
                    .create_descriptor_set_layout(&set_layout_info, None)
                    .map_err(vk_err("create descriptor set layout"))?;

                // Same stage set the camera's descriptor binding uses above:
                // fragment (+ vertex, free to declare) for graphics, compute
                // for compute. `cmd_push_constants` below must name exactly
                // these flags — Vulkan requires the push call's stage mask to
                // match a range the active pipeline layout declares.
                let push_constant_stages = match pass.stage {
                    StagePlan::Graphics { .. } => {
                        vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX
                    }
                    StagePlan::Compute { .. } => vk::ShaderStageFlags::COMPUTE,
                };
                let push_constant_ranges: Vec<vk::PushConstantRange> = pass
                    .push_constants
                    .iter()
                    .map(|plan| {
                        vk::PushConstantRange::default()
                            .stage_flags(push_constant_stages)
                            .offset(0)
                            .size(plan.size)
                    })
                    .collect();
                if let Some(plan) = &pass.push_constants {
                    resources.push_constants = Some((push_constant_stages, plan.bytes.clone()));
                }

                let set_layouts = [resources.set_layout];
                let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_constant_ranges);
                resources.pipeline_layout = device
                    .create_pipeline_layout(&pipeline_layout_info, None)
                    .map_err(vk_err("create pipeline layout"))?;

                let pass_modules = modules
                    .get(&pass.name)
                    .ok_or_else(|| ExecError::MissingModule(pass.name.clone()))?;
                let create_module = |words: &[u32]| {
                    device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(words),
                        None,
                    )
                };

                match &pass.stage {
                    StagePlan::Graphics {
                        vertex_entry,
                        fragment_entry,
                    } => {
                        let PassModules::Graphics { vertex, fragment } = pass_modules else {
                            return Err(ExecError::ModuleKindMismatch(
                                pass.name.clone(),
                                "graphics",
                            ));
                        };
                        resources.vertex_module =
                            create_module(vertex).map_err(vk_err("create vertex shader module"))?;
                        resources.fragment_module = create_module(fragment)
                            .map_err(vk_err("create fragment shader module"))?;
                        self.build_graphics_pipeline(
                            device,
                            &mut resources,
                            vertex_entry,
                            fragment_entry,
                            &targets,
                            writes_swapchain,
                            output,
                            pass_extent,
                            pass_writes_history,
                        )?;
                        let views0: Vec<vk::ImageView> =
                            targets.iter().map(|&(view, _)| view).collect();
                        resources.framebuffer = self.create_framebuffer(
                            device,
                            resources.render_pass,
                            &views0,
                            pass_extent,
                        )?;
                        if let Some(targets_odd) = &targets_odd {
                            let views1: Vec<vk::ImageView> =
                                targets_odd.iter().map(|&(view, _)| view).collect();
                            resources.framebuffer_odd = Some(self.create_framebuffer(
                                device,
                                resources.render_pass,
                                &views1,
                                pass_extent,
                            )?);
                        }
                    }
                    StagePlan::Compute {
                        entry,
                        workgroup_size,
                    } => {
                        let PassModules::Compute { compute } = pass_modules else {
                            return Err(ExecError::ModuleKindMismatch(
                                pass.name.clone(),
                                "compute",
                            ));
                        };
                        resources.compute_module = create_module(compute)
                            .map_err(vk_err("create compute shader module"))?;
                        let entry_name = CString::new(entry.as_str())
                            .map_err(|_| ExecError::BadEntryPointName(entry.clone()))?;
                        let stage_info = vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(resources.compute_module)
                            .name(&entry_name);
                        let pipeline_info = vk::ComputePipelineCreateInfo::default()
                            .stage(stage_info)
                            .layout(resources.pipeline_layout);
                        resources.pipeline = device
                            .create_compute_pipelines(
                                vk::PipelineCache::null(),
                                &[pipeline_info],
                                None,
                            )
                            .map_err(|(_, result)| vk_err("create compute pipeline")(result))?[0];
                        let group_counts = [
                            pass_extent.width.div_ceil(workgroup_size[0].max(1)),
                            pass_extent.height.div_ceil(workgroup_size[1].max(1)),
                            1,
                        ];
                        let resolve_output_image = |parity: usize| {
                            pass.outputs
                                .first()
                                .and_then(|resource| {
                                    self.history_or_image(resource.0.as_str(), parity, images)
                                })
                                // Unreachable as for targets above: a compute
                                // output is always a single intermediate or
                                // history resource (the planner rejects
                                // compute→swapchain and MRT).
                                .ok_or_else(|| ExecError::MissingExternalInput(pass.name.clone()))
                        };
                        resources.compute = Some(ComputeDispatch {
                            group_counts,
                            output_image: resolve_output_image(0)?,
                            output_level: pass.output_mip_level,
                        });
                        if pass_uses_history {
                            resources.compute_odd = Some(ComputeDispatch {
                                group_counts,
                                output_image: resolve_output_image(1)?,
                                output_level: pass.output_mip_level,
                            });
                        }
                    }
                }

                // Populate one already-allocated descriptor `set` for one
                // parity of history state. Called once for parity 0
                // (always) and again for parity 1 (only when
                // `pass_uses_history`, into a second set allocated below) —
                // the only difference between the two calls is which
                // physical images `self.history_or_view` resolves a
                // history-touching binding or output to.
                let write_descriptor_set = |parity: usize,
                                            set: vk::DescriptorSet|
                 -> Result<(), ExecError> {
                    let image_infos: Vec<[vk::DescriptorImageInfo; 1]> = pass
                        .bindings
                        .iter()
                        .map(|binding| {
                            let (view, sampler) =
                                self.sampled_view(binding, parity, views).ok_or_else(|| {
                                    ExecError::MissingExternalInput(binding.resource.0.clone())
                                })?;
                            Ok([vk::DescriptorImageInfo::default()
                                .sampler(sampler)
                                .image_view(view)
                                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)])
                        })
                        .collect::<Result<_, ExecError>>()?;
                    let camera_info = match pass.camera_binding {
                        Some(_) => {
                            let camera = self
                                .camera
                                .as_ref()
                                // Unreachable: build() created the buffer from
                                // the same plan. Runtime code, so still an error.
                                .ok_or_else(|| ExecError::CameraMissing(pass.name.clone()))?;
                            Some([vk::DescriptorBufferInfo::default()
                                .buffer(camera.buffer)
                                .offset(0)
                                .range(CameraUniforms::STD140_SIZE as u64)])
                        }
                        None => None,
                    };
                    let mut writes: Vec<vk::WriteDescriptorSet<'_>> = pass
                        .bindings
                        .iter()
                        .zip(&image_infos)
                        .map(|(binding, info)| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(binding.binding)
                                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                                .image_info(info)
                        })
                        .collect();
                    if let (Some(slot), Some(info)) = (pass.camera_binding, camera_info.as_ref()) {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(slot)
                                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                                .buffer_info(info),
                        );
                    }
                    // The compute output: written in GENERAL (record() puts the
                    // image there before the dispatch).
                    let output_info = pass
                        .output_binding
                        .map(|_| {
                            let view = pass
                                .outputs
                                .first()
                                .and_then(|resource| match pass.output_mip_level {
                                    0 => self.history_or_view(
                                        resource.0.as_str(),
                                        false,
                                        parity,
                                        views,
                                    ),
                                    level => self.level_view(resource.0.as_str(), level),
                                })
                                .ok_or_else(|| {
                                    ExecError::MissingExternalInput(pass.name.clone())
                                })?;
                            Ok::<_, ExecError>([vk::DescriptorImageInfo::default()
                                .image_view(view)
                                .image_layout(vk::ImageLayout::GENERAL)])
                        })
                        .transpose()?;
                    if let (Some(slot), Some(info)) = (pass.output_binding, output_info.as_ref()) {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(slot)
                                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                                .image_info(info),
                        );
                    }
                    device.update_descriptor_sets(&writes, &[]);
                    Ok(())
                };

                let set_layouts = [resources.set_layout];
                let alloc_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&set_layouts);
                resources.descriptor_set = device
                    .allocate_descriptor_sets(&alloc_info)
                    .map_err(vk_err("allocate descriptor set"))?[0];
                write_descriptor_set(0, resources.descriptor_set)?;
                if pass_uses_history {
                    let odd_set = device
                        .allocate_descriptor_sets(&alloc_info)
                        .map_err(vk_err("allocate odd-parity descriptor set"))?[0];
                    write_descriptor_set(1, odd_set)?;
                    resources.descriptor_set_odd = Some(odd_set);
                }
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok(resources),
            Err(error) => {
                self.passes.push(resources);
                Err(error)
            }
        }
    }

    /// The graphics half of [`PackExecutor::build_pass`]: render pass,
    /// framebuffer, and the fullscreen-triangle pipeline over one color
    /// attachment per target (fragment location order). `resources.module`
    /// and `resources.pipeline_layout` must already be created.
    #[expect(
        clippy::too_many_arguments,
        reason = "private continuation of build_pass, not an API"
    )]
    fn build_graphics_pipeline(
        &self,
        device: &ash::Device,
        resources: &mut PassResources,
        vertex_entry: &str,
        fragment_entry: &str,
        targets: &[(vk::ImageView, vk::Format)],
        writes_swapchain: bool,
        output: &OutputTarget,
        pass_extent: vk::Extent2D,
        pass_writes_history: bool,
    ) -> Result<(), ExecError> {
        // Each target is written by exactly one pass (graph-guaranteed),
        // then only sampled — the render pass carries the transition, the
        // exit dependency makes the writes visible to consumers.
        let final_layout = if writes_swapchain {
            output.final_layout
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let (exit_stage, exit_access) = if writes_swapchain {
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            )
        } else {
            (
                // The consuming pass may sample from a fragment shader or a
                // compute dispatch.
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            )
        };
        // SAFETY: as in build_pass — create infos borrow locals that outlive
        // each call; every handle lands in `resources`.
        unsafe {
            let attachments: Vec<vk::AttachmentDescription> = targets
                .iter()
                .map(|&(_, format)| {
                    vk::AttachmentDescription::default()
                        .format(format)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .final_layout(final_layout)
                })
                .collect();
            let color_refs: Vec<vk::AttachmentReference> = (0..targets.len() as u32)
                .map(|location| {
                    vk::AttachmentReference::default()
                        .attachment(location)
                        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                })
                .collect();
            let subpasses = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color_refs)];
            // The entry dependency's job is normally just a WAW guard: order
            // this pass's attachment writes after any previous frame's
            // writes to the same image (`COLOR_ATTACHMENT_OUTPUT` on both
            // sides). A pass whose own output is a history resource has an
            // extra hazard the WAW guard alone doesn't cover: the image it's
            // about to write is the *other* parity's physical buffer, which
            // last frame's schedule may still have been sampling as
            // `prev_<name>` (a fragment or compute shader read, in
            // `SHADER_READ_ONLY_OPTIMAL`) — a write-after-read hazard. Fixing
            // it just means widening this same dependency's source scope to
            // also cover those shader-read stages/accesses, so this pass's
            // writes are ordered after them too.
            //
            // `PackExecutor::record`'s compute acquire barrier already does
            // the equivalent thing unconditionally (its `UNDEFINED` entry
            // transition sources from `FRAGMENT_SHADER | COMPUTE_SHADER`
            // regardless of whether the output is history), so only the
            // graphics path needs a conditional case here.
            //
            // This is sufficient, not just plausible, because of Vulkan's
            // per-queue submission-order guarantee: everything submitted to
            // `ctx.queue` in an earlier `vkQueueSubmit` is defined to
            // complete its execution-dependency-order position before a
            // later submission's commands, so a stage/access-scoped barrier
            // here only has to reason about "was there an earlier read of
            // this stage/access on this queue," never about two submissions
            // racing concurrently. That said, this barrier is what
            // production correctness actually rests on, not the test
            // harness: `PackExecutor::execute` (used by every GPU test in
            // this crate) fence-waits after every single frame, which
            // incidentally makes the hazard moot by full CPU-side
            // serialization regardless of this dependency; `vk-rt`'s
            // compositor drives `record`/`record_over` inside a real
            // application's own per-frame submission and is not guaranteed
            // to insert an equivalent wait between frames.
            let entry_dependency = if pass_writes_history {
                vk::SubpassDependency::default()
                    .src_subpass(vk::SUBPASS_EXTERNAL)
                    .dst_subpass(0)
                    .src_stage_mask(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                    )
                    .src_access_mask(vk::AccessFlags::SHADER_READ)
                    .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            } else {
                vk::SubpassDependency::default()
                    .src_subpass(vk::SUBPASS_EXTERNAL)
                    .dst_subpass(0)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            };
            let dependencies = [
                entry_dependency,
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(exit_stage)
                    .dst_access_mask(exit_access),
            ];
            let render_pass_info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses)
                .dependencies(&dependencies);
            resources.render_pass = device
                .create_render_pass(&render_pass_info, None)
                .map_err(vk_err("create render pass"))?;

            let vertex_entry = CString::new(vertex_entry)
                .map_err(|_| ExecError::BadEntryPointName(vertex_entry.to_owned()))?;
            let fragment_entry = CString::new(fragment_entry)
                .map_err(|_| ExecError::BadEntryPointName(fragment_entry.to_owned()))?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(resources.vertex_module)
                    .name(&vertex_entry),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(resources.fragment_module)
                    .name(&fragment_entry),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewports = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: pass_extent.width as f32,
                height: pass_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let scissors = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: pass_extent,
            }];
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewports)
                .scissors(&scissors);
            let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend_attachments = vec![
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA);
                targets.len()
            ];
            let color_blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterization)
                .multisample_state(&multisample)
                .color_blend_state(&color_blend)
                .layout(resources.pipeline_layout)
                .render_pass(resources.render_pass)
                .subpass(0);
            resources.pipeline = device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
                .map_err(|(_, result)| vk_err("create graphics pipeline")(result))?[0];
        }
        resources.clear_values = vec![
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            };
            targets.len()
        ];
        Ok(())
    }

    /// Overwrite the contract camera block. A no-op when the pack never
    /// binds the camera.
    ///
    /// # Safety
    /// No submitted work may still be reading the buffer — either wait the
    /// frame that sampled it (as [`PackExecutor::execute`]'s fence does) or
    /// only call this before work is submitted.
    pub unsafe fn update_camera(&self, camera: &CameraUniforms) -> Result<(), ExecError> {
        let Some(buffer) = &self.camera else {
            return Ok(());
        };
        let bytes = camera.to_std140_bytes();
        // gpu-allocator persistently maps CpuToGpu allocations, so the
        // pointer is already valid — no map/unmap needed (and calling
        // vkMapMemory ourselves on already-mapped memory would be invalid).
        let ptr = buffer
            .allocation
            .mapped_ptr()
            .ok_or(ExecError::CameraNotMapped)?;
        // SAFETY: the mapping is exactly STD140_SIZE bytes host-visible
        // memory; the caller guarantees no in-flight readers.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.as_ptr().cast::<u8>(), bytes.len());
        }
        Ok(())
    }

    /// Record a write of `camera` into the camera block, ordered in the queue
    /// like everything else in `command_buffer`: after every earlier
    /// submission's reads of the block, before this one's. A no-op when the
    /// pack never binds the camera.
    ///
    /// This is what a caller with frames in flight wants instead of
    /// [`PackExecutor::update_camera`]: a host write lands at once, so a
    /// frame recorded but not yet executed would read the camera of
    /// whichever frame was recorded after it (still shots cannot tell; a
    /// moving camera reprojects its history with the wrong matrices).
    ///
    /// # Safety
    /// `command_buffer` must be in the recording state, outside a render
    /// pass instance, on the queue family this executor was built for, and
    /// recorded before any of this executor's passes in the same buffer.
    pub unsafe fn record_camera_update(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        camera: &CameraUniforms,
    ) {
        let Some(buffer) = &self.camera else {
            return;
        };
        let bytes = camera.to_std140_bytes();
        let barrier = |src: vk::AccessFlags, dst: vk::AccessFlags| {
            vk::BufferMemoryBarrier::default()
                .buffer(buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        };
        // SAFETY: the caller's contract; the buffer lives as long as `self`.
        unsafe {
            // Earlier frames' reads finish before the overwrite (WAR)...
            device.cmd_pipeline_barrier(
                command_buffer,
                buffer.readers,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier(
                    vk::AccessFlags::UNIFORM_READ,
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
                &[],
            );
            // (352 bytes: well inside vkCmdUpdateBuffer's 64 KiB, a multiple of 4.)
            device.cmd_update_buffer(command_buffer, buffer.buffer, 0, &bytes);
            // ...and this frame's passes read the new values.
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                buffer.readers,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::UNIFORM_READ,
                )],
                &[],
            );
        }
    }

    /// Record the whole schedule into `command_buffer`: for each graphics
    /// pass one render pass, pipeline + descriptor set, one fullscreen
    /// triangle; for each compute pass a `GENERAL` transition, the dispatch,
    /// and a release into `SHADER_READ_ONLY_OPTIMAL`. This is the seam the
    /// layer calls inside an intercepted frame.
    ///
    /// Every history-touching pass picks its descriptor set / framebuffer /
    /// dispatch for `self.history_current`'s parity — the `_odd` field when
    /// `history_current == 1`, falling back to the base field otherwise
    /// (which is also just what a non-history-touching pass always uses,
    /// since it never populates an `_odd` field at all). Once every pass in
    /// the schedule has been recorded, every history resource's notion of
    /// "current" flips for next time — unconditionally, which is a no-op
    /// when `self.history` is empty. Flipping only *after* the whole
    /// schedule, not per-pass, matters: a pass's own current-frame write and
    /// a later pass's plain-name (not `prev_`) read of that same resource
    /// must resolve to the same parity within one replay, and flipping
    /// mid-schedule would break that.
    ///
    /// # Safety
    /// `command_buffer` must be in the recording state, on the queue family
    /// this executor was built for, and the executor must stay alive until
    /// the buffer's execution completes.
    pub unsafe fn record(&mut self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        // SAFETY: forwarded contract.
        unsafe { self.record_timed(device, command_buffer, None) };
    }

    /// [`PackExecutor::record`], calling `timer` after each pass with that
    /// pass's manifest name, outside any render pass — where a profiler
    /// writes a timestamp (see [`PassTimer`]).
    ///
    /// # Safety
    /// As [`PackExecutor::record`].
    pub unsafe fn record_timed(
        &mut self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        mut timer: Option<&mut dyn PassTimer>,
    ) {
        let parity = self.history_current;
        for pass in &self.passes {
            if let Some(timer) = timer.as_deref_mut() {
                timer.pass_begin(command_buffer, &pass.name);
            }
            let descriptor_set = if parity == 1 {
                pass.descriptor_set_odd.unwrap_or(pass.descriptor_set)
            } else {
                pass.descriptor_set
            };
            let framebuffer = if parity == 1 {
                pass.framebuffer_odd.unwrap_or(pass.framebuffer)
            } else {
                pass.framebuffer
            };
            let compute = if parity == 1 {
                pass.compute_odd.as_ref().or(pass.compute.as_ref())
            } else {
                pass.compute.as_ref()
            };
            match compute {
                None => {
                    let begin = vk::RenderPassBeginInfo::default()
                        .render_pass(pass.render_pass)
                        .framebuffer(framebuffer)
                        // This pass's own extent, not the frame's: a scaled
                        // pass's framebuffer is smaller (or larger) than
                        // `self.extent`, and a render area past the
                        // framebuffer's actual size is a validation error.
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: pass.extent,
                        })
                        .clear_values(&pass.clear_values);
                    // SAFETY: all handles were created together on `device` by
                    // build(); the caller guarantees the command buffer state.
                    unsafe {
                        device.cmd_begin_render_pass(
                            command_buffer,
                            &begin,
                            vk::SubpassContents::INLINE,
                        );
                        device.cmd_bind_pipeline(
                            command_buffer,
                            vk::PipelineBindPoint::GRAPHICS,
                            pass.pipeline,
                        );
                        device.cmd_bind_descriptor_sets(
                            command_buffer,
                            vk::PipelineBindPoint::GRAPHICS,
                            pass.pipeline_layout,
                            0,
                            &[descriptor_set],
                            &[],
                        );
                        if let Some((stages, bytes)) = &pass.push_constants {
                            device.cmd_push_constants(
                                command_buffer,
                                pass.pipeline_layout,
                                *stages,
                                0,
                                bytes,
                            );
                        }
                        device.cmd_draw(command_buffer, 3, 1, 0, 0);
                        device.cmd_end_render_pass(command_buffer);
                    }
                }
                Some(dispatch) => {
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(dispatch.output_level)
                        .level_count(1)
                        .layer_count(1);
                    // UNDEFINED discards last frame's contents (the dispatch
                    // rewrites every texel); the source stages order the
                    // write-after-read against the previous frame's samplers
                    // — this already covers a history-output compute pass's
                    // extra WAR hazard unconditionally (the same one
                    // `build_graphics_pipeline`'s entry dependency handles
                    // for the graphics case), since it sources from
                    // `FRAGMENT_SHADER | COMPUTE_SHADER` regardless of
                    // whether the output happens to be history.
                    let acquire = vk::ImageMemoryBarrier::default()
                        .image(dispatch.output_image)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ,
                        )
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .subresource_range(range);
                    let release = vk::ImageMemoryBarrier::default()
                        .image(dispatch.output_image)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .subresource_range(range);
                    // SAFETY: as in the graphics arm.
                    unsafe {
                        device.cmd_pipeline_barrier(
                            command_buffer,
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[acquire],
                        );
                        device.cmd_bind_pipeline(
                            command_buffer,
                            vk::PipelineBindPoint::COMPUTE,
                            pass.pipeline,
                        );
                        device.cmd_bind_descriptor_sets(
                            command_buffer,
                            vk::PipelineBindPoint::COMPUTE,
                            pass.pipeline_layout,
                            0,
                            &[descriptor_set],
                            &[],
                        );
                        if let Some((stages, bytes)) = &pass.push_constants {
                            device.cmd_push_constants(
                                command_buffer,
                                pass.pipeline_layout,
                                *stages,
                                0,
                                bytes,
                            );
                        }
                        device.cmd_dispatch(
                            command_buffer,
                            dispatch.group_counts[0],
                            dispatch.group_counts[1],
                            dispatch.group_counts[2],
                        );
                        device.cmd_pipeline_barrier(
                            command_buffer,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[release],
                        );
                    }
                }
            }
            if let Some(timer) = timer.as_deref_mut() {
                timer.pass_end(command_buffer);
            }
        }
        self.history_current = 1 - self.history_current;
    }

    /// Re-copy every pass's push-constant bytes from `plan` — the same plan
    /// this executor was built from, after [`ExecutionPlan::set_constant`]
    /// changed some of them. Takes effect from the next [`record`].
    ///
    /// [`record`]: PackExecutor::record
    pub fn refresh_push_constants(&mut self, plan: &ExecutionPlan) {
        for (resources, pass) in self.passes.iter_mut().zip(&plan.passes) {
            if let (Some((_, bytes)), Some(plan)) = (
                resources.push_constants.as_mut(),
                pass.push_constants.as_ref(),
            ) && bytes.len() == plan.bytes.len()
            {
                bytes.copy_from_slice(&plan.bytes);
            }
        }
    }

    /// The real device extent and format a named intermediate resource was
    /// actually created at, or `None` if no such resource exists in this
    /// executor's plan. Exists for tests: `plan_execution`'s `Scale`/
    /// `IntermediateFormat` enums prove a pack's declarations parsed and
    /// wired correctly with no device involved at all, which is exactly the
    /// thing that would still pass if `PackExecutor::build` silently ignored
    /// them and created every image at the frame's own extent and the
    /// default format instead. This is the one place that would notice.
    pub fn intermediate_image_info(&self, name: &str) -> Option<(vk::Extent2D, vk::Format)> {
        self.intermediates
            .iter()
            .find(|intermediate| intermediate.name == name)
            .map(|intermediate| (intermediate.extent, intermediate.format))
    }

    /// How many mip levels a named intermediate was actually created with
    /// (1 for an ordinary one), or `None` if no such resource exists. The
    /// same reasoning as [`PackExecutor::intermediate_image_info`]: the
    /// plan's `mip_levels` proves the declaration parsed, this proves it
    /// reached `vkCreateImage`.
    pub fn intermediate_mip_levels(&self, name: &str) -> Option<u32> {
        self.intermediates
            .iter()
            .find(|intermediate| intermediate.name == name)
            .map(|intermediate| intermediate.mip_levels)
    }

    /// Run the schedule once on the context's queue and wait for completion.
    ///
    /// `&mut self` (not `&self`, as before history support) because
    /// [`PackExecutor::record`] now flips which physical buffer is
    /// "current" for every history resource — a real per-frame state change
    /// this method must be able to make.
    pub fn execute(&mut self, ctx: &ExecContext<'_>) -> Result<(), ExecError> {
        let device = ctx.device;
        // SAFETY: pool/fence belong to this executor on this device; the
        // fence wait below means nothing is in flight when the pool is reset
        // on the next call; the recorded buffer lives until that reset.
        unsafe {
            device
                .reset_command_pool(self.command_pool, vk::CommandPoolResetFlags::empty())
                .map_err(vk_err("reset command pool"))?;
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = device
                .allocate_command_buffers(&alloc_info)
                .map_err(vk_err("allocate command buffer"))?[0];
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(command_buffer, &begin_info)
                .map_err(vk_err("begin command buffer"))?;
            self.record(device, command_buffer);
            device
                .end_command_buffer(command_buffer)
                .map_err(vk_err("end command buffer"))?;
            let command_buffers = [command_buffer];
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
            device
                .queue_submit(ctx.queue, &[submit], self.fence)
                .map_err(vk_err("submit"))?;
            device
                .wait_for_fences(&[self.fence], true, fence_timeout_ns())
                .map_err(vk_err("wait for execution"))?;
            device
                .reset_fences(&[self.fence])
                .map_err(vk_err("reset fence"))?;
        }
        Ok(())
    }

    /// Destroy every device object this executor created. Idempotent
    /// (destroying nulls is a no-op).
    ///
    /// # Safety
    /// No submitted work may still reference this executor's objects —
    /// [`PackExecutor::execute`] waits its fence, so after it returns this is
    /// safe unless the caller recorded via [`PackExecutor::record`] and has
    /// its own submission in flight.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: every handle was created on `device` by build() and is
        // destroyed exactly once (nulled by take/drain semantics below).
        unsafe {
            device.destroy_fence(self.fence, None);
            self.fence = vk::Fence::null();
            device.destroy_command_pool(self.command_pool, None);
            self.command_pool = vk::CommandPool::null();
            for pass in self.passes.drain(..) {
                device.destroy_pipeline(pass.pipeline, None);
                device.destroy_shader_module(pass.vertex_module, None);
                device.destroy_shader_module(pass.fragment_module, None);
                device.destroy_shader_module(pass.compute_module, None);
                device.destroy_framebuffer(pass.framebuffer, None);
                if let Some(framebuffer_odd) = pass.framebuffer_odd {
                    device.destroy_framebuffer(framebuffer_odd, None);
                }
                device.destroy_render_pass(pass.render_pass, None);
                device.destroy_pipeline_layout(pass.pipeline_layout, None);
                device.destroy_descriptor_set_layout(pass.set_layout, None);
            }
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.descriptor_pool = vk::DescriptorPool::null();
            let mut allocator = self.allocator.lock().expect("allocator poisoned");
            for intermediate in self.intermediates.drain(..) {
                for view in intermediate.mip_views {
                    device.destroy_image_view(view, None);
                }
                device.destroy_image_view(intermediate.chain_view, None);
                device.destroy_image_view(intermediate.view, None);
                device.destroy_image(intermediate.image, None);
                // A free() failure here would only mean a leaked block in an
                // allocator we're not tearing down (the device may outlive
                // this executor) — nothing to recover into, so it's dropped.
                let _ = allocator.free(intermediate.allocation);
            }
            for buffer in self.history.drain(..) {
                for image in buffer.buffers {
                    device.destroy_image_view(image.view, None);
                    device.destroy_image(image.image, None);
                    let _ = allocator.free(image.allocation);
                }
            }
            for texture in self.pack_texture_images.drain(..) {
                device.destroy_image_view(texture.view, None);
                device.destroy_image(texture.image, None);
                let _ = allocator.free(texture.allocation);
            }
            if let Some(camera) = self.camera.take() {
                device.destroy_buffer(camera.buffer, None);
                let _ = allocator.free(camera.allocation);
            }
            drop(allocator);
            device.destroy_sampler(self.sampler_nearest, None);
            self.sampler_nearest = vk::Sampler::null();
            device.destroy_sampler(self.sampler_linear, None);
            self.sampler_linear = vk::Sampler::null();
            device.destroy_sampler(self.sampler_chain_nearest, None);
            self.sampler_chain_nearest = vk::Sampler::null();
            device.destroy_sampler(self.sampler_chain_linear, None);
            self.sampler_chain_linear = vk::Sampler::null();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_format_maps_every_manifest_variant() {
        assert_eq!(
            vk_format(IntermediateFormat::Rgba16Float),
            vk::Format::R16G16B16A16_SFLOAT
        );
        assert_eq!(
            vk_format(IntermediateFormat::R16Float),
            vk::Format::R16_SFLOAT
        );
        assert_eq!(vk_format(IntermediateFormat::R8Unorm), vk::Format::R8_UNORM);
    }

    #[test]
    fn required_format_features_always_include_sampled() {
        // Every intermediate is sampled by something downstream — even a
        // compute-only write usage still requires it.
        assert!(
            required_format_features(vk::ImageUsageFlags::STORAGE)
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        );
        assert!(
            required_format_features(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        );
    }

    #[test]
    fn required_format_features_add_the_write_usage() {
        let compute = required_format_features(vk::ImageUsageFlags::STORAGE);
        assert!(compute.contains(vk::FormatFeatureFlags::STORAGE_IMAGE));
        assert!(!compute.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT));

        let graphics = required_format_features(vk::ImageUsageFlags::COLOR_ATTACHMENT);
        assert!(graphics.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT));
        assert!(!graphics.contains(vk::FormatFeatureFlags::STORAGE_IMAGE));
    }

    /// Vulkan's own level-size rule, which rounds *down* (unlike
    /// `Scale::scale_dim`): a 27-wide level 0 has a 13-wide level 1, not 14.
    #[test]
    fn mip_extent_floors_and_never_reaches_zero() {
        let base = vk::Extent2D {
            width: 27,
            height: 11,
        };
        let levels: Vec<(u32, u32)> = (0..6)
            .map(|level| mip_extent(base, level))
            .map(|extent| (extent.width, extent.height))
            .collect();
        assert_eq!(levels, [(27, 11), (13, 5), (6, 2), (3, 1), (1, 1), (1, 1)]);
    }

    #[test]
    fn max_mip_levels_is_a_full_chain_over_the_longer_side() {
        let extent = |width, height| vk::Extent2D { width, height };
        assert_eq!(max_mip_levels(extent(1, 1)), 1);
        assert_eq!(max_mip_levels(extent(2, 1)), 2);
        assert_eq!(max_mip_levels(extent(3, 7)), 3);
        assert_eq!(max_mip_levels(extent(8, 3)), 4);
        assert_eq!(max_mip_levels(extent(1920, 1080)), 11);
    }

    /// The `vk::Extent2D` wrapper around [`Scale::scale_dim`] — the rounding
    /// rule itself is unit-tested directly in `pack-format`; this just
    /// checks both dimensions actually go through it.
    #[test]
    fn scale_extent_applies_to_both_dimensions() {
        let frame = vk::Extent2D {
            width: 1359,
            height: 721,
        };
        let half = scale_extent(frame, Scale::Half);
        assert_eq!(half.width, 680);
        assert_eq!(half.height, 361);
        let full = scale_extent(frame, Scale::Full);
        assert_eq!(full, frame);
    }
}
