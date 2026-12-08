# Pack capability audit

This is an honest inventory of what a Ferridian pack can actually do today,
written before a real third-party pack gets picked for the v1 port (§6 of
[`overhaul.md`](https://github.com/ferridian/ferridian/blob/main/overhaul.md)).
Every row cites the code that establishes it and says whether it's
GPU-under-validation-proven (a `crates/testkit/tests/pack_*.rs` test) or only
exercised by unit tests / present in code. Where a claim is inference rather
than something read directly, it's flagged "inferred".

The single fact that should gate every candidate-pack conversation: **a pack
sees exactly two images from the game (`game_color`, `game_depth`) captured
at one fixed point in the frame, and a uniform block carrying sun direction
(world and view space), time, near/far, real view/projection/inverse-
projection/previous-view-projection matrices, and the camera's world
position.** The contract (`ferridian_contract::CameraUniforms`) now publishes
those matrices — see the "Per-frame state" section below — and `packs/ferrous`
has adopted them: its `Camera` struct declares the full 352-byte block, its
`view_position` unprojects `game_depth` with the real inverse projection
matrix instead of the old unit-focal reconstruction, and its temporal AO
reprojects through the view matrices. (`ferrous` once had post-chain sky and
screen-space shadow passes too; both moved into its geometry stage — see
[Geometry Shaders](../pack-authors/geometry-shaders.md) — which now lights
the world with a real sun shadow map before the post chain ever runs.)
`packs/reference/shaders/common.slang` still declares only the original
9-scalar, 48-byte `Camera` struct and still reconstructs a fake unit-focal
view position — adopting the matrices there remains a separate, not-yet-done
task. A pack *can* now ship
its own texture assets (PNG, decoded at build time — see the resource-binding
table below), a pass can choose its own resolution scale and intermediate
pixel format, an intermediate can be a mip chain whose levels the pack's own
passes write and read (see "Render targets" below), and a pack can maintain
its *own* history: a resource it both
writes and reads back a frame later, for temporal accumulation (see
"Temporal capability" below). That last one is a pack accumulating its own
computed values across frames, not the game supplying any new input —
`game_color`/`game_depth` are always this frame's single snapshot, never last
frame's. There is still no G-buffer. Everything below is detail on top of
that.

## Pass kinds

| Capability | Status | Evidence | Proof |
|---|---|---|---|
| Fullscreen graphics pass | Supported | `PassKind::Graphics` (`crates/pack-format/src/lib.rs:62-65`); the executor always emits a hardcoded 3-vertex draw with no vertex buffer, `device.cmd_draw(command_buffer, 3, 1, 0, 0)` (`crates/vk-rt/src/exec.rs:960`) | GPU-proven: `pack_exec.rs`, `pack_mrt.rs`, `pack_filters.rs` |
| Compute pass | Supported | `PassKind::Compute`; reflection reads `OpExecutionMode LocalSize` (`crates/pack-format/src/reflection.rs:127-131`), the planner requires it (`crates/engine/src/exec.rs` `MissingWorkgroupSize`), the executor dispatches `ceil(extent / workgroup_size)` groups (`crates/vk-rt/src/exec.rs:608-613`) | GPU-proven: the reference pack's `volumetric` pass (`pack_exec.rs`), reproduces the pre-conversion fragment golden byte-for-byte per the README |
| Rasterizing real geometry (a mesh, not a fullscreen triangle) | **Missing** | The graphics pipeline has no vertex input state at all — `vk::PipelineVertexInputStateCreateInfo::default()` (`crates/vk-rt/src/exec.rs:832`) — and `cmd_draw`'s vertex/instance counts are hardcoded to 3/1. There is no manifest concept of a mesh, vertex buffer, or index buffer | Code-only (there's nothing to test — the capability doesn't exist) |
| Ray query / mesh shading pass kinds | **Missing** | `CapabilityTier`/`DeviceProfile` (`crates/vk-rt/src/capability.rs`) detect `VK_EXT_mesh_shader`/`VK_KHR_ray_query` support for future gating, but `PassKind` has only `Graphics`/`Compute` — there is no manifest surface to author a mesh or ray-query pass | Code-only |

Every graphics pass is a screen-space effect over the frame's images. A pack
cannot draw its own geometry (a full-scene shadow map, a skybox mesh, a
volumetric froxel grid rendered as geometry) — everything has to be
expressed as a fullscreen-triangle fragment shader or a compute dispatch
reading/writing 2D images at frame resolution.

## Render targets

| Capability | Status | Evidence | Proof |
|---|---|---|---|
| Single render target | Supported | `outputs = ["swapchain"]` or one intermediate; `packs/reference/pack.toml` | GPU-proven, every `pack_*.rs` test |
| MRT (multiple render targets) | Supported, cap unclear | Reflection reads `SV_TargetN` locations (`crates/pack-format/src/reflection.rs:36-40`), the planner checks the fragment's `output_locations` against `0..outputs.len()` (`crates/engine/src/exec.rs:293-302`, `FragmentOutputMismatch`), the executor builds one attachment + one blend-state per target (`crates/vk-rt/src/exec.rs:759-782`, `857-861`) | GPU-proven for **2** targets: `crates/testkit/tests/pack_mrt.rs` (exact-value, swapped-order-would-fail assertions). No test or hardcoded limit found above 2 — the code is target-count-generic, but nothing exercises higher counts against a real device's `maxColorAttachments`, so treat >2 as unverified rather than unsupported |
| Depth attachment as a pass **output** | **Missing** | `build_graphics_pipeline` only ever creates `vk::AttachmentDescription`s from `targets`, which are always `INTERMEDIATE_FORMAT` (`R16G16B16A16_SFLOAT`, `crates/vk-rt/src/exec.rs:36`) or the swapchain's color format — there is no depth-format branch, no `DepthStencilAttachment` reference, and no depth-test/depth-write pipeline state anywhere in `build_graphics_pipeline` | Code-only (would fail if attempted — the manifest has no way to declare it anyway) |
| Depth attachment as a pass **input** | Supported (sampled only) | `game_depth` is a `BUILTIN_RESOURCE` sampled as `Sampler2D` (`packs/reference/shaders/shadows.slang:10`) | GPU-proven: every `pack_exec.rs`-family test samples `game_depth` |
| Intermediate image format choice | Supported | `PassDecl::format: IntermediateFormat` (`crates/pack-format/src/lib.rs:174`), a closed set — `Rgba16Float`/`R16Float`/`R8Unorm` (`crates/pack-format/src/lib.rs:130-135`) — rather than a raw `vk::Format`, so a manifest can never name a format the executor doesn't know how to check. Wired through the planner onto `IntermediateDecl`/`PassPlan` (`crates/engine/src/exec.rs`). The executor maps it with `vk_format` (`crates/vk-rt/src/exec.rs:47-53`) and validates it against the real device's `vkGetPhysicalDeviceFormatProperties` for the usage that pass actually needs — sampled, plus attachment or storage — before creating the image (`required_format_features`, `crates/vk-rt/src/exec.rs:66-75`, checked at `crates/vk-rt/src/exec.rs:311-330`); an unsupported combination is a clean `ExecError::UnsupportedIntermediateFormat` (`crates/vk-rt/src/exec.rs:139-144`), not a driver-dependent failure. A pass that writes `swapchain` is rejected at manifest load if it declares a non-default format — the frame's own pixel format isn't a pass's to change (`ManifestError::ReformattedSwapchainWrite`, `crates/pack-format/src/lib.rs:202`, unit-tested at `crates/pack-format/src/lib.rs:458`). `Rgba16Float` (the default) is universal on the portability floor; `R16Float`/`R8Unorm` are checked, not assumed — the spec does not mandate storage-image support for either on every device, so a pack that asks for one the device can't back gets that error rather than shipping on hope | GPU-proven: `crates/testkit/tests/pack_format.rs` (a `format = "r8_unorm"` pass writes a constant `2.0`; UNORM's fixed-function clamp-to-`[0,1]` means a *correctly* r8_unorm-backed target reads back ~0.5 after halving, ~127 away from the ~1.0 an ignored-format rgba16f target would produce). Odd-extent and mapping logic additionally unit-tested (`crates/pack-format/src/lib.rs:400`, `crates/vk-rt/src/exec.rs:1247-1300`) |
| Per-pass resolution scaling (e.g. half-res bloom/fog) | Supported | `PassDecl::scale: Scale` (`crates/pack-format/src/lib.rs:170`), an enum — `Full`/`Half`/`Quarter` (`crates/pack-format/src/lib.rs:88-93`) — rather than a float, so every legal value is exhaustively matched and there's no way to author a scale the executor can't reason about. `Scale::scale_dim` rounds up with `div_ceil` and floors at 1 (`crates/pack-format/src/lib.rs:113-118`), e.g. 1359px at half scale is 680px, not 679 or 679.5 — exact, tested rounding rather than an implicit float truncation. Wired through the planner onto `IntermediateDecl`/`PassPlan` (`crates/engine/src/exec.rs`); the executor applies it per-resource via `scale_extent` to size the image (`crates/vk-rt/src/exec.rs:79-84`, used at `crates/vk-rt/src/exec.rs:331` for intermediates and `crates/vk-rt/src/exec.rs:532` for the writing pass's own framebuffer/viewport/scissor/compute dispatch extent). A pass that writes `swapchain` is rejected at manifest load if it declares a non-default scale — the frame's own resolution isn't a pass's to change (`ManifestError::ScaledSwapchainWrite`, `crates/pack-format/src/lib.rs:198`, unit-tested at `crates/pack-format/src/lib.rs:447`). Sampling a differently-scaled input works through the existing per-binding filter mechanism unchanged — a `linear`-filtered read of a half-res image is a genuine bilinear resample against a physically smaller image, not a same-extent lookup (commented at the sampler-selection site in `crates/vk-rt/src/exec.rs`) | GPU-proven: `crates/testkit/tests/pack_scale.rs` (a single hot texel in an 8x8 source, downsampled by a `scale = "half"` pass to 4x4, then read back at 8x8 through a declared `linear` filter; the resulting bilinear-blended neighbourhood only exists if the intermediate was genuinely 4x4 — an ignored scale degenerates to a same-extent read and reproduces the original binary spike instead). Odd-extent rounding additionally unit-tested (`crates/pack-format/src/lib.rs:400`, `crates/vk-rt/src/exec.rs:1288-1300`) |
| Mip chains / downsample pyramids | Supported, pack-generated | **Declared** by the pass that writes level 0, as a count: `mips = { bloom = 6 }` (`PassDecl::mips`, `crates/pack-format/src/lib.rs:404`), 2 to `MAX_MIP_LEVELS = 16` (`crates/pack-format/src/lib.rs:103`). A count, never "as many as fit", because every level needs a pass that writes it and a manifest names a fixed number of passes. **Named** like history: level `k` of `bloom` is the resource `bloom_mip<k>`, level 0 is `bloom` itself, and `bloom_mips` is the whole chain (`mip_level_name`/`mip_chain_name`/`parse_mip_name`/`mip_ref`, `crates/pack-format/src/lib.rs:89-198`). Every level is its own resource name, so the unmodified dependency sort orders level k after level k-1; the one graph change is that a `_mips` read depends on every level (`crates/engine/src/pack.rs:123-133`). **Written** by ordinary pack passes, not an engine blit, so the pack picks the filter: a level write must be the pass's only output and inherits the chain's scale and format. Validation reserves every `_mip<digits>`/`_mips` name and rejects a level of an undeclared chain, a non-canonical spelling, a level past the count, a level with no writer, a chain on `swapchain` or on a `history` resource, and a level writer that declares its own shape (eleven named `ManifestError::Mip*`/`*Mip*` variants, `crates/pack-format/src/lib.rs:697-750`, checked at `784-1068`). **Read** one level by its name (sampled like any single-level image), or all levels through `<name>_mips`, choosing the level in the shader with `SampleLevel`. On the device a chain is one `vk::Image` with `mip_levels(N)` (`crates/vk-rt/src/exec.rs:862`), one view per level plus one view over all levels (`level_view`/`sampled_view`, `crates/vk-rt/src/exec.rs:1349-1362`); a level's pass renders or dispatches at that level's extent, by Vulkan's `max(1, floor(dim >> k))` rule (`mip_extent`, `crates/vk-rt/src/exec.rs:94`), which is not `Scale`'s round-up. Render-pass transitions and the compute path's `GENERAL` acquire/release barriers name that one level only (`.base_mip_level(dispatch.output_level).level_count(1)`, `crates/vk-rt/src/exec.rs:2170`). Image usage is the union over every pass writing any level (`crates/vk-rt/src/exec.rs:592-603`), since one chain can mix graphics and compute writers. A chain deeper than the real frame allows (more than `floor(log2(max(w, h))) + 1` levels at the chain's own scale) is a clean `ExecError::MipChainTooDeep` at instantiation (`crates/vk-rt/src/exec.rs:224`, checked at `631`), never an image the device would reject; only the executor can check this, because only it knows the frame size. Pack *textures* and the compositor's tap images are still single-level | GPU-proven: `crates/testkit/tests/pack_mips.rs` (a four-level pyramid over a 27×22 frame, chosen so floor and round-up disagree at every level but the last; levels written graphics, graphics, compute, graphics; every texel encodes its level, its coordinates and a depth count that is only right if each level above was read at the right texel of the right level; drawn through both the chain view and the per-level views and compared pixel for pixel against a CPU reference; two frames under core **and synchronization** validation). Fifteen executor sabotages were each caught, covering level views, extents, barriers, samplers, the chain view, image usage and the too-deep check; the list is in the commit that added it. In a real pack: `packs/ferrous`'s bloom is a six-level downsample and five-level upsample pyramid, and `ferrous_pack_executes_end_to_end_on_a_real_device` (`crates/testkit/tests/pack_ferrous.rs`) runs it under synchronization validation and pins both chains' depths and per-pass levels. Host side: manifest, round-trip and planner unit tests in `pack-format`/`engine` |

MRT works and is proven for the 2-target case a modern deferred pack's
gbuffer pass would need at minimum (typically packs want 3-5: albedo,
normal, material/PBR params, lightmap, sometimes velocity). A pass can now
choose its own format and resolution (a gbuffer's normal target could be
`r16_float`, a bloom pyramid can start at half res), and a target can be a
mip chain, so a downsample pyramid is buildable and `ferrous` builds one.
The remaining gap is depth: there is still no way to declare *what a target
is for* in a depth sense, with no depth attachment output, so even with
per-target format, resolution and mip control a pack can't build a proper
gbuffer with depth.

## Resource binding

| Capability | Status | Evidence | Proof |
|---|---|---|---|
| Binding resolution by name | Supported | Reflection carries `OpName` (`crates/pack-format/src/reflection.rs:132-138`); the planner matches binding names against declared `inputs` verbatim (`crates/engine/src/exec.rs:398-404`, `UnknownBindingResource`/`UnboundInput`) — a rename on either side is a load-time error, never a silent misconnection | GPU-proven end to end by every `pack_*.rs` test (the mismatch-rejection paths are unit-tested in `engine/src/exec.rs`'s own test module) |
| Combined image samplers | Supported | `"UniformConstant" if !storage_image => {}` path (`crates/engine/src/exec.rs:361`); descriptor type is always `COMBINED_IMAGE_SAMPLER` (`crates/vk-rt/src/exec.rs:487`) | GPU-proven |
| Per-input sampler filter (nearest/linear) | Supported | `Filter` enum, default nearest (`crates/pack-format/src/lib.rs:71-77`); manifest `filters = { name = "linear" }` per input, validated against declared inputs (`ManifestError::FilterWithoutInput`); two fixed samplers built once and shared (`crates/vk-rt/src/exec.rs:221-227`) | GPU-proven: `crates/testkit/tests/pack_filters.rs` (asserts the two channels diverge, so it fails if the filter table doesn't actually reach the sampler) |
| Mipmap filtering | Supported, for whole-chain reads only | A `<name>_mips` read is bound through one of two chain samplers (`sampler_chain_nearest`/`sampler_chain_linear`, `crates/vk-rt/src/exec.rs:544-569`) with `max_lod = LOD_CLAMP_NONE` and a mipmap mode that follows the declared filter (nearest snaps a fractional LOD to one level, linear blends the two around it). Every other read keeps the ordinary samplers, whose `max_lod = 0` is harmless on a single-level view. There is no manifest knob for the mipmap mode separate from the filter | GPU-proven: `pack_mips.rs` (clamping the chain sampler's LOD to 0, binding the level sampler for chain reads, or pairing a linear filter with a nearest mipmap mode each fail it; the last is caught by a probe column read halfway between two LODs) |
| Filter modes beyond nearest/linear (anisotropic, comparison samplers for shadow PCF) | **Missing** | Only the two ordinary samplers and the two chain samplers above ever exist; no `vk::SamplerCreateInfo` anywhere sets `anisotropy_enable` or `compare_enable` | Code-only |
| Storage images (compute read/write) | Supported | `storage_image` detection from `OpTypeImage`'s `Sampled` operand (`crates/pack-format/src/reflection.rs:161-166, 190-196`); wired only as a compute pass's sole declared output (`crates/engine/src/exec.rs:335-360`) | GPU-proven: `volumetric` pass in `pack_exec.rs` |
| Uniform buffers | Supported, but **exactly one**, engine-owned | Only the contract's `camera` block is wireable (`crates/engine/src/exec.rs:112`, `UnknownUniformBlock` rejects any other `Uniform`-class binding by name); still no manifest mechanism for a pack to declare its own `Uniform`-class block — see "Pack-declared constants" below for the mechanism that now covers the scalar/vector-constant use case instead | GPU-proven the camera block updates live: `pack_exec.rs`'s far-plane-swap assertion. The layer writes it inside each frame's command buffer (`PackExecutor::record_camera_update`), not from the host, so a frame recorded before the GPU ran the last one still reads its own camera: the same test records two frames with different cameras before submitting either |
| Push constants | Supported, for pack-declared scalar/vector constants | A pack lists `[[constant]]` entries in its manifest (name, type, default, min/max — `ConstantDecl`, `crates/pack-format/src/lib.rs:285-345`) and reads them from a `[[vk::push_constant]]` struct in its shader; reflection walks the SPIR-V type graph to recover each member's name, byte offset, and scalar/vector type with no `DescriptorSet`/`Binding` decoration involved (`PushConstantBlockReflection`/`PushConstantMember`, `crates/pack-format/src/reflection.rs:31-49`); the planner cross-checks every member's name and reflected type against the manifest, encodes the resolved values (defaults, or live overrides from the options menu) into one byte buffer per pass at the reflected offsets (`PushConstantsPlan`, `crates/engine/src/exec.rs:198-230`, wiring loop at `crates/engine/src/exec.rs:516-590`), and the executor builds a real `vk::PushConstantRange` per pass and calls `device.cmd_push_constants` before both `cmd_draw` and `cmd_dispatch` (`crates/vk-rt/src/exec.rs:546-563`, `993-995`, `1059-1061`). Correction to this doc's own earlier inference: a `PushConstant`-class SPIR-V variable carries no `DescriptorSet`/`Binding` decoration, so it never reaches `UnsupportedStorageClass` at all — it's invisible to the `bindings`-reflection path entirely, which is exactly why a dedicated `push_constants` reflection field (not a loosened match arm) was necessary. Size is capped at `PUSH_CONSTANT_BUDGET_BYTES = 128` (`crates/pack-format/src/lib.rs:121`), the Vulkan-guaranteed `maxPushConstantsSize` floor, so a conformant device never needs querying. Untrusted-manifest posture: unknown-name, duplicate-name, unnamed-member, wrong-type, and over-budget shapes are all named `WireError`/`ManifestError` variants rejected at load time, never silently miswired or truncated (`ManifestError::{UnknownConstantType, ConstantOutOfRange, DuplicateConstantName, ConstantNameCollidesWithCamera, ...}` in `crates/pack-format/src/lib.rs`; `WireError::{ConflictingPushConstantBlocks, PushConstantBlockTooLarge, UnnamedPushConstantMember, DuplicatePushConstantMember, UnknownConstant, UnsupportedConstantType, ConstantTypeMismatch, PushConstantMemberOutOfBounds}` in `crates/engine/src/exec.rs:127-165`) | GPU-proven: `crates/testkit/tests/pack_constants.rs` — a fixture pack scales its output by a declared constant and is run with two different manifest defaults, asserting the two renders diverge by exactly the predicted factor (so a test that silently defaulted to zero would fail), plus two more GPU-run tests proving a reflected-type mismatch and an undeclared member name are both rejected before the pipeline is ever built. Runtime *user-adjustable* values (as opposed to the manifest-declared default) are not wired yet — see below |
| SSBOs (`StorageBuffer`) | **Missing** | Same `UnsupportedStorageClass` path explicitly names `StorageBuffer` in its doc comment (`crates/engine/src/reflection.rs`/`exec.rs`) and in its own unit test (`rejects_hostile_binding_shapes`, `crates/engine/src/exec.rs:797-835`) | Unit-tested (rejection), never wired — no positive path exists |
| Multiple descriptor sets | **Missing** | `WireError::UnsupportedSet` rejects anything but `set = 0` (`crates/engine/src/exec.rs:97-102, 324-330`); one `vk::DescriptorSetLayout`/set per pass, period | Unit-tested (rejection) |
| Pack-supplied texture assets (noise, LUTs, sky textures, block-atlas-adjacent lookups) | Supported (PNG only, RGB/RGBA8, ≤4096×4096) | `PackManifest.textures: Vec<TextureDecl>` (`crates/pack-format/src/lib.rs:40`), each declaring a name, a pack-relative `file`, and a mandatory (no default) `color_space: Srgb \| Linear` (`crates/pack-format/src/texture.rs:49-77`); manifest `validate()` rejects bad/duplicate/builtin-colliding names and any path escaping the pack directory (`../`, absolute, backslash, `\\?\`/drive prefixes) purely by string shape (`crates/pack-format/src/lib.rs:164-208`). `packc`/`pack-compiler` decode PNG once at build time via the already-vendored `png` crate with an explicit byte-size limit (`png::Limits{bytes: MAX_TEXTURE_BYTES}`, 64 MiB — the same figure as `png`'s own default, `crates/pack-compiler/src/texture.rs:80-113`) and bounds-check the declared dimensions *before* allocating the decoded buffer (`validate_dimensions`, `crates/pack-format/src/texture.rs:29-38,121-141`); a symlink-based directory escape is caught by canonicalizing both the pack dir and the resolved file and requiring a prefix match (`crates/pack-compiler/src/texture.rs:45-61`), catching what the manifest's string-only check in `pack-format` can't see. The artifact ships one `<name>.texture` container per declared texture — a trivial 13-byte-header + raw-RGBA8 format (`encode`/`decode`, `crates/pack-format/src/texture.rs:142-197`) — so the load-time path (`crates/engine/src/pack.rs:174-195`) only ever re-parses and bounds-checks that flat container; no image decoder ever runs against untrusted load-time bytes, and a manifest/container color-space disagreement is rejected outright (`ReloadError::TextureColorSpaceMismatch`, `crates/engine/src/pack.rs:55-62,186-193`). A declared texture is wired into the pass graph as a read with no writer (`PassGraph::add_external`, `crates/engine/src/lib.rs:66,82-85,121`) and appears in `ExecutionPlan.pack_textures` only if some pass actually samples it by name (`crates/engine/src/exec.rs:193,286-288,429-430`); a pass that tries to *write* one is a load-time `WireError::WritesPackTexture` (`crates/engine/src/exec.rs:87,287`). The executor creates one `vk::Image` per sampled texture (`R8G8B8A8_SRGB` or `_UNORM` depending on the declared color space, `crates/vk-rt/src/exec.rs:114-131`), uploads it once via a host-visible staging buffer and a one-time command submission (`upload_pack_texture`, `crates/vk-rt/src/exec.rs:510-725`), and binds it as an ordinary `COMBINED_IMAGE_SAMPLER` alongside every other input — all allocations go through the same shared `gpu-allocator` instance as everything else (`crates/vk-rt/src/exec.rs:380-386` calls it, `PackExecutor::destroy` frees it at `crates/vk-rt/src/exec.rs:1415-1419`), never a dedicated `vkAllocateMemory`. Hostile-input handling (oversized dimensions, decompression-bomb byte limits, path/symlink escapes, truncated/bad-magic/wrong-length containers, non-PNG or corrupt PNG bytes) is unit-tested in `pack-format`/`pack-compiler`/`engine` and fuzzed (`crates/pack-format/fuzz/fuzz_targets/pack_texture.rs`, targeting `texture::decode`) | GPU-proven: `crates/testkit/tests/pack_textures.rs` — `pack_texture_content_reaches_the_sampler` asserts a 2×2 four-distinct-color texture's exact bytes come back through a real sampler (not a fallback, not a misconnected binding); `srgb_and_linear_textures_produce_different_sampled_values` asserts two textures with *identical stored bytes* but different declared `color_space` produce sampled values that diverge by construction (the hardware sRGB EOTF), matching the Vulkan-spec formula within a few counts; `a_malformed_texture_file_is_rejected_without_crashing_the_compiler` asserts a non-PNG file is rejected as a typed `CompileError`, wrapped in `catch_unwind` to prove no panic. What's *not* GPU-proven: symlink-escape rejection and dimension/byte-limit rejection are unit-tested (`pack-compiler`/`pack-format`, no GPU needed for a rejection that never reaches a device), and the fuzz target has not been run for a sustained corpus-building session (it builds and passes a smoke `cargo check`, but no coverage-guided run has been recorded) |

The SSBO/multi-set gaps aren't oversights waiting for a small PR — they're
enforced by an explicit rejection list (`UnsupportedStorageClass`,
`UnsupportedSet`) with its own unit tests, so the engine *actively* refuses a
shader that tries either rather than silently miswiring it. That's a
deliberate "reject unknown shapes at load time" posture (consistent with
the project's build-time-safety thesis), but it does mean supporting them
is real, scoped engine work, not just "turn on a code path." Push constants
used to be on this list too (a plain `[[vk::push_constant]]` struct hit
`UnsupportedStorageClass`, or so this doc claimed — see the correction in
the "Push constants" row above); they're now a supported, manifest-declared
mechanism for pack constants specifically, built and proven the same way
everything else in this document is.

**Pack-declared constants.** The new `[[constant]]`
manifest mechanism closes the "no way to ship a quality slider or strength
setting" gap named at the top of this document: a pack
author can now declare a named, typed, range-checked constant and read its
default in a shader, wired through push constants end to end and
GPU-proven. A settings surface now changes it after load: the shim's
options menu (see [The Options Menu](../pack-authors/options-menu.md))
sends overrides over the layer's control channel
(`crates/vk-layer/src/pack_control.rs`, `set_constant`), and at the next
composite trigger `PackCompositor::apply_constant_overrides`
(`crates/vk-rt/src/compositor.rs`) re-encodes them, clamped to each
`ConstantDecl`'s `min`/`max`, and `refresh_push_constants` pushes the new
bytes without rebuilding the plan. `crates/testkit/tests/pack_constants.rs`
GPU-proves a changed override reaches the shader. Converting `packs/ferrous`'s existing `static const`
shader tunables onto this mechanism has since been done, partially and
deliberately: `AO_STRENGTH`, `AO_RADIUS`, `AO_INTENSITY` and
`BLOOM_INTENSITY` are now `[[constant]]`
entries in `packs/ferrous/pack.toml`, each a single scalar tunable with an
obvious default that gates a purely cosmetic effect, exactly the profile
this paragraph used to predict as a good first candidate. `BLOOM_THRESHOLD`
and `BLOOM_KNEE` (the "threshold constants" this paragraph used to lump in
with `BLOOM_INTENSITY`) and `NORMAL_EDGE_THRESHOLD` stayed `static const`
on purpose, not as an oversight: they're calibrated against a correctness
test (`ferrous_ao_blur_does_not_bleed_across_a_silhouette`'s
`leak_fraction < 0.01` bound, in the edge-threshold case) or shape the
bloom prefilter's threshold curve rather than dial a cosmetic strength, so
exposing them as a runtime-adjustable range would risk a setting that can
silently break a test the pack ships with. See `packs/ferrous/pack.toml`'s
own "Pack-declared constants" comment for the full per-constant reasoning.
The menu reads their labels, ranges and the pack's profiles from
`pack.toml`, so these are now live settings, not manifest-time defaults.

The texture-asset gap — previously the single most consequential blocker for
porting *any* real pack, since nearly every Iris/OptiFine-lineage pack ships
at least a blue-noise or dithering texture, and many ship LUTs for color
grading, sky gradients, or precomputed scattering — is now closed for the
common case: a pack can declare and sample its own PNG assets end to end.
What remains scoped-out rather than "missing": only PNG is decoded (no
`.dds`/`.ktx`/basis-universal, no HDR/float formats), pack textures are
uploaded single-level (mip chains exist for intermediates only; there is no
mipmap generation for an asset), there is no texture-array/cubemap support, and no shader pack in this repo
(`packs/ferrous`, `packs/reference`) has actually been converted to use a
real asset yet — e.g. `packs/ferrous`'s SSAO pass still uses a
procedural/no-texture noise source rather than a real blue-noise PNG, which
would be the natural first consumer of this feature and a good way to
exercise it against a real pack before a third-party port.

## Per-frame state (`CameraUniforms`, `crates/contract/src/lib.rs:308-364`)

The entire per-frame contract a pack shader can read is this std140 block
(`crates/contract/src/lib.rs:394-424` for the exact field/offset table).
`packs/reference` still declares only the original 9-scalar, 48-byte prefix
(wired into shaders as `ConstantBuffer<Camera> camera` at binding 7,
`packs/reference/shaders/common.slang:16-34`) — the matrix fields below exist
on the wire and are real, but adopting them into `packs/reference` is a
separate, not-yet-done task. `packs/ferrous` declares the full block
(`packs/ferrous/shaders/common.slang`) and reads `view_matrix`,
`projection_matrix` and `inverse_projection_matrix`; it now reads
`previous_view_projection_matrix` too, to reproject its own temporally-
accumulated ambient occlusion (`common.slang`'s `reproject_to_previous_frame`,
consumed by `ao_temporal.slang` — see the "Temporal capability" section
below for what that does and does not correct for). It now reads
`camera_world_position` and `previous_camera_world_position` as well, though
only as a pair: their difference is one frame of camera translation, which is
what makes that reprojection exact for a camera that moved rather than only
for one that turned (see the field table below for what each one is for):

| Field | Real or placeholder | Evidence |
|---|---|---|
| `sun_direction: float3` | **Real, but 2D-derived** | `CameraPublisher.java` computes it from Minecraft's `EnvironmentAttributes.SUN_ANGLE` as `sunX = -sin(angle), sunY = cos(angle), z = 0.0` (`shim/fabric/src/main/java/io/ferridian/shim/CameraPublisher.java`) — a single horizon-plane angle, not a full 3D world-space sun vector; there's no azimuth/day-night horizontal rotation term, so the sun never moves off the one great circle this formula describes |
| `time_seconds: f32` | Real | `level.getDefaultClockTime() / 20.0f` — the world clock, published live |
| `near_plane` / `far_plane: f32` | Real | `Camera.PROJECTION_Z_NEAR` and `effectiveRenderDistance * 16 * 4.0` (vanilla's classic far-plane margin), published live |
| `sun_view_direction: float3` | **Real** | The same sun vector rotated into view space (+X right, +Y up, −Z forward) by the camera's own orientation, published live: `CameraPublisher.java` projects the world sun onto `Camera.leftVector()/upVector()/forwardVector()`, the world-space images of the view-space axes. Verified against `Camera.getViewRotationMatrix` on the real 26.2 client jar (worst component error 1.2e-07 over eight poses × five sun angles), and live — with the clock frozen, turning the player rotates this vector rigidly while `sun_direction` stays fixed and the elevation component is preserved |
| `view_matrix: float4x4` | **Real** | World -> view, rotation only (Minecraft renders camera-relative, so there is no translation to carry). `CameraPublisher.java` publishes `camera.getViewRotationMatrix` verbatim — the same call `sun_view_direction` already trusts. Row-major on the wire (`ferridian_contract::Mat4`'s doc); shaders must call `mul(v, M)`, vector argument first, not the HLSL-idiomatic `mul(M, v)` — see that doc and `crates/testkit/tests/pack_camera_matrices.rs` for why the argument order is load-bearing here |
| `projection_matrix` / `inverse_projection_matrix: float4x4` | **Real** | Built from live fov/aspect/near/far with the reversed-Z convention `game_depth` actually uses (`ferridian_contract::perspective_reversed_z`/`_inverse`) — deliberately *not* Minecraft's own `Projection.getMatrix()` forwarded as-is, since that is non-reversed and would be inconsistent with `game_depth` |
| `previous_view_projection_matrix: float4x4` | **Real, one frame behind** | `projection_matrix * view_matrix` from the previous publish — the Tier 2 reprojection prerequisite, and now consumed: `packs/ferrous/shaders/common.slang`'s `reproject_to_previous_frame` uses it to find where this frame's surface sat on screen last frame, for `ao_temporal.slang`'s history blend. Rotation-only, like `view_matrix` and for the same reason; the translation it cannot carry is published separately as `previous_camera_world_position` below, and the two together make that reprojection exact rather than approximate |
| `camera_world_position: float3` | **Real** | `Camera.position()`, published live; float32, so subject to the same precision ceiling every Iris/OptiFine-lineage pack's `cameraPosition` uniform already lives with far from origin |
| `previous_camera_world_position: float3` | **Real, one frame behind** | `Camera.position()` from the previous publish, remembered by `CameraPublisher.java` the same way `previous_view_projection_matrix` is (and seeded with the current position on the first frame, so the first frame's translation delta is zero rather than a teleport from the origin). This is what lets a pack restate a this-frame-relative offset as a last-frame-relative one — add `camera_world_position - previous_camera_world_position` — before pushing it through the rotation-only previous view-projection. **Consumers should subtract the two and use the difference, never reconstruct an absolute world position and subtract a camera position out there**: the difference is one frame of camera motion and keeps its significant figures at world coordinates where the two float32 absolutes have already lost theirs |
| `eye_in_water: f32` | **Real** | What the camera's eye is inside: 0 air, 1 water, 2 lava, 3 powder snow (`ferridian_contract::eye_in_water`), from `Camera.getFluidInCamera()`, published live; Iris's `isEyeInWater`. It sits in the 4-byte tail of `previous_camera_world_position`'s std140 slot (offset 332), so it takes no space of its own. `packs/ferrous`'s `camera.slang` uses it for the underwater wobble, lava shimmer and powder-snow frost (`ferrous_eye_in_water_distorts_the_view_only_when_submerged`) |
| `jitter: float2` | **Real (Fabric), zero elsewhere** | The sub-pixel offset the shim rasterised this frame's world with, in pixels (+x toward increasing `uv.x`, +y toward increasing `uv.y`, which is up in the view: the game stores its target bottom row first): the sample at pixel centre `c` saw the scene at `c - jitter`. The Fabric shim's `TemporalJitter` cycles the first eight Halton (2, 3) points when the selected pack's `TAA_JITTER` option is on and the layer runs its post chain; otherwise, and always on NeoForge (no geometry stage), it is zero. Every matrix above stays unjittered, so reprojection is unaffected and a still camera has no motion; only a temporal resolve that un-jitters its input (`packs/ferrous/shaders/aa_temporal.slang`) should read it. GPU-proven by `ferrous_aa_converges_a_jittered_still_frame_toward_supersampled` (`pack_ferrous.rs`) |

GPU-proven end to end (real `slangc` compile, real device, no seam mocked):
`crates/testkit/tests/pack_camera_matrices.rs` reconstructs absolute
world-space position from `game_depth` alone using exactly these four matrix
fields plus `camera_world_position`, with a deliberately-asymmetric camera
pose chosen so a transposed or miswired matrix moves the answer by tens of
world units rather than by rounding noise. Transport of all fields through
the real shim -> layer JNI boundary is proven separately by
`crates/vk-layer/tests/camera_transport.rs` (a real JVM, the real generated
`NativeBridge`, all 79 std140 floats round-tripped).

Placeholder fallback: `CameraUniforms::placeholder()` (`crates/contract/src/lib.rs:470-501`) is used for the one frame before the shim's first publish reaches the layer (`crates/vk-rt/src/compositor.rs:468-473`) and throughout every engine/vk-rt unit and GPU test that doesn't run the real shim. Its camera pose is the identity (looking down world −Z), so its matrices are real-shaped but describe a fixed, arbitrary pose rather than any actual frame.

**What a pack categorically cannot know today** (none of these exist anywhere
in `CameraUniforms`, the wire transport, or the shim):

- Player look direction as such, beyond what the matrices above encode.
  `sun_view_direction` remains the one place a *single direction's* worth of
  camera orientation reaches a pack cheaply (no matrix math needed just to
  find the sun), but the shader author working with the full `view_matrix`
  can now recover yaw/pitch themselves if they need to
- Biome, weather state (rain/thunder), or any per-biome color (fog color,
  sky color, water tint)
- Time of day as a *phase* (dawn/day/dusk/night) beyond the raw sun angle —
  a pack has to derive it itself from `sun_direction.y`
- Lightmap coordinates/values (block light vs. sky light) — Minecraft's own
  lightmap texture is not among the tapped images
- Frame index / random seed for a pack's own noise dithering
- Screen resolution as a uniform (inferable from `SV_Position`/texel
  coordinates and `GetDimensions()`, but not published as a scalar)

## What the layer actually taps

The interception model (`crates/engine/src/frame.rs`, `crates/vk-rt/src/compositor.rs`, `crates/vk-rt/src/tap.rs`):

| Capability | Status | Evidence | Proof |
|---|---|---|---|
| Classifying game render passes by debug-utils label | Supported | `PassObserver` (`crates/engine/src/frame.rs`), 10 `GamePassKind` variants (`crates/contract/src/lib.rs:20-33`) | Unit-tested; classification against a *live* 26.2 client is asserted true in README (real per-frame terrain/translucent/sky/entities/gui counts) — not a `testkit` GPU test, so call this "live-verified, not CI-gated" |
| Real anchors for `Sky`/`Terrain`/`Entities`/`Translucent`/`Gui` | Supported | `Contract::current()`'s `anchor()` function (`crates/contract/src/lib.rs:181-196`) | Live-verified (harvested from a real 26.2 client, per README) |
| Anchors for `BlockEntities`/`Particles`/`Weather`/`Hand` | **Missing** | Same function, `todo/{kind}` placeholder strings (`crates/contract/src/lib.rs:190-194`) — these pass kinds are never actually classified against a real game, they fall through to `Unknown` | Honestly documented as untested in the README itself |
| Compositing point | Supported, but singular | `composite_trigger(kind) == GamePassKind::Translucent` only (`crates/engine/src/frame.rs:107-109`) — there is exactly one point in the frame where a pack ever runs | Live-verified on real frames (README) |
| Tappable images | **Only 2, ever** | `source_for()` matches exactly `"game_color"`/`"game_depth"`, everything else returns `None` (`crates/vk-rt/src/compositor.rs:77-83`) | GPU-proven the tap-and-copy mechanics work: `pack_exec.rs` (via `testkit`'s synthetic-frame path, not the real layer) |
| Material/albedo, normals, specular/roughness, block ID, entity mask | **Missing** | Not tapped — Minecraft's Vulkan renderer doesn't currently expose these as separate render targets the layer could tap even if it wanted to (the whole scene is composited into one color attachment before the layer ever sees it, per README's real-frame pass-order trace) | Inferred from the README's pass-order documentation; not something code can prove or disprove further without a Blaze3D internals change |
| Sky/cloud separation | **Missing** | The README's own real-frame trace states clouds and translucent-entity draws happen into the *same* attachment, and **after** the `composite_trigger` point — a pack's output is drawn over by clouds/translucent entities, not the other way around, and there is no separate sky/cloud tap at all | Documented finding from the live-client run (README lines ~201-209) |

This is the crux of the "screen-space only" ceiling: the layer taps one
already-composited color image and one depth image, at one point per frame,
from whichever pipeline Minecraft happened to render last before
translucent geometry. There is no per-material, per-object, or per-layer
separation available to a pack at any layer of this stack — not because the
engine chooses not to expose it, but because Blaze3D's Vulkan path doesn't
produce it as a separate resource in the first place (composited straight
into the swapchain-bound color attachment, per the README's traced pass
order).

### What that ceiling costs a depth-only normal, measured

The one consequence packs hit hardest is normal reconstruction, so it is
worth recording how far depth alone can actually be pushed — the answer
turned out to be further than assumed, and the limit is not where it looked.

Both packs rebuild a surface normal from `game_depth` because there is no
normal to read. Across an alpha-tested cutout edge the depth derivative is a
discontinuity rather than a slope, which is the black speckle through foliage
the README tracks. A guard that samples explicit neighbours and takes the
near side of the jump fixes most of it; what was left over, measured on a
deterministic per-pixel cutout fixture, was **entirely** the guard's own
bail-out path — it rejected 41.25% of leaf pixels, while the pixels it did
reconstruct scored a leaf-luma standard deviation of exactly 0.000. Searching
three texels out before abandoning an axis, and abandoning one axis at a time
rather than both, takes the rejected population to zero on that fixture.

So the reachable limits of depth-only reconstruction, as measured rather than
assumed:

| Question | Answer | Evidence |
|---|---|---|
| Can the guard's discontinuity threshold be fooled by distance? | **No** | A pixel's perspective footprint is `2 * z * texel` and the threshold is proportional to `z`, so the maximum admitted slope has no depth in it. Rendering a graded cutout fixture a hundredfold further away leaves the accept/reject decision unchanged on every pixel (`crates/testkit/tests/pack_exec.rs`) |
| Can a leaf's true orientation be recovered? | **No — structural** | Depth records the plane a run of cutout pixels lies in, never which way the quad faces. A leaf and a wall at the same distance are identical to any technique built on this tap. Needs the missing normal/material tap above |
| Can reconstruction noise be filtered out? | **Spatially and temporally, both measured** | Spatial filtering is entirely within a pack's reach and `packs/ferrous` does it: `ssao` feeds a cross-bilateral `ao_blur_h`/`ao_blur_v` pair that weights each tap by linear-depth agreement on the same edge model the AO pass reconstructs with, and `ao_temporal` reads the filtered mask. Measured on the pack's cutout comb, within-row luma spread fell 0.98 -> 0.57 with zero measured bleed across a depth step (`crates/testkit/tests/pack_ferrous.rs`). Temporal accumulation is no longer just a substrate — ferrous spends it on the AO estimate (`ao_temporal.slang`), and the effect is measured, not asserted: tracking a fixed set of comb pixels across independent, unaccumulated frames gives a mean per-pixel temporal standard deviation of 0.475 luma; the *same* pixels, same twenty-four `time_seconds` draws, sampled from a persistent executor's already-converged accumulator instead, give 0.088 — an 81.5% reduction (ratio 0.185), close to the `HISTORY_WEIGHT = 0.9` EMA's own theoretical floor of `(1-w)/(1+w) ≈ 0.053` in variance, `≈0.23` in standard deviation (`ferrous_ao_temporal_accumulation_reduces_noise`, `crates/testkit/tests/pack_ferrous.rs`). This is *temporal* noise (how much one pixel moves frame to frame), deliberately distinct from the spatial (within-row) measurement above — a first attempt at this test reused the spatial metric and found no reduction, because most of that metric's spread turned out to be a deterministic per-column reconstruction bias tied to the comb's own alternating-column geometry, not frame-to-frame sampling noise; a bias that repeats identically every frame is exactly what accumulation cannot remove, and the fix was measuring the right quantity, not the shader |

The middle row is the real ceiling and it is the one the engine roadmap has
to care about. The first row is a suspicion that measurement refuted, kept
here so it is not re-raised. The third is now closed inside the pack, for a
camera that only rotates or moves slowly — see the "Temporal capability"
section immediately below for the reprojection this rests on and its
camera-motion-only ceiling.

## Temporal capability

| Capability | Status | Evidence |
|---|---|---|
| Reading the previous frame's output | **Supported (own resource only)** | A pass declares `history = ["name"]` (a subset of its own `outputs`, never `swapchain`) and any pass reads `prev_name` as an ordinary sampled binding (`PassDecl::history`, `crates/pack-format/src/lib.rs:248`; the reserved `prev_` prefix and `history_read_name`, `crates/pack-format/src/lib.rs:60-64`). The engine wires `prev_name` as an unconditionally-available external resource so it never trips cycle detection (`graph_from_manifest`, `crates/engine/src/pack.rs:112-121`), and the executor backs it with a genuine second physical image per history resource, not a same-image reinterpretation (`HistoryBuffer`, `crates/vk-rt/src/exec.rs:250`). **GPU-proven**: `crates/testkit/tests/pack_history.rs` runs a real accumulate-then-present pack across 8 real frames on a real device under validation and checks the exact predicted running total, and reads back after *every* frame in a second test to prove the sequence grows by exactly one increment per frame rather than plateauing (the signature of a broken or absent flip) |
| History/ping-pong buffer mechanism | **Supported (single generation, no resize handling)** | Two images per declared history resource (`IntermediateDecl::history`, `crates/engine/src/exec.rs:269`; `BindingPlan::history` distinguishes a `prev_` read from an ordinary read of the same resource name, `crates/engine/src/exec.rs:186`). Both images are cleared to `(0,0,0,0)` once at creation so frame one reads a defined sentinel rather than driver garbage (`PackExecutor::clear_history_pair`, `crates/vk-rt/src/exec.rs:815`), and which physical image is "current" flips once per `PackExecutor::record` call, after every pass in that frame's schedule has been recorded (`PackExecutor::history_current`, `crates/vk-rt/src/exec.rs`). Cost is scoped to packs that actually declare history: a pass gets a second descriptor set / framebuffer / compute dispatch only when it actually touches a history resource (`pass_touches_history`, `crates/vk-rt/src/exec.rs:109`), and the descriptor pool is sized accordingly rather than doubled unconditionally. **Not handled**: a resolution change or pack reload rebuilds the whole `PackExecutor` from scratch (same as every other resource), so history is invalidated — correctly, since there is nothing meaningful to carry over across a resize — but this is by construction/absence rather than an explicitly tested code path. **Code-reviewed, not separately GPU-proven**: the pool-sizing and cost-scoping logic itself has no dedicated GPU test beyond the history fixture pack exercising one history resource; the synchronization argument below is the part most load-bearing and least visually obvious if wrong |
| Camera reprojection (history against *this* frame's camera) | **Supported, camera-motion only, exact — GPU-proven** | `previous_view_projection_matrix` and `previous_camera_world_position` (see the per-frame-state table above) plus this frame's `view_matrix`/depth are enough to find where a surface sat on screen last frame, exactly, for rotation and translation alike. `packs/ferrous/shaders/common.slang`'s `reproject_to_previous_frame` implements this, and `ao_temporal.slang` uses it for two things: reading history from the *right* pixel instead of this frame's own uv, and disocclusion rejection — comparing the depth this reprojection expects against what `ao_temporal_depth.slang` actually stashed there last frame, falling back to this frame's own estimate (no history contribution at all) when they disagree by more than `ao_edge_limit`, this pack's one shared same-surface test. **GPU-proven** three ways. `ferrous_ao_temporal_rejects_history_on_disocclusion` (`crates/testkit/tests/pack_ferrous.rs`) removes a seated object between frames (revealing the ground behind it) under a real camera yaw and shows the newly-visible region matches a historyless control to the pixel (measured gap 0.00 luma, against a 4.95 luma gap between the occluded and unoccluded ground truths). `reprojection_lands_on_the_right_surface_when_the_camera_translates` (`crates/testkit/tests/pack_camera_reprojection.rs`) reprojects over an analytic ground plane and checks where it landed against where that plane actually was as seen from last frame's camera — a ground truth the shader has no access to — measuring a mean landing error of 1e-5 blocks with the previous position published, against 0.33 / 1.10 / 4.39 blocks for camera moves of 0.3 / 1.0 / 4.0 blocks with it withheld. `ferrous_ao_temporal_keeps_history_across_a_translating_camera` (`pack_ferrous.rs`) takes the same question through the whole pack over a ray-cast scene, and measures history retention rising from 40.6% to 76.9% of the frame across a 0.8-block camera move |
| Per-object motion vectors | **Missing** | Not produced by the layer (Blaze3D doesn't expose them per the README's trace) and not a `CameraUniforms` field. This is the ceiling the row above cannot lift: camera reprojection corrects for the *camera's* motion only, and has no way to distinguish "the camera moved" from "the thing I'm looking at moved" — an entity that walks across the frame carries no per-object motion vector, so its accumulated history reprojects as if it were part of the static world and will visibly ghost/smear behind it for a few frames while the EMA catches up. Stated plainly in `packs/ferrous/shaders/ao_temporal.slang`'s own doc comment as a permanent limitation of screen-space-only reprojection in an engine with no per-object motion vectors, not a bug to chase inside the pack |

The previous-frame-output gap is closed for a pack's *own* resources: a pack
can now declare "give me last frame's `lit` image" for something it itself
wrote, which is what TAA, temporal AO/GI denoising, and accumulated
volumetrics all fundamentally need. Reprojection against the *camera's own*
motion is now closed too (the row above) — `packs/ferrous` is the first pack
in this repo to spend it, on its AO estimate. What is still missing, and
still blocks a faithful port of a pack like Photon, is *per-object* motion:
there are no per-object motion vectors anywhere in the contract, so a pack
can correct a history buffer for the camera turning or moving but not for
anything that moved independently of it. Naive accumulation with camera
reprojection but no per-object motion vectors is usable for static geometry
under any camera motion the reprojection's rejection can catch a bad
approximation on, and for effects whose signal doesn't need per-pixel object
motion correction, but a moving entity will still ghost — see the row above.

**Synchronization, briefly** (see `crates/vk-rt/src/exec.rs`'s
`build_graphics_pipeline` for the full argument in comments): a history
resource's write this frame is a write-after-read hazard against last
frame's `prev_` samplers of that same physical image, on top of the
ordinary write-after-write hazard the executor already guarded for every
resource. The graphics entry subpass dependency is widened to source from
`FRAGMENT_SHADER | COMPUTE_SHADER` reads (not just `COLOR_ATTACHMENT_OUTPUT`
writes) whenever a pass's own output is history; the compute acquire barrier
already sourced from both shader stages unconditionally, so it needed no
change. This rests on Vulkan's per-queue submission-order guarantee between
successive `vkQueueSubmit` calls on the same queue — `testkit`'s GPU tests
happen to fence-wait after every single frame, which would mask a missing
barrier by full CPU-side serialization alone, so the dependency's presence
is verified by code review and the Vulkan validation layers (which did not
flag anything across the whole existing GPU suite, including the new
history tests) rather than by a test specifically engineered to fail
without it.

## Shadow maps

> **Update (26.3):** this section describes the post chain on its own. The
> Fabric shim's geometry stage now renders a real sun shadow map and hands it
> to the pack's GLSL core-shader overrides (see
> [Geometry Shaders](../pack-authors/geometry-shaders.md)); `ferrous` uses
> it. A post pass still cannot sample that shadow map.

**Screen-space is a stated limitation, not a stylistic choice.** The
reference pack's own shader comments say so directly:

- `shadows.slang:3-4`: "This produces the shadow term the deferred and
  volumetric passes consume; **real cascaded shadow maps arrive once the
  layer taps the game's own shadow pass**."
- `volumetric.slang:4-5`: "Height falloff and froxel scattering land once
  world-space transforms are available from the contract."

There is no engine-side mechanism today for:
- Rendering the scene from the sun's point of view (no light-space
  view/projection anywhere in the contract, and no way to rasterize real
  geometry at all — see the "pass kinds" table above)
- A depth-only shadow-map render target (no depth-output attachments — see
  "render targets" above)
- Cascades / multiple shadow-map splits

`packs/reference`'s `shadows` pass is a 12-step screen-space ray march
against `game_depth` (`shadows.slang:12-43`) — a contact-shadow approximation
that only occludes against geometry already visible in the depth buffer, the
classic screen-space-shadow failure mode (nothing off-screen or behind the
camera can occlude). It works and is GPU-proven (`pack_exec.rs`), but it is
categorically not what "shadow maps" means to a shader-pack author coming
from Iris/OptiFine, where `shadow`-stage programs render the whole
shadow-casting scene from the sun.

## Pass ordering / conditionals

| Capability | Status | Evidence |
|---|---|---|
| Static, dependency-derived schedule | Supported | `PassGraph::execution_order()` runs Kahn's algorithm over reader/writer edges, ties broken by insertion order for determinism (`crates/engine/src/lib.rs:81-153`); declaration order in the manifest is irrelevant, the real schedule comes from the resource graph (proven by `graph_reorders_manifest_declaration_order`, `crates/engine/src/pack.rs:220-235`) |
| Cycle / multiple-writer / dangling-read detection | Supported | `GraphError` variants, unit-tested exhaustively (`crates/engine/src/lib.rs:155-234`) |
| Conditional passes (author-time settings toggling a branch) | **Missing** | The manifest has no conditional/feature-flag construct; every declared pass always runs |
| Iteration (e.g. N-tap blur passes, a variable-length bloom chain) | **Missing** | No loop/repeat construct in `PassDecl`; a pack wanting a 5-tap blur has to declare 5 literal passes. `ferrous`'s bloom pyramid is eleven literal passes, each with its own small shader file, because descriptors bind by name and a pass cannot take its level as a parameter |
| Mip chains / downsample pyramids | Supported | Covered above under render targets. Each level is its own resource name, so the ordinary dependency sort schedules a pyramid level by level with no mip-specific ordering code; only a whole-chain (`_mips`) read is expanded to depend on every level (`crates/engine/src/pack.rs:123-133`, unit-tested there) |

This is a real static DAG, correctly and safely scheduled — good
foundations — but it's a fixed graph resolved once per hot-reload
generation, not something a pack can shape at runtime (no user settings
toggling optional passes, no data-driven pass counts).

## Hot reload

| Capability | Status | Evidence | Proof |
|---|---|---|---|
| Source-change detection → rebuild → atomic publish | Supported | `SourceSnapshot::scan`/`changes_since` (`crates/pack-compiler/src/serve.rs:39-91`), atomic `generation` file via write-temp+rename (`write_generation`, `serve.rs:96-107`) | Unit-tested (`serve.rs`'s own tests) |
| Engine consuming a new generation exactly once, torn-read guarded | Supported | `PackWatcher::poll()` (`crates/engine/src/pack.rs:184-206`) re-reads `generation` after loading and discards on mismatch | GPU-proven: `crates/testkit/tests/pack_reload.rs` puts every reloaded module through a real device under validation |
| Swapping a running compositor between frames | Supported | README describes a hot-swapped generation flipping the very next frame on the real loader, and a corrupt generation being rejected while the old one keeps running | Live-verified on the real loader (README), not a `testkit` GPU test — the compositor's own build-and-swap logic (`PackCompositor::record_over`, `crates/vk-rt/src/compositor.rs:175-222`) is what's exercised |
| What *isn't* covered | — | Hot reload rebuilds the whole pack from scratch every generation (`compile_pack` recompiles every pass, `crates/pack-compiler/src/lib.rs:112-169`) — there's no incremental/per-pass recompilation, and a restarted `packc serve` renumbers from generation 1 even though a running watcher may have already consumed higher numbers (documented gotcha in the README's real-game-harness recipe) | Documented limitation, not a bug being tracked |

Hot reload is one of the most solid, well-proven parts of the stack — it's
the one area with both a unit-test suite *and* a real-device GPU round-trip
*and* a live-loader demonstration.

## What this means for porting a real pack

`overhaul.md` §6 names Photon (sixthsurge) as the primary v1 port candidate:
a modern, clean deferred-architecture GLSL pack with volumetrics, colored
lighting, SSR, and temporal upscaling. Held up against the matrix above,
here's the honest read.

**Iris/OptiFine-lineage packs assume a program model this engine does not
have yet.** That ecosystem is built around `gbuffers_*` programs that
rasterize real, per-material game geometry into a multi-target G-buffer
(albedo, normal, specular/PBR, sometimes lightmap and entity data), a
`shadow` program that rasterizes the scene from the sun into a real shadow
map, and `composite*`/`deferred*` post-processing programs chained with
mip-chain blurs, all reading dozens of engine-supplied uniforms (view and
projection matrices and their inverses, previous-frame matrices for
reprojection, player position, biome/weather/time-of-day, the lightmap) and
often the previous frame's own output for temporal accumulation.

Ferridian today gives a pack exactly one composited color image, one depth
image, and four scalars — the post-processing tail of that pipeline, with
none of the `gbuffers_*`/`shadow` stages that produce the G-buffer and
shadow map those post passes normally consume.

**Concretely, by class of pack:**

- **Pure screen-space post-processing packs** (tone mapping / color grading
  / vignette / screen-space contact shadows and AO / simple fog over
  depth) — **portable now**, close to as-is. This is exactly the shape of
  `packs/reference` itself: fullscreen graphics + compute passes over
  `game_color`/`game_depth`, no G-buffer, no shadow map, no temporal state.
  Expect a real pack in this class to need only binding renames and shader
  syntax porting (GLSL→Slang) to fit the manifest's name-resolution model.

- **Classic deferred packs with a real G-buffer, sun shadow maps, and
  volumetrics keyed off world-space positions** (Photon, Complementary,
  BSL, Bliss — i.e. essentially every well-known pack named in `overhaul.md`
  §6) — **not portable as designed; needs real engine work first**, in at
  least three independent, non-trivial areas:
  1. A way to rasterize real per-material geometry into multiple targets
     (a true `gbuffers_*` equivalent) — currently impossible, not just
     unsupported (no vertex input state, no manifest concept of a mesh
     pass).
  2. A sun-space shadow-map pass (light-space matrices in the contract, a
     depth-output render target, geometry rasterization again) — currently
     impossible for the same reason plus the missing light-space transform.
  3. Temporal reuse — **partially closed**: a pack can now declare a
     history/ping-pong resource and read its own previous frame (see
     "Temporal capability" above), but previous-frame matrices for
     reprojection are still entirely absent from the contract, so
     accumulation without motion correction is what's available today.

  The first two are each still a multi-week engine effort on their own (new
  manifest fields, new `WireError` cases, new executor image-lifetime and
  barrier logic, new contract fields threaded through the shim, plus the
  testkit coverage this project holds itself to for anything device-facing).
  Reprojection (finishing #3) is smaller — a contract/uniform addition and
  the shader-side math, not a new executor resource class — but still real
  work. Photon specifically also leans on temporal
  upscaling as a first-class feature (per `overhaul.md` §6's own
  description), which makes it a poor *first* real-pack port target even
  after the G-buffer and shadow-map work lands — it exercises the temporal
  gap hardest of all the named candidates.

- **Packs relying on their own texture assets** (any pack shipping a
  blue-noise/dither texture or a color-grading LUT — which is nearly all of
  them, including simpler screen-space ones) — **no longer blocked**: a pack
  can declare a PNG texture and sample it by name (see the resource-binding
  table above). The remaining gap for a real port is only format breadth
  (PNG only, no `.dds`/`.ktx`/HDR) and that no pack in this repo has been
  converted to consume the feature yet — `packs/ferrous`'s SSAO pass, for
  one, still rotates a fixed sample pattern per pixel instead of dithering
  against a real blue-noise texture (`packs/ferrous/shaders/ssao.slang:204-214`),
  which would be a natural, low-risk first user of this feature.

**What would make a port outright impossible, not just laborious**, if
nothing changes: nothing found in this audit is architecturally
impossible — the engine's pass-graph, reflection, and executor design look
general enough to grow into all three gaps (mesh rasterization, shadow
maps, temporal buffers) without a rewrite. The one real ceiling is
upstream, not in this codebase: **the layer can only tap what Blaze3D's
Vulkan backend actually renders as a separate resource**, and today that's
one composited color+depth pair per frame (per the README's live pass-order
trace). If Minecraft's Vulkan renderer never exposes per-material/normal
buffers or a native shadow pass as separately tappable resources, then
*any* screen-space reconstruction (derivative normals from depth, as
`deferred.slang` already does) is the practical ceiling for material
quality regardless of how much executor work lands — a pack can get a real
shadow map and a real G-buffer *of the engine's own construction* (rendered
by Ferridian's own geometry pipeline once one exists), but it can't recover
true per-material data Minecraft already discarded before the layer's tap
point. That's a design question for a much larger effort (does Ferridian
ever get its own geometry pass, replacing rather than post-processing
Blaze3D's output?) that is out of scope for this audit, but it's the thing
to flag now rather than after a port is underway.

**Bottom line for pack selection:** don't pick Photon (or any G-buffer/
shadow-map/temporal-heavy pack) as the *first* proof point. The reference
pack already represents the ceiling of what today's engine can execute
end-to-end and GPU-proven. A v1 port candidate should either be a
screen-space-only pack, or the project should budget the G-buffer + shadow-
map + temporal-buffer work explicitly as pre-work before committing to a
port timeline — treating it as "a bit of glue code" would be a significant
underestimate of what the code in this repository can prove today. (The
texture-asset item that used to sit in that same pre-work list is now
supported; see the resource-binding table above.)
