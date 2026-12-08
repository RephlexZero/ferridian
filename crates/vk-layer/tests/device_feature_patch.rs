//! Real-loader coverage of the `vkCreateDevice` feature patch (defense in
//! depth for a pack whose author forgot a `[format(...)]` declaration on an
//! unformatted `RWTexture2D` — see `README.md` and
//! `patch_storage_image_without_format_features`'s doc comment in
//! `src/lib.rs`).
//!
//! What a real loader + VVL can and can't prove here:
//! - It *can* prove the patch is scoped correctly (only pack-armed processes
//!   get it, `FERRIDIAN_DISABLE_FEATURE_PATCH` opts back out even then) and
//!   that turning the features on never itself trips validation.
//! - It *can't* organically produce "the physical device doesn't support the
//!   features" (lavapipe/most real GPUs support both) or exercise the
//!   `VkPhysicalDeviceFeatures2` pNext-splicing edge cases — those are pure
//!   logic, covered deterministically by `feature_patch_tests` in
//!   `src/lib.rs` without any ICD at all.
//!
//! nextest runs each test in its own process, so setting env vars here is
//! safe — and the layer's process-global counters start at zero per test.

use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ash::ext::debug_utils;
use ash::vk;
use ferridian_vk_rt::{RuntimeOptions, VkRuntime};

mod support;
use support::{env_lock, layer_dylib_path};

// Every test here holds `env_lock()` (see `support`) for its whole run. The
// layer's patch counters also accumulate for the life of the process, and
// test order is not fixed, so the assertions compare a delta sampled around
// the action under test, never an absolute total.

/// Stage the *committed* manifest with its library_path rewritten to the
/// freshly built cdylib, and point `VK_LAYER_PATH` at it. Returns (manifest
/// dir, cdylib path).
fn stage_layer() -> (PathBuf, PathBuf) {
    let dylib = layer_dylib_path();
    let manifest_dir = std::env::temp_dir().join(format!(
        "ferridian-layer-feature-patch-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&manifest_dir).expect("create manifest dir");
    let mut manifest: serde_json::Value =
        serde_json::from_str(include_str!("../manifest/VkLayer_FERRIDIAN_overlay.json"))
            .expect("committed manifest is JSON");
    manifest["layer"]["library_path"] =
        serde_json::Value::from(dylib.to_str().expect("dylib path is valid UTF-8"));
    std::fs::write(
        manifest_dir.join("VkLayer_FERRIDIAN_overlay.json"),
        manifest.to_string(),
    )
    .expect("write manifest");
    let system_layers = std::env::var("VK_LAYER_PATH")
        .unwrap_or_else(|_| "/usr/share/vulkan/explicit_layer.d".to_owned());
    let layer_path = std::env::join_paths(
        std::iter::once(manifest_dir.clone()).chain(std::env::split_paths(&system_layers)),
    )
    .expect("join VK_LAYER_PATH entries");
    // SAFETY: every caller holds `support::env_lock()` for its whole test,
    // so nothing else in this binary reads or writes the environment now.
    unsafe { std::env::set_var("VK_LAYER_PATH", layer_path) };
    (manifest_dir, dylib)
}

fn boot_layered_runtime() -> VkRuntime {
    let layer_name = ferridian_vk_layer::LAYER_NAME
        .to_str()
        .expect("layer name is ASCII")
        .to_owned();
    VkRuntime::new(&RuntimeOptions {
        app_name: "ferridian-feature-patch-test".to_owned(),
        enable_validation: true,
        enable_sync_validation: false,
        prefer_software_device: true,
        extra_layers: vec![layer_name],
    })
    .expect("boot lavapipe with the Ferridian layer + validation enabled")
}

fn assert_validation_clean(runtime: &VkRuntime, context: &str) {
    let messages = runtime.validation_messages();
    assert!(
        messages.is_empty(),
        "validation reported {} message(s) {context}:\n{}",
        messages.len(),
        messages.join("\n")
    );
}

/// The loader loaded its own copy of the cdylib; dlopen the same file to
/// reach that copy's exported counters (dlopen refcounts, same handle).
struct LayerProbe {
    library: libloading::Library,
}

impl LayerProbe {
    fn new(dylib: &PathBuf) -> LayerProbe {
        // SAFETY: the layer cdylib is already resident and its init is trivial.
        let library = unsafe { libloading::Library::new(dylib) }.expect("dlopen the layer cdylib");
        LayerProbe { library }
    }

    fn feature_patch_counts(&self) -> (u64, u64) {
        // SAFETY: the symbols are defined by this crate with exactly this
        // type; both are trivial exported getters.
        unsafe {
            let read: libloading::Symbol<'_, unsafe extern "system" fn() -> u64> = self
                .library
                .get(b"ferridian_layer_feature_patch_read_count")
                .expect("layer exports its feature-patch read counter");
            let write: libloading::Symbol<'_, unsafe extern "system" fn() -> u64> = self
                .library
                .get(b"ferridian_layer_feature_patch_write_count")
                .expect("layer exports its feature-patch write counter");
            (read(), write())
        }
    }
}

/// Whether the physical device the layered runtime would pick supports
/// `shaderStorageImage{Read,Write}WithoutFormat` — queried independently
/// (raw `ash`, no layer) so the assertions below adapt to whatever's
/// actually running the test (lavapipe in the pinned container; radv or
/// another driver if run elsewhere) rather than assuming.
fn device_supports_storage_image_without_format() -> (bool, bool) {
    // SAFETY: loading the system Vulkan loader; no Vulkan objects exist yet.
    let entry = unsafe { ash::Entry::load() }.expect("load the Vulkan loader");
    let app_name = CString::new("ferridian-feature-patch-probe").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .api_version(vk::API_VERSION_1_3);
    let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    // SAFETY: create info and everything it borrows outlive the call.
    let instance = unsafe { entry.create_instance(&instance_info, None) }
        .expect("create a plain probe instance");
    // SAFETY: `instance` was just created and is live for this whole function.
    let devices =
        unsafe { instance.enumerate_physical_devices() }.expect("enumerate physical devices");
    let physical_device = devices
        .into_iter()
        .find(|&device| {
            // SAFETY: `device` was just enumerated from this instance.
            unsafe { instance.get_physical_device_queue_family_properties(device) }
                .iter()
                .any(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        })
        .expect("at least one physical device with a graphics queue");
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    // SAFETY: `physical_device` belongs to `instance`, both live.
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
    let support = (
        features2.features.shader_storage_image_read_without_format == vk::TRUE,
        features2.features.shader_storage_image_write_without_format == vk::TRUE,
    );
    // SAFETY: nothing else references this instance.
    unsafe { instance.destroy_instance(None) };
    support
}

/// A directory named by `FERRIDIAN_PACK` that has no `manifest.toml`: the
/// layer's `create_compositor` fails to load it (logged, not fatal) and
/// compositing simply stays off — irrelevant here, since this test only
/// cares about the device-create feature patch, which runs before any pack
/// is loaded.
fn empty_pack_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferridian-feature-patch-pack-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create empty pack dir");
    dir
}

unsafe extern "system" fn collect_validation_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    if data.is_null() || user_data.is_null() {
        return vk::FALSE;
    }
    // SAFETY: `data` is valid for the duration of the callback per the Vulkan
    // spec; `user_data` is the `Mutex<Vec<String>>` this test owns, which
    // outlives the messenger.
    unsafe {
        let message = (*data)
            .message_as_c_str()
            .map(|m| m.to_string_lossy().into_owned())
            .unwrap_or_else(|| "<message missing>".to_owned());
        let sink = &*(user_data as *const Mutex<Vec<String>>);
        if let Ok(mut messages) = sink.lock() {
            messages.push(format!("[{severity:?}] {message}"));
        }
    }
    vk::FALSE
}

/// Boot instance+device through the real loader with the Ferridian layer and
/// `VK_LAYER_KHRONOS_validation` enabled, chaining a bare `VkPhysicalDeviceFeatures2`
/// (no other features requested) as the *sole* entry in `VkDeviceCreateInfo`'s
/// `pNext` — the shape a modern engine reaching for per-version feature
/// structs (`VkPhysicalDeviceVulkan1{1,2,3}Features`, which only exist behind
/// the `Features2` chaining mechanism, not the classic `pEnabledFeatures`)
/// would produce. `VkRuntime` (used by every other test in this file) always
/// takes the `pEnabledFeatures`-shaped path instead, so it can't answer the
/// question this test exists for: does the loader's own inserted
/// `VkLayerDeviceCreateInfo` land *before* the app's `Features2` node in the
/// `pNext` chain our hook sees, defeating the "must be the head of the
/// chain" guard in `patch_storage_image_without_format_features`?
///
/// Returns the collected validation messages and the live instance/device
/// (kept alive so the caller can query the layer's counters before tearing
/// down).
fn boot_layered_device_with_bare_features2_chain() -> (
    ash::Entry,
    ash::Instance,
    Option<vk::DebugUtilsMessengerEXT>,
    ash::Device,
    Vec<String>,
) {
    // SAFETY: loading the system Vulkan loader; no Vulkan objects exist yet.
    let entry = unsafe { ash::Entry::load() }.expect("load the Vulkan loader");
    let app_name = CString::new("ferridian-feature-patch-features2-probe").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .api_version(vk::API_VERSION_1_3);
    let validation_layer = c"VK_LAYER_KHRONOS_validation";
    let ferridian_layer_name = ferridian_vk_layer::LAYER_NAME;
    let layers = [ferridian_layer_name.as_ptr(), validation_layer.as_ptr()];
    let extensions = [debug_utils::NAME.as_ptr()];
    let validation_messages: Arc<Mutex<Vec<String>>> = Arc::default();
    let mut debug_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(collect_validation_message))
        .user_data(Arc::as_ptr(&validation_messages) as *mut c_void);
    let instance_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions)
        .push_next(&mut debug_info);
    // SAFETY: create info and everything it borrows (including `debug_info`)
    // outlive the call.
    let instance =
        unsafe { entry.create_instance(&instance_info, None) }.expect("create a layered instance");
    let debug_loader = debug_utils::Instance::new(&entry, &instance);
    // SAFETY: `debug_info` borrows `validation_messages`, which this function
    // keeps alive in its return value; the messenger's lifetime is the
    // caller's responsibility.
    let messenger = unsafe { debug_loader.create_debug_utils_messenger(&debug_info, None) }
        .expect("create a debug messenger");

    // SAFETY: `instance` is live for the whole function.
    let devices =
        unsafe { instance.enumerate_physical_devices() }.expect("enumerate physical devices");
    let physical_device = devices
        .into_iter()
        .find(|&device| {
            // SAFETY: `device` was just enumerated from this instance.
            unsafe { instance.get_physical_device_queue_family_properties(device) }
                .iter()
                .any(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        })
        .expect("at least one physical device with a graphics queue");
    // SAFETY: `physical_device` belongs to `instance`.
    let queue_family_index = u32::try_from(
        unsafe { instance.get_physical_device_queue_family_properties(physical_device) }
            .iter()
            .position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .expect("already filtered for a graphics-capable family"),
    )
    .expect("family index fits u32");
    let priorities = [1.0f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&priorities)];
    // The app's *entire* pNext contribution is this one bare Features2 node —
    // no `pEnabledFeatures`, nothing else chained — so it is unambiguously
    // the head of the app's own chain. Whether it's still the head by the
    // time our hook sees it (i.e. whether the loader's own link node comes
    // *before* it) is exactly what this test measures.
    let mut app_features2 = vk::PhysicalDeviceFeatures2::default();
    let device_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .push_next(&mut app_features2);
    // SAFETY: `physical_device` comes from this instance; create info and
    // everything it borrows outlive the call.
    let device = unsafe { instance.create_device(physical_device, &device_info, None) }
        .expect("create a device through the layered chain with a bare Features2 chained");

    let messages = validation_messages
        .lock()
        .expect("validation message lock poisoned")
        .clone();
    (entry, instance, Some(messenger), device, messages)
}

#[test]
fn patches_when_the_app_chains_a_bare_features2_as_its_sole_pnext_entry() {
    ferridian_testkit::require_gpu!();
    let _env = env_lock();
    let (manifest_dir, dylib) = stage_layer();
    let pack_dir = empty_pack_dir("features2-chain");
    // SAFETY: `env_lock()` above is held for this whole test, so nothing else
    // in this binary reads or writes the environment concurrently.
    unsafe { std::env::set_var(ferridian_vk_layer::PACK_ENV, &pack_dir) };
    // SAFETY: as above.
    unsafe { std::env::remove_var(ferridian_vk_layer::FEATURE_PATCH_DISABLE_ENV) };

    let (supports_read, supports_write) = device_supports_storage_image_without_format();
    let probe = LayerProbe::new(&dylib);
    let (read_before, write_before) = probe.feature_patch_counts();
    let (entry, instance, messenger, device, messages) =
        boot_layered_device_with_bare_features2_chain();
    assert!(
        messages.is_empty(),
        "validation reported {} message(s) creating a device with a bare Features2 chained:\n{}",
        messages.len(),
        messages.join("\n")
    );

    let (read_after, write_after) = probe.feature_patch_counts();
    assert_eq!(
        read_after - read_before,
        u64::from(supports_read),
        "the app's sole pNext entry is a bare VkPhysicalDeviceFeatures2 with neither feature \
         requested — if the device supports read, the patch must still fire even though the \
         loader's own VkLayerDeviceCreateInfo also sits in this chain"
    );
    assert_eq!(
        write_after - write_before,
        u64::from(supports_write),
        "see the read-count assertion above; same reasoning for write"
    );

    // SAFETY: teardown in dependency order; nothing else references these.
    unsafe {
        device.destroy_device(None);
        if let Some(messenger) = messenger {
            debug_utils::Instance::new(&entry, &instance)
                .destroy_debug_utils_messenger(messenger, None);
        }
        instance.destroy_instance(None);
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var(ferridian_vk_layer::PACK_ENV) };
    std::fs::remove_dir_all(manifest_dir).ok();
    std::fs::remove_dir_all(pack_dir).ok();
}

#[test]
fn patches_supported_features_when_pack_is_armed() {
    ferridian_testkit::require_gpu!();
    let _env = env_lock();
    let (manifest_dir, dylib) = stage_layer();
    let pack_dir = empty_pack_dir("armed");
    // SAFETY: `env_lock()` above is held for this whole test, so nothing else
    // in this binary reads or writes the environment concurrently.
    unsafe { std::env::set_var(ferridian_vk_layer::PACK_ENV, &pack_dir) };
    // SAFETY: as above.
    unsafe { std::env::remove_var(ferridian_vk_layer::FEATURE_PATCH_DISABLE_ENV) };

    let (supports_read, supports_write) = device_supports_storage_image_without_format();
    let probe = LayerProbe::new(&dylib);
    let (read_before, write_before) = probe.feature_patch_counts();
    let runtime = boot_layered_runtime();
    assert_validation_clean(&runtime, "creating a device with the feature patch armed");

    let (read_after, write_after) = probe.feature_patch_counts();
    assert_eq!(
        read_after - read_before,
        u64::from(supports_read),
        "read patch count should track physical-device support exactly"
    );
    assert_eq!(
        write_after - write_before,
        u64::from(supports_write),
        "write patch count should track physical-device support exactly"
    );

    // SAFETY: as above.
    unsafe { std::env::remove_var(ferridian_vk_layer::PACK_ENV) };
    drop(runtime);
    std::fs::remove_dir_all(manifest_dir).ok();
    std::fs::remove_dir_all(pack_dir).ok();
}

#[test]
fn does_not_patch_when_no_pack_is_armed() {
    ferridian_testkit::require_gpu!();
    let _env = env_lock();
    let (manifest_dir, dylib) = stage_layer();
    // SAFETY: `env_lock()` above is held for this whole test, so nothing else
    // in this binary reads or writes the environment concurrently.
    unsafe { std::env::remove_var(ferridian_vk_layer::PACK_ENV) };
    // SAFETY: as above.
    unsafe { std::env::remove_var(ferridian_vk_layer::FEATURE_PATCH_DISABLE_ENV) };

    let probe = LayerProbe::new(&dylib);
    let before = probe.feature_patch_counts();
    let runtime = boot_layered_runtime();
    assert_validation_clean(&runtime, "creating a device with no pack armed");

    let (read_after, write_after) = probe.feature_patch_counts();
    assert_eq!(
        (read_after - before.0, write_after - before.1),
        (0, 0),
        "an implicit, global layer must not touch device features for a process that never \
         armed FERRIDIAN_PACK — every other Vulkan app on the machine takes this path"
    );

    drop(runtime);
    std::fs::remove_dir_all(manifest_dir).ok();
}

#[test]
fn disable_env_var_opts_back_out_even_with_a_pack_armed() {
    ferridian_testkit::require_gpu!();
    let _env = env_lock();
    let (manifest_dir, dylib) = stage_layer();
    let pack_dir = empty_pack_dir("disabled");
    // SAFETY: `env_lock()` above is held for this whole test, so nothing else
    // in this binary reads or writes the environment concurrently.
    unsafe { std::env::set_var(ferridian_vk_layer::PACK_ENV, &pack_dir) };
    // SAFETY: as above.
    unsafe { std::env::set_var(ferridian_vk_layer::FEATURE_PATCH_DISABLE_ENV, "1") };

    let probe = LayerProbe::new(&dylib);
    let before = probe.feature_patch_counts();
    let runtime = boot_layered_runtime();
    assert_validation_clean(
        &runtime,
        "creating a device with the feature patch opted out",
    );

    let (read_after, write_after) = probe.feature_patch_counts();
    assert_eq!(
        (read_after - before.0, write_after - before.1),
        (0, 0),
        "FERRIDIAN_DISABLE_FEATURE_PATCH must suppress the patch even with a pack armed"
    );

    // SAFETY: as above.
    unsafe { std::env::remove_var(ferridian_vk_layer::PACK_ENV) };
    // SAFETY: as above.
    unsafe { std::env::remove_var(ferridian_vk_layer::FEATURE_PATCH_DISABLE_ENV) };
    drop(runtime);
    std::fs::remove_dir_all(manifest_dir).ok();
    std::fs::remove_dir_all(pack_dir).ok();
}
