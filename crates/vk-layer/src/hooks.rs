//! The seam between the boring interception shell and the engine.
//!
//! Everything the layer learns about the game funnels through these
//! functions; `ferridian-engine` never sees loader plumbing, and this module
//! never grows logic — classification lives in [`ferridian_engine::frame`].

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use ferridian_contract::{CameraUniforms, Contract, GamePassKind};
use ferridian_engine::frame::PassObserver;
use ferridian_engine::pack::{PackWatcher, load_pack};
use ferridian_vk_rt::PackCompositor;

use crate::pack_control::{self, PackState, Request};
use gpu_allocator::vulkan::Allocator;

/// Artifact directory to composite over intercepted frames. Read once per
/// device creation; a [`PackWatcher`] over the same directory drives hot
/// reload afterward (see [`create_watcher`] / [`poll_reload`]).
pub const PACK_ENV: &str = "FERRIDIAN_PACK";

/// Render passes begun through the layer since load. The first observable
/// fact the layer extracts from a host application.
static RENDER_PASSES_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Pack composites actually recorded over intercepted frames. Zero after a
/// session that classified trigger passes means the composite path never
/// ran — exactly the silent failure the success-path logging exists to rule
/// out.
static COMPOSITES_RECORDED: AtomicU64 = AtomicU64::new(0);

/// Trigger passes that fired with a pack armed but could not be resolved to
/// tapped attachments (frame forwarded untouched).
static COMPOSITES_UNRESOLVED: AtomicU64 = AtomicU64::new(0);

/// Devices created with `shaderStorageImageReadWithoutFormat` /
/// `...WriteWithoutFormat` force-enabled by [`crate::patch_storage_image_without_format_features`]
/// (defense-in-depth for a pack whose author forgot a `[format(...)]`
/// declaration — see the README follow-up this closes). Two counters, not
/// one, since an app may have already enabled one of the two itself.
static DEVICE_FEATURE_READ_PATCHED: AtomicU64 = AtomicU64::new(0);
static DEVICE_FEATURE_WRITE_PATCHED: AtomicU64 = AtomicU64::new(0);

/// One observer for the whole process: label state is per-command-buffer on
/// the Vulkan side, so this assumes single-threaded recording (true of the
/// test harness and vanilla's render thread). TODO(M2): per-command-buffer
/// observers when multi-threaded recording matters.
static OBSERVER: Mutex<Option<PassObserver>> = Mutex::new(None);

/// Throttle for [`log_camera_state`]: composited frames arrive far faster
/// than this is useful at, so this caps it to roughly once per interval
/// regardless of frame rate.
static LAST_CAMERA_LOG: Mutex<Option<Instant>> = Mutex::new(None);
const CAMERA_LOG_INTERVAL: Duration = Duration::from_secs(2);

/// Log the camera state a composited frame just used, at most once per
/// [`CAMERA_LOG_INTERVAL`].
///
/// The shim's own "first real camera published" line (see
/// `CameraPublisher.java`) is logged exactly once, at the first publish —
/// which happens during world join, long before a harness run's `--time`
/// settles the clock. Comparing a screenshot against that line is exactly
/// the stale-reading trap that confounded a before/after comparison in
/// practice: nothing published *at capture time* was ever on the record.
/// A throttled periodic reading here (rather than every frame, which would
/// flood the log for no benefit) means whatever `FERRIDIAN_LOG` already
/// captures has a camera state timestamped close to any given moment,
/// screenshot included, without the shim needing to change at all.
pub(crate) fn log_camera_state(camera: &CameraUniforms) {
    if !tracing::enabled!(tracing::Level::INFO) {
        return;
    }
    let mut last = LAST_CAMERA_LOG
        .lock()
        .expect("camera log throttle lock poisoned");
    let now = Instant::now();
    let due = last.is_none_or(|previous| now.duration_since(previous) >= CAMERA_LOG_INTERVAL);
    if !due {
        return;
    }
    *last = Some(now);
    // Both sun vectors, because the interesting question at capture time is
    // now how they differ: the world one moves only with the clock, the view
    // one only with where the player is looking. Seeing just one of them
    // cannot tell a frozen clock from a frozen camera.
    tracing::info!(
        sun = ?camera.sun_direction,
        sun_view = ?camera.sun_view_direction,
        time_seconds = camera.time_seconds,
        near = camera.near_plane,
        far = camera.far_plane,
        "camera state at composite time"
    );
}

fn with_observer<T>(observe: impl FnOnce(&mut PassObserver) -> T) -> T {
    let mut guard = OBSERVER.lock().expect("pass observer lock poisoned");
    let observer = guard.get_or_insert_with(|| PassObserver::new(&Contract::current()));
    observe(observer)
}

/// Wires up `tracing`'s output for real host processes (tests install their
/// own subscriber). Opt-in via `RUST_LOG`/`FERRIDIAN_LOG` so a host with
/// neither set pays nothing beyond the `EnvFilter` check; `try_init` because
/// a multi-instance host calls this more than once and a second subscriber
/// must be a no-op, not a panic.
fn init_logging() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let filter = tracing_subscriber::EnvFilter::try_from_env("FERRIDIAN_LOG")
            .or_else(|_| tracing_subscriber::EnvFilter::try_from_default_env())
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("off"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .try_init();
    });
}

pub(crate) fn instance_created() {
    init_logging();
    tracing::debug!("ferridian layer: instance created");
}

pub(crate) fn instance_destroyed() {
    tracing::debug!("ferridian layer: instance destroyed");
}

pub(crate) fn device_created() {
    tracing::debug!("ferridian layer: device created");
}

/// Load and wire the pack named by [`PACK_ENV`], if any. Every failure is a
/// warning and `None` — a broken pack must never take the game down with it.
pub(crate) fn create_compositor(
    device: ash::Device,
    queue: vk::Queue,
    queue_family_index: u32,
    allocator: Option<Arc<Mutex<Allocator>>>,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<PackCompositor> {
    let dir = std::env::var_os(PACK_ENV)?;
    let Some(allocator) = allocator else {
        tracing::warn!("pack compositing disabled: gpu-allocator failed to initialize");
        return None;
    };
    let pack = match load_pack(Path::new(&dir), 0) {
        Ok(pack) => pack,
        Err(error) => {
            tracing::warn!(%error, pack = %dir.to_string_lossy(), "pack failed to load; compositing disabled");
            return None;
        }
    };
    match PackCompositor::new(
        device,
        queue,
        queue_family_index,
        allocator,
        instance,
        physical_device,
        &pack,
    ) {
        Ok(compositor) => {
            tracing::info!(
                pack = %dir.to_string_lossy(),
                passes = compositor.pass_count(),
                "pack loaded and wired; compositing armed"
            );
            Some(compositor)
        }
        Err(error) => {
            tracing::warn!(%error, pack = %dir.to_string_lossy(), "pack does not wire; compositing disabled");
            None
        }
    }
}

/// Build a watcher over the directory [`create_compositor`] loaded from
/// (`None` if [`PACK_ENV`] is unset), primed against whatever generation is
/// already published so the first [`poll_reload`] only fires on a build that
/// lands *after* device creation. A one-shot `packc build` output publishes
/// no generation file, so priming is a no-op there and the watcher simply
/// never fires — hot reload only drives directories under `packc serve`.
pub(crate) fn create_watcher() -> Option<PackWatcher> {
    let dir = std::env::var_os(PACK_ENV)?;
    let mut watcher = PackWatcher::new(Path::new(&dir));
    watcher.poll();
    Some(watcher)
}

/// Poll for a newer generation and, if it loads and wires successfully,
/// return the freshly built compositor to swap in. `None` means keep
/// whatever compositor is already running — nothing published, or a reload
/// that failed to load/wire (logged, and not retried: the producer only
/// moves forward, so the fix arrives as the next generation).
pub(crate) fn poll_reload(
    watcher: &mut PackWatcher,
    device: ash::Device,
    queue: vk::Queue,
    queue_family_index: u32,
    allocator: Option<Arc<Mutex<Allocator>>>,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<PackCompositor> {
    let pack = match watcher.poll()? {
        Ok(pack) => pack,
        Err(error) => {
            tracing::warn!(%error, "pack reload failed; keeping the previous compositor");
            return None;
        }
    };
    let Some(allocator) = allocator else {
        tracing::warn!("pack reload skipped: gpu-allocator failed to initialize");
        return None;
    };
    match PackCompositor::new(
        device,
        queue,
        queue_family_index,
        allocator,
        instance,
        physical_device,
        &pack,
    ) {
        Ok(compositor) => {
            tracing::info!(
                generation = pack.generation,
                passes = compositor.pass_count(),
                "pack reloaded; compositing rearmed"
            );
            Some(compositor)
        }
        Err(error) => {
            tracing::warn!(
                %error,
                generation = pack.generation,
                "reloaded pack does not wire; keeping the previous compositor"
            );
            None
        }
    }
}

/// Act on a pack switch from the in-game menu (see [`crate::pack_control`]):
/// the compositor to run from now on (`None`: vanilla) and the watcher over
/// its directory. Every failure is reported to the shim and leaves the frame
/// vanilla — never the previous pack, which the player switched away from,
/// and never a panic.
pub(crate) fn select_pack(
    request: &Request,
    device: ash::Device,
    queue: vk::Queue,
    queue_family_index: u32,
    allocator: Option<Arc<Mutex<Allocator>>>,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> (Option<PackCompositor>, Option<PackWatcher>) {
    let dir = match request {
        Request::Off => {
            tracing::info!("post chain switched off by the shim");
            pack_control::report(PackState::Off, String::new());
            return (None, None);
        }
        Request::Pack(dir) => dir,
    };
    let fail = |message: String| {
        tracing::warn!(pack = %dir.display(), %message, "selected pack failed; frame stays vanilla");
        pack_control::report(PackState::Failed, message);
    };
    // A `packc serve` directory publishes a generation (priming the watcher
    // loads it); a one-shot `packc build` output does not, and is loaded
    // directly.
    let mut watcher = PackWatcher::new(dir);
    let loaded = watcher.poll().unwrap_or_else(|| load_pack(dir, 0));
    let pack = match loaded {
        Ok(pack) => pack,
        Err(error) => {
            fail(format!("the post chain did not load: {error}"));
            return (None, Some(watcher));
        }
    };
    let Some(allocator) = allocator else {
        fail("gpu-allocator failed to initialize".to_owned());
        return (None, Some(watcher));
    };
    match PackCompositor::new(
        device,
        queue,
        queue_family_index,
        allocator,
        instance,
        physical_device,
        &pack,
    ) {
        Ok(compositor) => {
            tracing::info!(
                pack = %dir.display(),
                passes = compositor.pass_count(),
                "selected pack loaded and wired; compositing armed"
            );
            pack_control::report(PackState::Active, String::new());
            (Some(compositor), Some(watcher))
        }
        Err(error) => {
            fail(format!("the post chain does not wire: {error}"));
            (None, Some(watcher))
        }
    }
}
pub(crate) fn device_destroyed() {
    tracing::debug!("ferridian layer: device destroyed");
}

pub(crate) fn render_pass_begun() -> GamePassKind {
    RENDER_PASSES_BEGUN.fetch_add(1, Ordering::Relaxed);
    let kind = with_observer(|observer| observer.render_pass_begun());
    tracing::trace!(kind = kind.as_str(), "ferridian layer: render pass begun");
    kind
}

pub(crate) fn label_begun(name: &str) {
    tracing::trace!(name, "ferridian layer: debug-utils label begun");
    with_observer(|observer| observer.label_begun(name));
}

pub(crate) fn label_ended() {
    with_observer(|observer| observer.label_ended());
}

/// The innermost open debug-utils label right now — diagnostic context for
/// per-pass attachment tracing (which image each labeled pass renders into).
pub(crate) fn innermost_label() -> Option<String> {
    with_observer(|observer| observer.innermost_label().map(str::to_owned))
}

pub(crate) fn render_pass_count() -> u64 {
    RENDER_PASSES_BEGUN.load(Ordering::Relaxed)
}

/// The positive confirmation the composite path ran: info the first time (a
/// live-game session greps for this one line), trace per frame afterward.
pub(crate) fn composite_recorded(kind: GamePassKind) {
    let count = COMPOSITES_RECORDED.fetch_add(1, Ordering::Relaxed) + 1;
    if count == 1 {
        tracing::info!(
            kind = kind.as_str(),
            "pack composite recorded over intercepted frame"
        );
    } else {
        tracing::trace!(count, kind = kind.as_str(), "pack composite recorded");
    }
}

/// A trigger pass fired with a pack armed but didn't resolve to attachments:
/// warn the first time (this is the failure the visible-composite follow-up
/// hunts), debug afterward to keep a broken session's log readable.
pub(crate) fn composite_unresolved(kind: GamePassKind) {
    let count = COMPOSITES_UNRESOLVED.fetch_add(1, Ordering::Relaxed) + 1;
    if count == 1 {
        tracing::warn!(
            kind = kind.as_str(),
            "trigger pass not resolvable to attachments; frame left untouched"
        );
    } else {
        tracing::debug!(
            count,
            kind = kind.as_str(),
            "trigger pass not resolvable to attachments; frame left untouched"
        );
    }
}

pub(crate) fn composite_count() -> u64 {
    COMPOSITES_RECORDED.load(Ordering::Relaxed)
}

/// Record that `vkCreateDevice`'s feature patch force-enabled one or both of
/// `shaderStorageImage{Read,Write}WithoutFormat` for the device that was just
/// created. Info-level: this only ever fires for a process that armed
/// `FERRIDIAN_PACK` in the first place, so it is not noise on the common
/// "some unrelated Vulkan app loaded the implicit layer" path.
pub(crate) fn device_feature_patched(read: bool, write: bool) {
    if read {
        DEVICE_FEATURE_READ_PATCHED.fetch_add(1, Ordering::Relaxed);
    }
    if write {
        DEVICE_FEATURE_WRITE_PATCHED.fetch_add(1, Ordering::Relaxed);
    }
    tracing::info!(
        read,
        write,
        "ferridian layer: force-enabled storage-image without-format feature(s) on device create (defense in depth)"
    );
}

pub(crate) fn device_feature_read_patched_count() -> u64 {
    DEVICE_FEATURE_READ_PATCHED.load(Ordering::Relaxed)
}

pub(crate) fn device_feature_write_patched_count() -> u64 {
    DEVICE_FEATURE_WRITE_PATCHED.load(Ordering::Relaxed)
}

/// Count of passes classified as `GamePassKind::ALL[kind]`; 0 if out of range.
pub(crate) fn classified_pass_count(kind: u32) -> u64 {
    let Some(&kind) = usize::try_from(kind)
        .ok()
        .and_then(|index| GamePassKind::ALL.get(index))
    else {
        return 0;
    };
    with_observer(|observer| observer.count_for(kind))
}
