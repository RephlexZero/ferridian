//! `FERRIDIAN_GPU_TIMING=1`: GPU timestamps around the game's labelled
//! regions and around every pass of the pack's post chain, averaged and
//! logged to stderr every couple of seconds as `[ferridian-gpu]` lines.
//!
//! Off by default, and then free: every entry point is one relaxed load of
//! a flag read once from the environment.
//!
//! # How it measures
//!
//! One query pool split into [`RING`] slots of [`SLOT_QUERIES`] timestamps.
//! A "frame" runs from one composite trigger (the end of the world-final
//! pass, where the layer already does its per-frame work) to the next.
//! Every timestamp is written at `BOTTOM_OF_PIPE`, so a region's time is
//! "when its last command finished, minus when the work before it
//! finished": consecutive regions add up to the frame instead of
//! double-counting overlap.
//!
//! * A debug-utils label the game begins gets a timestamp, and its end gets
//!   another. Labels nest, so a label's time is inclusive of its children.
//! * The post chain calls [`PassTimer`] around the tap copies and each pass.
//!
//! At each composite trigger the frame advances: the slot about to be
//! reused (written [`RING`] frames ago, long retired) is read back with
//! `vkGetQueryPoolResults` (never waiting; a slot whose results are not all
//! available is dropped from the average), then reset with
//! `vkCmdResetQueryPool` in the command buffer being recorded, outside any
//! render pass. Query commands on one queue execute in submission order, so
//! that reset lands before the next frame's timestamps. A slot is only
//! written once a reset for it has been recorded: the first frame goes
//! untimed.
//!
//! The layer's own CPU cost is timed the same way, on the host: the
//! composite trigger's whole tail (reload poll, camera upload, recording
//! the post chain) per frame.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use ferridian_vk_rt::PassTimer;

pub const GPU_TIMING_ENV: &str = "FERRIDIAN_GPU_TIMING";

/// Frames between a slot's use and its read-back. Far more than any
/// swapchain keeps in flight.
const RING: usize = 8;
/// Timestamps per frame. Labels past this are left untimed for the frame.
const SLOT_QUERIES: u32 = 1024;
const REPORT_INTERVAL: Duration = Duration::from_secs(2);
const UNTIMED: u32 = u32::MAX;
/// Labels nested deeper than this are left untimed.
const MAX_TIMED_DEPTH: usize = 64;

/// 0 unknown, 1 off, 2 on.
static ENABLED: AtomicU8 = AtomicU8::new(0);
/// Host time spent in the layer's own part of the per-pass and per-label
/// hooks (not the forwarded driver call), and how many there were.
static HOOK_NS: AtomicU64 = AtomicU64::new(0);
static HOOK_CALLS: AtomicU64 = AtomicU64::new(0);

/// Start timing one hook's own work: `None` (no clock read) when off.
pub(crate) fn hook_start() -> Option<Instant> {
    enabled().then(Instant::now)
}

pub(crate) fn hook_end(start: Option<Instant>) {
    if let Some(start) = start {
        HOOK_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HOOK_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}
static TIMER: Mutex<Option<GpuTimer>> = Mutex::new(None);

pub(crate) fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        0 => {
            let on = std::env::var(GPU_TIMING_ENV).is_ok_and(|value| value == "1");
            ENABLED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
        state => state == 2,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Label,
    Post,
}

#[derive(Clone, Copy)]
struct Region {
    kind: Kind,
    name: u16,
    begin: u32,
    end: u32,
}

#[derive(Default)]
struct Slot {
    reset_recorded: bool,
    used: u32,
    regions: Vec<Region>,
}

#[derive(Default, Clone, Copy)]
struct Total {
    ns: f64,
    calls: u64,
}

struct GpuTimer {
    device_key: usize,
    device: ash::Device,
    pool: vk::QueryPool,
    period_ns: f64,
    mask: u64,
    slots: Vec<Slot>,
    current: usize,
    /// Open labels: (name, slot, begin query or `UNTIMED`).
    label_stack: Vec<(u16, usize, u32)>,
    /// The open post-chain pass, as for labels.
    open_pass: Option<(u16, usize, u32)>,
    names: Vec<String>,
    name_ids: HashMap<String, u16>,
    totals: HashMap<(Kind, u16), Total>,
    frames: u64,
    span_ns: f64,
    post_ns: f64,
    cpu_ns: f64,
    cpu_frames: u64,
    dropped: u64,
    last_report: Instant,
    results: Vec<[u64; 2]>,
}

impl GpuTimer {
    /// # Safety
    /// `device`/`instance`/`physical_device` are live and belong together.
    unsafe fn new(
        device_key: usize,
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_index: u32,
    ) -> Option<GpuTimer> {
        // SAFETY: per this function's contract.
        let (limits, families) = unsafe {
            (
                instance
                    .get_physical_device_properties(physical_device)
                    .limits,
                instance.get_physical_device_queue_family_properties(physical_device),
            )
        };
        let valid_bits = families
            .get(queue_family_index as usize)
            .map_or(0, |family| family.timestamp_valid_bits);
        if valid_bits == 0 || limits.timestamp_period <= 0.0 {
            eprintln!("[ferridian-gpu] this queue has no timestamps; GPU timing off");
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(SLOT_QUERIES * RING as u32);
        // SAFETY: live device, valid create info.
        let pool = match unsafe { device.create_query_pool(&info, None) } {
            Ok(pool) => pool,
            Err(error) => {
                eprintln!("[ferridian-gpu] query pool creation failed ({error}); GPU timing off");
                return None;
            }
        };
        eprintln!(
            "[ferridian-gpu] timing on: {RING} slots of {SLOT_QUERIES} timestamps, period {} ns",
            limits.timestamp_period
        );
        Some(GpuTimer {
            device_key,
            device: device.clone(),
            pool,
            period_ns: f64::from(limits.timestamp_period),
            mask: if valid_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << valid_bits) - 1
            },
            slots: (0..RING)
                .map(|_| Slot {
                    regions: Vec::with_capacity(SLOT_QUERIES as usize / 2),
                    ..Slot::default()
                })
                .collect(),
            current: 0,
            label_stack: Vec::with_capacity(MAX_TIMED_DEPTH),
            open_pass: None,
            names: Vec::new(),
            name_ids: HashMap::new(),
            totals: HashMap::new(),
            frames: 0,
            span_ns: 0.0,
            post_ns: 0.0,
            cpu_ns: 0.0,
            cpu_frames: 0,
            dropped: 0,
            last_report: Instant::now(),
            results: vec![[0; 2]; SLOT_QUERIES as usize],
        })
    }

    fn name_id(&mut self, name: &str) -> u16 {
        if let Some(&id) = self.name_ids.get(name) {
            return id;
        }
        let id = u16::try_from(self.names.len()).unwrap_or(u16::MAX);
        if id != u16::MAX {
            self.names.push(name.to_owned());
            self.name_ids.insert(name.to_owned(), id);
        }
        id
    }

    /// A timestamp into the current slot, or `UNTIMED`.
    fn stamp(&mut self, command_buffer: vk::CommandBuffer) -> (usize, u32) {
        let slot_index = self.current;
        let slot = &mut self.slots[slot_index];
        if !slot.reset_recorded || slot.used >= SLOT_QUERIES {
            return (slot_index, UNTIMED);
        }
        let query = slot_index as u32 * SLOT_QUERIES + slot.used;
        slot.used += 1;
        // SAFETY: the command buffer is being recorded by the caller (a hook
        // forwarding the app's own command); the query was reset in an
        // earlier-submitted command and is written once per reset.
        unsafe {
            self.device.cmd_write_timestamp(
                command_buffer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                query,
            );
        }
        (slot_index, query)
    }

    /// The end of a region begun in `slot_index`: a timestamp in that same
    /// slot (it may have stopped being current; it is still far from
    /// being read).
    fn close(
        &mut self,
        command_buffer: vk::CommandBuffer,
        kind: Kind,
        name: u16,
        slot_index: usize,
        begin: u32,
    ) {
        if begin == UNTIMED {
            return;
        }
        let slot = &mut self.slots[slot_index];
        if slot.used >= SLOT_QUERIES {
            return;
        }
        let end = slot_index as u32 * SLOT_QUERIES + slot.used;
        slot.used += 1;
        slot.regions.push(Region {
            kind,
            name,
            begin,
            end,
        });
        // SAFETY: as in `stamp`.
        unsafe {
            self.device.cmd_write_timestamp(
                command_buffer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                end,
            );
        }
    }

    /// Read a retired slot back into the running totals.
    fn collect(&mut self, slot_index: usize) {
        let used = self.slots[slot_index].used as usize;
        if used == 0 {
            return;
        }
        let first = slot_index as u32 * SLOT_QUERIES;
        let results = &mut self.results[..used];
        // SAFETY: the range lies inside the pool; `[u64; 2]` matches
        // TYPE_64 | WITH_AVAILABILITY (value, availability). Never waits.
        let read = unsafe {
            self.device.get_query_pool_results(
                self.pool,
                first,
                results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        let all_available = read.is_ok() && results.iter().all(|result| result[1] != 0);
        if !all_available {
            self.dropped += 1;
            return;
        }
        let mut lowest = u64::MAX;
        let mut highest = 0u64;
        for result in results.iter() {
            let value = result[0] & self.mask;
            lowest = lowest.min(value);
            highest = highest.max(value);
        }
        let period = self.period_ns;
        let mask = self.mask;
        let mut post = 0.0;
        for region in &self.slots[slot_index].regions {
            let begin = self.results[(region.begin - first) as usize][0] & mask;
            let end = self.results[(region.end - first) as usize][0] & mask;
            let ns = end.wrapping_sub(begin) as f64 * period;
            let total = self.totals.entry((region.kind, region.name)).or_default();
            total.ns += ns;
            total.calls += 1;
            if region.kind == Kind::Post {
                post += ns;
            }
        }
        self.frames += 1;
        self.span_ns += highest.saturating_sub(lowest) as f64 * period;
        self.post_ns += post;
    }

    fn report(&mut self) {
        if self.frames == 0 {
            return;
        }
        let frames = self.frames as f64;
        let ms = |ns: f64| ns / frames / 1.0e6;
        let host_frames = self.cpu_frames.max(1) as f64;
        let hook_ns = HOOK_NS.swap(0, Ordering::Relaxed) as f64;
        let hook_calls = HOOK_CALLS.swap(0, Ordering::Relaxed) as f64;
        eprintln!(
            "[ferridian-gpu] over {} frames: labelled-span {:.3} ms/frame, post chain {:.3} ms/frame, \
             layer CPU {:.1} us/frame at the composite + {:.1} us/frame in {:.0} pass/label hooks, \
             {} frames dropped",
            self.frames,
            ms(self.span_ns),
            ms(self.post_ns),
            self.cpu_ns / host_frames / 1.0e3,
            hook_ns / host_frames / 1.0e3,
            hook_calls / host_frames,
            self.dropped
        );
        for kind in [Kind::Post, Kind::Label] {
            let mut rows: Vec<(&str, Total)> = self
                .totals
                .iter()
                .filter(|((k, _), _)| *k == kind)
                .map(|(&(_, name), &total)| (self.names[usize::from(name)].as_str(), total))
                .collect();
            if kind == Kind::Label {
                rows.sort_by(|a, b| b.1.ns.total_cmp(&a.1.ns));
            } else {
                // Schedule order is first-seen order of the names.
                rows.sort_by_key(|row| self.name_ids.get(row.0).copied());
            }
            for (name, total) in rows {
                eprintln!(
                    "[ferridian-gpu]   {} {:<40} {:8.3} ms/frame  ({:.1} per frame)",
                    if kind == Kind::Post { "post " } else { "label" },
                    name,
                    ms(total.ns),
                    total.calls as f64 / frames
                );
            }
        }
        self.totals.clear();
        self.frames = 0;
        self.span_ns = 0.0;
        self.post_ns = 0.0;
        self.cpu_ns = 0.0;
        self.cpu_frames = 0;
        self.dropped = 0;
    }

    /// The composite trigger: retire the oldest slot and make it current.
    fn advance(&mut self, command_buffer: vk::CommandBuffer) {
        let next = (self.current + 1) % RING;
        if self.slots[next].reset_recorded {
            self.collect(next);
        }
        let slot = &mut self.slots[next];
        slot.used = 0;
        slot.regions.clear();
        slot.reset_recorded = true;
        // SAFETY: called outside any render pass (after the trigger pass
        // ended) on a recording command buffer; the slot's previous use was
        // just read back (or dropped) and is `RING` frames old.
        unsafe {
            self.device.cmd_reset_query_pool(
                command_buffer,
                self.pool,
                next as u32 * SLOT_QUERIES,
                SLOT_QUERIES,
            );
        }
        self.current = next;
        if self.last_report.elapsed() >= REPORT_INTERVAL {
            self.report();
            self.last_report = Instant::now();
        }
    }
}

impl PassTimer for GpuTimer {
    fn pass_begin(&mut self, command_buffer: vk::CommandBuffer, name: &str) {
        let id = self.name_id(name);
        let (slot, query) = self.stamp(command_buffer);
        self.open_pass = Some((id, slot, query));
    }

    fn pass_end(&mut self, command_buffer: vk::CommandBuffer) {
        if let Some((id, slot, begin)) = self.open_pass.take() {
            self.close(command_buffer, Kind::Post, id, slot, begin);
        }
    }
}

fn with_timer<T>(device_key: usize, act: impl FnOnce(&mut GpuTimer) -> T) -> Option<T> {
    let mut guard = TIMER.lock().ok()?;
    guard
        .as_mut()
        .filter(|timer| timer.device_key == device_key)
        .map(act)
}

/// Create the timer for this device on first use (the first device to get
/// here owns it).
pub(crate) fn ensure(
    device_key: usize,
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
) {
    if !enabled() {
        return;
    }
    let Ok(mut guard) = TIMER.lock() else {
        return;
    };
    if guard.is_none() {
        // SAFETY: the caller passes one device's live handles.
        *guard = unsafe {
            GpuTimer::new(
                device_key,
                device,
                instance,
                physical_device,
                queue_family_index,
            )
        };
        if guard.is_none() {
            // Never try again.
            ENABLED.store(1, Ordering::Relaxed);
        }
    }
}

pub(crate) fn label_begun(device_key: usize, command_buffer: vk::CommandBuffer, name: &str) {
    if !enabled() {
        return;
    }
    with_timer(device_key, |timer| {
        let id = timer.name_id(name);
        let (slot, query) = if timer.label_stack.len() < MAX_TIMED_DEPTH {
            timer.stamp(command_buffer)
        } else {
            (timer.current, UNTIMED)
        };
        timer.label_stack.push((id, slot, query));
    });
}

pub(crate) fn label_ended(device_key: usize, command_buffer: vk::CommandBuffer) {
    if !enabled() {
        return;
    }
    with_timer(device_key, |timer| {
        if let Some((id, slot, begin)) = timer.label_stack.pop() {
            timer.close(command_buffer, Kind::Label, id, slot, begin);
        }
    });
}

/// Run `record` (the post chain) with the timer, if timing is on.
pub(crate) fn with_pass_timer<T>(
    device_key: usize,
    record: impl FnOnce(Option<&mut dyn PassTimer>) -> T,
) -> T {
    if !enabled() {
        return record(None);
    }
    let mut guard = match TIMER.lock() {
        Ok(guard) => guard,
        Err(_) => return record(None),
    };
    match guard
        .as_mut()
        .filter(|timer| timer.device_key == device_key)
    {
        Some(timer) => record(Some(timer)),
        None => record(None),
    }
}

/// End of the composite trigger's tail: count its host time and advance the
/// frame. `command_buffer` is outside any render pass.
pub(crate) fn frame_composited(
    device_key: usize,
    command_buffer: vk::CommandBuffer,
    cpu: Duration,
) {
    if !enabled() {
        return;
    }
    with_timer(device_key, |timer| {
        timer.cpu_ns += cpu.as_nanos() as f64;
        timer.cpu_frames += 1;
        timer.advance(command_buffer);
    });
}

pub(crate) fn device_destroyed(device_key: usize) {
    if !enabled() {
        return;
    }
    let Ok(mut guard) = TIMER.lock() else {
        return;
    };
    if let Some(timer) = guard.take_if(|timer| timer.device_key == device_key) {
        // SAFETY: the app is destroying the device, so nothing is in flight.
        unsafe { timer.device.destroy_query_pool(timer.pool, None) };
    }
}
