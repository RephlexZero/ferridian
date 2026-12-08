//! `TIER3-ROUTES.md` §3.6's one-section geometry-capture probe.
//!
//! **Pure observation.** Nothing here records a Vulkan command, allocates a
//! buffer, or touches a pack. Every hook reads its arguments, updates a
//! counter, and forwards the caller's own arguments down the chain
//! unmodified. The probe exists to answer three questions §3.1/§3.5 answer
//! today only by reading Blaze3D's class shapes:
//!
//! 1. Does a terrain section's `(vertexBuffer, indexBuffer, indexType,
//!    firstIndex, indexCount, baseVertex)` tuple come back identical frame
//!    over frame while the player stands still?
//! 2. When a section is remeshed (a block changes) or the player moves, do
//!    the underlying `VkBuffer` handles get replaced — and **can the layer
//!    tell**? §3.5 is explicit that a stale-handle read is a GPU crash, not
//!    a glitch, so "recycled invisibly" is the outcome that would kill the
//!    route, not merely complicate it.
//! 3. How many distinct section draws are actually in one frame? §3.5 bounds
//!    the order of magnitude from debug-label counts and has no per-frame
//!    draw count at all.
//!
//! Off unless [`PROBE_ENV`] is set. That matters more here than for the
//! layer's other hooks: `VkLayer_FERRIDIAN_overlay` is a GLOBAL implicit
//! layer, so a per-draw hook installed unconditionally would sit in the hot
//! path of *every* Vulkan application on the machine. When the env var is
//! unset, [`crate::ferridian_get_device_proc_addr`] never hands these
//! functions out and the driver's own pointers reach the game directly.
//!
//! ## Why these hooks and not only the three §3.6 named
//!
//! §3.6 names `vkCmdBindVertexBuffers`, `vkCmdBindIndexBuffer` and
//! `vkCmdDrawIndexed`. Those three capture the tuple; on their own they
//! cannot answer question 2, and they cannot distinguish "terrain issues no
//! indexed draws" from "terrain issues them through a command we didn't
//! hook":
//!
//! - `vkCreateBuffer`/`vkDestroyBuffer` — a bind only carries a handle, not
//!   a size, and §3.6 asks for sizes. More importantly, destruction is the
//!   *only* signal an external layer gets that a captured handle died.
//!   Watching creates as well is what makes handle *recycling* (a fresh
//!   buffer handed the numeric handle of a dead one) observable rather than
//!   a thing we'd have to assume doesn't happen.
//! - `vkCmdCopyBuffer`/`vkCmdUpdateBuffer` — the genuinely dangerous case
//!   isn't a replaced handle, it's a *reused* one: same `VkBuffer`, new
//!   contents, no API event in between. If Blaze3D re-uploads a remeshed
//!   section over its existing buffer, a capture keyed to the handle stays
//!   valid-looking while pointing at different geometry. These two hooks are
//!   what make that case visible instead of silent.
//! - `vkCmdDraw`/`vkCmdDrawIndexedIndirect` — counted, never captured.
//!   Purely so a zero `draw_indexed` count reads as "terrain draws some
//!   other way" rather than "the probe is broken".
//! - `vkQueuePresentKHR` — the frame boundary. The engine's own end-of-world
//!   trigger (a Translucent pass ending) is *a* per-frame event, but tying
//!   "next frame" to the game's actual presents keeps the answer to question
//!   1 from depending on a second inference.
//!
//! ## The all-captures tracker, and when a copy "happens"
//!
//! §3.6's first version range-checked writes against one tracked section.
//! The probe now also feeds every terrain draw and every buffer write into a
//! [`CaptureTracker`] — the reusable byte-range invalidation table a shadow
//! pass would consume — so every copy region is checked against *every* live
//! capture, and the per-frame line says how many it invalidated and whether
//! a tuple-set diff would have noticed.
//!
//! That needs an answer to a question the one-section check could ignore:
//! `vkCmdCopyBuffer` and `vkCmdDrawIndexed` are *recorded*, and take effect
//! when their command buffer *executes*. A tracker updated at record time is
//! only right if the game submits command buffers in the order it recorded
//! the commands in them. The probe does not assume that. Each command
//! buffer's draws and writes are logged in recording order and applied to
//! the authoritative tracker when the buffer reaches `vkQueueSubmit`/
//! `vkQueueSubmit2`, in submission order (secondaries are spliced in at
//! their `vkCmdExecuteCommands`). Within one command buffer, recording order
//! *is* execution order for a copy and a draw that the game has correctly
//! separated with a barrier, which is the only case in which its own draw
//! reads well-defined bytes at all. Across queues, submission order is not
//! execution order — semaphores are — but the layer only ever sees the game
//! render on one queue (`DeviceState::queue`).
//!
//! A second tracker is fed the same events at *record* time, purely to
//! measure whether the cheaper model would have given different verdicts for
//! how this game actually submits. A shadow pass recorded into the game's
//! own command buffer sits between the two: it can see every write already
//! submitted plus the writes recorded earlier in its own buffer, but not a
//! write recorded later into a different buffer that is submitted first. The
//! per-frame line counts exactly that shape (`write_cb_after_draw_cb`) so the
//! hazard is a number rather than a hypothetical.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::Instant;

use ash::vk;
use ash::vk::Handle;

use crate::capture_tracker::{CaptureTracker, DrawOutcome, SectionDraw};

/// Set to anything to arm the probe. Unset (the default) means the hooks are
/// never installed at all — see the module docs on why that matters for a
/// GLOBAL implicit layer.
pub const PROBE_ENV: &str = "FERRIDIAN_GEOMETRY_PROBE";

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os(PROBE_ENV).is_some())
}

/// Bytes per terrain vertex, from `TIER3-ROUTES.md` §2.6's verified
/// `DefaultVertexFormat.BLOCK` attribute list for `26.2`: Position (3×f32,
/// 12) + Color (4×u8, 4) + UV0 (2×f32, 8) + UV2 (2×short, 4).
///
/// **This is the probe's one inference**, and the only number here that is
/// not read straight off a Vulkan call — the layer would need a
/// `vkCreateGraphicsPipelines` hook to observe a stride, which §3.6 does not
/// ask for. It is used solely to bound a captured section's vertex bytes, so
/// [`buffer_written`] can say whether a write landed on *this* section
/// rather than merely somewhere in the shared arena.
///
/// Because a wrong stride would quietly turn every overlap verdict into
/// noise, the probe does not just assume it: every write into a
/// terrain-backing vertex buffer is also checked for divisibility by it, and
/// the per-frame line reports both tallies. A run where the misaligned count
/// is non-zero is a run whose overlap verdicts should not be believed.
const ASSUMED_VERTEX_STRIDE: u64 = 28;

/// What the probe remembers about a live `VkBuffer`. `size` is the only
/// reason `vkCreateBuffer` is hooked at all for question 1 — the rest earns
/// its place under question 2.
#[derive(Clone, Copy)]
struct BufferInfo {
    size: u64,
    usage: vk::BufferUsageFlags,
    /// Frame this buffer was created in, so a destroy can report a lifetime
    /// in frames rather than a bare event.
    created_frame: u64,
    /// Frames in which this handle backed at least one terrain draw. Zero
    /// means the probe never saw it as geometry, and its destruction is not
    /// interesting.
    terrain_frames: u64,
    /// `Option`, not a zero sentinel: frame 0 is a real frame, and a buffer
    /// first drawn in it would otherwise look like it had already been
    /// counted and never get counted at all.
    last_terrain_frame: Option<u64>,
}

/// A destroyed handle the probe had seen backing terrain geometry. Kept
/// (not dropped) precisely so a later `vkCreateBuffer` returning the same
/// numeric handle can be *named* as a recycle rather than mistaken for the
/// original still being alive.
#[derive(Clone, Copy)]
struct DeadBuffer {
    size: u64,
    destroyed_frame: u64,
    terrain_frames: u64,
}

/// Per-command-buffer bind state. Vulkan's binds are sticky within a command
/// buffer, so a draw's geometry is whatever was last bound — this is the
/// minimum state needed to turn a `vkCmdDrawIndexed` into a §3.2 tuple.
#[derive(Clone, Copy, Default)]
struct BindState {
    vertex: Option<(u64, u64)>,
    index: Option<(u64, u64, vk::IndexType)>,
}

/// One command that changes what a capture means, as recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Draw(SectionDraw),
    Write { buffer: u64, offset: u64, size: u64 },
}

/// Everything the probe holds per command buffer between `vkBeginCommandBuffer`
/// and the next begin/reset: the sticky binds, and the draw/write log the
/// submit-order tracker replays (see the module docs on ordering).
#[derive(Default)]
struct Recording {
    binds: BindState,
    events: Vec<Event>,
    /// How many times this recording has been submitted. Zero at a reset
    /// with a non-empty log means the game recorded commands it never ran —
    /// which a record-order tracker would have applied anyway.
    submits: u32,
    /// Spliced into a primary by `vkCmdExecuteCommands` — a secondary is
    /// never submitted itself, so `submits == 0` is expected of it.
    executed: bool,
}

/// Per-frame tallies for the all-captures tracker, separate from
/// [`FrameCounts`] so the original probe's line keeps its meaning.
#[derive(Default)]
struct TrackerFrame {
    submits: u64,
    command_buffers: u64,
    /// Write regions whose destination backs at least one capture.
    arena_writes: u64,
    invalidated: u64,
    vertex_hits: u64,
    index_hits: u64,
    new: u64,
    revalidated: u64,
    untrackable: u64,
    /// A submitted command buffer containing arena writes, after an earlier
    /// submission in the same frame already carried terrain draws — the
    /// shape in which a shadow pass recorded into the draw buffer could not
    /// have seen the write in time (module docs).
    write_cb_after_draw_cb: u64,
    /// Arena writes recorded in a command buffer *after* a terrain draw in
    /// that same buffer. Ordered correctly by replay either way; counted
    /// because it says whether uploads are interleaved with drawing.
    write_after_draw_in_cb: u64,
    terrain_draw_submitted: bool,
    /// Wall time spent applying events to the authoritative tracker.
    tracker_ns: u64,
    record_order_invalidated: u64,
}

/// An invalidation waiting for frame N+1 to end before it can be classified.
#[derive(Clone, Copy)]
struct PendingInvalidation {
    draw: SectionDraw,
    frame: u64,
    /// Drawn in frame N-1, i.e. in the set going into the overwrite.
    drawn_previous_frame: bool,
    /// Drawn at all in N-1 or earlier in N — false means the capture was
    /// being held while off the drawn set entirely.
    on_screen: bool,
    /// The write that did it, and the capture's vertex extent, so a silent
    /// case can say whether it was an exact in-place re-upload of the same
    /// bytes or a partial overlap from a neighbouring upload.
    write: (u64, u64),
    extent: Option<(u64, u64)>,
}

/// How an overwrite of a valid capture looked from the tuple set alone.
#[derive(Default, Clone, Copy)]
struct Classification {
    /// Drawn in N-1, N and N+1: the drawn set never changed around the
    /// overwrite, so diffing it every frame would have noticed nothing.
    /// §5's "fully silent" case.
    silent: u64,
    /// On screen, but the tuple entered or left the set within N-1..N+1, so
    /// a set diff would have flagged *something*.
    churn: u64,
    /// Not drawn in N-1 or earlier in N: a capture held for a section out of
    /// view. Only byte tracking catches these, and they are the ones a
    /// shadow pass (which wants sections the camera cannot see) relies on.
    offscreen: u64,
}

/// Captures not drawn for this many frames are evicted from both trackers,
/// bounding memory in a long session. Far longer than any phase of the
/// harness run, so it does not shape the numbers.
const EVICT_AFTER_FRAMES: u64 = 3_600;

/// The recency bound the per-frame line's `valid_recent` uses: an
/// illustration of the policy a consumer needs on top of byte validity, not
/// a tuned value.
const CONSUMER_RECENCY_FRAMES: u64 = 60;

#[derive(Default)]
struct FrameCounts {
    draw_indexed: u64,
    /// Indexed draws in a pass that is not `terrain`. Ordinary and
    /// uninteresting — GUI, entities, sky — but counted separately from the
    /// row below, because conflating the two would make "the probe sees
    /// every terrain draw" unfalsifiable.
    draw_indexed_elsewhere: u64,
    /// Indexed draws *inside* a terrain pass whose binds the probe never
    /// saw. This one is a defect signal: a non-zero value means geometry
    /// reached the GPU by a path these hooks do not cover, and any
    /// stability claim below is then a claim about a subset.
    draw_indexed_terrain_unbound: u64,
    draw: u64,
    draw_indexed_indirect: u64,
}

struct ProbeState {
    frame: u64,
    counts: FrameCounts,
    current: BTreeSet<SectionDraw>,
    previous: BTreeSet<SectionDraw>,
    /// The one section §3.6 asks about, pinned so its survival can be
    /// reported as a streak rather than re-derived per frame. Chosen as the
    /// minimum tuple of the first frame that had any, which is arbitrary but
    /// deterministic — and re-chosen the same way whenever the pinned one
    /// stops appearing.
    tracked: Option<SectionDraw>,
    tracked_since_frame: u64,
    tracked_streak: u64,
    buffers: BTreeMap<u64, BufferInfo>,
    dead: BTreeMap<u64, DeadBuffer>,
    /// Totals, so the end of a run has a single summary line to read rather
    /// than a scroll of per-frame ones to add up by hand.
    frames_with_terrain: u64,
    total_terrain_draws: u64,
    tuple_carry_over: u64,
    tuple_added: u64,
    tuple_removed: u64,
    terrain_buffers_destroyed: u64,
    handle_recycles: u64,
    in_place_writes: u64,
    /// In-place writes that landed on the exact index bytes the *currently
    /// tracked* section reads. This is the sharp version of question 2: an
    /// arena-wide write proves only that the game re-uploads somewhere, while
    /// this proves a capture that was still holding a live, unchanged tuple
    /// had the geometry under it replaced.
    tracked_range_overwrites: u64,
    /// Evidence for and against [`ASSUMED_VERTEX_STRIDE`], gathered by the
    /// same run that depends on it.
    vertex_writes_stride_aligned: u64,
    vertex_writes_stride_misaligned: u64,

    /// The authoritative all-captures tracker, fed in submission order.
    tracker: CaptureTracker,
    /// The same events in recording order — a measurement of whether the
    /// cheaper model would differ, never consulted for a verdict.
    record_order: CaptureTracker,
    tracker_frame: TrackerFrame,
    pending: Vec<PendingInvalidation>,
    totals: Classification,
    total_invalidated: u64,
    total_arena_writes: u64,
    total_tracker_ns: u64,
    max_tracker_ns: u64,
    /// Frames whose end-of-frame valid sets differed between the two
    /// ordering models, and the summed size of the differences.
    order_mismatch_frames: u64,
    order_mismatch_captures: u64,
    total_write_cb_after_draw_cb: u64,
    total_write_after_draw_in_cb: u64,
    unsubmitted_recordings: u64,
    resubmitted_recordings: u64,
    executed_secondaries: u64,
    last_present: Option<Instant>,
}

impl ProbeState {
    fn new() -> Self {
        Self {
            frame: 0,
            counts: FrameCounts {
                draw_indexed: 0,
                draw_indexed_elsewhere: 0,
                draw_indexed_terrain_unbound: 0,
                draw: 0,
                draw_indexed_indirect: 0,
            },
            current: BTreeSet::new(),
            previous: BTreeSet::new(),
            tracked: None,
            tracked_since_frame: 0,
            tracked_streak: 0,
            buffers: BTreeMap::new(),
            dead: BTreeMap::new(),
            frames_with_terrain: 0,
            total_terrain_draws: 0,
            tuple_carry_over: 0,
            tuple_added: 0,
            tuple_removed: 0,
            terrain_buffers_destroyed: 0,
            handle_recycles: 0,
            in_place_writes: 0,
            tracked_range_overwrites: 0,
            vertex_writes_stride_aligned: 0,
            vertex_writes_stride_misaligned: 0,
            tracker: CaptureTracker::new(ASSUMED_VERTEX_STRIDE),
            record_order: CaptureTracker::new(ASSUMED_VERTEX_STRIDE),
            tracker_frame: TrackerFrame::default(),
            pending: Vec::new(),
            totals: Classification::default(),
            total_invalidated: 0,
            total_arena_writes: 0,
            total_tracker_ns: 0,
            max_tracker_ns: 0,
            order_mismatch_frames: 0,
            order_mismatch_captures: 0,
            total_write_cb_after_draw_cb: 0,
            total_write_after_draw_in_cb: 0,
            unsubmitted_recordings: 0,
            resubmitted_recordings: 0,
            executed_secondaries: 0,
            last_present: None,
        }
    }
}

static STATE: LazyLock<Mutex<ProbeState>> = LazyLock::new(|| Mutex::new(ProbeState::new()));
static RECORDINGS: Mutex<BTreeMap<u64, Recording>> = Mutex::new(BTreeMap::new());

/// Poison is recovered from rather than propagated, unlike everywhere else
/// in this layer. The probe owns no Vulkan object and changes nothing the
/// game asked for, so a panic inside one of its hooks must not be allowed to
/// escalate into every later draw killing the process — a diagnostic that
/// can take the game down is worse than no diagnostic.
fn with_state<T>(read: impl FnOnce(&mut ProbeState) -> T) -> T {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    read(&mut guard)
}

/// As [`with_state`], for the per-command-buffer recordings. Never held at
/// the same time as [`STATE`]: every caller takes one, releases it, then
/// takes the other, so there is no lock order to get wrong.
fn with_recordings<T>(read: impl FnOnce(&mut BTreeMap<u64, Recording>) -> T) -> T {
    let mut guard = RECORDINGS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    read(&mut guard)
}

// ---------------------------------------------------------------------------
// Buffer lifetime — question 2's whole apparatus.
// ---------------------------------------------------------------------------

pub(crate) fn buffer_created(buffer: vk::Buffer, size: u64, usage: vk::BufferUsageFlags) {
    if buffer == vk::Buffer::null() {
        return;
    }
    let raw = buffer.as_raw();
    with_state(|state| {
        // A handle value the probe watched die, handed back by the driver
        // for a different buffer. This is the exact shape of the failure
        // §3.5 calls a GPU crash rather than a glitch: a capture keyed to
        // the handle alone would now be pointing at someone else's memory
        // while still looking live. Logged whether or not it ever happens,
        // because "we looked and it never happened" and "we never looked"
        // are different claims.
        if let Some(dead) = state.dead.remove(&raw) {
            state.handle_recycles += 1;
            tracing::info!(
                buffer = format!("0x{raw:x}"),
                old_size = dead.size,
                new_size = size,
                destroyed_frame = dead.destroyed_frame,
                current_frame = state.frame,
                terrain_frames = dead.terrain_frames,
                "geometry probe: VkBuffer handle recycled — a previously \
                 terrain-backing handle was reissued for a new buffer"
            );
        }
        let frame = state.frame;
        state.buffers.insert(
            raw,
            BufferInfo {
                size,
                usage,
                created_frame: frame,
                terrain_frames: 0,
                last_terrain_frame: None,
            },
        );
    });
}

pub(crate) fn buffer_destroyed(buffer: vk::Buffer) {
    if buffer == vk::Buffer::null() {
        return;
    }
    let raw = buffer.as_raw();
    with_state(|state| {
        // Host-side and immediate, unlike a copy: the spec forbids destroying
        // a buffer any pending submission still uses, so by now every
        // recorded use of it has executed and there is nothing to order.
        let dropped = state.tracker.buffer_destroyed(raw);
        state.record_order.buffer_destroyed(raw);
        if dropped > 0 {
            tracing::info!(
                buffer = format!("0x{raw:x}"),
                captures_dropped = dropped,
                "geometry probe: tracker dropped every capture naming a destroyed VkBuffer"
            );
        }
        let Some(info) = state.buffers.remove(&raw) else {
            return;
        };
        if info.terrain_frames == 0 {
            return;
        }
        state.terrain_buffers_destroyed += 1;
        let frame = state.frame;
        tracing::info!(
            buffer = format!("0x{raw:x}"),
            size = info.size,
            usage = format!("{:?}", info.usage),
            created_frame = info.created_frame,
            destroyed_frame = frame,
            lifetime_frames = frame.saturating_sub(info.created_frame),
            terrain_frames = info.terrain_frames,
            last_terrain_frame = ?info.last_terrain_frame,
            "geometry probe: terrain-backing VkBuffer destroyed"
        );
        state.dead.insert(
            raw,
            DeadBuffer {
                size: info.size,
                destroyed_frame: frame,
                terrain_frames: info.terrain_frames,
            },
        );
    });
}

/// A GPU-side write recorded into `command_buffer`. Every write is logged
/// for the submit-order tracker and applied to the record-order one at once;
/// the rest of this function is §3.6's original one-section check, for
/// writes into a buffer the probe has seen backing terrain. The handle
/// survives such a write, so this is the case where "the tuple is
/// unchanged" and "the geometry is unchanged" come apart.
pub(crate) fn buffer_written(
    command_buffer: vk::CommandBuffer,
    dst: vk::Buffer,
    offset: u64,
    size: u64,
    via: &'static str,
) {
    if dst == vk::Buffer::null() {
        return;
    }
    let raw = dst.as_raw();
    with_recordings(|recordings| {
        recordings
            .entry(command_buffer.as_raw())
            .or_default()
            .events
            .push(Event::Write {
                buffer: raw,
                offset,
                size,
            });
    });
    with_state(|state| {
        let frame = state.frame;
        let rec = state.record_order.write(raw, offset, size, frame);
        state.tracker_frame.record_order_invalidated += rec.invalidated.len() as u64;

        let Some(info) = state.buffers.get(&raw) else {
            return;
        };
        if info.terrain_frames == 0 {
            return;
        }
        let terrain_frames = info.terrain_frames;
        state.in_place_writes += 1;

        // Does this write land on the bytes the tracked section is actually
        // reading? Same handle, same draw parameters, different geometry is
        // the failure a handle-keyed capture cannot see; naming it precisely
        // is the difference between "the game writes into this arena" (which
        // it does constantly, and which proves nothing) and "the game
        // overwrote what we captured".
        // Same extents the all-captures tracker uses, so the two checks
        // cannot disagree about what "this section's bytes" means.
        let overlaps = |extent: Option<crate::capture_tracker::Extent>| {
            extent.is_some_and(|e| offset < e.end && e.start < offset.saturating_add(size))
        };
        let tracked = state.tracked;
        let vertex_hit = tracked
            .filter(|tuple| tuple.vertex_buffer == raw)
            .is_some_and(|tuple| overlaps(tuple.vertex_extent(ASSUMED_VERTEX_STRIDE)));
        let index_hit = tracked
            .filter(|tuple| tuple.index_buffer == raw)
            .is_some_and(|tuple| overlaps(tuple.index_extent()));
        if vertex_hit || index_hit {
            state.tracked_range_overwrites += 1;
        }

        // Keep the stride assumption honest (see `ASSUMED_VERTEX_STRIDE`): a
        // write into the vertex arena that is not a whole number of vertices
        // means the assumed layout is wrong and every `vertex_hit` above is
        // noise. Only counted for the vertex side, since the index side
        // needs no assumption.
        let is_vertex_arena = tracked.is_some_and(|tuple| tuple.vertex_buffer == raw);
        if is_vertex_arena {
            if size.is_multiple_of(ASSUMED_VERTEX_STRIDE) {
                state.vertex_writes_stride_aligned += 1;
            } else {
                state.vertex_writes_stride_misaligned += 1;
            }
        }

        tracing::info!(
            buffer = format!("0x{raw:x}"),
            offset,
            size,
            via,
            frame = state.frame,
            terrain_frames,
            vertex_hit,
            index_hit,
            "geometry probe: in-place write into a terrain-backing VkBuffer \
             — same handle, new contents"
        );
    });
}

// ---------------------------------------------------------------------------
// Binds and draws.
// ---------------------------------------------------------------------------

pub(crate) fn vertex_buffers_bound(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    buffers: &[vk::Buffer],
    offsets: &[vk::DeviceSize],
) {
    // §1.2/§2.6 both establish terrain binds exactly one vertex binding at
    // slot 0; anything else is some other pipeline's bind and is not what
    // this probe captures.
    if first_binding != 0 || buffers.is_empty() {
        return;
    }
    let entry = (buffers[0].as_raw(), offsets.first().copied().unwrap_or(0));
    with_recordings(|recordings| {
        recordings
            .entry(command_buffer.as_raw())
            .or_default()
            .binds
            .vertex = Some(entry);
    });
}

pub(crate) fn index_buffer_bound(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    with_recordings(|recordings| {
        recordings
            .entry(command_buffer.as_raw())
            .or_default()
            .binds
            .index = Some((buffer.as_raw(), offset, index_type));
    });
}

/// A `vkCmdDrawIndexed` that the pass registry says is inside a
/// `terrain`-classified pass. `in_terrain` is resolved by the caller, which
/// is the only place with access to the overlay's active-pass registry.
pub(crate) fn draw_indexed(
    command_buffer: vk::CommandBuffer,
    in_terrain: bool,
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
) {
    if !in_terrain {
        with_state(|state| state.counts.draw_indexed_elsewhere += 1);
        return;
    }
    // Resolve the tuple and log it in one lock: the draw joins this command
    // buffer's event log exactly where it was recorded, after any write
    // recorded before it.
    let tuple = with_recordings(|recordings| {
        let recording = recordings.entry(command_buffer.as_raw()).or_default();
        let (Some((vertex_buffer, vertex_offset)), Some((index_buffer, index_offset, index_type))) =
            (recording.binds.vertex, recording.binds.index)
        else {
            return None;
        };
        let tuple = SectionDraw {
            vertex_buffer,
            vertex_offset,
            index_buffer,
            index_offset,
            index_type: index_type.as_raw(),
            first_index,
            index_count,
            base_vertex,
        };
        recording.events.push(Event::Draw(tuple));
        Some(tuple)
    });
    let Some(tuple) = tuple else {
        // A terrain indexed draw with no bind the probe saw. Counted, not
        // captured — and worth counting, because it would mean the geometry
        // came from somewhere these hooks don't reach.
        with_state(|state| state.counts.draw_indexed_terrain_unbound += 1);
        return;
    };
    with_state(|state| {
        state.counts.draw_indexed += 1;
        state.current.insert(tuple);
        let frame = state.frame;
        state.record_order.draw(tuple, frame);
        let (vertex_buffer, index_buffer) = (tuple.vertex_buffer, tuple.index_buffer);
        for raw in [vertex_buffer, index_buffer] {
            if let Some(info) = state.buffers.get_mut(&raw)
                && info.last_terrain_frame != Some(frame)
            {
                info.last_terrain_frame = Some(frame);
                info.terrain_frames += 1;
            }
        }
    });
}

pub(crate) fn draw(in_terrain: bool) {
    if in_terrain {
        with_state(|state| state.counts.draw += 1);
    }
}

pub(crate) fn draw_indexed_indirect(in_terrain: bool) {
    if in_terrain {
        with_state(|state| state.counts.draw_indexed_indirect += 1);
    }
}

/// Command buffers are recycled by the application; their sticky bind state
/// is not. Dropping it at reset/free keeps a draw from being attributed to a
/// bind that belonged to a previous recording.
pub(crate) fn command_buffer_reset(command_buffer: vk::CommandBuffer) {
    let unsubmitted = with_recordings(|recordings| {
        recordings
            .remove(&command_buffer.as_raw())
            .is_some_and(|recording| {
                recording.submits == 0 && !recording.executed && !recording.events.is_empty()
            })
    });
    if unsubmitted {
        with_state(|state| state.unsubmitted_recordings += 1);
    }
}

/// `vkCmdExecuteCommands`: a secondary's draws and writes execute at this
/// point of the primary, so its log is spliced in here. A secondary must be
/// fully recorded before it can be executed, so its log is complete.
pub(crate) fn commands_executed(primary: vk::CommandBuffer, secondaries: &[vk::CommandBuffer]) {
    let spliced = with_recordings(|recordings| {
        let mut events = Vec::new();
        for secondary in secondaries {
            if let Some(recording) = recordings.get_mut(&secondary.as_raw()) {
                recording.executed = true;
                events.extend_from_slice(&recording.events);
            }
        }
        let spliced = !events.is_empty();
        recordings
            .entry(primary.as_raw())
            .or_default()
            .events
            .extend(events);
        spliced
    });
    with_state(|state| {
        state.executed_secondaries += secondaries.len() as u64;
        if spliced {
            tracing::info!(
                secondaries = secondaries.len(),
                "geometry probe: spliced secondary command buffer events into a primary"
            );
        }
    });
}

/// One `VkSubmitInfo`'s (or `VkSubmitInfo2`'s) command buffers reaching the
/// queue, in order. This is where the authoritative tracker learns about a
/// draw or a write: see the module docs on why submission order rather than
/// recording order.
pub(crate) fn command_buffers_submitted(command_buffers: &[vk::CommandBuffer]) {
    for command_buffer in command_buffers {
        let logged = with_recordings(|recordings| {
            recordings
                .get_mut(&command_buffer.as_raw())
                .map(|recording| {
                    recording.submits += 1;
                    (recording.events.clone(), recording.submits)
                })
        });
        let Some((events, submits)) = logged else {
            with_state(|state| state.tracker_frame.command_buffers += 1);
            continue;
        };
        with_state(|state| replay(state, &events, submits));
    }
    with_state(|state| state.tracker_frame.submits += 1);
}

/// Apply one submitted command buffer's log to the authoritative tracker.
fn replay(state: &mut ProbeState, events: &[Event], submits: u32) {
    let frame = state.frame;
    let started = Instant::now();
    let mut drew_terrain = false;
    let mut wrote_arena = false;
    let mut pending = Vec::new();
    for event in events {
        match *event {
            Event::Draw(draw) => {
                drew_terrain = true;
                match state.tracker.draw(draw, frame) {
                    DrawOutcome::New => state.tracker_frame.new += 1,
                    DrawOutcome::Revalidated { .. } => state.tracker_frame.revalidated += 1,
                    DrawOutcome::Untrackable => state.tracker_frame.untrackable += 1,
                    DrawOutcome::Redrawn => {}
                }
            }
            Event::Write {
                buffer,
                offset,
                size,
            } => {
                let outcome = state.tracker.write(buffer, offset, size, frame);
                if !outcome.into_captured_buffer {
                    continue;
                }
                wrote_arena = true;
                state.tracker_frame.arena_writes += 1;
                if drew_terrain {
                    state.tracker_frame.write_after_draw_in_cb += 1;
                }
                for inv in outcome.invalidated {
                    state.tracker_frame.invalidated += 1;
                    state.tracker_frame.vertex_hits += u64::from(inv.vertex_hit);
                    state.tracker_frame.index_hits += u64::from(inv.index_hit);
                    let drawn_previous_frame = frame.checked_sub(1).is_some_and(|previous| {
                        inv.streak_start_frame <= previous && previous <= inv.last_drawn_frame
                    });
                    let extent = state
                        .tracker
                        .get(&inv.draw)
                        .and_then(|capture| capture.extents.vertex)
                        .map(|extent| (extent.start, extent.end));
                    pending.push(PendingInvalidation {
                        draw: inv.draw,
                        frame,
                        drawn_previous_frame,
                        on_screen: inv.last_drawn_frame + 1 >= frame,
                        write: (offset, size),
                        extent,
                    });
                }
            }
        }
    }
    let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    state.tracker_frame.tracker_ns += elapsed;
    state.pending.extend(pending);
    state.tracker_frame.command_buffers += 1;
    if wrote_arena && state.tracker_frame.terrain_draw_submitted {
        state.tracker_frame.write_cb_after_draw_cb += 1;
    }
    if drew_terrain {
        state.tracker_frame.terrain_draw_submitted = true;
    }
    if submits > 1 {
        state.resubmitted_recordings += 1;
    }
}

/// Classify every invalidation from frame `closing - 1` now that frame
/// `closing` (its N+1) is complete, and drop them from the pending list.
fn classify_pending(state: &mut ProbeState, closing: u64) -> Classification {
    let mut resolved = Classification::default();
    let tracker = &state.tracker;
    state.pending.retain(|pending| {
        if pending.frame + 1 > closing {
            return true;
        }
        if !pending.on_screen {
            resolved.offscreen += 1;
            return false;
        }
        let stayed = tracker.get(&pending.draw).is_some_and(|capture| {
            capture.drawn_in(pending.frame) && capture.drawn_in(pending.frame + 1)
        });
        if pending.drawn_previous_frame && stayed {
            resolved.silent += 1;
            // Rare enough to log each one; this is the case §5 asked for.
            let (write_offset, write_size) = pending.write;
            let exact = pending.extent == Some((write_offset, write_offset + write_size));
            tracing::info!(
                tuple = pending.draw.render(),
                frame = pending.frame,
                write_offset,
                write_size,
                extent = ?pending.extent,
                exact,
                "geometry probe: silent overwrite — tuple drawn in N-1, N and N+1 \
                 with its bytes rewritten in N"
            );
        } else {
            resolved.churn += 1;
        }
        false
    });
    resolved
}

/// Close the all-captures tracker's frame: classify, compare the two
/// ordering models, log one line, evict. Runs for every present, terrain or
/// not, so a pending classification never waits on a menu frame.
fn close_tracker_frame(state: &mut ProbeState) {
    let frame = state.frame;
    let resolved = classify_pending(state, frame);
    state.totals.silent += resolved.silent;
    state.totals.churn += resolved.churn;
    state.totals.offscreen += resolved.offscreen;

    let tf = std::mem::take(&mut state.tracker_frame);
    let now = Instant::now();
    let frame_us = state
        .last_present
        .map(|last| u64::try_from(now.duration_since(last).as_micros()).unwrap_or(u64::MAX));
    state.last_present = Some(now);

    let active = state.tracker.len() > 0 || tf.arena_writes > 0;
    if active {
        let valid = state.tracker.valid_captures().count();
        let valid_offscreen = state
            .tracker
            .valid_captures()
            .filter(|capture| capture.last_drawn_frame < frame)
            .count();
        // What a consumer that bounds "still part of the world" by recency
        // would be offered (see `CaptureTracker::valid_drawn_since`).
        let valid_recent = state
            .tracker
            .valid_drawn_since(frame.saturating_sub(CONSUMER_RECENCY_FRAMES))
            .count();
        // Where the two ordering models disagree about validity right now.
        let mismatch = state
            .tracker
            .valid_captures()
            .filter(|c| {
                !state
                    .record_order
                    .get(&c.draw)
                    .is_some_and(|r| r.is_valid())
            })
            .count()
            + state
                .record_order
                .valid_captures()
                .filter(|r| !state.tracker.get(&r.draw).is_some_and(|c| c.is_valid()))
                .count();
        if mismatch > 0 {
            state.order_mismatch_frames += 1;
            state.order_mismatch_captures += mismatch as u64;
        }
        state.total_invalidated += tf.invalidated;
        state.total_arena_writes += tf.arena_writes;
        state.total_tracker_ns += tf.tracker_ns;
        state.max_tracker_ns = state.max_tracker_ns.max(tf.tracker_ns);
        state.total_write_cb_after_draw_cb += tf.write_cb_after_draw_cb;
        state.total_write_after_draw_in_cb += tf.write_after_draw_in_cb;
        tracing::info!(
            frame,
            captures = state.tracker.len(),
            valid,
            valid_offscreen,
            valid_recent,
            arena_writes = tf.arena_writes,
            invalidated = tf.invalidated,
            vertex_hits = tf.vertex_hits,
            index_hits = tf.index_hits,
            new = tf.new,
            revalidated = tf.revalidated,
            untrackable = tf.untrackable,
            silent = resolved.silent,
            churn = resolved.churn,
            offscreen = resolved.offscreen,
            submits = tf.submits,
            command_buffers = tf.command_buffers,
            write_cb_after_draw_cb = tf.write_cb_after_draw_cb,
            write_after_draw_in_cb = tf.write_after_draw_in_cb,
            record_order_invalidated = tf.record_order_invalidated,
            order_mismatch = mismatch,
            tracker_ns = tf.tracker_ns,
            frame_us = ?frame_us,
            "geometry probe: tracker frame"
        );
    }

    if frame > EVICT_AFTER_FRAMES && frame.is_multiple_of(600) {
        let horizon = frame - EVICT_AFTER_FRAMES;
        state.tracker.evict_not_drawn_since(horizon);
        state.record_order.evict_not_drawn_since(horizon);
    }
}

// ---------------------------------------------------------------------------
// Frame boundary.
// ---------------------------------------------------------------------------

/// Close the frame and report. Called from the `vkQueuePresentKHR` hook,
/// before forwarding.
pub(crate) fn frame_presented() {
    with_state(|state| {
        close_tracker_frame(state);
        let draws = state.counts.draw_indexed;
        if draws == 0 && state.current.is_empty() {
            // A GUI-only frame (main menu, loading screen). Advance the
            // frame number so lifetimes stay in real frames, but don't let
            // it count as evidence about terrain either way.
            state.frame += 1;
            state.counts = FrameCounts::default();
            return;
        }

        let carried = state.current.intersection(&state.previous).count() as u64;
        let added = state.current.difference(&state.previous).count() as u64;
        let removed = state.previous.difference(&state.current).count() as u64;
        let distinct_vertex_buffers = state
            .current
            .iter()
            .map(|tuple| tuple.vertex_buffer)
            .collect::<BTreeSet<_>>()
            .len();
        let distinct_index_buffers = state
            .current
            .iter()
            .map(|tuple| tuple.index_buffer)
            .collect::<BTreeSet<_>>()
            .len();

        // The pinned section: still there, or gone and re-pinned.
        let tracked_present = state
            .tracked
            .is_some_and(|tuple| state.current.contains(&tuple));
        if tracked_present {
            state.tracked_streak += 1;
        } else {
            if let Some(lost) = state.tracked {
                tracing::info!(
                    tuple = lost.render(),
                    survived_frames = state.tracked_streak,
                    first_seen_frame = state.tracked_since_frame,
                    lost_at_frame = state.frame,
                    "geometry probe: tracked section tuple no longer drawn"
                );
            }
            state.tracked = state.current.iter().next().copied();
            state.tracked_streak = if state.tracked.is_some() { 1 } else { 0 };
            state.tracked_since_frame = state.frame;
            if let Some(tuple) = state.tracked {
                tracing::info!(
                    tuple = tuple.render(),
                    frame = state.frame,
                    "geometry probe: tracking section tuple"
                );
            }
        }

        state.frames_with_terrain += 1;
        state.total_terrain_draws += draws;
        state.tuple_carry_over += carried;
        state.tuple_added += added;
        state.tuple_removed += removed;

        tracing::info!(
            frame = state.frame,
            terrain_draws = draws,
            distinct_tuples = state.current.len(),
            distinct_vertex_buffers,
            distinct_index_buffers,
            carried,
            added,
            removed,
            tracked_streak = state.tracked_streak,
            indexed_elsewhere = state.counts.draw_indexed_elsewhere,
            terrain_unbound = state.counts.draw_indexed_terrain_unbound,
            terrain_draw_nonindexed = state.counts.draw,
            terrain_draw_indirect = state.counts.draw_indexed_indirect,
            "geometry probe: frame"
        );

        state.previous = std::mem::take(&mut state.current);
        state.counts = FrameCounts::default();
        state.frame += 1;
    });
}

/// One summary line, logged at device teardown so a run that ends with the
/// harness killing the process still leaves a total behind.
pub(crate) fn log_summary() {
    with_state(|state| {
        tracing::info!(
            frames = state.frame,
            frames_with_terrain = state.frames_with_terrain,
            total_terrain_draws = state.total_terrain_draws,
            tuple_carry_over = state.tuple_carry_over,
            tuple_added = state.tuple_added,
            tuple_removed = state.tuple_removed,
            terrain_buffers_destroyed = state.terrain_buffers_destroyed,
            handle_recycles = state.handle_recycles,
            in_place_writes = state.in_place_writes,
            tracked_range_overwrites = state.tracked_range_overwrites,
            vertex_writes_stride_aligned = state.vertex_writes_stride_aligned,
            vertex_writes_stride_misaligned = state.vertex_writes_stride_misaligned,
            live_buffers = state.buffers.len(),
            "geometry probe: summary"
        );
        tracing::info!(
            captures = state.tracker.len(),
            total_arena_writes = state.total_arena_writes,
            total_invalidated = state.total_invalidated,
            silent = state.totals.silent,
            churn = state.totals.churn,
            offscreen = state.totals.offscreen,
            pending_unclassified = state.pending.len(),
            total_tracker_ns = state.total_tracker_ns,
            max_tracker_ns = state.max_tracker_ns,
            order_mismatch_frames = state.order_mismatch_frames,
            order_mismatch_captures = state.order_mismatch_captures,
            write_cb_after_draw_cb = state.total_write_cb_after_draw_cb,
            write_after_draw_in_cb = state.total_write_after_draw_in_cb,
            unsubmitted_recordings = state.unsubmitted_recordings,
            resubmitted_recordings = state.resubmitted_recordings,
            executed_secondaries = state.executed_secondaries,
            "geometry probe: tracker summary"
        );
    });
}

/// The probe's state is process-global by design — it mirrors one game
/// process — so tests that touch it share it and must not run concurrently.
/// This serialises them and hands each one a clean slate; it lives outside
/// `tests` so `lib.rs`'s hook-level tests take the same lock. Poison is
/// deliberately ignored: a failing test panics while holding this lock, and
/// every *other* test failing with `PoisonError` would bury the one real
/// failure under a dozen fake ones.
#[cfg(test)]
pub(crate) fn exclusive_for_test() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    let guard = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    with_state(|state| *state = ProbeState::new());
    with_recordings(BTreeMap::clear);
    guard
}

/// Every write logged against `command_buffer`, as `(buffer, offset, size)`,
/// for hook-level tests that need to see what a hook handed the probe.
#[cfg(test)]
pub(crate) fn logged_writes_for_test(command_buffer: vk::CommandBuffer) -> Vec<(u64, u64, u64)> {
    with_recordings(|recordings| {
        recordings
            .get(&command_buffer.as_raw())
            .map(|recording| {
                recording
                    .events
                    .iter()
                    .filter_map(|event| match *event {
                        Event::Write {
                            buffer,
                            offset,
                            size,
                        } => Some((buffer, offset, size)),
                        Event::Draw(_) => None,
                    })
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// How many command buffers the authoritative tracker has replayed this
/// frame, for the submit hook's test.
#[cfg(test)]
pub(crate) fn replayed_command_buffers_for_test() -> u64 {
    with_state(|state| state.tracker_frame.command_buffers)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// See [`exclusive_for_test`].
    fn probe_test(body: impl FnOnce()) {
        let _guard = exclusive_for_test();
        body();
    }

    fn buffer(raw: u64) -> vk::Buffer {
        vk::Buffer::from_raw(raw)
    }

    fn command_buffer() -> vk::CommandBuffer {
        // Never dereferenced: every probe entry point keys command buffers
        // by `as_raw()` and nothing here reads the dispatch word.
        vk::CommandBuffer::from_raw(0x1234)
    }

    fn bind_and_draw(index_count: u32, first_index: u32, base_vertex: i32) {
        let cb = command_buffer();
        vertex_buffers_bound(cb, 0, &[buffer(0xA0)], &[0]);
        index_buffer_bound(cb, buffer(0xB0), 0, vk::IndexType::UINT16);
        draw_indexed(cb, true, index_count, first_index, base_vertex);
    }

    /// The property §3.6 is actually built to measure: an unchanged draw
    /// repeated across a frame boundary must read as carried, not as a new
    /// tuple plus a removed one.
    #[test]
    fn identical_draw_across_frames_reads_as_carried() {
        probe_test(|| {
            bind_and_draw(384, 0, 0);
            frame_presented();
            bind_and_draw(384, 0, 0);
            frame_presented();
            with_state(|state| {
                assert_eq!(state.frames_with_terrain, 2);
                assert_eq!(state.tuple_carry_over, 1);
                // One "added" from the first frame, which has no predecessor.
                assert_eq!(state.tuple_added, 1);
                assert_eq!(state.tuple_removed, 0);
                assert_eq!(state.tracked_streak, 2);
            });
        });
    }

    /// The counter-case. If a remesh changes any field of the tuple, the
    /// probe must report a replacement rather than quietly matching on the
    /// buffer handle alone — otherwise a "stable" result would be an
    /// artifact of what the comparison ignores.
    #[test]
    fn changed_draw_parameters_read_as_replacement() {
        probe_test(|| {
            bind_and_draw(384, 0, 0);
            frame_presented();
            bind_and_draw(390, 0, 0);
            frame_presented();
            with_state(|state| {
                assert_eq!(state.tuple_carry_over, 0);
                assert_eq!(state.tuple_added, 2);
                assert_eq!(state.tuple_removed, 1);
                assert_eq!(state.tracked_streak, 1);
            });
        });
    }

    /// Question 2's detectability claim, asserted rather than assumed: a
    /// destroy followed by a create at the same numeric handle has to be
    /// *named* a recycle. If this ever silently passed, the probe would be
    /// reporting "handles are stable" about a handle that had died.
    #[test]
    fn destroy_then_recreate_at_same_handle_is_named_a_recycle() {
        probe_test(|| {
            buffer_created(buffer(0xA0), 4096, vk::BufferUsageFlags::VERTEX_BUFFER);
            buffer_created(buffer(0xB0), 2048, vk::BufferUsageFlags::INDEX_BUFFER);
            bind_and_draw(384, 0, 0);
            frame_presented();
            buffer_destroyed(buffer(0xA0));
            with_state(|state| assert_eq!(state.terrain_buffers_destroyed, 1));
            buffer_created(buffer(0xA0), 8192, vk::BufferUsageFlags::VERTEX_BUFFER);
            with_state(|state| assert_eq!(state.handle_recycles, 1));
        });
    }

    /// A buffer the probe never saw backing terrain is not interesting, and
    /// its destruction must not inflate the invalidation numbers.
    #[test]
    fn destroying_an_unrelated_buffer_reports_nothing() {
        probe_test(|| {
            buffer_created(buffer(0xC0), 1024, vk::BufferUsageFlags::UNIFORM_BUFFER);
            buffer_destroyed(buffer(0xC0));
            with_state(|state| {
                assert_eq!(state.terrain_buffers_destroyed, 0);
                assert_eq!(state.handle_recycles, 0);
            });
        });
    }

    /// The silent case: handle alive, contents replaced. The probe has to
    /// count it, because this is the one failure mode a handle-keyed capture
    /// cannot notice on its own.
    #[test]
    fn in_place_write_into_terrain_buffer_is_counted() {
        probe_test(|| {
            buffer_created(buffer(0xA0), 4096, vk::BufferUsageFlags::VERTEX_BUFFER);
            buffer_created(buffer(0xB0), 2048, vk::BufferUsageFlags::INDEX_BUFFER);
            bind_and_draw(384, 0, 0);
            frame_presented();
            buffer_written(command_buffer(), buffer(0xA0), 0, 4096, "vkCmdCopyBuffer");
            buffer_written(command_buffer(), buffer(0xC0), 0, 64, "vkCmdCopyBuffer");
            with_state(|state| assert_eq!(state.in_place_writes, 1));
        });
    }

    /// Question 2's sharp case, asserted both ways. The shared-arena layout
    /// the live run found means "this buffer was written" is almost always
    /// true and almost never interesting; only an overlap with the bytes the
    /// captured draw reads is evidence the capture went stale. A detector
    /// that fired on any write to the arena would report a refutation every
    /// frame regardless of the truth, so the negative half of this test is
    /// the half that makes the positive half mean anything.
    #[test]
    fn only_a_write_overlapping_the_tracked_index_range_counts() {
        probe_test(|| {
            buffer_created(buffer(0xA0), 1 << 20, vk::BufferUsageFlags::VERTEX_BUFFER);
            buffer_created(buffer(0xB0), 1 << 20, vk::BufferUsageFlags::INDEX_BUFFER);
            let cb = command_buffer();
            vertex_buffers_bound(cb, 0, &[buffer(0xA0)], &[0]);
            index_buffer_bound(cb, buffer(0xB0), 0, vk::IndexType::UINT32);
            // first_index 100, count 60, 4 bytes each: bytes [400, 640).
            draw_indexed(cb, true, 60, 100, 0);
            frame_presented();

            buffer_written(command_buffer(), buffer(0xB0), 0, 400, "vkCmdCopyBuffer");
            buffer_written(command_buffer(), buffer(0xB0), 640, 4096, "vkCmdCopyBuffer");
            with_state(|state| {
                assert_eq!(state.in_place_writes, 2);
                assert_eq!(state.tracked_range_overwrites, 0);
            });

            buffer_written(command_buffer(), buffer(0xB0), 384, 32, "vkCmdCopyBuffer");
            with_state(|state| assert_eq!(state.tracked_range_overwrites, 1));
        });
    }

    /// The same discrimination on the side that actually identifies a
    /// section. The live run found one shared vertex arena behind every
    /// terrain draw, with `baseVertex` as the only per-section
    /// discriminator — so a detector that could not tell "wrote into the
    /// arena" from "wrote over this section" would report a refutation on
    /// every frame of every run. The first two writes here are the ones that
    /// must *not* count.
    #[test]
    fn only_a_write_overlapping_the_tracked_vertex_range_counts() {
        probe_test(|| {
            buffer_created(buffer(0xA0), 1 << 24, vk::BufferUsageFlags::VERTEX_BUFFER);
            buffer_created(buffer(0xB0), 1 << 20, vk::BufferUsageFlags::INDEX_BUFFER);
            let cb = command_buffer();
            vertex_buffers_bound(cb, 0, &[buffer(0xA0)], &[0]);
            index_buffer_bound(cb, buffer(0xB0), 0, vk::IndexType::UINT32);
            // baseVertex 1000, 888 indices = 148 quads = 592 vertices.
            // At 28 bytes a vertex: [28000, 28000 + 16576).
            draw_indexed(cb, true, 888, 0, 1000);
            frame_presented();

            buffer_written(command_buffer(), buffer(0xA0), 0, 28000, "vkCmdCopyBuffer");
            buffer_written(
                command_buffer(),
                buffer(0xA0),
                28000 + 16576,
                65520,
                "vkCmdCopyBuffer",
            );
            with_state(|state| {
                assert_eq!(state.in_place_writes, 2);
                assert_eq!(state.tracked_range_overwrites, 0);
                assert_eq!(state.vertex_writes_stride_aligned, 2);
                assert_eq!(state.vertex_writes_stride_misaligned, 0);
            });

            buffer_written(
                command_buffer(),
                buffer(0xA0),
                28000,
                16576,
                "vkCmdCopyBuffer",
            );
            with_state(|state| assert_eq!(state.tracked_range_overwrites, 1));

            // A write that is not a whole number of vertices is the signal
            // that ASSUMED_VERTEX_STRIDE is wrong; it must be tallied rather
            // than silently folded in with the aligned ones.
            buffer_written(command_buffer(), buffer(0xA0), 0, 30, "vkCmdCopyBuffer");
            with_state(|state| assert_eq!(state.vertex_writes_stride_misaligned, 1));
        });
    }

    /// The range arithmetic itself, separately from the detector that uses
    /// it — an off-by-one here would silently widen or narrow every overlap
    /// test above. The probe's one-section check now uses the tracker's
    /// extents, so this pins the two to the same numbers.
    #[test]
    fn index_and_vertex_extents_follow_the_index_type() {
        let base = SectionDraw {
            vertex_buffer: 0,
            vertex_offset: 0,
            index_buffer: 0,
            index_offset: 64,
            index_type: vk::IndexType::UINT32.as_raw(),
            first_index: 12,
            index_count: 6,
            base_vertex: 0,
        };
        let range = |e: Option<crate::capture_tracker::Extent>| e.map(|e| (e.start, e.end));
        assert_eq!(range(base.index_extent()), Some((64 + 48, 64 + 48 + 24)));
        // firstIndex 12 + 6 indices = 3 quads of the pattern, widened from
        // baseVertex 0: 12 vertices.
        assert_eq!(
            range(base.vertex_extent(ASSUMED_VERTEX_STRIDE)),
            Some((0, 12 * ASSUMED_VERTEX_STRIDE))
        );
        // Not a whole number of quads: the quad-topology derivation does not
        // apply and the probe must decline to guess rather than round.
        assert_eq!(
            SectionDraw {
                index_count: 7,
                ..base
            }
            .vertex_extent(ASSUMED_VERTEX_STRIDE),
            None
        );
        let narrow = SectionDraw {
            index_type: vk::IndexType::UINT16.as_raw(),
            ..base
        };
        assert_eq!(range(narrow.index_extent()), Some((64 + 24, 64 + 24 + 12)));
    }

    /// Frames with no terrain draw at all (menus, loading) must advance the
    /// frame counter without being counted as evidence — otherwise a long
    /// main-menu prelude would read as thousands of frames of perfect
    /// stability.
    #[test]
    fn terrainless_frames_advance_the_clock_but_prove_nothing() {
        probe_test(|| {
            frame_presented();
            frame_presented();
            with_state(|state| {
                assert_eq!(state.frame, 2);
                assert_eq!(state.frames_with_terrain, 0);
            });
        });
    }

    /// A draw whose binds the probe never saw must not be silently folded
    /// into the captured set — it is exactly the case that would make a
    /// capture point at the wrong memory.
    #[test]
    fn draw_without_binds_is_counted_not_captured() {
        probe_test(|| {
            draw_indexed(command_buffer(), true, 384, 0, 0);
            with_state(|state| {
                assert_eq!(state.counts.draw_indexed, 0);
                assert_eq!(state.counts.draw_indexed_terrain_unbound, 1);
                assert!(state.current.is_empty());
            });
        });
    }

    /// Sub-allocation guard: two sections out of one buffer at different
    /// offsets are two captures, not one. Dropping the bind offsets from the
    /// tuple would make this test fail, which is why they are in it.
    #[test]
    fn same_buffer_different_offsets_are_distinct_sections() {
        probe_test(|| {
            let cb = command_buffer();
            vertex_buffers_bound(cb, 0, &[buffer(0xA0)], &[0]);
            index_buffer_bound(cb, buffer(0xB0), 0, vk::IndexType::UINT16);
            draw_indexed(cb, true, 384, 0, 0);
            vertex_buffers_bound(cb, 0, &[buffer(0xA0)], &[4096]);
            draw_indexed(cb, true, 384, 0, 0);
            with_state(|state| assert_eq!(state.current.len(), 2));
        });
    }

    /// Terrain binds slot 0 (§1.2). A bind at another slot belongs to some
    /// other pipeline and must not overwrite the captured one.
    #[test]
    fn non_zero_binding_slot_is_ignored() {
        probe_test(|| {
            let cb = command_buffer();
            vertex_buffers_bound(cb, 0, &[buffer(0xA0)], &[0]);
            vertex_buffers_bound(cb, 1, &[buffer(0xEE)], &[0]);
            index_buffer_bound(cb, buffer(0xB0), 0, vk::IndexType::UINT16);
            draw_indexed(cb, true, 384, 0, 0);
            with_state(|state| {
                assert_eq!(
                    state.current.iter().next().map(|tuple| tuple.vertex_buffer),
                    Some(0xA0)
                );
            });
        });
    }

    // -- The all-captures tracker as the probe drives it -------------------

    const DRAW_CB: u64 = 0x1111;
    const UPLOAD_CB: u64 = 0x2222;

    fn cb(raw: u64) -> vk::CommandBuffer {
        vk::CommandBuffer::from_raw(raw)
    }

    /// One section at baseVertex 1000, 1 quad: vertex bytes [28000, 28112).
    fn record_section_draw(raw: u64) {
        let cb = cb(raw);
        vertex_buffers_bound(cb, 0, &[buffer(0xA0)], &[0]);
        index_buffer_bound(cb, buffer(0xB0), 0, vk::IndexType::UINT32);
        draw_indexed(cb, true, 6, 0, 1000);
    }

    fn record_section_overwrite(raw: u64) {
        buffer_written(cb(raw), buffer(0xA0), 28_000, 112, "vkCmdCopyBuffer");
    }

    fn the_section() -> SectionDraw {
        SectionDraw {
            vertex_buffer: 0xA0,
            vertex_offset: 0,
            index_buffer: 0xB0,
            index_offset: 0,
            index_type: vk::IndexType::UINT32.as_raw(),
            first_index: 0,
            index_count: 6,
            base_vertex: 1000,
        }
    }

    fn submit(raw: u64) {
        command_buffers_submitted(&[cb(raw)]);
    }

    fn valid_in(tracker: &CaptureTracker) -> bool {
        tracker
            .get(&the_section())
            .is_some_and(crate::capture_tracker::Capture::is_valid)
    }

    /// Recorded draw-then-write, submitted write-then-draw. The GPU runs the
    /// copy first, so the draw read the new bytes and the capture is valid.
    /// The record-order model says the opposite, and the probe must report
    /// that the two disagree — this is the case that makes record-time
    /// tracking unsound for a game that submits uploads ahead of drawing.
    #[test]
    fn submission_order_decides_validity_not_recording_order() {
        probe_test(|| {
            record_section_draw(DRAW_CB);
            record_section_overwrite(UPLOAD_CB);
            submit(UPLOAD_CB);
            submit(DRAW_CB);
            with_state(|state| {
                assert!(valid_in(&state.tracker), "submit order: copy ran first");
                assert!(!valid_in(&state.record_order), "record order: copy last");
            });
            frame_presented();
            with_state(|state| assert_eq!(state.order_mismatch_frames, 1));
        });
    }

    /// The converse: recorded write-then-draw, submitted draw-then-write.
    /// The draw ran on the old bytes and the copy then replaced them, so the
    /// capture is stale; the record-order model would have called it valid,
    /// which is the unsafe direction.
    #[test]
    fn a_write_submitted_after_the_draw_invalidates_even_if_recorded_first() {
        probe_test(|| {
            record_section_overwrite(UPLOAD_CB);
            record_section_draw(DRAW_CB);
            submit(DRAW_CB);
            submit(UPLOAD_CB);
            with_state(|state| {
                assert!(!valid_in(&state.tracker));
                assert!(valid_in(&state.record_order));
                assert_eq!(state.tracker_frame.write_cb_after_draw_cb, 1);
            });
        });
    }

    /// Within one command buffer, recording order is execution order.
    #[test]
    fn within_one_command_buffer_the_recorded_order_holds() {
        probe_test(|| {
            record_section_draw(DRAW_CB);
            record_section_overwrite(DRAW_CB);
            submit(DRAW_CB);
            with_state(|state| {
                assert!(!valid_in(&state.tracker));
                assert_eq!(state.tracker_frame.write_after_draw_in_cb, 1);
            });
        });
    }

    /// A recording that is reset without ever being submitted never ran, so
    /// its writes must not invalidate anything.
    #[test]
    fn an_unsubmitted_recording_is_never_applied() {
        probe_test(|| {
            record_section_draw(DRAW_CB);
            submit(DRAW_CB);
            record_section_overwrite(UPLOAD_CB);
            command_buffer_reset(cb(UPLOAD_CB));
            with_state(|state| {
                assert!(valid_in(&state.tracker));
                assert_eq!(state.unsubmitted_recordings, 1);
            });
        });
    }

    /// A secondary's write executes inside the primary that runs it.
    #[test]
    fn a_secondary_write_lands_when_its_primary_is_submitted() {
        probe_test(|| {
            record_section_draw(DRAW_CB);
            submit(DRAW_CB);
            record_section_overwrite(UPLOAD_CB);
            commands_executed(cb(0x3333), &[cb(UPLOAD_CB)]);
            with_state(|state| assert!(valid_in(&state.tracker)));
            submit(0x3333);
            with_state(|state| assert!(!valid_in(&state.tracker)));
            // The secondary itself is not "recorded but never submitted".
            command_buffer_reset(cb(UPLOAD_CB));
            with_state(|state| assert_eq!(state.unsubmitted_recordings, 0));
        });
    }

    /// Run one frame: optional draw, optional overwrite, in one command
    /// buffer, submitted, presented. The command buffer is re-begun first,
    /// as the game does.
    fn frame(draw: bool, overwrite: bool) {
        command_buffer_reset(cb(DRAW_CB));
        if draw {
            record_section_draw(DRAW_CB);
        }
        if overwrite {
            record_section_overwrite(DRAW_CB);
        }
        submit(DRAW_CB);
        frame_presented();
    }

    fn classified() -> (u64, u64, u64) {
        with_state(|state| {
            (
                state.totals.silent,
                state.totals.churn,
                state.totals.offscreen,
            )
        })
    }

    /// §5's fully silent case: drawn in N-1, overwritten in N while still
    /// drawn, drawn again in N+1. Nothing about the drawn set changed, so it
    /// must be classified silent — and only once frame N+1 has closed.
    #[test]
    fn an_overwrite_the_drawn_set_never_shows_is_silent() {
        probe_test(|| {
            frame(true, false);
            frame(true, true);
            assert_eq!(classified(), (0, 0, 0), "not classifiable until N+1");
            frame(true, false);
            assert_eq!(classified(), (1, 0, 0));
        });
    }

    /// The same overwrite where the tuple drops out of the set in N+1: a set
    /// diff sees the removal, so it is churn, not silent.
    #[test]
    fn an_overwrite_followed_by_the_tuple_leaving_is_churn() {
        probe_test(|| {
            frame(true, false);
            frame(true, true);
            frame(false, false);
            assert_eq!(classified(), (0, 1, 0));
        });
    }

    /// And where the tuple was not drawn in N-1 (it entered the set in N),
    /// also churn.
    #[test]
    fn an_overwrite_of_a_tuple_that_just_entered_is_churn() {
        probe_test(|| {
            frame(true, false);
            frame(false, false);
            frame(true, true);
            frame(true, false);
            assert_eq!(classified(), (0, 1, 0));
        });
    }

    /// A capture held while off screen and then overwritten — the case a
    /// shadow pass cares about and only byte tracking can see.
    #[test]
    fn an_overwrite_of_a_capture_held_off_screen_is_offscreen() {
        probe_test(|| {
            frame(true, false);
            frame(false, false);
            frame(false, false);
            frame(false, true);
            frame(false, false);
            assert_eq!(classified(), (0, 0, 1));
            with_state(|state| assert_eq!(state.total_invalidated, 1));
        });
    }
}
