//! Byte-range invalidation for captured terrain draws — `TIER3-ROUTES.md`
//! §3.4's rewritten second row.
//!
//! §3.6's probe found that terrain geometry does not live in per-section
//! `VkBuffer`s with lifetimes. It lives in a shared, never-freed vertex arena
//! that is rewritten in place by `vkCmdCopyBuffer`, so a captured draw tuple
//! can stay structurally valid — every handle live, every parameter unchanged
//! — while the bytes it reads are replaced underneath it. The only way to
//! know a capture still describes the geometry it was taken from is to watch
//! every write into the buffers it reads and compare byte ranges.
//!
//! This module is that comparison and nothing else. It is deliberately pure:
//! no Vulkan calls, no globals, no logging, plain `u64` handles. The layer's
//! hooks (via [`crate::geometry_probe`]) feed it events in whatever order
//! they decide is the execution order, and a future shadow pass reads back
//! [`CaptureTracker::valid_captures`]. Diagnostics — how often each kind of
//! invalidation happens, whether ordering models disagree — are the probe's
//! job, built on the return values here, not state this type keeps.
//!
//! ## What a capture's extent is, and the one inference in it
//!
//! A capture is keyed by its full draw tuple ([`SectionDraw`]) and holds two
//! extents: the index bytes it reads and the vertex bytes it reads.
//!
//! - **Index extent** is exact arithmetic: `[indexOffset + firstIndex × isz,
//!   + indexCount × isz)`, with the index size from the bound index type.
//! - **Vertex extent** is *derived*, because a draw call does not say which
//!   vertices its indices reference. Under §3.2's verified `QUADS` topology,
//!   terrain indices come from Mojang's shared quad-index buffer
//!   (`RenderSystem$AutoStorageIndexBuffer`, two triangles per quad, `0 1 2
//!   2 3 0` offset by 4 per quad), so `n` indices reference exactly `n / 6 ×
//!   4` consecutive vertices starting at `baseVertex`. That is how §3.6 bounded
//!   the tracked section, and it is repeated here, not re-verified: the
//!   tracker cannot read index *contents*. A translucency resort's sorted
//!   index buffer is a permutation of whole quads, so it references the same
//!   vertex set and the derivation still holds; an arbitrary index buffer
//!   would not, and the tracker would under-protect it. The stride
//!   ([`CaptureTracker::new`]'s argument) is the probe's 28-byte
//!   `DefaultVertexFormat.BLOCK` inference, which §3.6 checked against 4,393
//!   live copy sizes.
//!
//!   A non-zero `firstIndex` (never observed live — §3.1(2)) is handled
//!   conservatively: the extent is widened to `[baseVertex, baseVertex +
//!   (firstIndex + indexCount) / 6 × 4)` so it covers the true range under the
//!   quad-pattern reading rather than guessing which part is read. A draw
//!   whose `firstIndex` or `indexCount` is not a whole number of quads, or
//!   whose vertex start would be negative, gets no vertex extent and is
//!   reported [`Extents::is_trackable`]` == false`: the tracker cannot protect
//!   it, so [`CaptureTracker::valid_captures`] never offers it.
//!
//! ## Validity
//!
//! A capture is *valid* from the moment the game draws its tuple until a
//! write overlaps either extent. Drawing the same tuple again after an
//! overwrite re-validates it ([`DrawOutcome::Revalidated`]): the game itself
//! has just vouched for whatever those bytes now are. Byte tracking answers
//! "are these the bytes the game last drew with this tuple", which is *not*
//! "is this section still part of the world" — a section unloaded without its
//! arena slot being reused stays valid here. A consumer has to bound that
//! separately (e.g. [`CaptureTracker::valid_drawn_since`]).
//!
//! ## The interval structure
//!
//! Per `VkBuffer`, valid extents live in a `BTreeSet` ordered by start byte.
//! A write `[a, b)` scans starts in `[a − maxLen, b)`, where `maxLen` is the
//! longest extent ever inserted on that buffer, and keeps those whose end is
//! past `a`. Extents may overlap one another (every capture's index extent
//! starts at byte 0 of the shared index buffer), which is why this is a
//! sorted set with a length bound rather than a disjoint range map. Only
//! *valid* captures are in it: an invalidated capture is removed at once, so
//! a burst of writes over one region pays for each capture once.

use std::collections::{BTreeSet, HashMap};
use std::ops::Bound;

use ash::vk;

/// Indices per quad and vertices per quad under §3.2's verified `QUADS`
/// topology, triangulated by Mojang's shared quad-index buffer.
pub(crate) const INDICES_PER_QUAD: u32 = 6;
pub(crate) const VERTICES_PER_QUAD: u32 = 4;

/// The §3.2 draw descriptor as it reaches the Vulkan command buffer — the key
/// a capture is held under.
///
/// `vertex_offset`/`index_offset` are the *bind* offsets rather than part of
/// §3.2's named tuple, but a capture that ignored them would be capturing the
/// wrong bytes: two sections sub-allocated out of one buffer at different
/// bind offsets are two captures.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct SectionDraw {
    pub vertex_buffer: u64,
    pub vertex_offset: u64,
    pub index_buffer: u64,
    pub index_offset: u64,
    pub index_type: i32,
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
}

impl SectionDraw {
    /// The least value under the derived `Ord`, used only as a range-query
    /// bound in [`BufferIntervals`].
    const MIN: Self = Self {
        vertex_buffer: 0,
        vertex_offset: 0,
        index_buffer: 0,
        index_offset: 0,
        index_type: i32::MIN,
        first_index: 0,
        index_count: 0,
        base_vertex: i32::MIN,
    };

    /// One line, stable field order, greppable. Deliberately not `Debug`'s
    /// derived form: this string is what the analysis of a live run keys on.
    pub(crate) fn render(&self) -> String {
        format!(
            "vb=0x{:x}+{} ib=0x{:x}+{} type={} first={} count={} base={}",
            self.vertex_buffer,
            self.vertex_offset,
            self.index_buffer,
            self.index_offset,
            self.index_type,
            self.first_index,
            self.index_count,
            self.base_vertex,
        )
    }

    /// The exact index bytes this draw reads. `None` for an index type the
    /// tracker does not know the width of (`UINT8` would be one byte; terrain
    /// never uses it and guessing is worse than declining).
    pub(crate) fn index_extent(&self) -> Option<Extent> {
        let width: u64 = match vk::IndexType::from_raw(self.index_type) {
            vk::IndexType::UINT16 => 2,
            vk::IndexType::UINT32 => 4,
            _ => return None,
        };
        let start = self
            .index_offset
            .checked_add(u64::from(self.first_index).checked_mul(width)?)?;
        let end = start.checked_add(u64::from(self.index_count).checked_mul(width)?)?;
        Some(Extent {
            buffer: self.index_buffer,
            start,
            end,
        })
    }

    /// The vertex bytes this draw reads, derived under the quad-index reading
    /// in the module docs. `None` when that derivation does not apply.
    pub(crate) fn vertex_extent(&self, stride: u64) -> Option<Extent> {
        if !self.first_index.is_multiple_of(INDICES_PER_QUAD)
            || !self.index_count.is_multiple_of(INDICES_PER_QUAD)
            || stride == 0
        {
            return None;
        }
        // Widened to cover [0, firstIndex + indexCount) of the pattern; see
        // the module docs. Equal to the exact range whenever firstIndex = 0,
        // which is every draw §3.6 observed.
        let quads = (u64::from(self.first_index) + u64::from(self.index_count))
            / u64::from(INDICES_PER_QUAD);
        let vertices = i128::from(quads) * i128::from(VERTICES_PER_QUAD);
        let stride = i128::from(stride);
        let start =
            i128::from(self.vertex_offset) + i128::from(self.base_vertex).checked_mul(stride)?;
        let end = start + vertices * stride;
        Some(Extent {
            buffer: self.vertex_buffer,
            start: u64::try_from(start).ok()?,
            end: u64::try_from(end).ok()?,
        })
    }
}

/// `[start, end)` bytes of one buffer. Half-open, so two extents that merely
/// touch (`a.end == b.start`) do not overlap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Extent {
    pub buffer: u64,
    pub start: u64,
    pub end: u64,
}

/// Both extents of one capture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Extents {
    pub vertex: Option<Extent>,
    pub index: Option<Extent>,
}

impl Extents {
    /// A capture can only be protected if both of its read ranges are known;
    /// one unknown side means writes there would go unseen.
    pub(crate) fn is_trackable(&self) -> bool {
        self.vertex.is_some() && self.index.is_some()
    }
}

/// One captured draw.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Capture {
    pub draw: SectionDraw,
    pub extents: Extents,
    /// Frame the current *generation* was taken: the first draw, or the
    /// redraw that re-validated it after an overwrite.
    pub captured_frame: u64,
    pub last_drawn_frame: u64,
    /// First frame of the unbroken run of frames (ending at
    /// `last_drawn_frame`) in which the game drew this tuple. Independent of
    /// validity: an overwrite does not break a drawing streak.
    pub streak_start_frame: u64,
    /// `Some(frame)` once a write has overlapped this generation; `None` while
    /// valid.
    pub overwritten_frame: Option<u64>,
}

impl Capture {
    pub(crate) fn is_valid(&self) -> bool {
        self.overwritten_frame.is_none() && self.extents.is_trackable()
    }

    /// Whether the game drew this tuple in `frame`, as far as the streak
    /// records it.
    pub(crate) fn drawn_in(&self, frame: u64) -> bool {
        self.streak_start_frame <= frame && frame <= self.last_drawn_frame
    }
}

/// What [`CaptureTracker::draw`] did with a draw.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DrawOutcome {
    /// A tuple the tracker was not holding.
    New,
    /// A valid capture drawn again — the common case, ~1,230 a frame.
    Redrawn,
    /// A capture that had been overwritten, drawn again: the game vouches for
    /// the new bytes, so this starts a fresh valid generation.
    Revalidated { overwritten_frame: u64 },
    /// A draw whose extents cannot be derived. Held (so it is counted, and so
    /// it is never mistaken for a new tuple next frame) but never valid.
    Untrackable,
}

/// One capture a write turned stale, with the drawing history needed to say
/// whether a tuple-set diff would have noticed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Invalidation {
    pub draw: SectionDraw,
    pub vertex_hit: bool,
    pub index_hit: bool,
    pub last_drawn_frame: u64,
    pub streak_start_frame: u64,
}

/// What one write did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WriteOutcome {
    /// The write's destination backs at least one capture (valid or not) —
    /// i.e. it went into the terrain arena or index buffer, not some
    /// unrelated uniform or staging buffer.
    pub into_captured_buffer: bool,
    pub invalidated: Vec<Invalidation>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Side {
    Vertex,
    Index,
}

/// Valid extents on one `VkBuffer`, ordered by start.
#[derive(Default)]
struct BufferIntervals {
    /// `(start, end, capture, side)`. `end` is in the key so a range scan
    /// never needs a second lookup.
    by_start: BTreeSet<(u64, u64, SectionDraw, Side)>,
    /// Longest extent ever inserted. Monotone (never shrinks on removal),
    /// which only ever widens a scan, never narrows one.
    max_len: u64,
}

impl BufferIntervals {
    fn insert(&mut self, extent: Extent, draw: SectionDraw, side: Side) {
        self.max_len = self.max_len.max(extent.end - extent.start);
        self.by_start.insert((extent.start, extent.end, draw, side));
    }

    fn remove(&mut self, extent: Extent, draw: SectionDraw, side: Side) {
        self.by_start
            .remove(&(extent.start, extent.end, draw, side));
    }

    /// Every `(capture, side)` whose extent overlaps `[start, end)`.
    fn overlapping(&self, start: u64, end: u64) -> Vec<(SectionDraw, Side)> {
        if start >= end {
            return Vec::new();
        }
        // An extent beginning at or before `start - max_len` ends at or before
        // `start`, so cannot overlap; everything from there up to (excluding)
        // `end` might.
        let lo = start.saturating_sub(self.max_len);
        self.by_start
            .range((
                Bound::Included((lo, 0, SectionDraw::MIN, Side::Vertex)),
                Bound::Excluded((end, 0, SectionDraw::MIN, Side::Vertex)),
            ))
            .filter(|(s, e, _, _)| *e > start && *s < end)
            .map(|(_, _, draw, side)| (*draw, *side))
            .collect()
    }
}

/// The capture table plus its per-buffer interval index. See the module docs.
pub(crate) struct CaptureTracker {
    vertex_stride: u64,
    captures: HashMap<SectionDraw, Capture>,
    intervals: HashMap<u64, BufferIntervals>,
    /// How many held captures (valid or not) name each buffer, so a write or
    /// destroy into an unrelated buffer — the overwhelming majority of the
    /// game's buffer traffic — is rejected with one hash lookup.
    references: HashMap<u64, usize>,
}

impl CaptureTracker {
    pub(crate) fn new(vertex_stride: u64) -> Self {
        Self {
            vertex_stride,
            captures: HashMap::new(),
            intervals: HashMap::new(),
            references: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.captures.len()
    }

    pub(crate) fn get(&self, draw: &SectionDraw) -> Option<&Capture> {
        self.captures.get(draw)
    }

    /// Captures a consumer may rasterize: valid now, in no particular order.
    pub(crate) fn valid_captures(&self) -> impl Iterator<Item = &Capture> {
        self.captures.values().filter(|capture| capture.is_valid())
    }

    /// As [`Self::valid_captures`], restricted to tuples the game drew in or
    /// after `frame` — the bound a consumer needs because byte validity says
    /// nothing about whether an undrawn section still exists (module docs).
    pub(crate) fn valid_drawn_since(&self, frame: u64) -> impl Iterator<Item = &Capture> {
        self.valid_captures()
            .filter(move |capture| capture.last_drawn_frame >= frame)
    }

    pub(crate) fn references_buffer(&self, buffer: u64) -> bool {
        self.references.contains_key(&buffer)
    }

    fn extents_of(&self, draw: &SectionDraw) -> Extents {
        Extents {
            vertex: draw.vertex_extent(self.vertex_stride),
            index: draw.index_extent(),
        }
    }

    fn index_capture(&mut self, draw: SectionDraw, extents: Extents) {
        if !extents.is_trackable() {
            return;
        }
        for (extent, side) in [(extents.vertex, Side::Vertex), (extents.index, Side::Index)] {
            if let Some(extent) = extent {
                self.intervals
                    .entry(extent.buffer)
                    .or_default()
                    .insert(extent, draw, side);
            }
        }
    }

    fn unindex_capture(&mut self, draw: SectionDraw, extents: Extents) {
        for (extent, side) in [(extents.vertex, Side::Vertex), (extents.index, Side::Index)] {
            if let Some(extent) = extent
                && let Some(intervals) = self.intervals.get_mut(&extent.buffer)
            {
                intervals.remove(extent, draw, side);
                if intervals.by_start.is_empty() {
                    self.intervals.remove(&extent.buffer);
                }
            }
        }
    }

    fn add_references(&mut self, draw: &SectionDraw) {
        *self.references.entry(draw.vertex_buffer).or_default() += 1;
        *self.references.entry(draw.index_buffer).or_default() += 1;
    }

    fn drop_references(&mut self, draw: &SectionDraw) {
        for buffer in [draw.vertex_buffer, draw.index_buffer] {
            if let Some(count) = self.references.get_mut(&buffer) {
                *count -= 1;
                if *count == 0 {
                    self.references.remove(&buffer);
                }
            }
        }
    }

    /// The game drew `draw` during `frame`.
    pub(crate) fn draw(&mut self, draw: SectionDraw, frame: u64) -> DrawOutcome {
        if let Some(capture) = self.captures.get_mut(&draw) {
            if capture.last_drawn_frame + 1 < frame {
                capture.streak_start_frame = frame;
            }
            capture.last_drawn_frame = capture.last_drawn_frame.max(frame);
            if !capture.extents.is_trackable() {
                return DrawOutcome::Untrackable;
            }
            let Some(overwritten_frame) = capture.overwritten_frame.take() else {
                return DrawOutcome::Redrawn;
            };
            capture.captured_frame = frame;
            let extents = capture.extents;
            self.index_capture(draw, extents);
            return DrawOutcome::Revalidated { overwritten_frame };
        }
        let extents = self.extents_of(&draw);
        self.captures.insert(
            draw,
            Capture {
                draw,
                extents,
                captured_frame: frame,
                last_drawn_frame: frame,
                streak_start_frame: frame,
                overwritten_frame: None,
            },
        );
        self.add_references(&draw);
        self.index_capture(draw, extents);
        if extents.is_trackable() {
            DrawOutcome::New
        } else {
            DrawOutcome::Untrackable
        }
    }

    /// A GPU write of `[offset, offset + size)` into `buffer`, taking effect
    /// in `frame`. `size == vk::WHOLE_SIZE` (fill) means "to the end of the
    /// buffer", which the tracker treats as unbounded since it does not know
    /// buffer sizes. Every valid capture overlapping it is invalidated and
    /// returned.
    pub(crate) fn write(
        &mut self,
        buffer: u64,
        offset: u64,
        size: u64,
        frame: u64,
    ) -> WriteOutcome {
        if !self.references_buffer(buffer) {
            return WriteOutcome::default();
        }
        let end = if size == vk::WHOLE_SIZE {
            u64::MAX
        } else {
            offset.saturating_add(size)
        };
        let hits = self
            .intervals
            .get(&buffer)
            .map(|intervals| intervals.overlapping(offset, end))
            .unwrap_or_default();

        let mut invalidated: Vec<Invalidation> = Vec::new();
        for (draw, side) in hits {
            // A capture hit on both sides by one write is one invalidation
            // with both flags set, not two.
            if let Some(existing) = invalidated.iter_mut().find(|inv| inv.draw == draw) {
                match side {
                    Side::Vertex => existing.vertex_hit = true,
                    Side::Index => existing.index_hit = true,
                }
                continue;
            }
            let Some(capture) = self.captures.get_mut(&draw) else {
                continue;
            };
            capture.overwritten_frame = Some(frame);
            invalidated.push(Invalidation {
                draw,
                vertex_hit: side == Side::Vertex,
                index_hit: side == Side::Index,
                last_drawn_frame: capture.last_drawn_frame,
                streak_start_frame: capture.streak_start_frame,
            });
        }
        for inv in &invalidated {
            if let Some(extents) = self.captures.get(&inv.draw).map(|c| c.extents) {
                self.unindex_capture(inv.draw, extents);
            }
        }
        WriteOutcome {
            into_captured_buffer: true,
            invalidated,
        }
    }

    fn remove(&mut self, draw: &SectionDraw) -> Option<Capture> {
        let capture = self.captures.remove(draw)?;
        self.unindex_capture(capture.draw, capture.extents);
        self.drop_references(&capture.draw);
        Some(capture)
    }

    /// `buffer` was destroyed: every capture naming it, on either side, is
    /// gone — not merely invalid, since its handle may be reissued for an
    /// unrelated buffer (§3.6's recycle case). Returns how many were dropped.
    pub(crate) fn buffer_destroyed(&mut self, buffer: u64) -> usize {
        if !self.references_buffer(buffer) {
            return 0;
        }
        let doomed: Vec<SectionDraw> = self
            .captures
            .keys()
            .filter(|draw| draw.vertex_buffer == buffer || draw.index_buffer == buffer)
            .copied()
            .collect();
        for draw in &doomed {
            self.remove(draw);
        }
        self.intervals.remove(&buffer);
        doomed.len()
    }

    /// Drop every capture the game has not drawn since `frame`, valid or not.
    /// Bounds memory over a long session; returns how many went.
    pub(crate) fn evict_not_drawn_since(&mut self, frame: u64) -> usize {
        let doomed: Vec<SectionDraw> = self
            .captures
            .values()
            .filter(|capture| capture.last_drawn_frame < frame)
            .map(|capture| capture.draw)
            .collect();
        for draw in &doomed {
            self.remove(draw);
        }
        doomed.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STRIDE: u64 = 28;
    const VB: u64 = 0xA0;
    const IB: u64 = 0xB0;

    /// A section at `base` with `quads` quads, sharing the one vertex arena
    /// and the one quad-index buffer — the layout §3.6 observed.
    fn section(base: i32, quads: u32) -> SectionDraw {
        SectionDraw {
            vertex_buffer: VB,
            vertex_offset: 0,
            index_buffer: IB,
            index_offset: 0,
            index_type: vk::IndexType::UINT32.as_raw(),
            first_index: 0,
            index_count: quads * INDICES_PER_QUAD,
            base_vertex: base,
        }
    }

    /// Vertex byte range of `section(base, quads)`.
    fn bytes(base: i32, quads: u32) -> (u64, u64) {
        let start = base as u64 * STRIDE;
        (start, start + u64::from(quads * VERTICES_PER_QUAD) * STRIDE)
    }

    fn valid(tracker: &CaptureTracker, draw: &SectionDraw) -> bool {
        tracker.get(draw).is_some_and(Capture::is_valid)
    }

    #[test]
    fn extents_follow_quad_topology_and_index_width() {
        // 148 quads = 888 indices = 592 vertices at base 1000.
        let draw = section(1000, 148);
        assert_eq!(
            draw.vertex_extent(STRIDE),
            Some(Extent {
                buffer: VB,
                start: 28_000,
                end: 28_000 + 592 * 28,
            })
        );
        assert_eq!(
            draw.index_extent(),
            Some(Extent {
                buffer: IB,
                start: 0,
                end: 888 * 4,
            })
        );
        let narrow = SectionDraw {
            index_type: vk::IndexType::UINT16.as_raw(),
            index_offset: 64,
            first_index: 6,
            ..draw
        };
        assert_eq!(
            narrow.index_extent(),
            Some(Extent {
                buffer: IB,
                start: 64 + 12,
                end: 64 + 12 + 888 * 2,
            })
        );
        // Non-zero firstIndex widens the vertex extent from baseVertex
        // rather than guessing which part of the pattern is read.
        assert_eq!(
            narrow.vertex_extent(STRIDE).map(|e| (e.start, e.end)),
            Some((28_000, 28_000 + 149 * 4 * 28))
        );
        // The bind offset is part of the vertex extent.
        let offset = SectionDraw {
            vertex_offset: 4096,
            ..draw
        };
        assert_eq!(
            offset.vertex_extent(STRIDE).map(|e| e.start),
            Some(4096 + 28_000)
        );
    }

    #[test]
    fn non_quad_and_negative_draws_are_untrackable_and_never_offered() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let ragged = SectionDraw {
            index_count: 7,
            ..section(0, 1)
        };
        let negative = SectionDraw {
            base_vertex: -1,
            ..section(0, 1)
        };
        let odd_type = SectionDraw {
            index_type: vk::IndexType::UINT8_EXT.as_raw(),
            ..section(0, 1)
        };
        for draw in [ragged, negative, odd_type] {
            assert_eq!(tracker.draw(draw, 0), DrawOutcome::Untrackable);
            assert_eq!(tracker.draw(draw, 1), DrawOutcome::Untrackable);
        }
        assert_eq!(tracker.len(), 3);
        assert_eq!(tracker.valid_captures().count(), 0);
        // A negative baseVertex is legal Vulkan when the bind offset covers
        // it, and then it is trackable.
        let covered = SectionDraw {
            vertex_offset: 28,
            ..negative
        };
        assert_eq!(tracker.draw(covered, 0), DrawOutcome::New);
        assert_eq!(
            covered.vertex_extent(STRIDE).map(|e| (e.start, e.end)),
            Some((0, 4 * 28))
        );
    }

    /// A write is checked against *every* live capture, not one: three
    /// sections, one write spanning the end of the first and the start of
    /// the third (and all of the second), invalidates all three.
    #[test]
    fn one_write_invalidates_every_overlapped_capture() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let (a, b, c, d) = (section(0, 2), section(8, 2), section(16, 2), section(24, 2));
        for draw in [a, b, c, d] {
            tracker.draw(draw, 0);
        }
        // a: [0,224) b: [224,448) c: [448,672) d: [672,896).
        let outcome = tracker.write(VB, 200, 260, 1); // [200, 460)
        assert!(outcome.into_captured_buffer);
        let mut hit: Vec<SectionDraw> = outcome.invalidated.iter().map(|i| i.draw).collect();
        hit.sort();
        let mut expected = vec![a, b, c];
        expected.sort();
        assert_eq!(hit, expected);
        assert!(
            outcome
                .invalidated
                .iter()
                .all(|i| i.vertex_hit && !i.index_hit)
        );
        assert!(valid(&tracker, &d));
        assert_eq!(tracker.valid_captures().count(), 1);
    }

    /// Partial overlaps at both ends: one byte into the start of a capture,
    /// and one byte before its end, each count.
    #[test]
    fn partial_overlap_at_either_end_invalidates() {
        let (start, end) = bytes(100, 3);
        let mut tracker = CaptureTracker::new(STRIDE);
        tracker.draw(section(100, 3), 0);
        assert_eq!(tracker.write(VB, start - 10, 11, 1).invalidated.len(), 1);

        let mut tracker = CaptureTracker::new(STRIDE);
        tracker.draw(section(100, 3), 0);
        assert_eq!(tracker.write(VB, end - 1, 500, 1).invalidated.len(), 1);

        // Strictly inside, too.
        let mut tracker = CaptureTracker::new(STRIDE);
        tracker.draw(section(100, 3), 0);
        assert_eq!(tracker.write(VB, start + 28, 28, 1).invalidated.len(), 1);
    }

    /// Half-open bounds: a write ending exactly where a capture starts, or
    /// starting exactly where it ends, touches it and does not overlap. This
    /// is the case the shared arena makes routine — the next section's
    /// upload lands flush against this one's last byte.
    #[test]
    fn adjacent_writes_do_not_invalidate() {
        let (start, end) = bytes(100, 3);
        let mut tracker = CaptureTracker::new(STRIDE);
        tracker.draw(section(100, 3), 0);
        let before = tracker.write(VB, start - 112, 112, 1);
        let after = tracker.write(VB, end, 112, 1);
        assert!(before.into_captured_buffer && after.into_captured_buffer);
        assert!(before.invalidated.is_empty());
        assert!(after.invalidated.is_empty());
        assert!(valid(&tracker, &section(100, 3)));
        // And two adjacent captures: overwriting exactly one leaves the
        // other alone.
        tracker.draw(section(112, 1), 0);
        let (s2, e2) = bytes(112, 1);
        assert_eq!(s2, end);
        let hit = tracker.write(VB, s2, e2 - s2, 2);
        assert_eq!(
            hit.invalidated.iter().map(|i| i.draw).collect::<Vec<_>>(),
            vec![section(112, 1)]
        );
        assert!(valid(&tracker, &section(100, 3)));
    }

    #[test]
    fn zero_sized_and_unrelated_writes_do_nothing() {
        let mut tracker = CaptureTracker::new(STRIDE);
        tracker.draw(section(0, 4), 0);
        assert!(tracker.write(VB, 10, 0, 1).invalidated.is_empty());
        let unrelated = tracker.write(0xC0, 0, 1 << 20, 1);
        assert!(!unrelated.into_captured_buffer);
        assert!(unrelated.invalidated.is_empty());
        assert!(valid(&tracker, &section(0, 4)));
    }

    /// `vkCmdFillBuffer`'s `VK_WHOLE_SIZE` means "to the end", and must not
    /// wrap around to a tiny range.
    #[test]
    fn whole_size_write_reaches_the_end_of_the_buffer() {
        let mut tracker = CaptureTracker::new(STRIDE);
        tracker.draw(section(1_000_000, 1), 0);
        assert_eq!(tracker.write(VB, 0, vk::WHOLE_SIZE, 1).invalidated.len(), 1);
    }

    /// A `vkCmdCopyBuffer` with several regions: the hook hands each one to
    /// [`CaptureTracker::write`], and a hit in the *last* region must count
    /// as much as one in the first.
    #[test]
    fn multi_region_copy_checks_every_region() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let (a, b) = (section(0, 1), section(1000, 1));
        tracker.draw(a, 0);
        tracker.draw(b, 0);
        let (b_start, _) = bytes(1000, 1);
        // Region 0 misses everything; region 1 hits b only.
        let regions = [
            vk::BufferCopy {
                src_offset: 0,
                dst_offset: 50_000,
                size: 112,
            },
            vk::BufferCopy {
                src_offset: 112,
                dst_offset: b_start,
                size: 112,
            },
        ];
        let hit: Vec<SectionDraw> = regions
            .iter()
            .flat_map(|r| tracker.write(VB, r.dst_offset, r.size, 1).invalidated)
            .map(|i| i.draw)
            .collect();
        assert_eq!(hit, vec![b]);
        assert!(valid(&tracker, &a));
    }

    /// The §3.6 sequence that motivated all this: a tuple drawn, its exact
    /// vertex bytes overwritten, and the *identical* tuple drawn again. The
    /// redraw must re-validate (the game vouches for the new bytes), and the
    /// generation must restart, so an overwrite before the redraw and one
    /// after are two invalidations, not one.
    #[test]
    fn same_tuple_redrawn_after_overwrite_revalidates() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let draw = section(689_639, 5); // 30 indices, 20 vertices
        assert_eq!(tracker.draw(draw, 953), DrawOutcome::New);
        let inv = tracker.write(VB, 689_639 * 28, 560, 955);
        assert_eq!(inv.invalidated.len(), 1);
        assert_eq!(inv.invalidated[0].last_drawn_frame, 953);
        assert!(!valid(&tracker, &draw));
        assert_eq!(tracker.valid_captures().count(), 0);
        // A second write onto an already-stale capture is not a second
        // invalidation.
        assert!(
            tracker
                .write(VB, 689_639 * 28, 560, 955)
                .invalidated
                .is_empty()
        );

        assert_eq!(
            tracker.draw(draw, 956),
            DrawOutcome::Revalidated {
                overwritten_frame: 955
            }
        );
        assert!(valid(&tracker, &draw));
        assert_eq!(tracker.get(&draw).map(|c| c.captured_frame), Some(956));
        assert_eq!(tracker.draw(draw, 957), DrawOutcome::Redrawn);
        assert_eq!(
            tracker.write(VB, 689_639 * 28, 28, 958).invalidated.len(),
            1
        );
    }

    /// The streak is what tells the probe whether a tuple-set diff would
    /// have noticed an overwrite; it must break on a gap and survive an
    /// overwrite.
    #[test]
    fn drawing_streak_tracks_consecutive_frames_regardless_of_validity() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let draw = section(0, 1);
        for frame in [10, 10, 11, 12] {
            tracker.draw(draw, frame);
        }
        let capture = *tracker.get(&draw).unwrap();
        assert_eq!(
            (capture.streak_start_frame, capture.last_drawn_frame),
            (10, 12)
        );
        assert!(capture.drawn_in(11) && !capture.drawn_in(9) && !capture.drawn_in(13));
        tracker.write(VB, 0, 28, 12);
        tracker.draw(draw, 13);
        assert_eq!(tracker.get(&draw).unwrap().streak_start_frame, 10);
        tracker.draw(draw, 15);
        assert_eq!(tracker.get(&draw).unwrap().streak_start_frame, 15);
    }

    /// Index-side invalidation: a write onto the shared index buffer's bytes
    /// hits every capture reading them (they all start at 0), a write past
    /// the longest one hits none, and a write onto a translucency-resort
    /// sub-range at a bind offset hits only the draw bound there.
    #[test]
    fn index_buffer_writes_invalidate_by_index_extent() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let short = section(0, 1); // indices [0, 24)
        let long = section(100, 10); // indices [0, 240)
        tracker.draw(short, 0);
        tracker.draw(long, 0);
        let past = tracker.write(IB, 240, 64, 1);
        assert!(past.into_captured_buffer && past.invalidated.is_empty());
        let mid = tracker.write(IB, 100, 4, 1);
        assert_eq!(
            mid.invalidated.iter().map(|i| i.draw).collect::<Vec<_>>(),
            vec![long]
        );
        assert!(mid.invalidated[0].index_hit && !mid.invalidated[0].vertex_hit);
        assert!(valid(&tracker, &short));

        let sorted = SectionDraw {
            index_offset: 1 << 16,
            ..section(500, 2)
        };
        tracker.draw(sorted, 2);
        let resort = tracker.write(IB, 1 << 16, 48, 3);
        assert_eq!(
            resort
                .invalidated
                .iter()
                .map(|i| i.draw)
                .collect::<Vec<_>>(),
            vec![sorted]
        );
        assert!(valid(&tracker, &short));
    }

    /// One buffer as both vertex and index source (legal, not observed):
    /// a write covering both extents is one invalidation with both flags.
    #[test]
    fn a_write_hitting_both_sides_is_one_invalidation() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let draw = SectionDraw {
            index_buffer: VB,
            index_offset: 0,
            vertex_offset: 0,
            ..section(1, 1)
        };
        tracker.draw(draw, 0);
        let out = tracker.write(VB, 0, 1 << 10, 1);
        assert_eq!(out.invalidated.len(), 1);
        assert!(out.invalidated[0].vertex_hit && out.invalidated[0].index_hit);
    }

    /// Sections that overlap one another (a remesh producing a new tuple at
    /// the same baseVertex while the old one is still held): both are
    /// found, and the long one is found even when the write lands well past
    /// the short one's start — the `max_len` bound is what makes that work.
    #[test]
    fn nested_and_overlapping_captures_are_all_found() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let old = section(0, 100); // [0, 11200)
        let new = section(0, 2); // [0, 224)
        let later = section(50, 1); // [1400, 1512)
        tracker.draw(old, 0);
        tracker.draw(new, 0);
        tracker.draw(later, 0);
        let hit: Vec<SectionDraw> = tracker
            .write(VB, 11_000, 10, 1)
            .invalidated
            .iter()
            .map(|i| i.draw)
            .collect();
        assert_eq!(hit, vec![old]);
        assert!(valid(&tracker, &new) && valid(&tracker, &later));
    }

    /// Destroying a buffer drops every capture naming it on either side,
    /// valid or already stale, and only those.
    #[test]
    fn buffer_destroy_drops_every_capture_naming_it() {
        let mut tracker = CaptureTracker::new(STRIDE);
        let a = section(0, 1);
        let b = section(100, 1);
        let other_arena = SectionDraw {
            vertex_buffer: 0xA1,
            ..section(0, 1)
        };
        let other_index = SectionDraw {
            index_buffer: 0xB1,
            vertex_buffer: 0xA1,
            ..section(500, 1)
        };
        for draw in [a, b, other_arena, other_index] {
            tracker.draw(draw, 0);
        }
        tracker.write(VB, 0, 28, 1); // a is stale, still held
        assert_eq!(tracker.buffer_destroyed(0xC0), 0);
        assert_eq!(tracker.buffer_destroyed(VB), 2);
        assert!(tracker.get(&a).is_none() && tracker.get(&b).is_none());
        assert!(!tracker.references_buffer(VB));
        // `other_arena` reads the destroyed index buffer IB.
        assert_eq!(tracker.buffer_destroyed(IB), 1);
        assert!(tracker.get(&other_arena).is_none());
        assert!(valid(&tracker, &other_index));
        // A recycled handle: a new buffer at VB's value is a blank slate,
        // and a write into it reports nothing.
        assert!(!tracker.write(VB, 0, 1 << 20, 2).into_captured_buffer);
        tracker.draw(a, 3);
        assert_eq!(tracker.get(&a).map(|c| c.captured_frame), Some(3));
        assert!(valid(&tracker, &a));
    }

    #[test]
    fn eviction_bounds_the_table_and_valid_drawn_since_filters_age() {
        let mut tracker = CaptureTracker::new(STRIDE);
        tracker.draw(section(0, 1), 0);
        tracker.draw(section(100, 1), 5);
        tracker.draw(section(200, 1), 9);
        assert_eq!(tracker.valid_drawn_since(5).count(), 2);
        assert_eq!(tracker.evict_not_drawn_since(5), 1);
        assert_eq!(tracker.len(), 2);
        // Evicted captures are out of the interval index too.
        assert!(tracker.write(VB, 0, 28, 10).invalidated.is_empty());
        assert_eq!(tracker.write(VB, 100 * 28, 28, 10).invalidated.len(), 1);
    }

    /// The interval index against a brute-force oracle over a few thousand
    /// pseudo-random captures and writes. The hand-written cases above pin
    /// the semantics; this is what catches a scan bound that is right for
    /// them and wrong for some layout nobody thought to write down.
    #[test]
    fn interval_index_matches_brute_force() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let mut tracker = CaptureTracker::new(STRIDE);
        let mut oracle: HashMap<SectionDraw, bool> = HashMap::new();
        for frame in 0..400 {
            for _ in 0..8 {
                let draw = section(next(20_000) as i32, 1 + next(300) as u32);
                tracker.draw(draw, frame);
                oracle.insert(draw, true);
            }
            for _ in 0..4 {
                let offset = next(20_000 * STRIDE);
                let size = 1 + next(4_000);
                let mut got: Vec<SectionDraw> = tracker
                    .write(VB, offset, size, frame)
                    .invalidated
                    .iter()
                    .map(|i| i.draw)
                    .collect();
                got.sort();
                let mut want: Vec<SectionDraw> = oracle
                    .iter_mut()
                    .filter(|(draw, valid)| {
                        let e = draw.vertex_extent(STRIDE).unwrap();
                        **valid && e.start < offset + size && offset < e.end
                    })
                    .map(|(draw, valid)| {
                        *valid = false;
                        *draw
                    })
                    .collect();
                want.sort();
                assert_eq!(got, want, "frame {frame} write [{offset}, +{size})");
            }
        }
        let valid_count = oracle.values().filter(|v| **v).count();
        assert_eq!(tracker.valid_captures().count(), valid_count);
    }
}
