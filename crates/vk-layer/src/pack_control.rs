//! The shim → layer control channel behind the in-game shader menus: which
//! pack's post chain runs (or none: vanilla), and live overrides of that
//! pack's `[[constant]]`s.
//!
//! Same process-global transport as [`crate::camera_transport`]: the shim
//! `System.load`s this cdylib, its generated `NativeBridge` natives land in
//! the statics here (see the JNI exports in `lib.rs`), and the layer's
//! composite hook drains them once per frame on the render thread
//! ([`take_request`], [`overrides_if_changed`]). A request is only *queued*
//! here; the pack is loaded and wired at the next composite, where the
//! device and the old compositor are at hand, and the outcome is reported
//! back through [`report`] for the shim to show the player.
//!
//! `FERRIDIAN_PACK` keeps working as before when nothing is ever requested:
//! the channel stays [`PackState::Idle`] and the env pack (if any) runs.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// What the shim can ask for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Request {
    /// No post chain at all: the frame stays vanilla.
    Off,
    /// The built pack (a `packc build`/`serve` artifact directory).
    Pack(PathBuf),
}

/// The outcome of the last request, as the shim reads it. The numeric
/// values are the wire values `NativeBridge.packState()` returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum PackState {
    /// Nothing requested yet: the `FERRIDIAN_PACK` env pack, if any, runs.
    Idle = 0,
    /// The post chain is off, as requested.
    Off = 1,
    /// Queued; the next composited frame will load it ([`message`] is the
    /// directory being loaded).
    Pending = 2,
    /// The requested pack loaded, wired and is compositing.
    Active = 3,
    /// The requested pack failed to load or wire: the frame stays vanilla
    /// and [`message`] says why.
    Failed = 4,
}

struct Status {
    state: PackState,
    message: String,
}

static PENDING: Mutex<Option<Request>> = Mutex::new(None);
static STATUS: Mutex<Status> = Mutex::new(Status {
    state: PackState::Idle,
    message: String::new(),
});
/// Set by the first request ever made: from then on the shim, not the env,
/// decides what runs, and the no-pack overlay skeleton stays off.
static CONTROLLED: AtomicBool = AtomicBool::new(false);

struct Overrides {
    values: BTreeMap<String, Vec<f64>>,
}

static OVERRIDES: Mutex<Overrides> = Mutex::new(Overrides {
    values: BTreeMap::new(),
});
/// Bumped on every change, so the per-frame check is one atomic load.
/// Starts at 0, which a fresh compositor also starts at: no overrides.
static OVERRIDES_REVISION: AtomicU64 = AtomicU64::new(0);

/// Queue a pack switch (or switching the post chain off). A newer request
/// replaces one not yet taken.
pub(crate) fn request(request: Request) {
    tracing::info!(?request, "pack switch requested by the shim");
    CONTROLLED.store(true, Ordering::Release);
    let target = match &request {
        Request::Off => String::new(),
        Request::Pack(dir) => dir.display().to_string(),
    };
    // Pending first: the render thread reports the outcome only after it
    // has taken the request, so that report is never overwritten.
    report(PackState::Pending, target);
    *PENDING.lock().expect("pack request lock poisoned") = Some(request);
}

/// The request to act on this frame, if any.
pub(crate) fn take_request() -> Option<Request> {
    PENDING.lock().expect("pack request lock poisoned").take()
}

/// Whether the shim has taken control of pack selection.
pub(crate) fn controlled() -> bool {
    CONTROLLED.load(Ordering::Acquire)
}

pub(crate) fn report(state: PackState, message: String) {
    let mut status = STATUS.lock().expect("pack status lock poisoned");
    status.state = state;
    status.message = message;
}

pub(crate) fn state() -> PackState {
    STATUS.lock().expect("pack status lock poisoned").state
}

pub(crate) fn message() -> String {
    STATUS
        .lock()
        .expect("pack status lock poisoned")
        .message
        .clone()
}

/// Override one constant (up to four components; the compositor uses as
/// many as the constant's declared type has).
pub(crate) fn set_constant(name: String, components: Vec<f64>) {
    let mut overrides = OVERRIDES.lock().expect("constant overrides lock poisoned");
    if overrides.values.get(&name) != Some(&components) {
        overrides.values.insert(name, components);
        OVERRIDES_REVISION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Drop every override: each constant goes back to its pack default.
pub(crate) fn clear_constants() {
    let mut overrides = OVERRIDES.lock().expect("constant overrides lock poisoned");
    if !overrides.values.is_empty() {
        overrides.values.clear();
        OVERRIDES_REVISION.fetch_add(1, Ordering::AcqRel);
    }
}

/// The current overrides and their revision, unless `applied` already is
/// that revision (the common, per-frame case: one atomic load, no lock).
pub(crate) fn overrides_if_changed(applied: u64) -> Option<(u64, BTreeMap<String, Vec<f64>>)> {
    let revision = OVERRIDES_REVISION.load(Ordering::Acquire);
    if revision == applied {
        return None;
    }
    let overrides = OVERRIDES.lock().expect("constant overrides lock poisoned");
    Some((
        OVERRIDES_REVISION.load(Ordering::Acquire),
        overrides.values.clone(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test, one lifecycle: the statics are process-global.
    #[test]
    fn requests_queue_and_overrides_bump_the_revision() {
        assert_eq!(state(), PackState::Idle);
        assert!(!controlled());
        request(Request::Pack(PathBuf::from("/packs/a/build")));
        request(Request::Off);
        assert_eq!(state(), PackState::Pending);
        assert!(controlled());
        assert_eq!(take_request(), Some(Request::Off), "the newer request wins");
        assert_eq!(take_request(), None);
        report(PackState::Failed, "no manifest".to_owned());
        assert_eq!(
            (state(), message().as_str()),
            (PackState::Failed, "no manifest")
        );

        assert!(overrides_if_changed(0).is_none());
        set_constant("bloom".to_owned(), vec![0.5, 0.0, 0.0, 0.0]);
        let (rev, values) = overrides_if_changed(0).expect("changed");
        assert_eq!(values["bloom"][0], 0.5);
        assert!(overrides_if_changed(rev).is_none());
        set_constant("bloom".to_owned(), vec![0.5, 0.0, 0.0, 0.0]);
        assert!(
            overrides_if_changed(rev).is_none(),
            "the same value again is no change"
        );
        clear_constants();
        let (rev, values) = overrides_if_changed(rev).expect("cleared");
        assert!(values.is_empty());
        clear_constants();
        assert!(
            overrides_if_changed(rev).is_none(),
            "clearing nothing is no change"
        );
    }
}
