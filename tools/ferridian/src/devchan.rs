//! The dev channel: a directory (`<pack>/.ferridian/dev`) the CLI and a
//! running game talk through. Plain files, written atomically, polled on
//! both sides: nothing to connect, nothing to break when either side
//! restarts, and every message is inspectable with `cat`.
//!
//! CLI -> game:
//!   `diagnostics.json`  what the in-game overlay shows (both halves)
//!   `reload`            a number; when it changes the shim reloads shaders
//!   `defines.properties` `NAME=value` overrides injected on that reload
//!   `views.json`        the pack's DEBUG_VIEW names, for the F7 key
//! game -> CLI:
//!   `game.json`         reload results and the game's own compile errors
//!
//! `src/main/java/io/ferridian/shim/render/dev/DevChannel.java` is the
//! other end; `docs/src/pack-authors/cli.md` documents the protocol.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::debug::GeometryView;
use crate::diag::Diagnostic;

pub const DIAGNOSTICS: &str = "diagnostics.json";
pub const RELOAD: &str = "reload";
pub const DEFINES: &str = "defines.properties";
pub const VIEWS: &str = "views.json";
pub const GAME: &str = "game.json";
pub const SESSION: &str = "session.json";
pub const CAPTURE: &str = "capture.json";
pub const CAPTURE_DONE: &str = "capture.done";

/// The overlay's view of the world.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct OverlayState {
    pub seq: u64,
    pub geometry: Vec<Diagnostic>,
    pub post: Vec<Diagnostic>,
    /// One line of status per half: "ok", "checking", "3 errors; not reloaded".
    #[serde(default)]
    pub status: BTreeMap<String, String>,
    /// What `ferridian debug show` has the post chain displaying.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_view: Option<String>,
}

/// What the game reports back.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct GameState {
    #[serde(default)]
    pub reloads: u64,
    /// The `reload` number the last reload answered.
    #[serde(default)]
    pub reload_seq: u64,
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub millis: u64,
    #[serde(default)]
    pub message: String,
    /// Compile errors from the game's own shader compiler.
    #[serde(default)]
    pub errors: Vec<GameError>,
    #[serde(default)]
    pub debug_view: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct GameError {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub line: u32,
    pub message: String,
}

pub struct DevChannel {
    pub dir: PathBuf,
}

impl DevChannel {
    pub fn open(dir: &Path) -> anyhow::Result<DevChannel> {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        Ok(DevChannel {
            dir: dir.to_owned(),
        })
    }

    fn write_atomic(&self, name: &str, contents: &[u8]) -> anyhow::Result<()> {
        let temp = self.dir.join(format!(".{name}.tmp{}", std::process::id()));
        let path = self.dir.join(name);
        fs::write(&temp, contents).with_context(|| format!("writing {}", temp.display()))?;
        fs::rename(&temp, &path).with_context(|| format!("publishing {}", path.display()))?;
        Ok(())
    }

    pub fn overlay(&self) -> OverlayState {
        fs::read_to_string(self.dir.join(DIAGNOSTICS))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    pub fn write_overlay(&self, state: &OverlayState) -> anyhow::Result<()> {
        self.write_atomic(DIAGNOSTICS, serde_json::to_string_pretty(state)?.as_bytes())
    }

    /// Update one half of the overlay (and bump its sequence number).
    pub fn set_half(
        &self,
        half: &str,
        diagnostics: Vec<Diagnostic>,
        status: &str,
    ) -> anyhow::Result<()> {
        let mut state = self.overlay();
        state.seq += 1;
        match half {
            "geometry" => state.geometry = diagnostics,
            _ => state.post = diagnostics,
        }
        state.status.insert(half.to_owned(), status.to_owned());
        self.write_overlay(&state)
    }

    pub fn reload_seq(&self) -> u64 {
        fs::read_to_string(self.dir.join(RELOAD))
            .ok()
            .and_then(|t| t.trim().parse().ok())
            .unwrap_or(0)
    }

    /// Ask the game to reload its shaders; returns the request's number.
    pub fn request_reload(&self) -> anyhow::Result<u64> {
        let next = self.reload_seq() + 1;
        self.write_atomic(RELOAD, format!("{next}\n").as_bytes())?;
        Ok(next)
    }

    pub fn defines(&self) -> BTreeMap<String, String> {
        fs::read_to_string(self.dir.join(DEFINES))
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter_map(|l| l.split_once('='))
            .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
            .filter(|(k, _)| !k.is_empty())
            .collect()
    }

    pub fn set_define(&self, name: &str, value: Option<&str>) -> anyhow::Result<()> {
        let mut defines = self.defines();
        match value {
            Some(value) => {
                defines.insert(name.to_owned(), value.to_owned());
            }
            None => {
                defines.remove(name);
            }
        }
        let mut text =
            String::from("# Define overrides `ferridian debug` injects into the pack's shaders.\n");
        for (k, v) in &defines {
            text.push_str(&format!("{k}={v}\n"));
        }
        self.write_atomic(DEFINES, text.as_bytes())
    }

    pub fn write_views(&self, views: &[GeometryView]) -> anyhow::Result<()> {
        self.write_atomic(VIEWS, serde_json::to_string_pretty(views)?.as_bytes())
    }

    pub fn game(&self) -> Option<GameState> {
        serde_json::from_str(&fs::read_to_string(self.dir.join(GAME)).ok()?).ok()
    }

    pub fn game_stamp(&self) -> Option<std::time::SystemTime> {
        fs::metadata(self.dir.join(GAME)).ok()?.modified().ok()
    }

    /// Ask the running game for a screenshot (GUI and dev overlay included)
    /// at `target`, and wait for it.
    pub fn screenshot(
        &self,
        target: &Path,
        timeout: std::time::Duration,
    ) -> anyhow::Result<PathBuf> {
        let done = self.dir.join("screenshot.done");
        let _ = fs::remove_file(&done);
        self.write_atomic("screenshot", format!("{}\n", target.display()).as_bytes())?;
        let started = std::time::Instant::now();
        while started.elapsed() < timeout {
            if let Ok(text) = fs::read_to_string(&done) {
                let text = text.trim();
                if let Some(error) = text.strip_prefix("error: ") {
                    anyhow::bail!("the game couldn't take the screenshot: {error}");
                }
                return Ok(PathBuf::from(text));
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = fs::remove_file(self.dir.join("screenshot"));
        anyhow::bail!(
            "no game answered within {}s (is `ferridian dev` running?)",
            timeout.as_secs()
        )
    }

    /// Mark a `ferridian dev` session as live (its pid, and whether its game
    /// runs the post chain), so other commands leave rebuilding to it.
    pub fn claim_session(&self, layer: bool) -> anyhow::Result<()> {
        self.write_atomic(
            SESSION,
            format!("{{\"pid\": {}, \"layer\": {layer}}}\n", std::process::id()).as_bytes(),
        )
    }

    /// Whether the live session's game runs the post chain (None: unknown).
    pub fn session_layer(&self) -> Option<bool> {
        fs::read_to_string(self.dir.join(SESSION))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v.get("layer").and_then(serde_json::Value::as_bool))
    }

    /// Ask the session's game to take `shots` (a `FERRIDIAN_CAPTURE_SHOTS`
    /// spec) into `out`. `Ok(false)` when no game picks the request up
    /// within `answer` (a `dev --no-game` session, or a game still starting);
    /// otherwise waits up to `timeout` for it to finish.
    pub fn capture(
        &self,
        id: &str,
        out: &Path,
        shots: &str,
        answer: std::time::Duration,
        timeout: std::time::Duration,
    ) -> anyhow::Result<bool> {
        let request = self.dir.join(CAPTURE);
        let done = self.dir.join(CAPTURE_DONE);
        let _ = fs::remove_file(&done);
        let body = serde_json::json!({ "id": id, "out": out, "shots": shots });
        self.write_atomic(CAPTURE, body.to_string().as_bytes())?;
        let started = std::time::Instant::now();
        while request.exists() {
            if started.elapsed() > answer {
                let _ = fs::remove_file(&request);
                return Ok(false);
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let started = std::time::Instant::now();
        loop {
            if let Some(reply) = fs::read_to_string(&done)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .filter(|v| v.get("id").and_then(serde_json::Value::as_str) == Some(id))
            {
                let message = reply
                    .get("message")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if reply.get("ok").and_then(serde_json::Value::as_bool) != Some(true) {
                    anyhow::bail!("the dev session's game didn't capture: {message}");
                }
                return Ok(true);
            }
            if started.elapsed() > timeout {
                anyhow::bail!(
                    "the dev session's game took the capture but didn't finish within {}s",
                    timeout.as_secs()
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }

    pub fn release_session(&self) {
        let _ = fs::remove_file(self.dir.join(SESSION));
    }

    /// Whether a `ferridian dev` session is watching this pack right now.
    pub fn session_live(&self) -> bool {
        let Some(pid) = fs::read_to_string(self.dir.join(SESSION))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v.get("pid").and_then(serde_json::Value::as_u64))
        else {
            return false;
        };
        Path::new(&format!("/proc/{pid}")).exists()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diag::Stage;

    #[test]
    fn round_trips() {
        let dir = std::env::temp_dir().join(format!("ferridian-devchan-{}", std::process::id()));
        let channel = DevChannel::open(&dir).unwrap();
        assert_eq!(channel.request_reload().unwrap(), 1);
        assert_eq!(channel.request_reload().unwrap(), 2);
        channel.set_define("DEBUG_VIEW", Some("3")).unwrap();
        channel.set_define("OTHER", Some("1")).unwrap();
        channel.set_define("OTHER", None).unwrap();
        assert_eq!(
            channel.defines().into_iter().collect::<Vec<_>>(),
            vec![("DEBUG_VIEW".to_owned(), "3".to_owned())]
        );
        channel
            .set_half(
                "geometry",
                vec![Diagnostic::error(Stage::Geometry, "/x.fsh", 3, 4, "bad")],
                "1 error",
            )
            .unwrap();
        let state = channel.overlay();
        assert_eq!(state.seq, 1);
        assert_eq!(state.geometry.len(), 1);
        assert_eq!(state.status["geometry"], "1 error");
        fs::remove_dir_all(&dir).unwrap();
    }
}
