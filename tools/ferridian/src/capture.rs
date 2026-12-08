//! `ferridian capture`: scripted screenshots of a pack, driven by the shim's
//! `CaptureDriver` (shot syntax: `name:time:yaw:pitch[:flag...][@where]`).
//! Shots are named in `<pack>/shots.toml`; captures land in
//! `<pack>/.ferridian/captures/<label>/`, goldens in `<pack>/goldens/`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, bail};
use serde::Deserialize;

use crate::dev;
use crate::post;
use crate::project::{Pack, Repo};

#[derive(clap::Args, Debug, Clone)]
pub struct CaptureArgs {
    /// Shots to take: names from shots.toml, or inline specs
    /// (`noon:6000:-60:10@0,-400`). Default: every shot in shots.toml.
    pub shots: Vec<String>,
    /// Name of this capture (default: a timestamp, or `rev-<sha>` with --rev).
    #[arg(long)]
    pub label: Option<String>,
    /// Write straight into the pack's goldens/ (the reference `diff` compares against).
    #[arg(long, conflicts_with = "out")]
    pub golden: bool,
    /// Output directory (overrides --label).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Geometry shaders only: no Vulkan layer, no post chain.
    #[arg(long)]
    pub no_layer: bool,
    /// Capture the pack as it was at this git revision (built with today's toolchain).
    #[arg(long)]
    pub rev: Option<String>,
    /// Give up after this many seconds (not counting the wait for another client).
    #[arg(long, default_value_t = 420)]
    pub timeout: u64,
    /// Always boot a new client, even with a `ferridian dev` game running
    /// for the pack (it then waits for that game to exit).
    #[arg(long)]
    pub fresh: bool,
    #[arg(long)]
    pub slangc: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct ShotsFile {
    #[serde(rename = "shot", default)]
    shots: Vec<ShotDecl>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct ShotDecl {
    pub name: String,
    /// Day time in ticks (6000 noon, 12300 sunset, 18000 midnight).
    pub time: u32,
    pub yaw: f32,
    pub pitch: f32,
    /// `x,z`, `x,y,z`, `nether:x,z`, `end:x,y,z`, `water:x,z`.
    #[serde(default)]
    pub at: Option<String>,
    /// `rain`, `hand`, `mobs`, `third`, `ground`.
    #[serde(default)]
    pub flags: Vec<String>,
}

impl ShotDecl {
    pub fn spec(&self) -> String {
        let mut spec = format!("{}:{}:{}:{}", self.name, self.time, self.yaw, self.pitch);
        for flag in &self.flags {
            spec.push(':');
            spec.push_str(flag);
        }
        if let Some(at) = &self.at {
            spec.push('@');
            spec.push_str(at);
        }
        spec
    }
}

/// Views of the committed dev save that show a pack off well.
pub const DEFAULT_SHOTS: &[&str] = &[
    "noon:6000:-60:10@0,-400",
    "sunset:12300:90:6@0,-400",
    "forest:4000:-30:4@800,800",
    "night:18000:-60:10@0,-400",
];

const FLAGS: &[&str] = &["rain", "hand", "mobs", "third", "ground"];

pub fn load_shots(pack: &Pack) -> anyhow::Result<Vec<ShotDecl>> {
    let path = pack.root.join("shots.toml");
    if !path.is_file() {
        return DEFAULT_SHOTS.iter().map(|s| parse_spec(s)).collect();
    }
    let file: ShotsFile = toml::from_str(&fs::read_to_string(&path)?)
        .with_context(|| format!("parsing {}", path.display()))?;
    for shot in &file.shots {
        validate(shot).with_context(|| format!("{}: shot {}", path.display(), shot.name))?;
    }
    Ok(file.shots)
}

fn validate(shot: &ShotDecl) -> anyhow::Result<()> {
    if shot.name.is_empty()
        || !shot
            .name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        bail!("shot names become file names: use [A-Za-z0-9_-]");
    }
    // The game splits the shot list on a comma that does not start a
    // coordinate, so a name that looks like one would join the shot before.
    if !shot
        .name
        .starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
    {
        bail!(
            "shot {:?}: a name must start with a letter or '_' (one starting with a digit or '-' reads as a coordinate)",
            shot.name
        );
    }
    for flag in &shot.flags {
        if !FLAGS.contains(&flag.as_str()) {
            bail!("unknown flag {flag:?} (known: {})", FLAGS.join(", "));
        }
    }
    Ok(())
}

/// Parse an inline `name:time:yaw:pitch[:flag...][@where]`.
pub fn parse_spec(spec: &str) -> anyhow::Result<ShotDecl> {
    let (head, at) = match spec.split_once('@') {
        Some((head, at)) => (head, Some(at.to_owned())),
        None => (spec, None),
    };
    let parts: Vec<&str> = head.split(':').collect();
    if parts.len() < 4 {
        bail!("shot {spec:?}: expected name:time:yaw:pitch[:flag...][@where]");
    }
    let shot = ShotDecl {
        name: parts[0].to_owned(),
        time: parts[1]
            .parse()
            .with_context(|| format!("shot {spec:?}: time"))?,
        yaw: parts[2]
            .parse()
            .with_context(|| format!("shot {spec:?}: yaw"))?,
        pitch: parts[3]
            .parse()
            .with_context(|| format!("shot {spec:?}: pitch"))?,
        at,
        flags: parts[4..].iter().map(|s| s.to_string()).collect(),
    };
    validate(&shot)?;
    Ok(shot)
}

/// The shots `args` asks for.
pub fn select(pack: &Pack, wanted: &[String]) -> anyhow::Result<Vec<ShotDecl>> {
    let declared = load_shots(pack)?;
    if wanted.is_empty() {
        return Ok(declared);
    }
    wanted
        .iter()
        .map(|w| {
            if w.contains(':') {
                parse_spec(w)
            } else {
                declared
                    .iter()
                    .find(|s| &s.name == w)
                    .cloned()
                    .with_context(|| {
                        format!(
                            "no shot {w:?} in shots.toml (have: {})",
                            declared
                                .iter()
                                .map(|s| s.name.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })
            }
        })
        .collect()
}

pub fn captures_dir(pack: &Pack) -> PathBuf {
    pack.state_dir().join("captures")
}

pub fn run(pack: &Pack, repo: Option<&Repo>, args: CaptureArgs) -> anyhow::Result<ExitCode> {
    let repo = repo.with_context(|| {
        format!(
            "capturing launches the game from a Ferridian checkout; {}",
            crate::project::no_checkout()
        )
    })?;
    let shots = select(pack, &args.shots)?;
    let (target, label) = match &args.rev {
        Some(rev) => {
            let snapshot = snapshot_at(pack, rev)?;
            let label = args.label.clone().unwrap_or_else(|| {
                format!(
                    "rev-{}",
                    short_rev(pack, rev).unwrap_or_else(|| rev.clone())
                )
            });
            (snapshot, label)
        }
        None => (pack.clone(), args.label.clone().unwrap_or_else(timestamp)),
    };
    let out = if args.golden {
        pack.root.join("goldens")
    } else {
        args.out
            .clone()
            .unwrap_or_else(|| captures_dir(pack).join(&label))
    };
    let live = if args.rev.is_none() && !args.fresh {
        capture_live(
            pack,
            repo,
            &shots,
            &out,
            !args.no_layer,
            args.timeout,
            args.slangc.as_deref(),
        )?
    } else {
        None
    };
    if live.is_none() {
        capture(
            &target,
            repo,
            &shots,
            &out,
            !args.no_layer,
            args.timeout,
            args.slangc.as_deref(),
        )?;
    }
    if !args.golden && args.out.is_none() {
        let latest = captures_dir(pack).join("latest");
        let _ = fs::remove_file(&latest);
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(&label, &latest);
    }
    Ok(ExitCode::SUCCESS)
}

/// What every capture does first: refuse a pack whose geometry doesn't
/// compile, build and publish the post chain (and, for a game about to
/// boot, the layer), and empty `out` of old shots.
fn prepare(
    pack: &Pack,
    repo: &Repo,
    layer: bool,
    boot: bool,
    slangc: Option<&Path>,
    out: &Path,
) -> anyhow::Result<()> {
    if let Some(rp) = pack.resourcepack() {
        let ctx = crate::check::Context {
            pack,
            repo: Some(repo),
            slangc,
        };
        let report = crate::check::run(
            &ctx,
            crate::check::Halves {
                geometry: true,
                post: false,
            },
            None,
        );
        if report.errors() > 0 {
            crate::print_report(pack, &report, crate::Format::Human);
            bail!("{} doesn't compile; not capturing", rp.display());
        }
    }
    if layer {
        if boot {
            dev::build_layer(repo)?;
        }
        let ctx = crate::check::Context {
            pack,
            repo: Some(repo),
            slangc,
        };
        let report = crate::check::run(
            &ctx,
            crate::check::Halves {
                geometry: false,
                post: true,
            },
            None,
        );
        let Some(artifact) = report
            .post
            .as_ref()
            .and_then(|p| p.artifact.as_ref())
            .filter(|_| report.errors() == 0)
        else {
            crate::print_report(pack, &report, crate::Format::Human);
            bail!("the post chain doesn't build; not capturing");
        };
        post::publish(pack, artifact, None)?;
    }
    fs::create_dir_all(out)?;
    for entry in fs::read_dir(out)?.flatten() {
        if entry.path().extension().is_some_and(|e| e == "png") {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

/// Shot flags a running game can take without changing the world for good
/// (the shim's `CaptureDriver.LIVE_FLAGS`).
const LIVE_FLAGS: &[&str] = &["rain", "third", "ground"];

/// Take the shots in the game a `ferridian dev` session is running for this
/// pack, through the dev channel: no boot, no world load, and the session
/// carries on afterwards as it was. `None` when there is no such game (the
/// caller boots one); an error when there is one but these shots can't be
/// taken in it.
fn capture_live(
    pack: &Pack,
    repo: &Repo,
    shots: &[ShotDecl],
    out: &Path,
    layer: bool,
    timeout: u64,
    slangc: Option<&Path>,
) -> anyhow::Result<Option<Vec<PathBuf>>> {
    let channel = crate::devchan::DevChannel::open(&pack.dev_dir())?;
    if !channel.session_live() {
        return Ok(None);
    }
    let layer = layer && pack.manifest().is_some();
    let refuse = |why: String| -> anyhow::Result<Option<Vec<PathBuf>>> {
        bail!(
            "a `ferridian dev` game is running for this pack, but {why}. Change that, or pass \
             --fresh to capture in a new client once the dev game exits"
        )
    };
    if channel.session_layer().is_some_and(|l| l != layer) {
        return refuse(format!(
            "it runs {} the post chain and this capture {}",
            if layer { "without" } else { "with" },
            if layer {
                "wants it"
            } else {
                "doesn't (--no-layer)"
            }
        ));
    }
    if channel
        .defines()
        .get("DEBUG_VIEW")
        .is_some_and(|v| v != "0")
        || channel.overlay().post_view.is_some()
    {
        return refuse("it shows a debug view (`ferridian debug off`)".to_owned());
    }
    for shot in shots {
        if let Some(flag) = shot
            .flags
            .iter()
            .find(|f| !LIVE_FLAGS.contains(&f.as_str()))
        {
            return refuse(format!(
                "shot {} has `{flag}`, which changes the world for good",
                shot.name
            ));
        }
        if shot.at.as_deref().is_some_and(|a| a.starts_with("end:")) {
            return refuse(format!(
                "shot {} is in the End, which ends the dragon fight",
                shot.name
            ));
        }
    }
    prepare(pack, repo, layer, false, slangc, out)?;
    let spec = shots
        .iter()
        .map(ShotDecl::spec)
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "capturing {} shot(s) in the running dev game -> {}",
        shots.len(),
        out.display()
    );
    println!("  shots: {spec}");
    let id = format!("{}-{}", std::process::id(), timestamp());
    if !channel.capture(
        &id,
        out,
        &spec,
        Duration::from_secs(5),
        Duration::from_secs(timeout),
    )? {
        println!("  (the dev session has no game answering; starting one)");
        return Ok(None);
    }
    let mut written: Vec<PathBuf> = shots
        .iter()
        .map(|s| out.join(format!("{}.png", s.name)))
        .filter(|p| p.is_file())
        .collect();
    written.sort();
    if written.len() != shots.len() {
        bail!(
            "the dev game finished with {}/{} shots written (its log: {})",
            written.len(),
            shots.len(),
            channel.dir.join("client.log").display()
        );
    }
    for path in &written {
        println!("  {}", path.display());
    }
    Ok(Some(written))
}

/// Launch the game on `pack`, take `shots`, write them to `out`.
pub fn capture(
    pack: &Pack,
    repo: &Repo,
    shots: &[ShotDecl],
    out: &Path,
    layer: bool,
    timeout: u64,
    slangc: Option<&Path>,
) -> anyhow::Result<Vec<PathBuf>> {
    // Without the save the game sits on a "Failed to Quick Play" screen
    // until the timeout, minutes from now.
    anyhow::ensure!(
        repo.dev_save().is_dir(),
        "no dev save at {}: captures open it. `ferridian doctor --fix` copies it from your main \
         checkout if you're in a worktree; otherwise {}",
        repo.dev_save().display(),
        crate::project::MAKE_DEV_SAVE
    );
    let layer = layer && pack.manifest().is_some();
    prepare(pack, repo, layer, true, slangc, out)?;
    let spec = shots
        .iter()
        .map(ShotDecl::spec)
        .collect::<Vec<_>>()
        .join(",");
    let mut env = dev::game_env(pack, repo, layer)?;
    env.push(("FERRIDIAN_CAPTURE".into(), out.display().to_string()));
    env.push(("FERRIDIAN_CAPTURE_SHOTS".into(), spec.clone()));
    println!(
        "capturing {} shot(s) of {} -> {}",
        shots.len(),
        pack.root.display(),
        out.display()
    );
    println!("  shots: {spec}");
    let log = out.join("client.log");
    let mut child = dev::launch_with(repo, &env, &log, false, true)?;
    let started = Instant::now();
    let mut waiting_for_lock = true;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        // The lock wait doesn't count: the timeout starts once the game logs.
        if waiting_for_lock && fs::metadata(&log).map(|m| m.len() > 0).unwrap_or(false) {
            waiting_for_lock = false;
        }
        if !waiting_for_lock && started.elapsed() > Duration::from_secs(timeout) {
            dev::stop(&mut child);
            bail!("capture timed out after {timeout}s; log: {}", log.display());
        }
        std::thread::sleep(Duration::from_millis(250));
    };
    let mut written: Vec<PathBuf> = shots
        .iter()
        .map(|s| out.join(format!("{}.png", s.name)))
        .filter(|p| p.is_file())
        .collect();
    written.sort();
    if !status.success() || written.len() != shots.len() {
        bail!(
            "the game exited ({status}) with {}/{} shots written; log: {}",
            written.len(),
            shots.len(),
            log.display()
        );
    }
    for path in &written {
        println!("  {}", path.display());
    }
    Ok(written)
}

/// Extract the pack as it was at `rev` (via `git archive`) into the state
/// dir; reused if already there.
pub fn snapshot_at(pack: &Pack, rev: &str) -> anyhow::Result<Pack> {
    let sha = git(
        pack,
        &["rev-parse", "--verify", &format!("{rev}^{{commit}}")],
    )
    .with_context(|| format!("{rev:?} is not a commit in the pack's repository"))?;
    let prefix = git(pack, &["rev-parse", "--show-prefix"])?;
    let dir = pack.state_dir().join("revs").join(&sha);
    if Pack::looks_like_pack(&dir) {
        return Ok(Pack { root: dir });
    }
    fs::create_dir_all(&dir)?;
    let archive = Command::new("git")
        .arg("-C")
        .arg(&pack.root)
        .args(["archive", "--format=tar", &sha, "--", "."])
        .output()
        .context("running git archive")?;
    if !archive.status.success() {
        bail!(
            "git archive failed: {}",
            String::from_utf8_lossy(&archive.stderr)
        );
    }
    let strip = prefix
        .trim_end_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .count();
    let mut tar = Command::new("tar")
        .args(["-x", "-f", "-", &format!("--strip-components={strip}")])
        .arg("-C")
        .arg(&dir)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .context("running tar")?;
    std::io::Write::write_all(tar.stdin.as_mut().context("tar stdin")?, &archive.stdout)?;
    drop(tar.stdin.take());
    if !tar.wait()?.success() {
        bail!("extracting the snapshot failed");
    }
    if !Pack::looks_like_pack(&dir) {
        bail!("the pack did not exist at {rev}");
    }
    Ok(Pack { root: dir })
}

fn git(pack: &Pack, args: &[&str]) -> anyhow::Result<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(&pack.root)
        .args(args)
        .output()
        .context("running git")?;
    if !output.status.success() {
        bail!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn short_rev(pack: &Pack, rev: &str) -> Option<String> {
    git(pack, &["rev-parse", "--short", rev]).ok()
}

/// `20261031-142501`, UTC.
pub fn timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's civil-from-days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_round_trip() {
        let shot = parse_spec("uw:6000:120:20:hand:rain@water:60,-360").unwrap();
        assert_eq!(shot.at.as_deref(), Some("water:60,-360"));
        assert_eq!(shot.flags, vec!["hand", "rain"]);
        assert_eq!(shot.spec(), "uw:6000:120:20:hand:rain@water:60,-360");
        assert!(parse_spec("bad:1:2").is_err());
        assert!(parse_spec("x:1:2:3:sideways").is_err());
        assert!(parse_spec("2nd:1:2:3").is_err(), "reads as a coordinate");
        assert!(parse_spec("-x:1:2:3").is_err(), "reads as a coordinate");
        assert!(parse_spec("_x:1:2:3").is_ok());
    }

    #[test]
    fn timestamp_shape() {
        let t = timestamp();
        assert_eq!(t.len(), 15);
        assert_eq!(&t[8..9], "-");
    }
}
