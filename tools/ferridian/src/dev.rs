//! `ferridian dev`: build, launch, and keep both halves live.
//!
//! On every save the changed half is checked offline first. A geometry
//! change that compiles in every variant is sent to the game as a shader
//! reload (a shader-only reload: no texture/model/sound reload, and the last
//! good shaders stay if the game's own compile disagrees); one that doesn't
//! is never sent, and its errors go to the terminal and to the in-game
//! overlay instead. A post-chain change is rebuilt and published; the layer
//! swaps it in on the next frame, or keeps the last good one.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context as _, bail};

use crate::check::{self, Halves};
use crate::devchan::DevChannel;
use crate::diag::{Printer, Severity};
use crate::project::{Pack, Repo, which};
use crate::{debug, post};

const POLL: Duration = Duration::from_millis(150);

#[derive(clap::Args, Debug, Clone)]
pub struct DevArgs {
    /// Don't launch the game; just watch, check and publish (for a game you
    /// started yourself with this pack's dev channel).
    #[arg(long)]
    pub no_game: bool,
    /// Geometry shaders only: no Vulkan layer, no post chain.
    #[arg(long)]
    pub no_layer: bool,
    /// Path to slangc.
    #[arg(long)]
    pub slangc: Option<PathBuf>,
    /// Print the whole game log, not just Ferridian's lines and errors.
    #[arg(long)]
    pub verbose: bool,
}

/// Which source files belong to which half.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Stamps(BTreeMap<PathBuf, (SystemTime, u64)>);

fn scan(dir: &Path, skip: &[PathBuf], out: &mut Stamps) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if skip.iter().any(|s| s == &path) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with('.') {
                scan(&path, skip, out);
            }
        } else if meta.is_file() {
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            out.0.insert(path, (modified, meta.len()));
        }
    }
}

fn geometry_stamps(pack: &Pack) -> Stamps {
    let mut stamps = Stamps::default();
    if let Some(rp) = pack.resourcepack() {
        scan(&rp, &[], &mut stamps);
    }
    stamps
}

fn post_stamps(pack: &Pack) -> Stamps {
    let mut stamps = Stamps::default();
    if pack.manifest().is_none() {
        return stamps;
    }
    let skip = vec![
        pack.build_dir(),
        pack.root.join("resourcepack"),
        pack.state_dir(),
        pack.root.join("goldens"),
    ];
    scan(&pack.root, &skip, &mut stamps);
    // The debug selection is tool state but changes the build.
    let selection = debug::PostSelection::path(pack);
    if let Ok(meta) = fs::metadata(&selection) {
        stamps.0.insert(
            selection,
            (
                meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                meta.len(),
            ),
        );
    }
    stamps
}

fn changed(old: &Stamps, new: &Stamps) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = new
        .0
        .iter()
        .filter(|(p, s)| old.0.get(*p) != Some(s))
        .map(|(p, _)| p.clone())
        .collect();
    out.extend(old.0.keys().filter(|p| !new.0.contains_key(*p)).cloned());
    out.sort();
    out
}

/// Wait until `stamps()` stops changing (a save can span several writes).
fn settle(mut current: Stamps, stamps: impl Fn() -> Stamps) -> Stamps {
    loop {
        std::thread::sleep(POLL);
        let next = stamps();
        if next == current {
            return current;
        }
        current = next;
    }
}

/// `ferridian check --watch`: re-check on every save, with markers a VS Code
/// background problem matcher keys on.
pub fn watch_check(
    ctx: &check::Context<'_>,
    halves: Halves,
    print: impl Fn(&check::Report),
) -> anyhow::Result<ExitCode> {
    let stamps = || {
        let mut all = geometry_stamps(ctx.pack);
        all.0.extend(post_stamps(ctx.pack).0);
        all
    };
    let mut last = stamps();
    loop {
        println!("ferridian: checking {}", ctx.pack.root.display());
        let report = check::run(ctx, halves, None);
        print(&report);
        println!("ferridian: done");
        let _ = std::io::stdout().flush();
        loop {
            std::thread::sleep(POLL);
            let next = stamps();
            if next != last {
                last = settle(next, stamps);
                break;
            }
        }
    }
}

pub fn run(pack: &Pack, repo: Option<&Repo>, args: DevArgs) -> anyhow::Result<ExitCode> {
    let channel = DevChannel::open(&pack.dev_dir())?;
    channel.claim_session(pack.manifest().is_some() && !args.no_layer)?;
    let result = session(pack, repo, &args, &channel);
    channel.release_session();
    result
}

fn session(
    pack: &Pack,
    repo: Option<&Repo>,
    args: &DevArgs,
    channel: &DevChannel,
) -> anyhow::Result<ExitCode> {
    let printer = Printer::new(&std::env::current_dir().unwrap_or_else(|_| pack.root.clone()));
    let views = pack
        .settings_glsl()
        .and_then(|p| fs::read_to_string(p).ok())
        .map(|t| debug::geometry_views(&t))
        .unwrap_or_default();
    channel.write_views(&views)?;
    let ctx = check::Context {
        pack,
        repo,
        slangc: args.slangc.as_deref(),
    };
    let has_post = pack.manifest().is_some() && !args.no_layer;
    let has_geometry = pack.resourcepack().is_some();
    if !has_post && !has_geometry {
        bail!(
            "{} has neither a resourcepack/ nor a pack.toml to run",
            pack.root.display()
        );
    }

    println!("ferridian dev: {}", pack.root.display());
    // First pass over both halves: what the game will start with.
    let geometry_ok = !has_geometry || geometry_round(&ctx, channel, &printer, false);
    let mut post_ok = true;
    if has_post {
        post_ok = post_round(&ctx, channel, &printer);
    }
    if !geometry_ok {
        println!(
            "  (launching anyway: fix the errors and save; the game gets the shaders once they compile)"
        );
    }
    if has_post && !post_ok && !pack.build_dir().join("manifest.toml").is_file() {
        println!("  (no post chain until it builds)");
    }

    let mut game = None;
    if !args.no_game {
        let repo = repo.with_context(|| {
            format!(
                "launching the game needs a Ferridian checkout; {}",
                crate::project::no_checkout()
            )
        })?;
        if !repo.dev_save().is_dir() {
            println!(
                "note: no dev save yet ({}). To make it: {}",
                repo.dev_save().display(),
                crate::project::MAKE_DEV_SAVE
            );
        }
        if has_post {
            println!("building the Vulkan layer (cargo build --release -p ferridian-vk-layer)...");
            build_layer(repo)?;
        }
        let mut env = game_env(pack, repo, has_post)?;
        env.push((
            "FERRIDIAN_DEV_DIR".into(),
            channel.dir.display().to_string(),
        ));
        game = Some(launch(
            repo,
            &env,
            &channel.dir.join("client.log"),
            args.verbose,
        )?);
        println!(
            "game launching; save a shader to hot-reload it. In game: F7 / Shift+F7 step DEBUG_VIEW, \
             Ctrl+F7 hides the error overlay. Ctrl-C quits."
        );
    } else {
        println!(
            "watching (no game launched). Start one with FERRIDIAN_DEV_DIR={} to connect it.",
            channel.dir.display()
        );
    }

    let mut geometry = geometry_stamps(pack);
    let mut post_files = post_stamps(pack);
    let mut game_stamp = channel.game_stamp();
    loop {
        std::thread::sleep(POLL);
        if let Some(child) = game.as_mut()
            && let Some(status) = child.try_wait()?
        {
            println!("game exited ({status})");
            return Ok(if status.success() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            });
        }
        let next = geometry_stamps(pack);
        if next != geometry {
            let settled = settle(next, || geometry_stamps(pack));
            for path in changed(&geometry, &settled) {
                println!("changed: {}", pack.relative(&path).display());
            }
            geometry = settled;
            geometry_round(&ctx, channel, &printer, true);
        }
        if has_post {
            let next = post_stamps(pack);
            if next != post_files {
                let settled = settle(next, || post_stamps(pack));
                for path in changed(&post_files, &settled) {
                    println!("changed: {}", pack.relative(&path).display());
                }
                post_files = settled;
                post_round(&ctx, channel, &printer);
            }
        }
        let stamp = channel.game_stamp();
        if stamp != game_stamp {
            game_stamp = stamp;
            if let Some(state) = channel.game() {
                report_game(&state);
            }
        }
    }
}

/// Check the geometry half; on success ask the game to reload (when
/// `reload`), on failure publish the errors to the overlay and don't.
fn geometry_round(
    ctx: &check::Context<'_>,
    channel: &DevChannel,
    printer: &Printer,
    reload: bool,
) -> bool {
    let started = Instant::now();
    let _ = channel.set_half("geometry", Vec::new(), "checking");
    match check::check_geometry(ctx, None) {
        Ok(Some(report)) => {
            let diagnostics = crate::diag::dedupe(report.diagnostics);
            let errors = diagnostics
                .iter()
                .filter(|d| d.severity == Severity::Error)
                .count();
            for d in &diagnostics {
                eprintln!("{}", printer.human(d));
            }
            if errors == 0 {
                let _ = channel.set_half("geometry", Vec::new(), "ok");
                if reload {
                    match channel.request_reload() {
                        Ok(seq) => println!(
                            "geometry: {} variants ok ({} ms) -> reload #{seq}",
                            report.variants_checked,
                            started.elapsed().as_millis()
                        ),
                        Err(e) => eprintln!("geometry: ok, but the reload request failed: {e:#}"),
                    }
                } else {
                    println!(
                        "geometry: {} variants of {} shader(s) ok ({} ms)",
                        report.variants_checked,
                        report.shaders,
                        started.elapsed().as_millis()
                    );
                }
                true
            } else {
                let status = format!(
                    "{errors} error(s); not reloaded, the game keeps the last good shaders"
                );
                eprintln!("geometry: {status}");
                let _ = channel.set_half("geometry", diagnostics, &status);
                false
            }
        }
        Ok(None) => true,
        Err(e) => {
            eprintln!("geometry: not checked: {e:#}");
            let _ = channel.set_half("geometry", Vec::new(), &format!("not checked: {e:#}"));
            false
        }
    }
}

/// Check and build the post chain; publish it when it builds.
fn post_round(ctx: &check::Context<'_>, channel: &DevChannel, printer: &Printer) -> bool {
    let started = Instant::now();
    let selection = debug::PostSelection::load(ctx.pack);
    let report = check::run(
        ctx,
        Halves {
            geometry: false,
            post: true,
        },
        None,
    );
    let (_, diagnostics) = check::split(&report);
    for d in &diagnostics {
        eprintln!("{}", printer.human(d));
    }
    let mut state = channel.overlay();
    state.post_view = selection.as_ref().map(|s| s.resource.clone());
    let _ = channel.write_overlay(&state);
    let errors = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count();
    match report.post.as_ref().and_then(|p| p.artifact.as_ref()) {
        Some(artifact) if errors == 0 => match post::publish(ctx.pack, artifact, None) {
            Ok((_, generation)) => {
                let shown = selection
                    .map(|s| format!(", showing {}", s.resource))
                    .unwrap_or_default();
                println!(
                    "post: {} pass(es) ok ({} ms) -> generation {generation}{shown}",
                    artifact.modules.len(),
                    started.elapsed().as_millis()
                );
                let _ = channel.set_half("post", Vec::new(), &format!("generation {generation}"));
                true
            }
            Err(e) => {
                eprintln!("post: publishing failed: {e:#}");
                false
            }
        },
        _ => {
            let status = format!("{errors} error(s); the layer keeps the last good chain");
            eprintln!("post: {status}");
            let _ = channel.set_half("post", diagnostics, &status);
            false
        }
    }
}

fn report_game(state: &crate::devchan::GameState) {
    if state.ok {
        println!("game: {} ({} ms)", state.message, state.millis);
    } else {
        eprintln!("game: {}", state.message);
    }
    for error in &state.errors {
        eprintln!("game:   {}:{}: {}", error.file, error.line, error.message);
    }
}

/// `cargo build --release -p ferridian-vk-layer` in the checkout.
pub fn build_layer(repo: &Repo) -> anyhow::Result<()> {
    let status = Command::new("cargo")
        .args(["build", "--release", "-q", "-p", "ferridian-vk-layer"])
        .current_dir(&repo.root)
        .status()
        .context("running cargo")?;
    if !status.success() {
        bail!("building the Vulkan layer failed");
    }
    Ok(())
}

/// The environment a game needs to run this pack: the resource pack mount,
/// and (with the layer) the Vulkan layer and the artifact to composite.
pub fn game_env(pack: &Pack, repo: &Repo, layer: bool) -> anyhow::Result<Vec<(String, String)>> {
    let mut env = Vec::new();
    if let Some(rp) = pack.resourcepack() {
        env.push(("FERRIDIAN_RESOURCEPACK".into(), rp.display().to_string()));
    }
    if layer {
        let lib = repo.layer_lib();
        if !lib.is_file() {
            bail!(
                "no Vulkan layer at {}; run `ferridian doctor --fix`",
                lib.display()
            );
        }
        let manifest_dir = repo.target_dir().join("layer-manifest");
        fs::create_dir_all(&manifest_dir)?;
        let source = repo
            .root
            .join("crates/vk-layer/manifest/VkLayer_FERRIDIAN_overlay.json");
        let mut json: serde_json::Value = serde_json::from_str(&fs::read_to_string(&source)?)?;
        json["layer"]["library_path"] = serde_json::Value::String(lib.display().to_string());
        fs::write(
            manifest_dir.join("VkLayer_FERRIDIAN_overlay.json"),
            serde_json::to_string_pretty(&json)?,
        )?;
        env.push((
            "VK_ADD_LAYER_PATH".into(),
            manifest_dir.display().to_string(),
        ));
        env.push((
            "VK_INSTANCE_LAYERS".into(),
            "VK_LAYER_FERRIDIAN_overlay".into(),
        ));
        env.push((
            "FERRIDIAN_PACK".into(),
            pack.build_dir().display().to_string(),
        ));
        env.push(("FERRIDIAN_LAYER_LIB".into(), lib.display().to_string()));
        env.push((
            "FERRIDIAN_LOG".into(),
            std::env::var("FERRIDIAN_LOG").unwrap_or_else(|_| "ferridian_vk_layer=info".into()),
        ));
    }
    Ok(env)
}

/// The one-client lock every Ferridian launcher shares (`tools/capture.sh`
/// and `tools/dev.sh` included).
pub fn client_lock() -> PathBuf {
    std::env::var_os("FERRIDIAN_CLIENT_LOCK")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/ferridian-client.lock"))
}

/// Gradle's `:fabric:runClient`, under the client lock, with `env`. The game
/// log goes to `log`; Ferridian's lines and errors (or everything, with
/// `verbose`) are echoed.
pub fn launch(
    repo: &Repo,
    env: &[(String, String)],
    log: &Path,
    verbose: bool,
) -> anyhow::Result<Child> {
    launch_with(repo, env, log, verbose, false)
}

/// Options the dev client needs so `--quickPlaySingleplayer` reaches the
/// world: a fresh run directory (a new checkout or worktree) otherwise opens
/// on the first-launch accessibility screen and the tutorial toasts, and a
/// `dev` or `capture` sits at the title screen forever.
const DEV_OPTIONS: &[(&str, &str)] = &[("onboardAccessibility", "false"), ("tutorialStep", "none")];

/// Set [`DEV_OPTIONS`] in the dev client's `options.txt`, leaving every other
/// option alone (the game fills in the rest on first start).
pub fn seed_options(path: &Path) -> anyhow::Result<()> {
    let text = fs::read_to_string(path).unwrap_or_default();
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let mut changed = false;
    for (key, value) in DEV_OPTIONS {
        let wanted = format!("{key}:{value}");
        match lines
            .iter_mut()
            .find(|l| l.split_once(':').is_some_and(|(k, _)| k == *key))
        {
            Some(line) if *line == wanted => {}
            Some(line) => {
                *line = wanted;
                changed = true;
            }
            None => {
                lines.push(wanted);
                changed = true;
            }
        }
    }
    if changed {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, lines.join("\n") + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

/// Game-log lines not worth a terminal line (they stay in the log file):
/// the offline dev client's auth complaints, and the per-pipeline copies of
/// a shader compile error, which the game sums up in `game.json` and `dev`
/// prints once.
const NOISE: &[&str] = &[
    "Realms",
    "sessionserver.mojang.com",
    "SocketTimeoutException",
    "MinecraftClientException",
    "Couldn't compile pipeline",
    "ShaderCompileException",
];

/// [`launch`], optionally in a process group of its own so [`stop`] can end
/// the whole tree (flock, gradle, the game) and nothing else.
pub fn launch_with(
    repo: &Repo,
    env: &[(String, String)],
    log: &Path,
    verbose: bool,
    own_group: bool,
) -> anyhow::Result<Child> {
    seed_options(&repo.root.join("shim/fabric/run/options.txt"))?;
    let lock = client_lock();
    if which("flock").is_none() {
        bail!("flock not found (util-linux): it keeps one game client running at a time");
    }
    let free = Command::new("flock")
        .args(["-n"])
        .arg(&lock)
        .arg("true")
        .status()
        .map(|s| s.success())
        .unwrap_or(true);
    if !free {
        println!("waiting for another Ferridian game client (a capture?) to finish...");
    }
    let mut command = Command::new("flock");
    command.arg(&lock);
    // mise first: the repo's mise.toml pins the JDK and gradle the shim
    // needs, whatever else is on PATH.
    if which("mise").is_some() {
        command.args(["mise", "exec", "--", "gradle"]);
    } else if which("gradle").is_some() {
        command.arg("gradle");
    } else {
        bail!(
            "gradle not found: run `mise install`, or put gradle 9.8+ and JDK 25 on PATH (`ferridian doctor`)"
        );
    }
    command
        .args([":fabric:runClient", "--console=plain", "-q"])
        .current_dir(repo.root.join("shim"))
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    if own_group {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn().context("launching the game")?;
    if let Some(parent) = log.parent() {
        fs::create_dir_all(parent)?;
    }
    let sink = std::sync::Arc::new(std::sync::Mutex::new(fs::File::create(log)?));
    let echo = move |line: &str, verbose: bool| {
        verbose
            || ((line.contains("[ferridian")
                || line.contains("ERROR")
                || line.contains("Exception")
                || line.contains("FAILED"))
                && !NOISE.iter().any(|noise| line.contains(noise)))
    };
    for stream in [
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    {
        let sink = sink.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                if let Ok(mut file) = sink.lock() {
                    let _ = writeln!(file, "{line}");
                }
                if echo(&line, verbose) {
                    println!("game| {line}");
                }
            }
        });
    }
    Ok(child)
}

/// End a game started by [`launch_with`] with `own_group`: the whole process
/// group, so the JVM can't outlive flock and keep holding the client lock.
pub fn stop(child: &mut Child) {
    #[cfg(unix)]
    {
        let group = format!("-{}", child.id());
        let _ = Command::new("kill").args(["-TERM", "--", &group]).status();
        for _ in 0..40 {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let _ = Command::new("kill").args(["-KILL", "--", &group]).status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_only_the_onboarding_options() {
        let dir = std::env::temp_dir().join(format!("ferridian-options-{}", std::process::id()));
        let path = dir.join("run/options.txt");
        seed_options(&path).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "onboardAccessibility:false\ntutorialStep:none\n"
        );
        fs::write(
            &path,
            "fov:0.5\nonboardAccessibility:true\ntutorialStep:movement\nguiScale:2\n",
        )
        .unwrap();
        seed_options(&path).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "fov:0.5\nonboardAccessibility:false\ntutorialStep:none\nguiScale:2\n"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
