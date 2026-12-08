//! `ferridian doctor`: is this machine ready to write and run a pack? Every
//! check that fails says how to fix it; `--fix` applies the safe fixes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use crate::project::{Pack, Repo, which};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Ok,
    /// Works, but something is degraded or optional is missing.
    Warn,
    Fail,
}

struct Finding {
    level: Level,
    what: &'static str,
    detail: String,
    fix: Option<String>,
}

fn ok(what: &'static str, detail: impl Into<String>) -> Finding {
    Finding {
        level: Level::Ok,
        what,
        detail: detail.into(),
        fix: None,
    }
}

fn warn(what: &'static str, detail: impl Into<String>, fix: impl Into<String>) -> Finding {
    Finding {
        level: Level::Warn,
        what,
        detail: detail.into(),
        fix: Some(fix.into()),
    }
}

fn fail(what: &'static str, detail: impl Into<String>, fix: impl Into<String>) -> Finding {
    Finding {
        level: Level::Fail,
        what,
        detail: detail.into(),
        fix: Some(fix.into()),
    }
}

/// First line of `cmd args` (stdout, else stderr), if it runs.
fn version_of(cmd: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new(cmd)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    let text = if output.stdout.is_empty() {
        output.stderr
    } else {
        output.stdout
    };
    String::from_utf8_lossy(&text)
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(str::to_owned)
}

pub fn run(pack_arg: Option<&Path>, fix: bool) -> anyhow::Result<ExitCode> {
    let pack = Pack::discover(pack_arg).ok();
    let repo = Repo::discover(pack.as_ref()).ok();
    if fix {
        apply_fixes(repo.as_ref())?;
    }
    let findings = diagnose(pack.as_ref(), repo.as_ref());
    let color = std::io::IsTerminal::is_terminal(&std::io::stdout())
        && std::env::var_os("NO_COLOR").is_none();
    let paint = |level: Level| -> &'static str {
        match (level, color) {
            (Level::Ok, true) => "\x1b[32m ok \x1b[0m",
            (Level::Warn, true) => "\x1b[33mwarn\x1b[0m",
            (Level::Fail, true) => "\x1b[31mFAIL\x1b[0m",
            (Level::Ok, false) => " ok ",
            (Level::Warn, false) => "warn",
            (Level::Fail, false) => "FAIL",
        }
    };
    for finding in &findings {
        println!(
            "[{}] {:<16} {}",
            paint(finding.level),
            finding.what,
            finding.detail
        );
        if let Some(fix) = &finding.fix {
            for line in fix.lines() {
                println!("       {:<16} -> {line}", "");
            }
        }
    }
    let fails = findings.iter().filter(|f| f.level == Level::Fail).count();
    let warns = findings.iter().filter(|f| f.level == Level::Warn).count();
    println!();
    if fails == 0 {
        println!("ready ({warns} warning(s))");
        Ok(ExitCode::SUCCESS)
    } else {
        println!(
            "{fails} problem(s), {warns} warning(s){}",
            if fix {
                ""
            } else {
                "; `ferridian doctor --fix` applies the automatic fixes"
            }
        );
        Ok(ExitCode::FAILURE)
    }
}

fn diagnose(pack: Option<&Pack>, repo: Option<&Repo>) -> Vec<Finding> {
    let mut out = Vec::new();
    match pack {
        Some(pack) => {
            let halves = match (pack.resourcepack().is_some(), pack.manifest().is_some()) {
                (true, true) => "geometry + post",
                (true, false) => "geometry only",
                (false, true) => "post only",
                (false, false) => "empty",
            };
            out.push(ok("pack", format!("{} ({halves})", pack.root.display())));
        }
        None => out.push(warn(
            "pack",
            "not inside a pack (checks the machine only)",
            "`ferridian new my-pack` makes one",
        )),
    }
    let Some(repo) = repo else {
        out.push(fail(
            "checkout",
            "no Ferridian checkout found",
            crate::project::no_checkout(),
        ));
        return out;
    };
    let mc = repo.minecraft_version().unwrap_or_else(|_| "?".into());
    out.push(ok(
        "checkout",
        format!(
            "{} (Minecraft {mc}; {})",
            repo.root.display(),
            repo.found_by()
        ),
    ));

    // Java + gradle: the game launches through the shim's gradle build.
    // The game launches through `mise exec` when mise is there (the repo's
    // mise.toml pins the JDK), so that's the java that counts.
    let mise = which("mise");
    let java = java_version(repo);
    match java {
        Some(v) if java_major(&v).is_some_and(|m| m >= 25) => out.push(ok("java", v)),
        Some(v) if mise.is_some() => out.push(fail(
            "java",
            format!("{v} (need 25+)"),
            "ferridian doctor --fix (runs `mise install java gradle` in the checkout)",
        )),
        Some(v) => out.push(fail(
            "java",
            format!("{v} (need 25+)"),
            "install mise (https://mise.jdx.dev) and run `ferridian doctor --fix`, or install JDK 25",
        )),
        None if mise.is_some() => out.push(fail(
            "java",
            "mise can't provide java",
            "ferridian doctor --fix (runs `mise install java gradle` in the checkout)",
        )),
        None => out.push(fail(
            "java",
            "not found",
            "install mise (https://mise.jdx.dev) and run `ferridian doctor --fix`, or install JDK 25",
        )),
    }
    match which("gradle") {
        Some(g) => out.push(ok(
            "gradle",
            version_of(&g, &["--version"])
                .map(|_| g.display().to_string())
                .unwrap_or_default(),
        )),
        None if which("mise").is_some() => out.push(ok("gradle", "via `mise exec -- gradle`")),
        None => out.push(fail(
            "gradle",
            "not found",
            "install gradle 9 or mise (the shim pins it)",
        )),
    }

    // The geometry half's offline compiler.
    match which("glslangValidator") {
        Some(g) => out.push(ok(
            "glslang",
            version_of(&g, &["--version"]).unwrap_or_default(),
        )),
        None => out.push(fail(
            "glslang",
            "glslangValidator not found: `ferridian check` can't compile GLSL",
            "install glslang (Arch: `pacman -S glslang`, Debian: `apt install glslang-tools`)",
        )),
    }
    // Vanilla shaders, for variants and includes.
    match repo.client_jar() {
        Ok(jar) if jar.is_file() => {
            let cached = repo.target_dir().join("vanilla-shaders").join(&mc);
            if cached.is_dir() {
                out.push(ok(
                    "vanilla",
                    format!("shaders extracted ({})", cached.display()),
                ));
            } else {
                out.push(warn(
                    "vanilla",
                    "client jar present, shaders not extracted yet",
                    "ferridian doctor --fix (or the first `ferridian check` does it)",
                ));
            }
        }
        _ => out.push(fail(
            "vanilla",
            format!("no Minecraft {mc} client jar in the Loom cache"),
            "ferridian doctor --fix (runs gradle in shim/ once, so Loom downloads the game)",
        )),
    }

    // The post half's compiler.
    let pinned = repo.slang_version().unwrap_or_else(|| "?".into());
    match crate::post::find_slangc(None, Some(repo)) {
        Some(slangc) => {
            let version = version_of(&slangc, &["-v"]).unwrap_or_default();
            if version.contains(&pinned) {
                out.push(ok("slangc", format!("{version} ({})", slangc.display())));
            } else if version.is_empty() {
                out.push(fail(
                    "slangc",
                    format!("{} doesn't run", slangc.display()),
                    "ferridian doctor --fix installs the pinned one; set FERRIDIAN_SLANGC to choose",
                ));
            } else {
                out.push(warn(
                    "slangc",
                    format!("{version} at {} (the repo pins {pinned})", slangc.display()),
                    "ferridian doctor --fix installs the pinned one; set FERRIDIAN_SLANGC to choose",
                ));
            }
        }
        None => out.push(fail(
            "slangc",
            "not found: `ferridian check` can't compile the post chain",
            format!(
                "ferridian doctor --fix downloads Slang {pinned} from github.com/shader-slang/slang/releases\n\
                 (or install it yourself and set FERRIDIAN_SLANGC to its bin/slangc)"
            ),
        )),
    }

    // Vulkan: the game runs on it, and the layer hooks it.
    let icds = ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"]
        .iter()
        .flat_map(|d| fs::read_dir(d).into_iter().flatten().flatten())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    if icds.is_empty() {
        out.push(fail(
            "vulkan",
            "no Vulkan ICD installed",
            "install your GPU's Vulkan driver (mesa-vulkan-drivers, nvidia-utils...)",
        ));
    } else {
        let gpu = which("vulkaninfo")
            .and_then(|v| {
                let output = Command::new(v)
                    .arg("--summary")
                    .stderr(Stdio::null())
                    .output()
                    .ok()?;
                String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .find(|l| l.trim_start().starts_with("deviceName"))
                    .map(|l| l.split('=').nth(1).unwrap_or("").trim().to_owned())
            })
            .unwrap_or_else(|| format!("{} ICD(s): {}", icds.len(), icds.join(", ")));
        out.push(ok("vulkan", gpu));
    }
    let layer = repo.layer_lib();
    if layer.is_file() {
        let stale = newest_source(&repo.root.join("crates"))
            .zip(mtime(&layer))
            .is_some_and(|(src, lib)| src > lib);
        if stale {
            out.push(warn(
                "layer",
                format!("{} is older than the sources", layer.display()),
                "ferridian doctor --fix (or `ferridian dev` rebuilds it)",
            ));
        } else {
            out.push(ok("layer", layer.display().to_string()));
        }
    } else {
        out.push(warn(
            "layer",
            "the Vulkan layer isn't built (the post chain won't run in game)",
            "ferridian doctor --fix (cargo build --release -p ferridian-vk-layer)",
        ));
    }

    // Goldens are LFS objects: without LFS they're pointer files and every
    // diff against them fails.
    let lfs = Command::new("git")
        .args(["lfs", "version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let mut goldens = Vec::new();
    for dir in [repo.root.join("goldens")]
        .into_iter()
        .chain(pack.map(|p| p.root.join("goldens")))
    {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            if entry.path().extension().is_some_and(|x| x == "png") {
                goldens.push(entry.path());
            }
        }
    }
    let pointers: Vec<String> = goldens
        .iter()
        .filter(|p| is_lfs_pointer(p))
        .map(|p| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    match (lfs, pointers.is_empty()) {
        (true, true) => out.push(ok(
            "git-lfs",
            format!("installed; {} golden(s) are real images", goldens.len()),
        )),
        (true, false) if pointers.len() == goldens.len() => out.push(fail(
            "git-lfs",
            "every golden is an LFS pointer file",
            "git lfs pull",
        )),
        (true, false) => out.push(warn(
            "git-lfs",
            format!(
                "{} of {} goldens are LFS pointers: {}",
                pointers.len(),
                goldens.len(),
                pointers.join(", ")
            ),
            "git lfs pull (if the server has them; otherwise they're missing upstream)",
        )),
        (false, false) => out.push(fail(
            "git-lfs",
            "not installed and goldens are pointers",
            "install git-lfs, then `git lfs install && git lfs pull`",
        )),
        (false, true) => out.push(warn(
            "git-lfs",
            "not installed",
            "install git-lfs (goldens are LFS objects)",
        )),
    }

    // The dev save `dev`/`capture` open.
    let save = repo.dev_save();
    if save.is_dir() {
        out.push(ok("dev save", save.display().to_string()));
    } else {
        let main = main_checkout(repo)
            .map(|m| m.join("shim/fabric/run/saves/New World"))
            .filter(|p| p.is_dir());
        out.push(warn(
            "dev save",
            format!("no \"New World\" in {}", repo.run_dir().display()),
            match main {
                Some(from) => format!("ferridian doctor --fix copies it from {}", from.display()),
                None => crate::project::MAKE_DEV_SAVE.to_owned(),
            },
        ));
    }

    match which("mdbook") {
        Some(m) => out.push(ok(
            "mdbook",
            version_of(&m, &["--version"]).unwrap_or_default(),
        )),
        None => out.push(warn(
            "mdbook",
            "not installed (only needed to build the docs)",
            "cargo install mdbook",
        )),
    }
    out
}

/// The java the game launches with: through `mise exec` when mise is there
/// (the repo's mise.toml pins the JDK), else the one on PATH.
fn java_version(repo: &Repo) -> Option<String> {
    match which("mise") {
        Some(mise) => Command::new(mise)
            .args(["exec", "--", "java", "-version"])
            .current_dir(&repo.root)
            .stdin(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                String::from_utf8_lossy(&o.stderr)
                    .lines()
                    .next()
                    .map(|l| format!("{} (via mise)", l.trim()))
            }),
        None => which("java").and_then(|j| version_of(&j, &["-version"])),
    }
}

/// gradle in `shim/`, the way `dev` runs it: through mise when it's there.
fn gradle(repo: &Repo) -> Option<Command> {
    let mut command = if which("mise").is_some() {
        let mut c = Command::new("mise");
        c.args(["exec", "--", "gradle"]);
        c
    } else {
        Command::new(which("gradle")?)
    };
    command.current_dir(repo.root.join("shim"));
    Some(command)
}

fn java_major(version: &str) -> Option<u32> {
    // `openjdk version "25.0.1" ...` or `java 25 ...`
    let quoted = version.split('"').nth(1).unwrap_or(version);
    quoted
        .split(|c: char| !c.is_ascii_digit())
        .find(|s| !s.is_empty())
        .and_then(|s| s.parse().ok())
}

fn docker_image(name: &str) -> bool {
    which("docker").is_some()
        && Command::new("docker")
            .args(["image", "inspect", name])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
}

fn is_lfs_pointer(path: &Path) -> bool {
    let mut head = [0u8; 40];
    use std::io::Read;
    fs::File::open(path)
        .and_then(|mut f| f.read(&mut head))
        .map(|n| head[..n].starts_with(b"version https://git-lfs"))
        .unwrap_or(false)
}

fn mtime(path: &Path) -> Option<std::time::SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn newest_source(dir: &Path) -> Option<std::time::SystemTime> {
    let mut newest = None;
    let mut stack = vec![dir.to_owned()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                if !path.ends_with("target") && !path.ends_with("fuzz") {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|e| e == "rs")
                && let Some(t) = mtime(&path)
            {
                newest = newest.max(Some(t));
            }
        }
    }
    newest
}

/// In a git worktree, the main checkout (where the dev save usually is).
fn main_checkout(repo: &Repo) -> Option<PathBuf> {
    let output = Command::new("git")
        .arg("-C")
        .arg(&repo.root)
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .output()
        .ok()?;
    let common = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    let main = common.parent()?.to_owned();
    (main != repo.root && Repo::looks_like_repo(&main)).then_some(main)
}

/// Apply every safe fix, in dependency order (the JDK before gradle, gradle
/// before the client jar's shaders). A fix that fails says so and the rest
/// still run; the report that follows shows what's left.
fn apply_fixes(repo: Option<&Repo>) -> anyhow::Result<()> {
    let Some(repo) = repo else { return Ok(()) };
    let report = |what: &str, result: anyhow::Result<()>| {
        if let Err(e) = result {
            println!("     {what} failed: {e:#}");
        }
    };

    if which("mise").is_some()
        && java_version(repo)
            .as_deref()
            .and_then(java_major)
            .is_none_or(|m| m < 25)
    {
        println!("fix: installing JDK 25 and gradle (mise install java gradle)");
        report(
            "mise install",
            run_attached(
                Command::new("mise")
                    .args(["install", "java", "gradle"])
                    .current_dir(&repo.root),
            ),
        );
    }

    if !repo.client_jar().is_ok_and(|j| j.is_file())
        && let Some(mut gradle) = gradle(repo)
    {
        let mc = repo.minecraft_version().unwrap_or_else(|_| "?".into());
        println!(
            "fix: downloading Minecraft {mc} through Loom (gradle in shim/; minutes the first time)"
        );
        report(
            "gradle",
            run_attached(gradle.args([":fabric:help", "--console=plain"])),
        );
    }
    if repo.client_jar().is_ok_and(|j| j.is_file()) {
        match crate::glsl::vanilla_root(repo) {
            Ok(dir) => println!("fix: vanilla shaders at {}", dir.display()),
            Err(e) => println!("fix: extracting vanilla shaders failed: {e:#}"),
        }
    }

    if std::env::var_os("FERRIDIAN_SLANGC").is_none() {
        fix_slang(repo);
    }

    if !repo.layer_lib().is_file()
        || newest_source(&repo.root.join("crates"))
            .zip(mtime(&repo.layer_lib()))
            .is_some_and(|(s, l)| s > l)
    {
        println!("fix: building the Vulkan layer");
        report("building the layer", crate::dev::build_layer(repo));
    }

    let lfs = Command::new("git")
        .args(["lfs", "version"])
        .output()
        .is_ok_and(|o| o.status.success());
    let pointers = fs::read_dir(repo.root.join("goldens"))
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| is_lfs_pointer(&e.path()));
    if lfs && pointers {
        println!("fix: fetching the goldens (git lfs pull)");
        report(
            "git lfs pull",
            run_attached(
                Command::new("git")
                    .arg("-C")
                    .arg(&repo.root)
                    .args(["lfs", "pull"]),
            ),
        );
    }

    let save = repo.dev_save();
    if !save.is_dir()
        && let Some(from) = main_checkout(repo)
            .map(|m| m.join("shim/fabric/run/saves/New World"))
            .filter(|p| p.is_dir())
    {
        println!("fix: copying the dev save from {}", from.display());
        fs::create_dir_all(save.parent().expect("has a parent"))?;
        report(
            "copying the dev save",
            run_attached(Command::new("cp").arg("-r").arg(&from).arg(&save)),
        );
    }
    println!();
    Ok(())
}

/// Run `command` with the terminal attached; an error if it fails.
fn run_attached(command: &mut Command) -> anyhow::Result<()> {
    let program = command.get_program().to_string_lossy().into_owned();
    let status = command
        .stdin(Stdio::null())
        .status()
        .map_err(|e| anyhow::anyhow!("running {program}: {e}"))?;
    anyhow::ensure!(status.success(), "{program} exited with {status}");
    Ok(())
}

/// Install the pinned slangc unless the one `check` would use already is
/// it: the official release archive first, the harness image's copy if the
/// download fails. Failure isn't fatal; the report says what's missing.
fn fix_slang(repo: &Repo) {
    let Some(version) = repo.slang_version() else {
        return;
    };
    let current = crate::post::find_slangc(None, Some(repo))
        .and_then(|s| version_of(&s, &["-v"]))
        .unwrap_or_default();
    if current.contains(&version) {
        return;
    }
    let Some(dest) = crate::post::installed_slang_dir(Some(repo)) else {
        return;
    };
    println!("fix: installing slangc {version} -> {}", dest.display());
    let err = match crate::slang::download(repo, &version, &dest) {
        Ok(_) => return,
        Err(e) => e,
    };
    println!("     download failed: {err:#}");
    if docker_image("ferridian-mesa:harness") {
        println!("     falling back to the ferridian-mesa:harness image");
        if let Err(e) = install_slang(&dest) {
            println!("     that failed too: {e:#}");
        }
    }
}

/// Copy `/opt/slang` out of the harness image (the same build CI uses).
fn install_slang(dest: &Path) -> anyhow::Result<()> {
    let name = format!("ferridian-slang-{}", std::process::id());
    let created = Command::new("docker")
        .args(["create", "--name", &name, "ferridian-mesa:harness", "true"])
        .stdout(Stdio::null())
        .status()?;
    anyhow::ensure!(created.success(), "docker create failed");
    fs::create_dir_all(dest)?;
    let copied = Command::new("docker")
        .args([
            "cp",
            &format!("{name}:/opt/slang/."),
            &dest.display().to_string(),
        ])
        .status();
    let _ = Command::new("docker")
        .args(["rm", &name])
        .stdout(Stdio::null())
        .status();
    anyhow::ensure!(copied?.success(), "docker cp failed");
    let slangc = dest.join("bin/slangc");
    anyhow::ensure!(slangc.is_file(), "the image has no /opt/slang/bin/slangc");
    println!("     {}", version_of(&slangc, &["-v"]).unwrap_or_default());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_versions() {
        assert_eq!(
            java_major("openjdk version \"25.0.1\" 2025-10-21"),
            Some(25)
        );
        assert_eq!(java_major("openjdk version \"1.8.0_402\""), Some(1));
        assert_eq!(java_major("java 21.0.2 2024-01-16 LTS"), Some(21));
    }
}
