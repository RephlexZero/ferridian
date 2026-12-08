//! `ferridian`: one front door for writing a shader pack.
//!
//! `new` scaffolds, `check` compiles both halves in every variant offline,
//! `build` publishes the post chain, `dev` plays with hot reload of both
//! halves and an in-game error overlay, `debug` switches debug views at
//! runtime, `capture`/`diff` take scripted screenshots and compare builds,
//! `editor` sets up VS Code, `doctor` checks the machine.

mod capture;
mod check;
mod debug;
mod dev;
mod devchan;
mod diag;
mod diff;
mod doctor;
mod editor;
mod glsl;
mod post;
mod project;
mod scaffold;
mod settings;
mod slang;
#[cfg(test)]
mod sync_tests;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use crate::diag::Printer;
use crate::project::{Pack, Repo};

#[derive(Parser)]
#[command(
    name = "ferridian",
    about = "The Ferridian shader-pack toolchain",
    long_about = "The Ferridian shader-pack toolchain.\n\nRun any command from inside a pack (or pass --pack). \
                  `ferridian new my-pack && cd my-pack && ferridian dev` is the whole loop.",
    version
)]
struct Cli {
    /// The pack to work on (default: the pack containing the working directory).
    #[arg(long, global = true)]
    pack: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum, Default, PartialEq, Eq)]
enum Format {
    /// rustc-style blocks with the offending line.
    #[default]
    Human,
    /// `file:line:col: severity: message`, one per line (editors, grep).
    Short,
    /// JSON (scripts, the in-game overlay).
    Json,
}

#[derive(Subcommand)]
enum Command {
    /// Create a new pack: geometry and post halves, comments, README, editor setup.
    New {
        /// Directory to create (its name becomes the pack's name).
        path: PathBuf,
        /// Don't write VS Code settings.
        #[arg(long)]
        no_editor: bool,
    },
    /// Compile both halves offline: every GLSL override in every variant,
    /// every Slang pass, the manifest and the engine's load-time wiring.
    Check {
        /// Only the geometry half (GLSL).
        #[arg(long, conflicts_with = "post")]
        geometry: bool,
        /// Only the post chain (Slang + manifest).
        #[arg(long)]
        post: bool,
        #[arg(long, value_enum, default_value_t)]
        format: Format,
        /// Keep watching and re-check on every save.
        #[arg(long)]
        watch: bool,
        /// Path to slangc.
        #[arg(long)]
        slangc: Option<PathBuf>,
    },
    /// Compile the post chain and publish it (a running game hot-swaps it).
    Build {
        /// Output directory (default: <pack>/build).
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        slangc: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t)]
        format: Format,
    },
    /// Build, launch the game with the pack, and hot-reload both halves on save.
    #[command(alias = "run")]
    Dev(dev::DevArgs),
    /// Switch debug views at runtime (no file edits).
    Debug {
        #[command(subcommand)]
        action: DebugAction,
    },
    /// Scripted screenshots of the pack (shots from <pack>/shots.toml).
    Capture(capture::CaptureArgs),
    /// Perceptual diff of two captures: an HTML report with heatmaps.
    Diff(diff::DiffArgs),
    /// Check the machine: JDK, gradle, slangc, glslang, Vulkan, the layer, LFS.
    Doctor {
        /// Apply the safe fixes (install the pinned slangc, extract vanilla
        /// shaders, build the layer).
        #[arg(long)]
        fix: bool,
    },
    /// Write VS Code settings, tasks, snippets, include paths and the
    /// uniform reference for the pack.
    Editor {
        /// Overwrite files that already exist.
        #[arg(long)]
        force: bool,
    },
    /// Print the generated reference of every uniform, define and material id.
    Reference {
        /// `glsl` (geometry) or `slang` (post).
        #[arg(value_enum, default_value_t = editor::RefLang::Glsl)]
        lang: editor::RefLang,
    },
    /// List the pack's settings (from settings.glsl and pack.toml constants).
    Settings {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum DebugAction {
    /// List the pack's DEBUG_VIEW values and post-chain resources.
    List,
    /// Set the geometry DEBUG_VIEW: a number or a name (`normals`, `lightmap`, `off`).
    View { view: String },
    /// Show a post-chain resource fullscreen (`ao_history`, `bloom_mip2`, `exposure`…).
    Show {
        resource: String,
        #[arg(long, value_enum, default_value_t)]
        mode: debug::ShowMode,
        /// Multiply the shown value (HDR or tiny values).
        #[arg(long, default_value_t = 1.0)]
        gain: f32,
        /// Final image on the left, the resource on the right.
        #[arg(long)]
        split: bool,
        #[arg(long)]
        slangc: Option<PathBuf>,
    },
    /// Save what the running game shows (overlay included) to a PNG.
    Screenshot {
        /// Where (default: .ferridian/captures/screenshot-<time>.png).
        out: Option<PathBuf>,
    },
    /// Clear both debug views.
    Off {
        #[arg(long)]
        slangc: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();
    match cli.command {
        Command::New { path, no_editor } => scaffold::new(&path, !no_editor),
        Command::Doctor { fix } => doctor::run(cli.pack.as_deref(), fix),
        command => {
            let pack = Pack::discover(cli.pack.as_deref())?;
            let repo = Repo::discover(Some(&pack)).ok();
            dispatch(command, &pack, repo.as_ref())
        }
    }
}

fn dispatch(command: Command, pack: &Pack, repo: Option<&Repo>) -> anyhow::Result<ExitCode> {
    match command {
        Command::Check {
            geometry,
            post,
            format,
            watch,
            slangc,
        } => {
            let halves = check::Halves {
                geometry: !post || geometry,
                post: !geometry || post,
            };
            let ctx = check::Context {
                pack,
                repo,
                slangc: slangc.as_deref(),
            };
            if watch {
                return dev::watch_check(&ctx, halves, |report| print_report(pack, report, format));
            }
            let report = check::run(&ctx, halves, None);
            print_report(pack, &report, format);
            Ok(exit(report.errors() == 0))
        }
        Command::Build {
            out,
            slangc,
            format,
        } => {
            let ctx = check::Context {
                pack,
                repo,
                slangc: slangc.as_deref(),
            };
            build(&ctx, out.as_deref(), format)
        }
        Command::Dev(args) => dev::run(pack, repo, args),
        Command::Debug { action } => debug_command(pack, repo, action),
        Command::Capture(args) => capture::run(pack, repo, args),
        Command::Diff(args) => diff::run(pack, repo, args),
        Command::Editor { force } => {
            editor::write(pack, repo, force)?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Reference { lang } => {
            print!("{}", editor::reference(lang));
            Ok(ExitCode::SUCCESS)
        }
        Command::Settings { json } => settings::run(pack, json),
        Command::New { .. } | Command::Doctor { .. } => {
            unreachable!("handled before pack discovery")
        }
    }
}

fn exit(ok: bool) -> ExitCode {
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

pub(crate) fn print_report(pack: &Pack, report: &check::Report, format: Format) {
    let base = std::env::current_dir().unwrap_or_else(|_| pack.root.clone());
    let printer = Printer::new(&base);
    let diagnostics = report.diagnostics();
    match format {
        Format::Json => {
            let value = serde_json::json!({
                "ok": report.errors() == 0,
                "summary": report.summary(),
                "diagnostics": diagnostics,
                "setup": report.setup,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&value).expect("diagnostics serialize")
            );
        }
        Format::Short => {
            for d in &diagnostics {
                println!("{}", printer.short(d));
            }
            for s in &report.setup {
                println!("ferridian: error: {s}");
            }
            println!("{}", report.summary());
        }
        Format::Human => {
            for d in &diagnostics {
                eprintln!("{}", printer.human(d));
            }
            for s in &report.setup {
                eprintln!("error: {s}");
            }
            let errors = report.errors();
            if errors == 0 {
                println!("ok: {}", report.summary());
            } else {
                eprintln!("{errors} error(s): {}", report.summary());
            }
        }
    }
}

fn build(
    ctx: &check::Context<'_>,
    out: Option<&std::path::Path>,
    format: Format,
) -> anyhow::Result<ExitCode> {
    let report = check::run(
        ctx,
        check::Halves {
            geometry: false,
            post: true,
        },
        None,
    );
    let artifact = report.post.as_ref().and_then(|p| p.artifact.as_ref());
    if report.errors() > 0 || artifact.is_none() {
        print_report(ctx.pack, &report, format);
        if report.post.is_none() && report.setup.is_empty() {
            eprintln!(
                "nothing to build: {} has no pack.toml (a geometry-only pack needs no build)",
                ctx.pack.root.display()
            );
            return Ok(ExitCode::SUCCESS);
        }
        return Ok(ExitCode::FAILURE);
    }
    let artifact = artifact.expect("checked above");
    let (dir, generation) = post::publish(ctx.pack, artifact, out)?;
    let shown = debug::PostSelection::load(ctx.pack)
        .map(|s| format!(" [debug view: {}]", s.resource))
        .unwrap_or_default();
    println!(
        "built {} ({} pass(es)) -> {} (generation {generation}, {} ms){shown}",
        artifact.manifest.pack.name,
        artifact.modules.len(),
        dir.display(),
        report.elapsed_ms
    );
    Ok(ExitCode::SUCCESS)
}

fn debug_command(
    pack: &Pack,
    repo: Option<&Repo>,
    action: DebugAction,
) -> anyhow::Result<ExitCode> {
    let channel = devchan::DevChannel::open(&pack.dev_dir())?;
    let views = pack
        .settings_glsl()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|text| debug::geometry_views(&text))
        .unwrap_or_default();
    match action {
        DebugAction::List => {
            println!("geometry DEBUG_VIEW (ferridian debug view <name|n>, or F7 in game):");
            if views.is_empty() {
                println!("  (none: settings.glsl has no commented `#define DEBUG_VIEW` list)");
            }
            let current = channel.defines().get("DEBUG_VIEW").cloned();
            for view in &views {
                let mark = if current.as_deref() == Some(&view.value.to_string()) {
                    "*"
                } else {
                    " "
                };
                println!(" {mark}{:>3}  {:<20} {}", view.value, view.name, view.label);
            }
            if pack.manifest().is_some() {
                let manifest =
                    post::load_manifest(pack).map_err(|d| anyhow::anyhow!("{}", d.message))?;
                let selected = debug::PostSelection::load(pack).map(|s| s.resource);
                println!("\npost-chain resources (ferridian debug show <name>):");
                for (name, format) in debug::resources(&manifest) {
                    let mark = if selected.as_deref() == Some(name.as_str()) {
                        "*"
                    } else {
                        " "
                    };
                    let format = format
                        .map(|f| format!("{f:?}"))
                        .unwrap_or_else(|| "game/texture".to_owned());
                    println!(" {mark} {name:<28} {format}");
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        DebugAction::View { view } => {
            let value = debug::resolve_view(&views, &view)?;
            channel.write_views(&views)?;
            if value == 0 {
                channel.set_define("DEBUG_VIEW", None)?;
            } else {
                channel.set_define("DEBUG_VIEW", Some(&value.to_string()))?;
            }
            let seq = channel.request_reload()?;
            let label = views
                .iter()
                .find(|v| v.value == value)
                .map(|v| v.label.clone())
                .unwrap_or_default();
            println!(
                "DEBUG_VIEW = {value} {label} (reload request {seq}; a running game applies it within a second)"
            );
            settings::warn_if_unguarded(pack, "DEBUG_VIEW");
            Ok(ExitCode::SUCCESS)
        }
        DebugAction::Show {
            resource,
            mode,
            gain,
            split,
            slangc,
        } => {
            let manifest =
                post::load_manifest(pack).map_err(|d| anyhow::anyhow!("{}", d.message))?;
            let selection = debug::PostSelection {
                resource,
                mode,
                gain,
                split,
            };
            // Validate before saving: a typo should fail here, not in the build.
            debug::splice(pack, manifest, &selection)?;
            selection.save(pack)?;
            println!(
                "post chain now shows {}{}",
                selection.resource,
                if split { " (split)" } else { "" }
            );
            republish(pack, repo, slangc.as_deref(), &channel)
        }
        DebugAction::Screenshot { out } => {
            let target = match out {
                Some(path) => std::path::absolute(path)?,
                None => capture::captures_dir(pack)
                    .join(format!("screenshot-{}.png", capture::timestamp())),
            };
            let written = channel.screenshot(&target, std::time::Duration::from_secs(15))?;
            println!("{}", written.display());
            Ok(ExitCode::SUCCESS)
        }
        DebugAction::Off { slangc } => {
            channel.set_define("DEBUG_VIEW", None)?;
            channel.request_reload()?;
            let had_post = debug::PostSelection::clear(pack)?;
            println!("debug views off");
            if had_post {
                republish(pack, repo, slangc.as_deref(), &channel)
            } else {
                Ok(ExitCode::SUCCESS)
            }
        }
    }
}

/// After a debug selection change: a live `ferridian dev` picks it up by
/// itself; otherwise rebuild and publish here.
fn republish(
    pack: &Pack,
    repo: Option<&Repo>,
    slangc: Option<&std::path::Path>,
    channel: &devchan::DevChannel,
) -> anyhow::Result<ExitCode> {
    if channel.session_live() {
        println!("(the running `ferridian dev` session rebuilds and the layer swaps it in)");
        return Ok(ExitCode::SUCCESS);
    }
    let ctx = check::Context { pack, repo, slangc };
    build(&ctx, None, Format::Human)
}
