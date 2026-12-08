//! The post-chain half: finding slangc, compiling every pass with its
//! diagnostics turned into ours, the load-time wiring check the engine
//! would otherwise only run inside the game, and publishing a build to a
//! running Vulkan layer.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Context;
use ferridian_pack_compiler::{
    CompileError, PackArtifact, SlangCompiler, compile_manifest, read_generation, write_artifact,
    write_generation,
};
use ferridian_pack_format::PackManifest;

use crate::debug;
use crate::diag::{Diagnostic, Severity, Stage, column_of};
use crate::project::{Pack, Repo, user_cache, which};

/// Locate slangc: `--slangc`, `$FERRIDIAN_SLANGC`, the pinned copy
/// `ferridian doctor --fix` installs, then `PATH`.
pub fn find_slangc(explicit: Option<&Path>, repo: Option<&Repo>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path.to_owned());
    }
    if let Some(path) = std::env::var_os("FERRIDIAN_SLANGC") {
        return Some(PathBuf::from(path));
    }
    installed_slangc(repo)
        .filter(|path| path.is_file())
        .or_else(|| which(&crate::slang::slangc_file()))
}

/// Where `doctor --fix` puts the pinned slangc.
pub fn installed_slangc(repo: Option<&Repo>) -> Option<PathBuf> {
    Some(
        installed_slang_dir(repo)?
            .join("bin")
            .join(crate::slang::slangc_file()),
    )
}

/// The directory `doctor --fix` unpacks the pinned Slang release into.
pub fn installed_slang_dir(repo: Option<&Repo>) -> Option<PathBuf> {
    let version = repo
        .and_then(Repo::slang_version)
        .unwrap_or_else(|| "current".to_owned());
    Some(user_cache().ok()?.join(format!("slang-{version}")))
}

pub fn compiler(pack: &Pack, slangc: PathBuf) -> SlangCompiler {
    SlangCompiler::new(slangc)
        .with_machine_readable_diagnostics()
        .with_cache(pack.cache_dir().join("spirv"))
}

/// Parse slangc's machine-readable diagnostics
/// (`code \t severity \t file \t line \t col \t end-line \t end-col \t message`).
/// A `span` row right after an `error` row carries the specific message
/// ("undefined identifier 'x'.") for the same place.
pub fn parse_slang(stderr: &str, cwd: &Path) -> Vec<Diagnostic> {
    let mut out: Vec<Diagnostic> = Vec::new();
    for line in stderr.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 8 {
            continue;
        }
        let [code, kind, file, l, c, el, ec] = [
            fields[0], fields[1], fields[2], fields[3], fields[4], fields[5], fields[6],
        ];
        let message = fields[7..].join("\t");
        let (Ok(line_no), Ok(col)) = (l.parse::<u32>(), c.parse::<u32>()) else {
            continue;
        };
        let end_line = el.parse::<u32>().unwrap_or(line_no);
        let end_col = ec.parse::<u32>().unwrap_or(col + 1);
        let path = if Path::new(file).is_absolute() {
            PathBuf::from(file)
        } else {
            cwd.join(file)
        };
        let path = fs::canonicalize(&path).unwrap_or(path);
        match kind {
            "span" => {
                if let Some(last) = out.last_mut()
                    && last.file == path
                    && last.line == line_no
                    && last.col == col
                {
                    last.message = message.trim_end_matches('.').to_owned();
                }
            }
            "note" => {
                if let Some(last) = out.last_mut() {
                    last.notes
                        .push(format!("{}:{line_no}:{col}: {message}", file));
                }
            }
            "error" | "warning" | "fatal" | "internal" => {
                let severity = if kind == "warning" {
                    Severity::Warning
                } else {
                    Severity::Error
                };
                out.push(Diagnostic {
                    severity,
                    code: Some(code.to_owned()),
                    len: if end_line == line_no && end_col > col {
                        end_col - col
                    } else {
                        1
                    },
                    ..Diagnostic::error(Stage::Post, path, line_no, col, message)
                });
            }
            _ => {}
        }
    }
    out.into_iter().map(Diagnostic::with_source).collect()
}

/// What a post-chain check found.
#[derive(Debug, Default)]
pub struct PostReport {
    pub passes: usize,
    pub diagnostics: Vec<Diagnostic>,
    pub artifact: Option<PackArtifact>,
}

/// Load the manifest, reporting a TOML or validation error at its line.
#[allow(clippy::result_large_err)] // one per check; the diagnostic is the point
pub fn load_manifest(pack: &Pack) -> Result<PackManifest, Diagnostic> {
    let path = pack.root.join("pack.toml");
    let text = fs::read_to_string(&path)
        .map_err(|e| Diagnostic::error(Stage::Manifest, &path, 0, 1, format!("can't read: {e}")))?;
    let manifest = PackManifest::from_toml_str(&text)
        .map_err(|error| manifest_diagnostic(&path, &text, &error.to_string()))?;
    // Files the manifest names must exist.
    for pass in &manifest.passes {
        if !pack.root.join(&pass.shader).is_file() {
            let (line, col, len) = locate(&text, Some(&pass.name), &format!("\"{}\"", pass.shader));
            return Err(Diagnostic {
                len,
                ..Diagnostic::error(
                    Stage::Manifest,
                    &path,
                    line,
                    col,
                    format!("pass {}: shader {} does not exist", pass.name, pass.shader),
                )
            }
            .with_source());
        }
    }
    for texture in &manifest.textures {
        if !pack.root.join(&texture.file).is_file() {
            let (line, col, len) = locate(&text, None, &format!("\"{}\"", texture.file));
            return Err(Diagnostic {
                len,
                ..Diagnostic::error(
                    Stage::Manifest,
                    &path,
                    line,
                    col,
                    format!(
                        "texture {}: file {} does not exist",
                        texture.name, texture.file
                    ),
                )
            }
            .with_source());
        }
    }
    Ok(manifest)
}

/// A manifest or wiring error, placed on the `pack.toml` line it is about.
pub fn manifest_diagnostic(path: &Path, text: &str, message: &str) -> Diagnostic {
    // The toml crate says where: "TOML parse error at line 5, column 3".
    if let Some(at) = message.find("at line ") {
        let rest = &message[at + 8..];
        let line: u32 = rest
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .parse()
            .unwrap_or(0);
        let col: u32 = rest
            .find("column ")
            .map(|c| {
                rest[c + 7..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
            })
            .and_then(|c| c.parse().ok())
            .unwrap_or(1);
        let summary = message
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty() && !l.trim_start().starts_with('|') && !l.contains("^"))
            .unwrap_or(message)
            .trim()
            .to_owned();
        return Diagnostic::error(Stage::Manifest, path, line, col, summary).with_source();
    }
    let pass = message
        .strip_prefix("pass ")
        .and_then(|rest| rest.split([' ', ':']).next())
        .map(str::to_owned);
    let quoted = message.split('"').nth(1).map(|q| format!("\"{q}\""));
    let (line, col, len) = match &quoted {
        Some(q) => locate(text, pass.as_deref(), q),
        None => locate(
            text,
            pass.as_deref(),
            &format!("\"{}\"", pass.as_deref().unwrap_or("")),
        ),
    };
    Diagnostic {
        len,
        ..Diagnostic::error(Stage::Manifest, path, line, col, message)
    }
    .with_source()
}

/// The best line for `needle` in `pack.toml`: inside the `[[pass]]` block
/// named `pass` when there is one, else anywhere. (line, col, len).
fn locate(text: &str, pass: Option<&str>, needle: &str) -> (u32, u32, u32) {
    let lines: Vec<&str> = text.lines().collect();
    let mut block = 0..lines.len();
    if let Some(pass) = pass {
        let name_line = format!("\"{pass}\"");
        if let Some(start) = lines
            .iter()
            .position(|l| l.trim_start().starts_with("name") && l.contains(&name_line))
        {
            let end = lines[start + 1..]
                .iter()
                .position(|l| l.trim_start().starts_with("[["))
                .map_or(lines.len(), |e| start + 1 + e);
            block = start..end;
            if needle == name_line {
                let col = column_of(lines[start], pass).unwrap_or(1);
                return (start as u32 + 1, col, pass.len() as u32);
            }
        }
    }
    for range in [block.clone(), 0..lines.len()] {
        for index in range {
            if let Some(col) = column_of(lines[index], needle) {
                return (index as u32 + 1, col, needle.chars().count() as u32);
            }
        }
    }
    (block.start as u32 + 1, 1, 1)
}

/// Discovery-compile every pass in parallel and report every failure (not
/// just the first), then, if they all compile, build the artifact and run
/// the engine's own load-time wiring plan over it.
pub fn check(pack: &Pack, manifest: &PackManifest, compiler: &SlangCompiler) -> PostReport {
    let mut report = PostReport {
        passes: manifest.passes.len(),
        ..PostReport::default()
    };
    let next = AtomicUsize::new(0);
    let found: Mutex<Vec<(usize, Vec<Diagnostic>)>> = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(manifest.passes.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(pass) = manifest.passes.get(index) else {
                        break;
                    };
                    let source = pack.root.join(&pass.shader);
                    let diagnostics = match compiler.compile_to_spirv(&source, &pass.name) {
                        Ok(_) => Vec::new(),
                        Err(error) => error_diagnostics(pack, &error),
                    };
                    found.lock().expect("found lock").push((index, diagnostics));
                }
            });
        }
    });
    let mut found = found.into_inner().expect("found lock");
    found.sort_by_key(|(index, _)| *index);
    for (index, diagnostics) in found {
        let pass = &manifest.passes[index].name;
        for mut diagnostic in diagnostics {
            diagnostic.notes.push(format!("in pass {pass}"));
            report.diagnostics.push(diagnostic);
        }
    }
    if report
        .diagnostics
        .iter()
        .any(|d| d.severity == Severity::Error)
    {
        return report;
    }
    match build_artifact(pack, manifest.clone(), compiler) {
        Ok(artifact) => {
            if let Err(diagnostic) = wiring(pack, &artifact) {
                report.diagnostics.push(*diagnostic);
            }
            report.artifact = Some(artifact);
        }
        Err(error) => report.diagnostics.extend(error_diagnostics(pack, &error)),
    }
    report
}

/// Every diagnostic a compile error carries, falling back to one plain
/// message when slangc's output wasn't machine-readable.
pub fn error_diagnostics(pack: &Pack, error: &CompileError) -> Vec<Diagnostic> {
    match error {
        CompileError::Slangc { pass, stderr } => {
            let parsed = parse_slang(stderr, &pack.root);
            if parsed.is_empty() {
                vec![Diagnostic::error(
                    Stage::Post,
                    pack.root.join("pack.toml"),
                    0,
                    1,
                    format!("slangc failed for pass {pass}: {}", stderr.trim()),
                )]
            } else {
                parsed
            }
        }
        CompileError::Manifest(error) => {
            let path = pack.root.join("pack.toml");
            let text = fs::read_to_string(&path).unwrap_or_default();
            vec![manifest_diagnostic(&path, &text, &error.to_string())]
        }
        CompileError::StageEntryPoints { pass, stage, count } => {
            vec![shader_diagnostic(
                pack,
                pass,
                None,
                format!(
                    "pass {pass}: expected exactly one {} entry point, found {count}",
                    stage.to_lowercase()
                ),
            )]
        }
        other => vec![Diagnostic::error(
            Stage::Post,
            pack.root.join("pack.toml"),
            0,
            1,
            other.to_string(),
        )],
    }
}

/// A diagnostic in a pass's shader, on the line naming `token` if any.
fn shader_diagnostic(pack: &Pack, pass: &str, token: Option<&str>, message: String) -> Diagnostic {
    let manifest_path = pack.root.join("pack.toml");
    let text = fs::read_to_string(&manifest_path).unwrap_or_default();
    let shader = PackManifest::from_toml_str(&text)
        .ok()
        .and_then(|m| m.passes.into_iter().find(|p| p.name == pass))
        .map(|p| pack.root.join(p.shader));
    let Some(shader) = shader else {
        return manifest_diagnostic(&manifest_path, &text, &message);
    };
    let source = fs::read_to_string(&shader).unwrap_or_default();
    let (line, col, len) = token
        .and_then(|token| {
            source.lines().enumerate().find_map(|(i, l)| {
                column_of(l, token).map(|c| (i as u32 + 1, c, token.chars().count() as u32))
            })
        })
        .unwrap_or((1, 1, 1));
    Diagnostic {
        len,
        ..Diagnostic::error(Stage::Post, shader, line, col, message)
    }
    .with_source()
}

/// Compile a manifest (with the debug view spliced in, when one is set).
pub fn build_artifact(
    pack: &Pack,
    manifest: PackManifest,
    compiler: &SlangCompiler,
) -> Result<PackArtifact, CompileError> {
    let manifest = match debug::PostSelection::load(pack) {
        Some(selection) => match debug::splice(pack, manifest.clone(), &selection) {
            Ok(spliced) => spliced,
            Err(error) => {
                eprintln!("warning: debug view ignored: {error:#}");
                manifest
            }
        },
        None => manifest,
    };
    compile_manifest(&pack.root, manifest, compiler)
}

/// Run the engine's load-time plan (bind-by-name, outputs, push constants)
/// against a compiled artifact, exactly as the layer will in the game.
pub fn wiring(pack: &Pack, artifact: &PackArtifact) -> Result<(), Box<Diagnostic>> {
    let scratch = pack.state_dir().join("check-artifact");
    let fail = |message: String| {
        Box::new(Diagnostic::error(
            Stage::Manifest,
            pack.root.join("pack.toml"),
            0,
            1,
            message,
        ))
    };
    write_artifact(artifact, &scratch)
        .map_err(|e| fail(format!("writing a scratch artifact: {e}")))?;
    let loaded = ferridian_engine::pack::load_pack(&scratch, 0)
        .map_err(|e| fail(format!("the engine would reject this artifact: {e}")))?;
    match ferridian_engine::exec::plan_execution(&loaded) {
        Ok(_) => Ok(()),
        Err(error) => Err(Box::new(wire_diagnostic(pack, &error))),
    }
}

fn wire_diagnostic(pack: &Pack, error: &ferridian_engine::exec::WireError) -> Diagnostic {
    use ferridian_engine::exec::WireError as W;
    let message = format!("{error} (the layer would refuse to load this pack)");
    match error {
        W::UnboundInput { pass, resource } => {
            let path = pack.root.join("pack.toml");
            let text = fs::read_to_string(&path).unwrap_or_default();
            let (line, col, len) = locate(&text, Some(pass), &format!("\"{resource}\""));
            Diagnostic {
                len,
                ..Diagnostic::error(Stage::Manifest, &path, line, col, message)
            }
            .with_source()
            .note(format!(
                "bind it as `[[vk::binding(n, 0)]] Sampler2D {resource};` and read it: slangc strips bindings the shader never uses"
            ))
        }
        W::UnknownBindingResource { pass, name } => shader_diagnostic(pack, pass, Some(name), message)
            .note("bindings wire by name: rename it to one of the pass's declared inputs, or add it to `inputs` in pack.toml"),
        W::UnknownConstant { pass, name }
        | W::UnsupportedConstantType { pass, name }
        | W::DuplicatePushConstantMember { pass, name } => {
            shader_diagnostic(pack, pass, Some(name), message)
        }
        W::ConstantTypeMismatch { pass, name, .. } => shader_diagnostic(pack, pass, Some(name), message),
        _ => {
            let path = pack.root.join("pack.toml");
            let text = fs::read_to_string(&path).unwrap_or_default();
            manifest_diagnostic(&path, &text, &message)
        }
    }
}

/// Write the artifact to the pack's build directory and bump its
/// generation, so a running layer swaps it in on its next frame.
pub fn publish(
    pack: &Pack,
    artifact: &PackArtifact,
    out: Option<&Path>,
) -> anyhow::Result<(PathBuf, u64)> {
    let out = out.map(Path::to_owned).unwrap_or_else(|| pack.build_dir());
    write_artifact(artifact, &out).with_context(|| format!("writing {}", out.display()))?;
    // Modules of passes that are gone (a removed pass, `debug off`) would
    // otherwise linger next to the new manifest.
    let mut keep: Vec<String> = artifact
        .modules
        .iter()
        .flat_map(|m| {
            ["vertex", "fragment", "compute"].map(|stage| format!("{}.{stage}.spv", m.pass))
        })
        .collect();
    keep.extend(
        artifact
            .textures
            .iter()
            .map(|(name, _)| format!("{name}.texture")),
    );
    for entry in fs::read_dir(&out)?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if (name.ends_with(".spv") || name.ends_with(".texture")) && !keep.contains(&name) {
            let _ = fs::remove_file(entry.path());
        }
    }
    let generation = read_generation(&out).unwrap_or(0) + 1;
    write_generation(&out, generation)?;
    Ok((out, generation))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_readable_slang_diagnostics() {
        let dir = std::env::temp_dir().join(format!("ferridian-slang-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("b3.slang"),
            "#include \"common.slang\"\nfloat4 main() : SV_Target { return x + y; }\n",
        )
        .unwrap();
        let stderr = "E30015\terror\tb3.slang\t2\t36\t2\t37\tundefined identifier\n\
                      E30015\tspan\tb3.slang\t2\t36\t2\t37\tundefined identifier 'x'.\n";
        let diagnostics = parse_slang(stderr, &dir);
        assert_eq!(diagnostics.len(), 1);
        let d = &diagnostics[0];
        assert_eq!((d.line, d.col, d.len), (2, 36, 1));
        assert_eq!(d.message, "undefined identifier 'x'");
        assert_eq!(d.code.as_deref(), Some("E30015"));
        assert!(d.source_line.as_deref().unwrap().contains("return x + y"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn manifest_errors_land_on_the_pass() {
        let text = "[pack]\nname = \"p\"\nversion = \"0\"\n\n[[pass]]\nname = \"a\"\nkind = \"graphics\"\nshader = \"a.slang\"\ninputs = [\"game_color\"]\noutputs = [\"swapchain\"]\n\n[[pass]]\nname = \"b\"\nkind = \"graphics\"\nshader = \"b.slang\"\ninputs = [\"nope\"]\noutputs = [\"x\"]\n";
        let d = manifest_diagnostic(
            Path::new("/p/pack.toml"),
            text,
            "pass b input \"nope\" is not produced by an earlier pass and is not a builtin",
        );
        assert_eq!((d.line, d.col), (16, 11));
        let parse = manifest_diagnostic(
            Path::new("/p/pack.toml"),
            text,
            "manifest is not valid TOML: TOML parse error at line 3, column 11\n  |\n3 | version = \n  |           ^\ninvalid string\n",
        );
        assert_eq!((parse.line, parse.col), (3, 11));
        assert_eq!(parse.message, "invalid string");
    }
}
