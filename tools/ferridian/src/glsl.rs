//! The geometry half's offline compiler check: every core-shader override,
//! in every define set the game compiles it with, through glslangValidator,
//! in parallel. Includes resolve the way the game resolves them (the pack
//! first, then vanilla's shaders out of the cached client jar), and every
//! error is reported against the original file, line and (where the
//! compiler quoted a token) column.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, bail};
use serde::Deserialize;

use crate::diag::{Diagnostic, Stage, column_of};
use crate::project::{Repo, which};

/// The define matrix (`tools/shader-variants.toml`).
#[derive(Debug, Clone, Default)]
pub struct Variants {
    by_shader: BTreeMap<String, Vec<Vec<String>>>,
}

#[derive(Deserialize)]
struct VariantsFile {
    #[serde(default)]
    sets: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    variants: BTreeMap<String, Vec<Vec<String>>>,
}

/// The copy compiled in, for a pack checked away from a checkout.
const EMBEDDED_VARIANTS: &str = include_str!("../../shader-variants.toml");

impl Variants {
    pub fn load(repo: Option<&Repo>) -> anyhow::Result<Variants> {
        let text = match repo.map(Repo::variants_file) {
            Some(path) if path.is_file() => {
                fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?
            }
            _ => EMBEDDED_VARIANTS.to_owned(),
        };
        Variants::parse(&text)
    }

    pub fn parse(text: &str) -> anyhow::Result<Variants> {
        let file: VariantsFile = toml::from_str(text).context("parsing shader-variants.toml")?;
        let mut by_shader = BTreeMap::new();
        for (shader, sets) in file.variants {
            let mut expanded = Vec::new();
            for set in sets {
                let mut defines = Vec::new();
                for item in set {
                    if let Some(name) = item.strip_prefix('@') {
                        let splice = file.sets.get(name).with_context(|| {
                            format!("shader-variants.toml: unknown set @{name}")
                        })?;
                        defines.extend(splice.iter().cloned());
                    } else {
                        defines.push(item);
                    }
                }
                expanded.push(defines);
            }
            by_shader.insert(shader, expanded);
        }
        Ok(Variants { by_shader })
    }

    /// Every define set to check `stem` in (`[[]]`, bare, when unlisted),
    /// each once without and once with the shim's `FERRIDIAN`. A set holding
    /// a `FERRIDIAN_*` define only ever comes from the shim, so it is checked
    /// with `FERRIDIAN` alone.
    pub fn for_shader(&self, stem: &str) -> Vec<Vec<String>> {
        let base = self
            .by_shader
            .get(stem)
            .cloned()
            .unwrap_or_else(|| vec![Vec::new()]);
        let mut out = Vec::with_capacity(base.len() * 2);
        for set in base {
            if !set.iter().any(|d| d.starts_with("FERRIDIAN_")) {
                out.push(set.clone());
            }
            let mut with = vec!["FERRIDIAN".to_owned()];
            with.extend(set);
            out.push(with);
        }
        out
    }
}

/// Vanilla's shaders, extracted once from the Loom-cached client jar.
pub fn vanilla_root(repo: &Repo) -> anyhow::Result<PathBuf> {
    let version = repo.minecraft_version()?;
    let cache = repo.target_dir().join("vanilla-shaders").join(&version);
    if cache.join("assets/minecraft/shaders").is_dir() {
        return Ok(cache);
    }
    let jar = repo.client_jar()?;
    if !jar.is_file() {
        bail!(
            "vanilla shaders aren't extracted yet and there is no cached client jar at {}; \
             `ferridian doctor --fix` has gradle download the game and extracts them",
            jar.display()
        );
    }
    let file = fs::File::open(&jar).with_context(|| format!("opening {}", jar.display()))?;
    let mut archive =
        zip::ZipArchive::new(file).with_context(|| format!("reading {}", jar.display()))?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index)?;
        let name = entry.name()?.into_owned();
        if !name.starts_with("assets/minecraft/shaders/")
            || name.ends_with('/')
            || name.contains("..")
        {
            continue;
        }
        let out = cache.join(&name);
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        fs::write(&out, bytes)?;
    }
    Ok(cache)
}

/// One core shader in one define set.
#[derive(Debug, Clone)]
struct Job {
    source: PathBuf,
    stage: &'static str,
    defines: Vec<String>,
}

/// What a geometry check found.
#[derive(Debug, Default)]
pub struct GeometryReport {
    pub variants_checked: usize,
    pub variants_failed: usize,
    pub shaders: usize,
    pub diagnostics: Vec<Diagnostic>,
}

/// Check every override under `resourcepack/assets/minecraft/shaders/core`
/// (or only those whose include graph reaches one of `only`).
pub fn check(
    resourcepack: &Path,
    vanilla: &Path,
    variants: &Variants,
    only: Option<&[PathBuf]>,
) -> anyhow::Result<GeometryReport> {
    let glslang = which("glslangValidator").context(
        "glslangValidator not found: install glslang (the geometry half is checked with it)",
    )?;
    let roots = vec![resourcepack.to_owned(), vanilla.to_owned()];
    // Core-shader overrides, keyed by stem in shader-variants.toml; Sodium's
    // terrain shaders, keyed by their id (`sodium:blocks/<name>`).
    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    for (dir, prefix) in [
        ("assets/minecraft/shaders/core", ""),
        ("assets/sodium/shaders/blocks", "sodium:blocks/"),
    ] {
        let Ok(entries) = fs::read_dir(resourcepack.join(dir)) else {
            continue;
        };
        let mut found: Vec<(PathBuf, String)> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "vsh" || e == "fsh"))
            .map(|p| {
                let key = format!(
                    "{prefix}{}",
                    p.file_stem().unwrap_or_default().to_string_lossy()
                );
                (p, key)
            })
            .collect();
        found.sort();
        sources.extend(found);
    }
    if let Some(only) = only {
        sources.retain(|(source, _)| {
            let reached = include_closure(source, &roots);
            only.iter().any(|changed| reached.contains(changed))
        });
    }
    let mut jobs = Vec::new();
    for (source, stem) in &sources {
        let stage = if source.extension().is_some_and(|e| e == "vsh") {
            "vert"
        } else {
            "frag"
        };
        for defines in variants.for_shader(stem) {
            jobs.push(Job {
                source: source.clone(),
                stage,
                defines,
            });
        }
    }

    let work = std::env::temp_dir().join(format!("ferridian-glsl-{}", std::process::id()));
    fs::create_dir_all(&work)?;
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, Vec<Diagnostic>)>> = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(jobs.len().max(1));
    std::thread::scope(|scope| {
        for worker in 0..workers {
            let (jobs, roots, glslang, work, next, results) =
                (&jobs, &roots, &glslang, &work, &next, &results);
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(index) else { break };
                    let scratch = work.join(format!("{worker}.{}", job.stage));
                    let diagnostics = compile(job, roots, glslang, &scratch);
                    results
                        .lock()
                        .expect("results lock")
                        .push((index, diagnostics));
                }
            });
        }
    });
    let _ = fs::remove_dir_all(&work);

    // Fold per-variant errors into one diagnostic per problem, noting which
    // variants hit it: "in 4 of 16 variants" is half the diagnosis.
    let mut results = results.into_inner().expect("results lock");
    results.sort_by_key(|(index, _)| *index);
    let mut report = GeometryReport {
        variants_checked: jobs.len(),
        shaders: sources.len(),
        ..GeometryReport::default()
    };
    // (file, line, col, message) -> (diagnostic, variants hitting it, shader)
    type Problems = BTreeMap<(PathBuf, u32, u32, String), (Diagnostic, BTreeSet<String>, PathBuf)>;
    let mut per_problem: Problems = BTreeMap::new();
    let totals: BTreeMap<&Path, usize> = jobs.iter().fold(BTreeMap::new(), |mut acc, job| {
        *acc.entry(job.source.as_path()).or_default() += 1;
        acc
    });
    for (index, diagnostics) in results {
        if diagnostics.is_empty() {
            continue;
        }
        report.variants_failed += 1;
        let job = &jobs[index];
        let label = if job.defines.is_empty() {
            "(no defines)".to_owned()
        } else {
            job.defines.join(" ")
        };
        for diagnostic in diagnostics {
            let key = (
                diagnostic.file.clone(),
                diagnostic.line,
                diagnostic.col,
                diagnostic.message.clone(),
            );
            per_problem
                .entry(key)
                .or_insert_with(|| (diagnostic, BTreeSet::new(), job.source.clone()))
                .1
                .insert(format!("{} [{label}]", file_name(&job.source)));
        }
    }
    let totals_by_name: BTreeMap<String, usize> =
        totals.iter().map(|(p, n)| (file_name(p), *n)).collect();
    for (_, (mut diagnostic, hits, _)) in per_problem {
        diagnostic.notes.push(variant_note(&hits, &totals_by_name));
        report.diagnostics.push(diagnostic.with_source());
    }
    Ok(report)
}

/// Where a problem shows up, from `shader [defines]` hits: which shaders,
/// how many of each one's variants, whether only with the shim, and one
/// variant to reproduce it with.
fn variant_note(hits: &BTreeSet<String>, totals: &BTreeMap<String, usize>) -> String {
    let mut per_shader: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for hit in hits {
        let (shader, label) = hit.split_once(" [").unwrap_or((hit, "]"));
        per_shader
            .entry(shader)
            .or_default()
            .push(label.trim_end_matches(']'));
    }
    let only_ferridian = hits.iter().all(|h| h.contains("[FERRIDIAN"));
    let shim = if only_ferridian {
        " (only with the shim: FERRIDIAN)"
    } else {
        ""
    };
    let example = per_shader
        .iter()
        .flat_map(|(shader, labels)| labels.iter().map(move |l| (*shader, *l)))
        .min_by_key(|(_, l)| l.len())
        .map(|(s, l)| format!("; e.g. {s} [{l}]"))
        .unwrap_or_default();
    if per_shader.len() == 1 {
        let (shader, labels) = per_shader.iter().next().expect("one shader");
        let total = totals.get(*shader).copied().unwrap_or(labels.len());
        if labels.len() == total {
            return format!("in every variant of {shader} ({total}){shim}");
        }
        return format!(
            "in {} of {total} variants of {shader}{shim}{example}",
            labels.len()
        );
    }
    let mut parts: Vec<String> = per_shader
        .iter()
        .map(|(shader, labels)| {
            let total = totals.get(*shader).copied().unwrap_or(labels.len());
            format!("{shader} {}/{total}", labels.len())
        })
        .collect();
    if parts.len() > 6 {
        let more = parts.len() - 6;
        parts.truncate(6);
        parts.push(format!("{more} more"));
    }
    format!(
        "in {} variants of {} shaders{shim}: {}{example}",
        hits.len(),
        per_shader.len(),
        parts.join(", ")
    )
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// Resolve `<ns:path>` / `"path"` the way the game does: namespace
/// `minecraft` when none is given, under `assets/<ns>/shaders/include/`, the
/// pack first.
pub fn resolve_include(reference: &str, roots: &[PathBuf]) -> Option<PathBuf> {
    let (namespace, path) = reference
        .split_once(':')
        .unwrap_or(("minecraft", reference));
    roots
        .iter()
        .map(|root| {
            root.join("assets")
                .join(namespace)
                .join("shaders/include")
                .join(path)
        })
        .find(|candidate| candidate.is_file())
}

fn include_target(line: &str) -> Option<&str> {
    let rest = line
        .trim_start()
        .strip_prefix('#')?
        .trim_start()
        .strip_prefix("include")?;
    let rest = rest.trim_start();
    let (open, close) = match rest.chars().next()? {
        '<' => ('<', '>'),
        '"' => ('"', '"'),
        _ => return None,
    };
    let inner = rest.strip_prefix(open)?;
    inner.find(close).map(|end| &inner[..end])
}

/// Every file `source` pulls in, itself included.
pub fn include_closure(source: &Path, roots: &[PathBuf]) -> BTreeSet<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![source.to_owned()];
    while let Some(file) = stack.pop() {
        if !seen.insert(file.clone()) {
            continue;
        }
        if let Ok(text) = fs::read_to_string(&file) {
            for line in text.lines() {
                if let Some(target) = include_target(line).and_then(|t| resolve_include(t, roots)) {
                    stack.push(target);
                }
            }
        }
    }
    seen
}

/// A flattened translation unit and where each of its lines came from.
struct Expanded {
    lines: Vec<String>,
    origin: Vec<(PathBuf, u32)>,
    errors: Vec<Diagnostic>,
}

fn expand(path: &Path, roots: &[PathBuf], out: &mut Expanded, seen: &mut BTreeSet<PathBuf>) {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            out.errors.push(Diagnostic::error(
                Stage::Geometry,
                path,
                0,
                1,
                format!("can't read: {error}"),
            ));
            return;
        }
    };
    for (number, line) in text.lines().enumerate() {
        let number = number as u32 + 1;
        if let Some(target) = include_target(line) {
            match resolve_include(target, roots) {
                Some(resolved) => {
                    if seen.insert(resolved.clone()) {
                        expand(&resolved, roots, out, seen);
                    }
                }
                None => {
                    let col = column_of(line, target).unwrap_or(1);
                    let (namespace, file) = target.split_once(':').unwrap_or(("minecraft", target));
                    out.errors.push(
                        Diagnostic {
                            len: target.chars().count() as u32,
                            ..Diagnostic::error(
                                Stage::Geometry,
                                path,
                                number,
                                col,
                                format!("include <{target}> not found"),
                            )
                        }
                        .note(format!(
                            "looked for assets/{namespace}/shaders/include/{file} in the pack and in vanilla's shaders"
                        )),
                    );
                }
            }
            // Keep line numbering 1:1 for the origin table: the include line
            // itself becomes blank.
            out.lines.push(String::new());
            out.origin.push((path.to_owned(), number));
            continue;
        }
        out.lines.push(line.to_owned());
        out.origin.push((path.to_owned(), number));
    }
}

fn compile(job: &Job, roots: &[PathBuf], glslang: &Path, scratch: &Path) -> Vec<Diagnostic> {
    let mut expanded = Expanded {
        lines: Vec::new(),
        origin: Vec::new(),
        errors: Vec::new(),
    };
    let mut seen = BTreeSet::new();
    expand(&job.source, roots, &mut expanded, &mut seen);
    if !expanded.errors.is_empty() {
        return expanded.errors;
    }
    // #version (and the #extension lines right after it) stay first; the
    // defines go right after, which is where the game puts them.
    let head = expanded
        .lines
        .iter()
        .take_while(|l| l.starts_with("#version") || l.starts_with("#extension"))
        .count();
    let injected: Vec<String> = job
        .defines
        .iter()
        .map(|d| format!("#define {}", d.replacen('=', " ", 1)))
        .collect();
    let mut text: Vec<&str> = expanded.lines[..head].iter().map(String::as_str).collect();
    text.extend(injected.iter().map(String::as_str));
    text.extend(expanded.lines[head..].iter().map(String::as_str));
    let mut origin: Vec<Option<&(PathBuf, u32)>> =
        expanded.origin[..head].iter().map(Some).collect();
    origin.extend(std::iter::repeat_n(None, injected.len()));
    origin.extend(expanded.origin[head..].iter().map(Some));

    if let Err(error) = fs::write(scratch, text.join("\n") + "\n") {
        return vec![Diagnostic::error(
            Stage::Geometry,
            &job.source,
            0,
            1,
            format!("can't write scratch file {}: {error}", scratch.display()),
        )];
    }
    let output = match Command::new(glslang)
        .args(["-V", "--auto-map-bindings", "--auto-map-locations", "-o"])
        .arg(if cfg!(windows) { "NUL" } else { "/dev/null" })
        .arg(scratch)
        .output()
    {
        Ok(output) => output,
        Err(error) => {
            return vec![Diagnostic::error(
                Stage::Geometry,
                &job.source,
                0,
                1,
                format!("running glslangValidator: {error}"),
            )];
        }
    };
    if output.status.success() {
        return Vec::new();
    }
    let log = String::from_utf8_lossy(&output.stdout).into_owned()
        + &String::from_utf8_lossy(&output.stderr);
    let mut diagnostics = parse_glslang(&log, &|line| {
        origin
            .get(line.checked_sub(1)? as usize)
            .copied()
            .flatten()
            .cloned()
    });
    if diagnostics.is_empty() {
        diagnostics.push(Diagnostic::error(
            Stage::Geometry,
            &job.source,
            0,
            1,
            format!("glslangValidator failed: {}", log.trim()),
        ));
    }
    for diagnostic in &mut diagnostics {
        if diagnostic.file.as_os_str().is_empty() {
            diagnostic.file = job.source.clone();
        }
    }
    diagnostics
}

/// Parse glslangValidator's `ERROR: <file>:<line>: <message>` lines, mapping
/// each line through `origin` (scratch line -> original file and line).
pub fn parse_glslang(log: &str, origin: &dyn Fn(u32) -> Option<(PathBuf, u32)>) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for raw in log.lines() {
        let Some(rest) = raw.strip_prefix("ERROR: ") else {
            continue;
        };
        if rest.contains("compilation errors") || rest.starts_with("Linking") {
            continue;
        }
        // `<file>:<line>: <message>`; the file part may itself be empty or
        // `0` (glslang's string number).
        let Some((location, message)) = split_location(rest) else {
            out.push(Diagnostic::error(
                Stage::Geometry,
                PathBuf::new(),
                0,
                1,
                rest.trim(),
            ));
            continue;
        };
        if message.trim() == "'' : compilation terminated" {
            continue;
        }
        let (file, line) = origin(location).unwrap_or_default();
        let message = message.trim().to_owned();
        // glslang quotes the offending token first: `'foo' : undeclared identifier`.
        let token = message
            .strip_prefix('\'')
            .and_then(|m| m.split_once('\''))
            .map(|(token, _)| token.to_owned())
            .filter(|token| !token.is_empty());
        let source_line = fs::read_to_string(&file).ok().and_then(|text| {
            text.lines()
                .nth(line.saturating_sub(1) as usize)
                .map(str::to_owned)
        });
        let col = match (&token, &source_line) {
            (Some(token), Some(text)) => column_of(text, token),
            _ => None,
        };
        let first_non_space = source_line
            .as_ref()
            .and_then(|text| text.chars().position(|c| !c.is_whitespace()))
            .map(|p| p as u32 + 1);
        out.push(Diagnostic {
            len: if col.is_some() {
                token
                    .as_ref()
                    .map(|t| t.chars().count() as u32)
                    .unwrap_or(1)
            } else {
                1
            },
            source_line,
            ..Diagnostic::error(
                Stage::Geometry,
                file,
                line,
                col.or(first_non_space).unwrap_or(1),
                message,
            )
        });
    }
    drop_cascades(out)
}

/// glslang keeps going after the first error and reports its consequences
/// too: an undeclared identifier also fails the call it's an argument to,
/// and an aborted parse "misses" every `#endif` after it. Keep the cause.
fn drop_cascades(mut diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    if diagnostics.len() < 2 {
        return diagnostics;
    }
    let undeclared: Vec<(PathBuf, u32)> = diagnostics
        .iter()
        .filter(|d| d.message.ends_with("undeclared identifier"))
        .map(|d| (d.file.clone(), d.line))
        .collect();
    diagnostics.retain(|d| {
        let follow_on = d.message.contains("missing #endif")
            || d.message.contains("compilation terminated")
            || (d.message.contains("no matching overloaded function")
                || d.message.contains("cannot convert from")
                || d.message.contains("wrong operand types"))
                && undeclared.contains(&(d.file.clone(), d.line));
        !follow_on
    });
    diagnostics
}

fn split_location(rest: &str) -> Option<(u32, &str)> {
    // Walk `:`-separated fields; the first all-digit one after the file is
    // the line, everything after the following `: ` the message.
    let mut search = 0;
    while let Some(colon) = rest[search..].find(':') {
        let start = search + colon + 1;
        let tail = &rest[start..];
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && tail[digits.len()..].starts_with(':') {
            let line = digits.parse().ok()?;
            let message = &tail[digits.len() + 1..];
            return Some((line, message));
        }
        search = start;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_splice_sets_and_add_ferridian() {
        let variants = Variants::parse(
            "[sets]\nOIT = [\"OIT\", \"OIT_RANK=2\"]\n[variants]\nterrain = [[], [\"@OIT\", \"ALPHA_CUTOUT=0.1\"]]\n",
        )
        .unwrap();
        let sets = variants.for_shader("terrain");
        assert_eq!(sets.len(), 4);
        assert_eq!(sets[2], vec!["OIT", "OIT_RANK=2", "ALPHA_CUTOUT=0.1"]);
        assert_eq!(
            sets[3],
            vec!["FERRIDIAN", "OIT", "OIT_RANK=2", "ALPHA_CUTOUT=0.1"]
        );
        assert_eq!(
            variants.for_shader("sky"),
            vec![Vec::<String>::new(), vec!["FERRIDIAN".to_owned()]]
        );
    }

    #[test]
    fn embedded_variants_parse() {
        let variants = Variants::parse(EMBEDDED_VARIANTS).unwrap();
        // 8 sets checked bare and with FERRIDIAN, plus 12 shim-only sets
        // (5 labPBR, 7 scene).
        assert_eq!(variants.for_shader("terrain").len(), 28);
    }

    #[test]
    fn shim_only_variants_skip_the_bare_pass() {
        let variants = Variants::parse(
            r#"[variants]
terrain = [["FERRIDIAN_SCENE", "ALPHA_CUTOUT=0.1"]]"#,
        )
        .unwrap();
        assert_eq!(
            variants.for_shader("terrain"),
            vec![vec!["FERRIDIAN", "FERRIDIAN_SCENE", "ALPHA_CUTOUT=0.1"]]
        );
    }

    #[test]
    fn include_targets() {
        assert_eq!(
            include_target("#include <ferridian:shadow.glsl>"),
            Some("ferridian:shadow.glsl")
        );
        assert_eq!(include_target("  #  include \"x.glsl\""), Some("x.glsl"));
        assert_eq!(include_target("// #include <no>"), None);
    }

    #[test]
    fn glslang_errors_map_back_through_origin() {
        let dir = std::env::temp_dir().join(format!("ferridian-glsl-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("terrain.fsh");
        fs::write(
            &file,
            "#version 330\nvoid main() {\n    vec3 c = lightt;\n}\n",
        )
        .unwrap();
        let log = "ERROR: /tmp/x/shader.frag:7: 'lightt' : undeclared identifier \nERROR: 1 compilation errors.  No code generated.\n";
        let origin_file = file.clone();
        let diagnostics = parse_glslang(log, &|line| (line == 7).then(|| (origin_file.clone(), 3)));
        assert_eq!(diagnostics.len(), 1);
        let d = &diagnostics[0];
        assert_eq!((d.line, d.col, d.len), (3, 14, 6));
        assert_eq!(d.message, "'lightt' : undeclared identifier");
        assert_eq!(d.source_line.as_deref(), Some("    vec3 c = lightt;"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
