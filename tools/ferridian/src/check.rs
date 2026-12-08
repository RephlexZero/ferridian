//! `ferridian check`: both halves and the manifest, one report.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context as _;

use crate::diag::{Diagnostic, Severity, Stage, dedupe};
use crate::glsl::{self, GeometryReport, Variants};
use crate::post::{self, PostReport};
use crate::project::{Pack, Repo};

#[derive(Debug, Default)]
pub struct Report {
    pub geometry: Option<GeometryReport>,
    pub post: Option<PostReport>,
    /// Problems that stopped a half from being checked at all.
    pub setup: Vec<String>,
    pub elapsed_ms: u128,
}

impl Report {
    pub fn diagnostics(&self) -> Vec<Diagnostic> {
        let mut all = Vec::new();
        if let Some(g) = &self.geometry {
            all.extend(g.diagnostics.iter().cloned());
        }
        if let Some(p) = &self.post {
            all.extend(p.diagnostics.iter().cloned());
        }
        all
    }

    pub fn errors(&self) -> usize {
        self.diagnostics()
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
            + self.setup.len()
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        let unchecked = |half: &str| self.setup.iter().any(|s| s.starts_with(half));
        if self.geometry.is_none() && unchecked("geometry") {
            parts.push("geometry: not checked".to_owned());
        }
        if let Some(g) = &self.geometry {
            parts.push(format!(
                "geometry: {}/{} variants of {} shader(s) compile",
                g.variants_checked - g.variants_failed,
                g.variants_checked,
                g.shaders
            ));
        }
        if let Some(p) = &self.post {
            let failed: BTreeSet<&str> = p
                .diagnostics
                .iter()
                .filter(|d| d.severity == Severity::Error)
                .map(|d| d.file.extension().and_then(|e| e.to_str()).unwrap_or(""))
                .collect();
            parts.push(if failed.is_empty() {
                format!("post: {} pass(es) compile and wire", p.passes)
            } else if p.passes == 0 || failed.contains("toml") {
                "post: pack.toml doesn't load".to_owned()
            } else {
                format!("post: {} pass(es), not all compile", p.passes)
            });
        }
        if self.post.is_none() && unchecked("post") {
            parts.push("post: not checked".to_owned());
        }
        format!("{} ({} ms)", parts.join("; "), self.elapsed_ms)
    }
}

/// Which halves to check.
#[derive(Debug, Clone, Copy)]
pub struct Halves {
    pub geometry: bool,
    pub post: bool,
}

pub struct Context<'a> {
    pub pack: &'a Pack,
    pub repo: Option<&'a Repo>,
    pub slangc: Option<&'a Path>,
}

/// Check what was asked; `only` narrows the geometry half to shaders whose
/// include graph reaches one of these files.
pub fn run(ctx: &Context<'_>, halves: Halves, only: Option<&[PathBuf]>) -> Report {
    let started = Instant::now();
    let mut report = Report::default();
    let (geometry, post) = std::thread::scope(|scope| {
        let geometry = halves
            .geometry
            .then(|| scope.spawn(|| check_geometry(ctx, only)));
        let post = halves.post.then(|| scope.spawn(|| check_post(ctx)));
        (
            geometry.map(|h| h.join().expect("geometry check panicked")),
            post.map(|h| h.join().expect("post check panicked")),
        )
    });
    match geometry {
        Some(Ok(Some(g))) => report.geometry = Some(g),
        Some(Err(e)) => report
            .setup
            .push(format!("geometry half not checked: {e:#}")),
        _ => {}
    }
    match post {
        Some(Ok(Some(p))) => report.post = Some(p),
        Some(Err(e)) => report.setup.push(format!("post chain not checked: {e:#}")),
        _ => {}
    }
    if let Some(g) = &mut report.geometry {
        g.diagnostics = dedupe(std::mem::take(&mut g.diagnostics));
    }
    if let Some(p) = &mut report.post {
        p.diagnostics = collapse_pass_notes(dedupe(std::mem::take(&mut p.diagnostics)));
    }
    report.elapsed_ms = started.elapsed().as_millis();
    report
}

pub fn check_geometry(
    ctx: &Context<'_>,
    only: Option<&[PathBuf]>,
) -> anyhow::Result<Option<GeometryReport>> {
    let Some(resourcepack) = ctx.pack.resourcepack() else {
        return Ok(None);
    };
    let repo = ctx.repo.with_context(|| {
        format!(
            "the geometry check needs vanilla's shaders, which come from a Ferridian checkout; {}",
            crate::project::no_checkout()
        )
    })?;
    let vanilla = glsl::vanilla_root(repo)?;
    let variants = Variants::load(Some(repo))?;
    Ok(Some(glsl::check(&resourcepack, &vanilla, &variants, only)?))
}

pub fn check_post(ctx: &Context<'_>) -> anyhow::Result<Option<PostReport>> {
    if ctx.pack.manifest().is_none() {
        return Ok(None);
    }
    let manifest = match post::load_manifest(ctx.pack) {
        Ok(manifest) => manifest,
        Err(diagnostic) => {
            return Ok(Some(PostReport {
                diagnostics: vec![diagnostic],
                ..PostReport::default()
            }));
        }
    };
    let slangc = post::find_slangc(ctx.slangc, ctx.repo).context(
        "slangc not found: `ferridian doctor --fix` downloads the pinned one (or set FERRIDIAN_SLANGC)",
    )?;
    let compiler = post::compiler(ctx.pack, slangc);
    Ok(Some(post::check(ctx.pack, &manifest, &compiler)))
}

/// An include's error shows once per pass that includes it; fold those
/// "in pass X" notes into one line.
fn collapse_pass_notes(diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    diagnostics
        .into_iter()
        .map(|mut d| {
            let passes: Vec<String> = d
                .notes
                .iter()
                .filter_map(|n| n.strip_prefix("in pass ").map(str::to_owned))
                .collect();
            if passes.len() > 1 {
                d.notes.retain(|n| !n.starts_with("in pass "));
                let shown = passes
                    .iter()
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                let more = passes.len().saturating_sub(5);
                d.notes.push(if more > 0 {
                    format!("in {} passes: {shown}, and {more} more", passes.len())
                } else {
                    format!("in {} passes: {shown}", passes.len())
                });
            }
            d
        })
        .collect()
}

/// Diagnostics for one half, for the dev channel.
pub fn split(report: &Report) -> (Vec<Diagnostic>, Vec<Diagnostic>) {
    let geometry = report
        .geometry
        .as_ref()
        .map(|g| g.diagnostics.clone())
        .unwrap_or_default();
    let mut post = report
        .post
        .as_ref()
        .map(|p| p.diagnostics.clone())
        .unwrap_or_default();
    for setup in &report.setup {
        post.push(Diagnostic::error(
            Stage::Manifest,
            PathBuf::from("ferridian"),
            0,
            1,
            setup.clone(),
        ));
    }
    (geometry, post)
}
