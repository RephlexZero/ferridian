//! One diagnostic shape for every checker (GLSL variants, Slang passes, the
//! manifest, load-time wiring) and the three ways it is printed: a
//! rustc-style report for people, `file:line:col: severity: message` lines
//! for editors' problem matchers, and JSON for the in-game overlay.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
        }
    }
}

/// Which half of a pack a diagnostic belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    /// GLSL core-shader overrides under `resourcepack/`.
    Geometry,
    /// The Slang post chain.
    Post,
    /// `pack.toml` and load-time wiring.
    Manifest,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Geometry => "geometry",
            Stage::Post => "post",
            Stage::Manifest => "manifest",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: Severity,
    pub stage: Stage,
    /// Absolute path of the file the problem is in.
    pub file: PathBuf,
    /// 1-based; 0 when the problem has no line (a missing file).
    pub line: u32,
    /// 1-based; 1 when the tool gave no column and none could be inferred.
    pub col: u32,
    /// Width of the underline, in characters (at least 1).
    #[serde(default = "one")]
    pub len: u32,
    pub message: String,
    /// The compiler's own code (`E30015`), when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Extra lines: which variants or passes hit it, hints.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// The offending source line, verbatim (filled by [`Diagnostic::with_source`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_line: Option<String>,
}

fn one() -> u32 {
    1
}

impl Diagnostic {
    pub fn error(
        stage: Stage,
        file: impl Into<PathBuf>,
        line: u32,
        col: u32,
        message: impl Into<String>,
    ) -> Diagnostic {
        Diagnostic {
            severity: Severity::Error,
            stage,
            file: file.into(),
            line,
            col: col.max(1),
            len: 1,
            message: message.into(),
            code: None,
            notes: Vec::new(),
            source_line: None,
        }
    }

    pub fn note(mut self, note: impl Into<String>) -> Diagnostic {
        self.notes.push(note.into());
        self
    }

    /// Read the offending line from disk, so every printer (and the game)
    /// can show it without the file.
    pub fn with_source(mut self) -> Diagnostic {
        if self.line > 0
            && self.source_line.is_none()
            && let Ok(text) = fs::read_to_string(&self.file)
        {
            self.source_line = text.lines().nth(self.line as usize - 1).map(str::to_owned);
        }
        self
    }

    /// Sort key: file, then position.
    pub fn key(&self) -> (PathBuf, u32, u32) {
        (self.file.clone(), self.line, self.col)
    }
}

/// How to print paths: relative to this directory when inside it.
pub struct Printer {
    pub base: PathBuf,
    pub color: bool,
}

impl Printer {
    pub fn new(base: &Path) -> Printer {
        let color = std::env::var_os("NO_COLOR").is_none()
            && std::env::var("TERM").map(|t| t != "dumb").unwrap_or(false)
            && std::io::IsTerminal::is_terminal(&std::io::stderr());
        Printer {
            base: base.to_owned(),
            color,
        }
    }

    #[cfg(test)]
    pub fn plain(base: &Path) -> Printer {
        Printer {
            base: base.to_owned(),
            color: false,
        }
    }

    pub fn path(&self, path: &Path) -> String {
        path.strip_prefix(&self.base)
            .unwrap_or(path)
            .display()
            .to_string()
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    /// `file:line:col: error: message` — one line per diagnostic, notes
    /// indented below. The shape VS Code's problem matcher (and every
    /// terminal's click-to-open) understands.
    pub fn short(&self, diagnostic: &Diagnostic) -> String {
        let mut out = format!(
            "{}:{}:{}: {}: {}",
            self.path(&diagnostic.file),
            diagnostic.line.max(1),
            diagnostic.col,
            diagnostic.severity.as_str(),
            diagnostic.message
        );
        for note in &diagnostic.notes {
            let _ = write!(out, "\n    note: {note}");
        }
        out
    }

    /// The rustc-style block: header, location, the source line with a caret
    /// under the problem, then notes.
    pub fn human(&self, diagnostic: &Diagnostic) -> String {
        let (label, color) = match diagnostic.severity {
            Severity::Error => ("error", "1;31"),
            Severity::Warning => ("warning", "1;33"),
        };
        let code = diagnostic
            .code
            .as_ref()
            .map(|c| format!("[{c}]"))
            .unwrap_or_default();
        let mut out = format!(
            "{}{} {}\n",
            self.paint(color, &format!("{label}{code}:")),
            self.paint("2", &format!(" [{}]", diagnostic.stage.as_str())),
            self.paint("1", &diagnostic.message)
        );
        let location = if diagnostic.line > 0 {
            format!(
                "{}:{}:{}",
                self.path(&diagnostic.file),
                diagnostic.line,
                diagnostic.col
            )
        } else {
            self.path(&diagnostic.file)
        };
        let gutter = diagnostic.line.max(1).to_string().len();
        let _ = writeln!(
            out,
            "{}{} {location}",
            " ".repeat(gutter),
            self.paint("1;34", "-->")
        );
        if let Some(source) = &diagnostic.source_line {
            let bar = self.paint("1;34", "|");
            let _ = writeln!(out, "{} {bar}", " ".repeat(gutter));
            let _ = writeln!(
                out,
                "{} {bar} {}",
                self.paint("1;34", &diagnostic.line.to_string()),
                source.replace('\t', "    ")
            );
            // Columns count characters; tabs were widened to four above.
            let prefix: String = source
                .chars()
                .take(diagnostic.col.saturating_sub(1) as usize)
                .map(|c| {
                    if c == '\t' {
                        "    ".to_owned()
                    } else {
                        " ".to_owned()
                    }
                })
                .collect();
            let _ = writeln!(
                out,
                "{} {bar} {prefix}{}",
                " ".repeat(gutter),
                self.paint(color, &"^".repeat(diagnostic.len.max(1) as usize))
            );
        }
        for note in &diagnostic.notes {
            let _ = writeln!(
                out,
                "{} {} {note}",
                " ".repeat(gutter),
                self.paint("1;36", "= note:")
            );
        }
        out
    }
}

/// Sort, then merge diagnostics that are the same problem at the same place
/// (an include's error shows up once per variant and once per pass that
/// includes it), concatenating their notes.
pub fn dedupe(mut diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    diagnostics.sort_by(|a, b| a.key().cmp(&b.key()).then(a.message.cmp(&b.message)));
    let mut out: Vec<Diagnostic> = Vec::with_capacity(diagnostics.len());
    for diagnostic in diagnostics {
        if let Some(last) = out.last_mut()
            && last.file == diagnostic.file
            && last.line == diagnostic.line
            && last.col == diagnostic.col
            && last.message == diagnostic.message
        {
            for note in diagnostic.notes {
                if !last.notes.contains(&note) {
                    last.notes.push(note);
                }
            }
            continue;
        }
        out.push(diagnostic);
    }
    out
}

/// Find `needle` (a token a compiler quoted) on `line`; 1-based column.
pub fn column_of(line: &str, needle: &str) -> Option<u32> {
    if needle.is_empty() {
        return None;
    }
    // Prefer a whole-identifier match, so `pos` doesn't land inside `position`.
    let bytes = line.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut from = 0;
    let mut first = None;
    while let Some(found) = line[from..].find(needle) {
        let start = from + found;
        let end = start + needle.len();
        first.get_or_insert(start);
        let left_ok = start == 0 || !is_ident(bytes[start - 1]);
        let right_ok = end >= bytes.len() || !is_ident(bytes[end]);
        if left_ok && right_ok {
            return Some(line[..start].chars().count() as u32 + 1);
        }
        from = start + 1;
        if from >= line.len() {
            break;
        }
    }
    first.map(|start| line[..start].chars().count() as u32 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Diagnostic {
        Diagnostic {
            source_line: Some("    vec3 c = albedo * lightt;".to_owned()),
            len: 6,
            ..Diagnostic::error(
                Stage::Geometry,
                "/pack/resourcepack/assets/minecraft/shaders/core/terrain.fsh",
                42,
                23,
                "'lightt' : undeclared identifier",
            )
        }
        .note("in 16 of 16 variants")
    }

    #[test]
    fn short_form_is_file_line_col() {
        let printer = Printer::plain(Path::new("/pack"));
        assert_eq!(
            printer.short(&sample()),
            "resourcepack/assets/minecraft/shaders/core/terrain.fsh:42:23: error: 'lightt' : undeclared identifier\n    note: in 16 of 16 variants"
        );
    }

    #[test]
    fn human_form_points_at_the_column() {
        let printer = Printer::plain(Path::new("/pack"));
        let text = printer.human(&sample());
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "error: [geometry] 'lightt' : undeclared identifier"
        );
        assert_eq!(
            lines[1],
            "  --> resourcepack/assets/minecraft/shaders/core/terrain.fsh:42:23"
        );
        assert_eq!(lines[3], "42 |     vec3 c = albedo * lightt;");
        let caret = lines[4].find('^').unwrap();
        let token = lines[3].find("lightt").unwrap();
        assert_eq!(caret, token, "caret under the token:\n{text}");
        assert!(lines[4].ends_with("^^^^^^"));
        assert_eq!(lines[5], "   = note: in 16 of 16 variants");
    }

    #[test]
    fn dedupe_merges_notes() {
        let a = sample();
        let mut b = sample();
        b.notes = vec!["in pass bloom".to_owned()];
        let merged = dedupe(vec![a, b]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].notes.len(), 2);
    }

    #[test]
    fn column_prefers_whole_identifiers() {
        assert_eq!(column_of("vec3 position = pos;", "pos"), Some(17));
        assert_eq!(column_of("x = lightt;", "lightt"), Some(5));
        assert_eq!(column_of("nothing", "zzz"), None);
    }
}
