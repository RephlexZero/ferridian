//! `ferridian settings`: the pack's knobs as a table, read from the same
//! places the game reads them (`settings.glsl` defines, `pack.toml`
//! constants). Read-only: the in-game options menu owns editing them.

use std::fs;
use std::process::ExitCode;

use serde::Serialize;

use crate::project::Pack;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Setting {
    pub half: &'static str,
    pub name: String,
    pub value: String,
    pub comment: String,
    /// `[min, max]` for a post constant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<(f64, f64)>,
}

/// `#define NAME value // comment` lines of a settings include, skipping
/// include guards, function-like macros and `#ifndef` wrappers.
pub fn glsl_settings(text: &str) -> Vec<Setting> {
    let mut out = Vec::new();
    let mut pending_comment = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(comment) = trimmed.strip_prefix("//") {
            // The line right above a define says what it is; a paragraph
            // above that is prose for the reader of the file.
            pending_comment = comment.trim().to_owned();
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("#define") else {
            if !trimmed.starts_with('#') {
                pending_comment.clear();
            }
            continue;
        };
        let (body, trailing) = match rest.split_once("//") {
            Some((body, comment)) => (body, comment.trim().to_owned()),
            None => (rest, String::new()),
        };
        let mut parts = body.trim().splitn(2, char::is_whitespace);
        let name = parts.next().unwrap_or_default();
        let value = parts.next().unwrap_or_default().trim();
        if name.is_empty() || name.contains('(') || value.is_empty() || name.ends_with("_GLSL") {
            pending_comment.clear();
            continue;
        }
        let comment = if trailing.is_empty() {
            std::mem::take(&mut pending_comment)
        } else {
            pending_comment.clear();
            trailing
        };
        out.push(Setting {
            half: "geometry",
            name: name.to_owned(),
            value: value.to_owned(),
            comment,
            range: None,
        });
    }
    out
}

pub fn run(pack: &Pack, json: bool) -> anyhow::Result<ExitCode> {
    let mut all = Vec::new();
    if let Some(path) = pack.settings_glsl() {
        all.extend(glsl_settings(&fs::read_to_string(&path)?));
    }
    if pack.manifest().is_some()
        && let Ok(manifest) = crate::post::load_manifest(pack)
    {
        for constant in manifest.constants {
            use ferridian_pack_format::ConstantValue;
            let value = match &constant.default {
                ConstantValue::Bool(b) => b.to_string(),
                ConstantValue::Number(n) => n.to_string(),
                ConstantValue::Vector(v) => format!("{v:?}"),
            };
            all.push(Setting {
                half: "post",
                name: constant.name.clone(),
                value,
                comment: format!("{:?}", constant.ty).to_lowercase(),
                range: constant.min.zip(constant.max),
            });
        }
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&all)?);
        return Ok(ExitCode::SUCCESS);
    }
    let width = all.iter().map(|s| s.name.len()).max().unwrap_or(4).max(4);
    let mut half = "";
    for setting in &all {
        if setting.half != half {
            half = setting.half;
            println!(
                "{}",
                if half == "geometry" {
                    "geometry (settings.glsl)"
                } else {
                    "\npost (pack.toml constants)"
                }
            );
        }
        let range = setting
            .range
            .map(|(lo, hi)| format!("  [{lo} .. {hi}]"))
            .unwrap_or_default();
        println!(
            "  {:<width$}  {:<24}{}{}",
            setting.name,
            setting.value,
            range,
            if setting.comment.is_empty() {
                String::new()
            } else {
                format!("  // {}", setting.comment)
            }
        );
    }
    Ok(ExitCode::SUCCESS)
}

/// Overriding a define the pack sets unconditionally is a redefinition
/// error; say how to make it overridable.
pub fn warn_if_unguarded(pack: &Pack, name: &str) {
    let Some(path) = pack.settings_glsl() else {
        return;
    };
    let Ok(text) = fs::read_to_string(&path) else {
        return;
    };
    let guarded = text.lines().any(|l| {
        let t = l.trim();
        t.starts_with("#ifndef") && t.split_whitespace().nth(1) == Some(name)
    });
    let defined = text.lines().any(|l| {
        let t = l.trim();
        t.starts_with("#define") && t.split_whitespace().nth(1) == Some(name)
    });
    if defined && !guarded {
        eprintln!(
            "warning: {} defines {name} unconditionally, so the override would be a redefinition error;\n         wrap it: `#ifndef {name}` / `#define {name} 0` / `#endif`",
            pack.relative(&path).display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_defines_and_comments() {
        let text = "#ifndef X_GLSL\n#define X_GLSL\n// Pack-wide knobs.\n\n#define EXPOSURE 1.0\n#define SKY 1.7   // sky light\n// Debug views, read by the tools.\n// 0 off, 1 on\n#ifndef DEBUG_VIEW\n#define DEBUG_VIEW 0\n#endif\n#define COLOR vec3(1.0, 0.6, 0.3)\n#define f(x) (x)\n#endif\n";
        let settings = glsl_settings(text);
        let names: Vec<&str> = settings.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["EXPOSURE", "SKY", "DEBUG_VIEW", "COLOR"]);
        assert_eq!(settings[1].comment, "sky light");
        assert_eq!(settings[2].comment, "0 off, 1 on");
        assert_eq!(settings[3].value, "vec3(1.0, 0.6, 0.3)");
    }
}
