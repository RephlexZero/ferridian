//! End to end through the built binary: scaffold a pack, check it clean,
//! break both halves, and hold the report to `file:line:col` and exit 1.
//!
//! The compile steps need glslang (and vanilla's shaders, which the binary
//! extracts from the Loom-cached client jar) for the geometry half and
//! slangc for the post half; without them the test says what it skipped
//! instead of failing, so `cargo test` still passes on a bare machine.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn ferridian(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferridian"))
        .args(args)
        .current_dir(dir)
        .env("FERRIDIAN_HOME", repo())
        .env("NO_COLOR", "1")
        .output()
        .expect("running ferridian")
}

fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn on_path(exe: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(exe).is_file()))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferridian-cli-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// 1-based line and column of `needle`'s first occurrence.
fn locate(path: &Path, needle: &str) -> (usize, usize) {
    let source = fs::read_to_string(path).unwrap();
    for (index, line) in source.lines().enumerate() {
        if let Some(col) = line.find(needle) {
            return (index + 1, col + 1);
        }
    }
    panic!("{needle:?} not in {}", path.display());
}

fn replace(path: &Path, from: &str, to: &str) {
    let source = fs::read_to_string(path).unwrap();
    assert!(source.contains(from), "{from:?} not in {}", path.display());
    fs::write(path, source.replacen(from, to, 1)).unwrap();
}

#[test]
fn new_refuses_a_non_empty_directory_and_a_bad_name() {
    let dir = scratch("refuse");
    fs::create_dir_all(dir.join("taken")).unwrap();
    fs::write(dir.join("taken/file"), "x").unwrap();
    let output = ferridian(&dir, &["new", "taken", "--no-editor"]);
    assert!(!output.status.success(), "{}", text(&output));
    assert!(text(&output).contains("isn't empty"), "{}", text(&output));

    let output = ferridian(&dir, &["new", "Bad Name!", "--no-editor"]);
    assert!(!output.status.success(), "{}", text(&output));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn scaffold_checks_clean_then_reports_both_halves_broken() {
    let dir = scratch("e2e");
    let output = ferridian(&dir, &["new", "glow"]);
    assert!(output.status.success(), "{}", text(&output));
    let pack = dir.join("glow");
    for file in [
        "pack.toml",
        "shots.toml",
        "README.md",
        "shaders/grade.slang",
        "shaders/camera.slang",
        "resourcepack/pack.mcmeta",
        "resourcepack/assets/minecraft/shaders/core/terrain.fsh",
        "resourcepack/assets/sodium/shaders/blocks/block_layer_opaque.fsh",
        "resourcepack/assets/ferridian/shaders/include/settings.glsl",
        ".vscode/tasks.json",
        ".ferridian/reference/ferridian.d.glsl",
    ] {
        assert!(pack.join(file).is_file(), "scaffold is missing {file}");
    }

    // The read-only commands work on a fresh pack, with no toolchain.
    let settings = ferridian(&pack, &["settings"]);
    assert!(
        settings.status.success() && text(&settings).contains("SATURATION"),
        "{}",
        text(&settings)
    );
    let views = ferridian(&pack, &["debug", "list"]);
    assert!(
        views.status.success() && text(&views).contains("normals"),
        "{}",
        text(&views)
    );

    if !on_path("glslangValidator") {
        eprintln!("skipping the compile half of this test: glslangValidator isn't installed");
        return;
    }
    let clean = ferridian(&pack, &["check"]);
    let clean_text = text(&clean);
    let have_slangc = !clean_text.contains("slangc not found");
    if clean_text.contains("vanilla") && !clean.status.success() && !clean_text.contains("error:") {
        eprintln!("skipping: vanilla shaders unavailable ({clean_text})");
        return;
    }
    if have_slangc {
        assert!(
            clean.status.success(),
            "a new pack must check clean:\n{clean_text}"
        );
        assert!(clean_text.starts_with("ok:"), "{clean_text}");
    } else {
        eprintln!("slangc not found: checking the geometry half only");
        let geometry = ferridian(&pack, &["check", "--geometry"]);
        assert!(geometry.status.success(), "{}", text(&geometry));
    }

    // Break both halves.
    // (terrain's shading, shared by vanilla's and Sodium's terrain shaders)
    let terrain = pack.join("resourcepack/assets/ferridian/shaders/include/terrain_fragment.glsl");
    replace(&terrain, "color.rgb, SATURATION)", "color.rgb, SATURATON)");
    let (gl_line, gl_col) = locate(&terrain, "SATURATON");
    let grade = pack.join("shaders/grade.slang");
    replace(&grade, "settings.contrast", "settings.contrst");
    let (sl_line, sl_col) = locate(&grade, "contrst");

    let args: &[&str] = if have_slangc {
        &["check", "--format", "short"]
    } else {
        &["check", "--geometry", "--format", "short"]
    };
    let broken = ferridian(&pack, args);
    let report = text(&broken);
    assert_eq!(broken.status.code(), Some(1), "{report}");
    let glsl = format!(
        "resourcepack/assets/ferridian/shaders/include/terrain_fragment.glsl:{gl_line}:{gl_col}: error: 'SATURATON' : undeclared identifier"
    );
    assert!(report.contains(&glsl), "expected `{glsl}` in:\n{report}");
    // One report for the problem, not one per variant, and no cascade.
    assert_eq!(report.matches("SATURATON").count(), 1, "{report}");
    if have_slangc {
        let slang = format!("shaders/grade.slang:{sl_line}:{sl_col}: error:");
        assert!(report.contains(&slang), "expected `{slang}` in:\n{report}");
        assert!(report.contains("contrst"), "{report}");
    }

    // JSON for scripts carries the same locations.
    let json = ferridian(&pack, &["check", "--geometry", "--format", "json"]);
    let value: serde_json::Value =
        serde_json::from_slice(&json.stdout).expect("check --format json is JSON");
    let first = &value["diagnostics"][0];
    assert_eq!(first["line"], gl_line, "{value}");
    assert_eq!(first["col"], gl_col, "{value}");

    fs::remove_dir_all(&dir).unwrap();
}
