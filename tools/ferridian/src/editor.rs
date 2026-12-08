//! `ferridian editor` and `ferridian reference`: editor setup for a pack, and
//! the generated reference of everything a pack's shaders can see.
//!
//! The reference files and the `uniforms.glsl`/`material.glsl`/`camera.slang`
//! a new pack starts with are rendered from `ferridian_contract`'s tables, the
//! same tables the contract-sync tests hold the shim's Java to, so none of
//! them can drift from what the game actually uploads.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context;
use ferridian_contract::CameraUniforms;
use ferridian_contract::geometry::{
    self, GAME_DEFINES, MATERIAL_ENCODING, MATERIALS, SAMPLERS, SHIM_DEFINES, UNIFORM_BLOCK,
    UNIFORMS,
};
use serde_json::{Value, json};

use crate::project::{Pack, Repo};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum RefLang {
    /// `ferridian.d.glsl`: the geometry stage (core-shader overrides).
    Glsl,
    /// `ferridian.d.slang`: the post chain.
    Slang,
}

const GENERATED: &str = "GENERATED from ferridian_contract by the ferridian CLI: do not edit.";

/// The `FerridianUniforms` block and `ShadowMap` sampler, guarded by
/// `FERRIDIAN` (what a pack's `uniforms.glsl` contains).
pub fn uniforms_block() -> String {
    let width = UNIFORMS.iter().map(|f| f.name.len()).max().unwrap_or(0) + 1;
    let mut out = String::new();
    let _ = writeln!(out, "#ifdef FERRIDIAN");
    let _ = writeln!(out, "layout(std140) uniform {UNIFORM_BLOCK} {{");
    for field in UNIFORMS {
        let decl = format!("{} {};", field.ty.as_glsl(), field.name);
        let _ = writeln!(out, "    {decl:<w$} // {}", field.doc, w = width + 6);
    }
    let _ = writeln!(out, "}};");
    for (name, doc) in SAMPLERS {
        // The game refuses a pipeline that declares a sampler the shim
        // doesn't bind there, used or not: one that only exists with another
        // define ("FERRIDIAN_SCENE only: ...") is declared only with it.
        match sampler_guard(doc) {
            Some(define) => {
                let _ = writeln!(
                    out,
                    "#ifdef {define}\nuniform sampler2D {name}; // {doc}\n#endif"
                );
            }
            None => {
                let _ = writeln!(out, "uniform sampler2D {name}; // {doc}");
            }
        }
    }
    let _ = writeln!(out, "#endif");
    out
}

/// The define a sampler only exists under, from its contract doc
/// (`FERRIDIAN_SCENE only: ...`).
fn sampler_guard(doc: &str) -> Option<&'static str> {
    let (head, _) = doc.split_once(" only:")?;
    SHIM_DEFINES
        .iter()
        .map(|d| d.name)
        .find(|name| *name == head)
}

/// A pack's `uniforms.glsl`.
pub fn uniforms_glsl() -> String {
    format!(
        "#ifndef FERRIDIAN_UNIFORMS_GLSL\n#define FERRIDIAN_UNIFORMS_GLSL\n\n\
         // {GENERATED}\n\
         // Everything the shim publishes each frame ({} bytes, std140). Only\n\
         // present when the shim extended the pipeline (it defines FERRIDIAN),\n\
         // so guard every use. `ferridian reference` prints the documented list.\n\
         //\n\
         // \"Camera-relative world\" is world space translated so the camera is at\n\
         // the origin: what terrain's `pos` already is.\n\n{}\n#endif\n",
        geometry::uniform_block_size(),
        uniforms_block()
    )
}

/// `#define MAT_*` lines.
fn material_defines() -> String {
    let width = MATERIALS.iter().map(|m| m.name.len()).max().unwrap_or(0) + 5;
    let mut out = String::new();
    for material in MATERIALS {
        let name = format!("MAT_{}", material.name);
        let _ = writeln!(
            out,
            "#define {name:<width$} {:<3} // {}",
            material.id, material.doc
        );
    }
    out
}

/// A pack's `material.glsl`: the ids and the UV2 decoding helpers.
pub fn material_glsl() -> String {
    format!(
        "#ifndef FERRIDIAN_MATERIAL_GLSL\n#define FERRIDIAN_MATERIAL_GLSL\n\n\
         // {GENERATED}\n\
         // While a pack overrides `terrain`, the shim stamps a material id and\n\
         // flags into the high bits of terrain's UV2:\n\
         //   {MATERIAL_ENCODING}\n\
         // so a terrain override MUST mask the light with `ferridian_light(UV2)`\n\
         // before using it (vanilla's light values only use 0..240).\n\n\
         {}\n\
         ivec2 ferridian_light(ivec2 uv2) {{\n    return uv2 & 255;\n}}\n\n\
         int ferridian_material(ivec2 uv2) {{\n    return (uv2.x >> 8) & 127;\n}}\n\n\
         bool ferridian_is_top(ivec2 uv2) {{\n    return ((uv2.y >> 8) & 1) != 0;\n}}\n\n\
         #endif\n",
        material_defines()
    )
}

/// One `Camera` member: a scalar, a `float3` (`_x/_y/_z`) or a `float4x4`
/// (`_r_c`), with its std140 offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraMember {
    pub ty: &'static str,
    pub name: String,
    pub offset: usize,
}

/// `CameraUniforms::STD140_FIELDS` folded back into the struct members a
/// shader declares.
pub fn camera_members() -> Vec<CameraMember> {
    let mut out: Vec<CameraMember> = Vec::new();
    for &(field, offset) in CameraUniforms::STD140_FIELDS.iter() {
        // A vector's components are `{name}_x`, `_y` and, for a float3, `_z`.
        let (ty, name) = if let Some(base) = matrix_base(field) {
            ("float4x4", base)
        } else if let Some(base) = field.strip_suffix("_x") {
            ("float2", base)
        } else if let Some(base) = ["_y", "_z"].iter().find_map(|s| field.strip_suffix(s))
            && let Some(last) = out.last_mut().filter(|m| m.name == base)
        {
            if field.ends_with("_z") {
                last.ty = "float3";
            }
            continue;
        } else {
            ("float", field)
        };
        if out.last().is_some_and(|m| m.name == name && m.ty == ty) {
            continue;
        }
        out.push(CameraMember {
            ty,
            name: name.to_owned(),
            offset,
        });
    }
    out
}

fn matrix_base(field: &str) -> Option<&str> {
    let (rest, col) = field.rsplit_once('_')?;
    let (base, row) = rest.rsplit_once('_')?;
    let digit = |s: &str| s.len() == 1 && s.chars().all(|c| ('0'..='3').contains(&c));
    (digit(row) && digit(col)).then_some(base)
}

/// What each camera member means; every member must have an entry (a test
/// holds this to the contract table).
pub const CAMERA_DOCS: &[(&str, &str)] = &[
    (
        "sun_direction",
        "unit vector toward the sun, world space, +Y up (z is always 0)",
    ),
    ("time_seconds", "seconds since level load"),
    ("near_plane", "near clip plane (blocks)"),
    ("far_plane", "far clip plane (blocks)"),
    (
        "sun_view_direction",
        "toward the sun in view space (+X right, +Y up, -Z forward); (x, -y) is the screen direction",
    ),
    (
        "view_matrix",
        "world -> view, rotation only; row-major: always mul(v, M), vector first",
    ),
    ("projection_matrix", "view -> clip, reversed-Z; mul(v, M)"),
    (
        "inverse_projection_matrix",
        "clip -> view (unproject game_depth with this); mul(v, M)",
    ),
    (
        "previous_view_projection_matrix",
        "last frame's projection * view, for reprojection; mul(v, M)",
    ),
    (
        "camera_world_position",
        "camera position, world space (float32: use differences, not absolutes)",
    ),
    (
        "previous_camera_world_position",
        "last frame's camera position; add (this - previous) to reproject a moving camera",
    ),
    (
        "eye_in_water",
        "what the eye is in: 0 air, 1 water, 2 lava, 3 powder snow (compare with a tolerance)",
    ),
    (
        "jitter",
        "sub-pixel offset this frame was rasterised with, in pixels (+x, +y toward increasing uv.x, uv.y); the matrices are unjittered",
    ),
];

/// The `Camera` struct and its binding (what a pack's `camera.slang` contains).
pub fn camera_struct(with_docs: bool) -> String {
    let mut out = String::from("struct Camera\n{\n");
    for member in camera_members() {
        if with_docs {
            let doc = CAMERA_DOCS
                .iter()
                .find(|(n, _)| *n == member.name)
                .map(|(_, d)| *d)
                .unwrap_or("");
            let _ = writeln!(out, "    // +{}: {doc}", member.offset);
        }
        let _ = writeln!(out, "    {} {};", member.ty, member.name);
    }
    out.push_str("};\n\n// The engine binds the camera block at binding 7 in every pass.\n[[vk::binding(7, 0)]]\nConstantBuffer<Camera> camera;\n");
    out
}

/// A pack's `shaders/camera.slang`.
pub fn camera_slang() -> String {
    format!(
        "// {GENERATED}\n\
         // The per-frame camera block ({} bytes, std140). Include it from any pass\n\
         // that needs it; slangc strips it from passes that don't read it.\n\
         // Matrices are row-major on the wire: multiply vector first, mul(v, M).\n\n{}",
        CameraUniforms::STD140_SIZE,
        camera_struct(true)
    )
}

pub fn reference(lang: RefLang) -> String {
    match lang {
        RefLang::Glsl => glsl_reference(),
        RefLang::Slang => slang_reference(),
    }
}

fn glsl_reference() -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "// ferridian.d.glsl: everything a Ferridian geometry shader can see.\n\
         // {GENERATED}\n\
         // Reference only, never included: a pack has its own uniforms.glsl and\n\
         // material.glsl (`ferridian new` writes them from the same tables).\n\
         // Vanilla's own uniforms (ProjMat, ModelViewMat, FogColor, GameTime...)\n\
         // come from <minecraft:globals.glsl>, <minecraft:dynamictransforms.glsl>\n\
         // and friends; `ferridian editor` links them under .ferridian/include/.\n"
    );
    let _ = writeln!(out, "// ---- Defines the shim adds ----");
    for define in SHIM_DEFINES {
        let _ = writeln!(out, "// #define {}\n//     {}", define.name, define.doc);
    }
    let _ = writeln!(
        out,
        "\n// ---- Variant defines the game compiles with (`ferridian check` tries them all) ----"
    );
    for define in GAME_DEFINES {
        let _ = writeln!(out, "// #define {:<34} {}", define.name, define.doc);
    }
    let _ = writeln!(
        out,
        "\n// ---- {UNIFORM_BLOCK} ({} bytes, std140; #include <ferridian:uniforms.glsl>) ----",
        geometry::uniform_block_size()
    );
    out.push_str(&uniforms_block());
    let _ = writeln!(
        out,
        "\n// ---- Material ids (#include <ferridian:material.glsl>) ----\n// {MATERIAL_ENCODING}"
    );
    out.push_str(&material_defines());
    let _ = writeln!(
        out,
        "\n// ---- Runtime overrides ----\n\
         // `ferridian debug view <name>` (or F7 in game) compiles the pack with\n\
         // DEBUG_VIEW=<n> without editing a file; settings.glsl must declare it as\n\
         // `#ifndef DEBUG_VIEW` / `#define DEBUG_VIEW 0` / `#endif` to allow that."
    );
    out
}

fn slang_reference() -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "// ferridian.d.slang: everything a Ferridian post-chain pass can see.\n\
         // {GENERATED}\n\
         // Reference only: include your pack's shaders/camera.slang instead.\n\
         //\n\
         // Bindings are matched by NAME against the pass's `inputs` in pack.toml:\n\
         //   [[vk::binding(n, 0)]] Sampler2D <input name>;\n\
         // Numbers only need to be distinct (7 is the camera). Built-in inputs:\n\
         //   game_color  the game's frame, already lit (geometry stage included)\n\
         //   game_depth  hardware depth, reversed-Z (1 near, 0 far)\n\
         // and exactly one pass writes `swapchain`. `prev_<name>` reads last frame's\n\
         // value of a `history` output; `<chain>_mip<k>` / `<chain>_mips` address a\n\
         // mip chain. Pack constants ([[constant]] in pack.toml) arrive as members of\n\
         // one [[vk::push_constant]] ConstantBuffer<...> struct, matched by name\n\
         // (max {} bytes).\n",
        ferridian_pack_format::PUSH_CONSTANT_BUDGET_BYTES
    );
    let _ = writeln!(
        out,
        "// ---- Camera ({} bytes, std140) ----",
        CameraUniforms::STD140_SIZE
    );
    out.push_str(&camera_struct(true));
    out
}

/// Write `contents` unless the file exists and `force` is off. Returns
/// whether it wrote.
fn write_file(path: &Path, contents: &str, force: bool) -> anyhow::Result<bool> {
    if path.exists() && !force {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, contents).with_context(|| format!("writing {}", path.display()))?;
    Ok(true)
}

/// Merge `ours` into the JSON object at `path`: our keys win, the user's
/// other keys stay. A file that isn't plain JSON (comments) is left alone
/// unless `force`.
fn merge_json(path: &Path, ours: Value, force: bool) -> anyhow::Result<&'static str> {
    let mut base = match fs::read_to_string(path) {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(map)) => Value::Object(map),
            _ if !force => return Ok("kept (not plain JSON; --force replaces it)"),
            _ => json!({}),
        },
        Err(_) => json!({}),
    };
    let existed = path.exists();
    if let (Value::Object(base), Value::Object(ours)) = (&mut base, ours) {
        for (key, value) in ours {
            base.insert(key, value);
        }
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, serde_json::to_string_pretty(&base)? + "\n")?;
    Ok(if existed { "merged" } else { "wrote" })
}

pub fn settings_json() -> Value {
    json!({
        "files.associations": {
            "*.vsh": "glsl",
            "*.fsh": "glsl",
            "*.glsl": "glsl",
            "*.slang": "slang",
            "*.slangh": "slang"
        },
        "files.readonlyInclude": {
            ".ferridian/reference/**": true,
            ".ferridian/include/**": true,
            ".ferridian/gen/**": true
        },
        "files.watcherExclude": {
            "**/.ferridian/cache/**": true,
            "**/build/**": true
        },
        "search.exclude": {
            "**/.ferridian/cache": true,
            "**/.ferridian/captures": true,
            "**/.ferridian/revs": true,
            "**/build": true
        },
        "slang.additionalSearchPaths": [
            "${workspaceFolder}/shaders",
            "${workspaceFolder}/.ferridian/reference"
        ],
        "slang.searchInAllWorkspaceDirectories": false
    })
}

/// The problem matcher every check task shares: `ferridian check --format
/// short` lines, bracketed by the watch mode's begin/end markers.
fn problem_matcher(background: bool) -> Value {
    let mut matcher = json!({
        "owner": "ferridian",
        "source": "ferridian",
        "fileLocation": ["autoDetect", "${workspaceFolder}"],
        "pattern": {
            "regexp": "^(.+?):(\\d+):(\\d+): (error|warning|note): (.*)$",
            "file": 1, "line": 2, "column": 3, "severity": 4, "message": 5
        }
    });
    if background {
        matcher["background"] = json!({
            "activeBegin": true,
            "beginsPattern": "^ferridian: checking",
            "endsPattern": "^ferridian: done"
        });
    }
    matcher
}

pub fn tasks_json() -> Value {
    json!({
        "version": "2.0.0",
        "tasks": [
            {
                "label": "ferridian: check (watch)",
                "detail": "Both halves, every variant, on every save; errors land in Problems",
                "type": "process",
                "command": "ferridian",
                "args": ["check", "--watch", "--format", "short"],
                "isBackground": true,
                "problemMatcher": problem_matcher(true),
                "runOptions": { "runOn": "folderOpen" },
                "presentation": { "reveal": "never", "panel": "dedicated" }
            },
            {
                "label": "ferridian: check",
                "type": "process",
                "command": "ferridian",
                "args": ["check", "--format", "short"],
                "problemMatcher": problem_matcher(false),
                "group": { "kind": "build", "isDefault": true }
            },
            {
                "label": "ferridian: dev",
                "detail": "Launch the game with this pack; hot-reload both halves on save",
                "type": "process",
                "command": "ferridian",
                "args": ["dev"],
                "isBackground": true,
                "problemMatcher": [],
                "presentation": { "reveal": "always", "panel": "dedicated" }
            },
            {
                "label": "ferridian: build",
                "type": "process",
                "command": "ferridian",
                "args": ["build", "--format", "short"],
                "problemMatcher": problem_matcher(false)
            },
            {
                "label": "ferridian: debug view",
                "type": "process",
                "command": "ferridian",
                "args": ["debug", "view", "${input:debugView}"],
                "problemMatcher": []
            },
            {
                "label": "ferridian: capture + diff against goldens",
                "type": "shell",
                "command": "ferridian capture && ferridian diff golden latest",
                "problemMatcher": []
            }
        ],
        "inputs": [
            {
                "id": "debugView",
                "type": "promptString",
                "description": "DEBUG_VIEW name or number (`ferridian debug list`), or `off`"
            }
        ]
    })
}

pub fn extensions_json() -> Value {
    json!({
        "recommendations": [
            "shader-slang.slang-language-extension",
            "slevesque.shader",
            "tamasfe.even-better-toml"
        ]
    })
}

pub const SNIPPETS: &str = r##"{
  "Ferridian guard": {
    "scope": "glsl",
    "prefix": "ifferridian",
    "body": ["#ifdef FERRIDIAN", "\t$0", "#endif"],
    "description": "Code that uses FerridianUniforms or ShadowMap (only present when the shim extended the pipeline)"
  },
  "Ferridian include": {
    "scope": "glsl",
    "prefix": "incf",
    "body": ["#include <ferridian:${1|uniforms,settings,material,shadow|}.glsl>"],
    "description": "Include one of the pack's own files (resourcepack/assets/ferridian/shaders/include/)"
  },
  "Minecraft include": {
    "scope": "glsl",
    "prefix": "incm",
    "body": ["#include <minecraft:${1|globals,fog,projection,dynamictransforms,sample_lightmap,texture_sampling,terrainglobals,chunksection,light,matrix|}.glsl>"],
    "description": "Include a vanilla shader include"
  },
  "Debug view case": {
    "scope": "glsl",
    "prefix": "debugview",
    "body": ["#elif DEBUG_VIEW == ${1:6}", "\treturn ${2:vec3(0.0)};"],
    "description": "Another DEBUG_VIEW case; add its name to the comment above #define DEBUG_VIEW in settings.glsl so `ferridian debug view` and F7 know it"
  },
  "Material test": {
    "scope": "glsl",
    "prefix": "ismat",
    "body": ["material == MAT_${1|DEFAULT,LEAVES,PLANT,TALL_LOWER,TALL_UPPER,WATER,GLASS,LAVA,EMISSIVE,TORCH,VINE,LILY,ICE,METAL,FIRE,PORTAL|}"],
    "description": "Compare a decoded material id"
  },
  "Fullscreen pass": {
    "scope": "slang",
    "prefix": "pass",
    "body": [
      "#include \"fullscreen.slang\"",
      "",
      "[[vk::binding(0, 0)]]",
      "Sampler2D ${1:game_color};",
      "",
      "[shader(\"fragment\")]",
      "float4 fs_main(VsOut input) : SV_Target",
      "{",
      "\tfloat4 color = ${1:game_color}.Sample(input.uv);",
      "\t$0",
      "\treturn color;",
      "}"
    ],
    "description": "A post-chain graphics pass (declare it in pack.toml with `ferridian` snippet `[[pass]]`)"
  },
  "Pack constants": {
    "scope": "slang",
    "prefix": "constants",
    "body": [
      "struct Settings",
      "{",
      "\tfloat ${1:strength};",
      "};",
      "",
      "[[vk::push_constant]]",
      "ConstantBuffer<Settings> settings;"
    ],
    "description": "Read [[constant]]s declared in pack.toml (members match by name)"
  },
  "Pass declaration": {
    "scope": "toml",
    "prefix": "[[pass]]",
    "body": [
      "[[pass]]",
      "name = \"${1:name}\"",
      "kind = \"graphics\"",
      "shader = \"shaders/${1:name}.slang\"",
      "inputs = [\"${2:game_color}\"]",
      "outputs = [\"${3:${1:name}}\"]",
      "$0"
    ],
    "description": "A post-chain pass"
  },
  "Constant declaration": {
    "scope": "toml",
    "prefix": "[[constant]]",
    "body": [
      "[[constant]]",
      "name = \"${1:name}\"",
      "type = \"f32\"",
      "default = ${2:1.0}",
      "min = ${3:0.0}",
      "max = ${4:2.0}"
    ],
    "description": "A named, range-checked constant passes read as a push constant"
  }
}
"##;

/// Write the generated reference files (always: they are build products).
pub fn write_reference(pack: &Pack) -> anyhow::Result<PathBuf> {
    let dir = pack.state_dir().join("reference");
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("ferridian.d.glsl"), reference(RefLang::Glsl))?;
    fs::write(dir.join("ferridian.d.slang"), reference(RefLang::Slang))?;
    Ok(dir)
}

/// `.ferridian/include/<namespace>/<file>`: every file `#include
/// <namespace:file>` can name, in one browsable tree (vanilla's included),
/// plus the same files under their literal `namespace:file` names so
/// `glslangValidator -I.ferridian/include` resolves them in tools that
/// enable `GL_GOOGLE_include_directive`.
pub fn write_include_tree(pack: &Pack, repo: Option<&Repo>) -> anyhow::Result<usize> {
    let root = pack.state_dir().join("include");
    if root.exists() {
        fs::remove_dir_all(&root)?;
    }
    fs::create_dir_all(&root)?;
    let mut sources: Vec<(String, PathBuf)> = Vec::new();
    if let Some(rp) = pack.resourcepack()
        && let Ok(entries) = fs::read_dir(rp.join("assets"))
    {
        for entry in entries.flatten() {
            let ns = entry.file_name().to_string_lossy().into_owned();
            sources.push((ns, entry.path().join("shaders/include")));
        }
    }
    if let Some(repo) = repo
        && let Ok(vanilla) = crate::glsl::vanilla_root(repo)
    {
        sources.push((
            "minecraft".to_owned(),
            vanilla.join("assets/minecraft/shaders/include"),
        ));
    }
    let mut count = 0;
    let mut seen = std::collections::BTreeSet::new();
    for (ns, dir) in sources {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let file = entry.file_name().to_string_lossy().into_owned();
            // The pack's own file wins over vanilla's (it comes first).
            if !seen.insert(format!("{ns}:{file}")) {
                continue;
            }
            let target = fs::canonicalize(entry.path()).unwrap_or(entry.path());
            fs::create_dir_all(root.join(&ns))?;
            link(&target, &root.join(&ns).join(&file))?;
            link(&target, &root.join(format!("{ns}:{file}")))?;
            count += 1;
        }
    }
    Ok(count)
}

fn link(target: &Path, at: &Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, at).with_context(|| format!("linking {}", at.display()))?;
    #[cfg(not(unix))]
    fs::copy(target, at).with_context(|| format!("copying to {}", at.display()))?;
    Ok(())
}

pub fn write(pack: &Pack, repo: Option<&Repo>, force: bool) -> anyhow::Result<()> {
    let vscode = pack.root.join(".vscode");
    let mut report = Vec::new();
    report.push((
        ".vscode/settings.json",
        merge_json(&vscode.join("settings.json"), settings_json(), force)?.to_owned(),
    ));
    let tasks = vscode.join("tasks.json");
    let wrote = write_file(
        &tasks,
        &(serde_json::to_string_pretty(&tasks_json())? + "\n"),
        force,
    )?;
    report.push((
        ".vscode/tasks.json",
        if wrote {
            "wrote"
        } else {
            "kept (--force replaces it)"
        }
        .to_owned(),
    ));
    report.push((
        ".vscode/extensions.json",
        merge_json(&vscode.join("extensions.json"), extensions_json(), force)?.to_owned(),
    ));
    let wrote = write_file(&vscode.join("ferridian.code-snippets"), SNIPPETS, true)?;
    report.push((
        ".vscode/ferridian.code-snippets",
        if wrote { "wrote" } else { "kept" }.to_owned(),
    ));
    write_reference(pack)?;
    report.push((
        ".ferridian/reference/",
        "ferridian.d.glsl, ferridian.d.slang".to_owned(),
    ));
    let includes = write_include_tree(pack, repo)?;
    let vanilla = repo.is_some_and(|r| crate::glsl::vanilla_root(r).is_ok());
    report.push((
        ".ferridian/include/",
        if vanilla {
            format!("{includes} include file(s) linked")
        } else {
            format!(
                "{includes} include file(s) linked; not vanilla's yet \
                 (`ferridian doctor --fix`, then `ferridian editor`)"
            )
        },
    ));
    for (path, what) in report {
        println!("  {path:<34} {what}");
    }
    println!(
        "open {} in VS Code: the `ferridian: check (watch)` task starts with the folder",
        pack.root.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sampler that only exists under a define is only declared under it:
    /// the game rejects a pipeline declaring one the shim doesn't bind.
    #[test]
    fn define_only_samplers_are_guarded() {
        let block = uniforms_block();
        let mut guarded = 0;
        for (name, doc) in SAMPLERS {
            let decl = format!("uniform sampler2D {name};");
            let at = block.find(&decl).expect("declared");
            let before = block[..at].lines().last().unwrap_or("");
            if doc.contains(" only:") {
                let define = sampler_guard(doc)
                    .unwrap_or_else(|| panic!("{name}: its guard isn't a shim define"));
                assert!(
                    block[..at].ends_with(&format!("#ifdef {define}\n")),
                    "{name}"
                );
                guarded += 1;
            } else {
                assert!(!before.starts_with("#ifdef"), "{name}");
            }
        }
        assert!(guarded >= 4);
    }

    #[test]
    fn camera_members_fold_the_flat_table() {
        let members: Vec<(&str, String)> = camera_members()
            .into_iter()
            .map(|m| (m.ty, m.name))
            .collect();
        assert_eq!(members[0], ("float3", "sun_direction".to_owned()));
        assert_eq!(members[1], ("float", "time_seconds".to_owned()));
        assert_eq!(members[5], ("float4x4", "view_matrix".to_owned()));
        assert_eq!(
            members[members.len() - 2],
            ("float", "eye_in_water".to_owned())
        );
        assert_eq!(members.last().unwrap(), &("float2", "jitter".to_owned()));
        assert_eq!(members.len(), 13);
    }

    #[test]
    fn every_camera_member_is_documented() {
        for member in camera_members() {
            assert!(
                CAMERA_DOCS.iter().any(|(n, _)| *n == member.name),
                "{} has no entry in CAMERA_DOCS",
                member.name
            );
        }
    }

    #[test]
    fn references_cover_every_table_entry() {
        let glsl = reference(RefLang::Glsl);
        for field in UNIFORMS {
            assert!(glsl.contains(&format!("{} {};", field.ty.as_glsl(), field.name)));
        }
        for material in MATERIALS {
            assert!(glsl.contains(&format!("MAT_{}", material.name)));
        }
        for define in GAME_DEFINES.iter().chain(SHIM_DEFINES) {
            assert!(glsl.contains(define.name));
        }
        let slang = reference(RefLang::Slang);
        assert!(slang.contains("float4x4 previous_view_projection_matrix;"));
        assert!(slang.contains("ConstantBuffer<Camera> camera;"));
    }

    #[test]
    fn task_matcher_parses_short_diagnostics() {
        let tasks = tasks_json();
        let regex = tasks["tasks"][0]["problemMatcher"]["pattern"]["regexp"]
            .as_str()
            .unwrap();
        // Spot-check the shape without a regex crate: the short printer's
        // output is `path:line:col: severity: message`.
        assert!(regex.starts_with("^(.+?):(\\d+):(\\d+): (error|warning|note): "));
        let snippets: Value = serde_json::from_str(SNIPPETS).expect("snippets are valid JSON");
        assert!(snippets.as_object().unwrap().len() >= 8);
    }
}
