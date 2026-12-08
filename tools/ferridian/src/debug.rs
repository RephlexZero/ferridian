//! Runtime debug views, without editing the pack.
//!
//! Geometry: the pack's `DEBUG_VIEW` define (shadow term, normals,
//! lightmap, material ids…) is overridden through the dev channel; the shim
//! injects it into every Ferridian pipeline and reloads the shaders. The
//! pack only has to guard its default with `#ifndef DEBUG_VIEW`.
//!
//! Post chain: any named resource (an AO history, a bloom mip, the exposure
//! value, the AA history…) is shown fullscreen by splicing a generated
//! passthrough pass in front of the swapchain at build time. The selection
//! lives in `.ferridian/debug.toml`, so `ferridian dev`'s watcher (or the
//! command itself, with no dev session) rebuilds and the layer hot-swaps it.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, bail};
use ferridian_pack_format::{Filter, IntermediateFormat, PackManifest, PassDecl, PassKind, Scale};
use serde::{Deserialize, Serialize};

use crate::project::Pack;

/// One value of the pack's `DEBUG_VIEW`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GeometryView {
    pub value: u32,
    /// Slug: `shadow-visibility`.
    pub name: String,
    /// As written: `shadow visibility (top-left inset)`.
    pub label: String,
}

/// Read the `DEBUG_VIEW` values from the comment block right above
/// `#define DEBUG_VIEW` in `settings.glsl`: `0 normal, 1 shadow visibility,
/// 2 shadow map depth (top-left inset), …`.
pub fn geometry_views(settings: &str) -> Vec<GeometryView> {
    let lines: Vec<&str> = settings.lines().collect();
    let Some(define) = lines.iter().position(|l| {
        let t = l.trim_start();
        t.starts_with("#define") && t.split_whitespace().nth(1) == Some("DEBUG_VIEW")
    }) else {
        return Vec::new();
    };
    // The comment block directly above (stopping at a non-comment line),
    // plus any trailing comment on the define itself.
    let mut text = String::new();
    let mut start = define;
    while start > 0 {
        let previous = lines[start - 1].trim_start();
        if previous.starts_with("//")
            || (previous.starts_with("#ifndef DEBUG_VIEW") && start == define)
        {
            start -= 1;
        } else {
            break;
        }
    }
    for line in &lines[start..define] {
        if let Some(comment) = line.trim_start().strip_prefix("//") {
            text.push_str(comment);
            text.push(' ');
        }
    }
    if let Some((_, trailing)) = lines[define].split_once("//") {
        text.push_str(trailing);
    }
    parse_view_list(&text)
}

fn parse_view_list(text: &str) -> Vec<GeometryView> {
    // Split on `<number> ` boundaries: each value is a number followed by a
    // label running to the next `, <number>` or the end.
    let mut views = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut starts = Vec::new();
    while i < chars.len() {
        let at_boundary = i == 0 || !chars[i - 1].is_alphanumeric() && chars[i - 1] != '.';
        if chars[i].is_ascii_digit() && at_boundary {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j < chars.len()
                && chars[j] == ' '
                && j + 1 < chars.len()
                && chars[j + 1].is_alphabetic()
            {
                starts.push((i, j));
            }
            i = j;
        } else {
            i += 1;
        }
    }
    for (index, &(number_start, number_end)) in starts.iter().enumerate() {
        let label_end = starts.get(index + 1).map_or(chars.len(), |next| next.0);
        let value: u32 = chars[number_start..number_end]
            .iter()
            .collect::<String>()
            .parse()
            .unwrap_or(0);
        let label: String = chars[number_end + 1..label_end].iter().collect();
        let label = label
            .trim()
            .trim_end_matches([',', '.', ';'])
            .trim()
            .to_owned();
        let plain: String = label.split('(').next().unwrap_or(&label).trim().to_owned();
        let name = plain
            .chars()
            .map(|c| {
                if c.is_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect::<String>()
            .split('-')
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("-");
        if !name.is_empty() && !views.iter().any(|v: &GeometryView| v.value == value) {
            views.push(GeometryView { value, name, label });
        }
    }
    views
}

/// Resolve `ferridian debug view <arg>`: a number, a name, or a unique
/// name prefix.
pub fn resolve_view(views: &[GeometryView], arg: &str) -> anyhow::Result<u32> {
    if let Ok(value) = arg.parse::<u32>() {
        return Ok(value);
    }
    if matches!(arg, "off" | "none" | "normal") {
        return Ok(0);
    }
    let wanted = arg.to_ascii_lowercase().replace([' ', '_'], "-");
    if let Some(exact) = views.iter().find(|v| v.name == wanted) {
        return Ok(exact.value);
    }
    let matches: Vec<&GeometryView> = views
        .iter()
        .filter(|v| v.name.starts_with(&wanted) || v.name.contains(&wanted))
        .collect();
    match matches.as_slice() {
        [one] => Ok(one.value),
        [] => bail!(
            "no DEBUG_VIEW called {arg:?}; the pack declares: {}",
            views
                .iter()
                .map(|v| format!("{} {}", v.value, v.name))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        many => bail!(
            "{arg:?} is ambiguous: {}",
            many.iter()
                .map(|v| v.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// How the post debug pass maps a resource to colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum, Default)]
#[serde(rename_all = "lowercase")]
pub enum ShowMode {
    /// Pick from the resource: depth for depth, red-as-grey for one-channel
    /// formats, colour otherwise.
    #[default]
    Auto,
    Rgb,
    R,
    G,
    B,
    A,
    /// Reversed-Z depth, log-scaled so near and far both read.
    Depth,
}

/// The post debug selection, `.ferridian/debug.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostSelection {
    pub resource: String,
    #[serde(default)]
    pub mode: ShowMode,
    #[serde(default = "unit")]
    pub gain: f32,
    /// Left half the final image, right half the resource.
    #[serde(default)]
    pub split: bool,
}

fn unit() -> f32 {
    1.0
}

impl PostSelection {
    pub fn path(pack: &Pack) -> std::path::PathBuf {
        pack.state_dir().join("debug.toml")
    }

    pub fn load(pack: &Pack) -> Option<PostSelection> {
        toml::from_str(&fs::read_to_string(PostSelection::path(pack)).ok()?).ok()
    }

    pub fn save(&self, pack: &Pack) -> anyhow::Result<()> {
        fs::create_dir_all(pack.state_dir())?;
        fs::write(PostSelection::path(pack), toml::to_string(self)?)?;
        Ok(())
    }

    pub fn clear(pack: &Pack) -> anyhow::Result<bool> {
        match fs::remove_file(PostSelection::path(pack)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.into()),
        }
    }
}

pub const DEBUG_PASS: &str = "ferridian_debug_show";
pub const DEBUG_FINAL: &str = "ferridian_debug_final";
const DEBUG_SHADER: &str = ".ferridian/gen/debug_show.slang";

/// Every resource a pass can read: builtins, outputs, mip levels and whole
/// chains, history reads, textures. With the format of each, where known.
pub fn resources(manifest: &PackManifest) -> Vec<(String, Option<IntermediateFormat>)> {
    let mut out: Vec<(String, Option<IntermediateFormat>)> = vec![
        ("game_color".to_owned(), None),
        ("game_depth".to_owned(), None),
    ];
    let mut seen: BTreeSet<String> = out.iter().map(|(n, _)| n.clone()).collect();
    let mut push = |name: String, format: Option<IntermediateFormat>, out: &mut Vec<_>| {
        if seen.insert(name.clone()) {
            out.push((name, format));
        }
    };
    let mut chain_format = std::collections::BTreeMap::new();
    for pass in &manifest.passes {
        for (chain, &levels) in &pass.mips {
            chain_format.insert(chain.clone(), pass.format);
            push(format!("{chain}_mips"), Some(pass.format), &mut out);
            for level in 1..levels {
                push(format!("{chain}_mip{level}"), Some(pass.format), &mut out);
            }
        }
    }
    for pass in &manifest.passes {
        for output in &pass.outputs {
            if output == "swapchain" {
                continue;
            }
            let format = chain_format
                .iter()
                .find(|(chain, _)| output.starts_with(&format!("{chain}_mip")))
                .map(|(_, f)| *f)
                .unwrap_or(pass.format);
            push(output.clone(), Some(format), &mut out);
        }
        for history in &pass.history {
            push(format!("prev_{history}"), Some(pass.format), &mut out);
        }
    }
    for texture in &manifest.textures {
        push(texture.name.clone(), None, &mut out);
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Rewrite `manifest` so the swapchain shows `selection.resource`: the pass
/// that wrote `swapchain` now writes an intermediate, and a generated pass
/// reads it (so it is still computed and can be split-screened) plus the
/// selected resource, and writes `swapchain`.
pub fn splice(
    pack: &Pack,
    mut manifest: PackManifest,
    selection: &PostSelection,
) -> anyhow::Result<PackManifest> {
    let known = resources(&manifest);
    let Some((_, format)) = known.iter().find(|(name, _)| *name == selection.resource) else {
        bail!(
            "{:?} is not a resource of this pack; `ferridian debug list` shows them",
            selection.resource
        );
    };
    let writer = manifest
        .passes
        .iter_mut()
        .find(|pass| pass.outputs.iter().any(|o| o == "swapchain"))
        .context("no pass writes swapchain")?;
    for output in &mut writer.outputs {
        if output == "swapchain" {
            *output = DEBUG_FINAL.to_owned();
        }
    }
    let mode = match selection.mode {
        ShowMode::Auto
            if selection.resource == "game_depth" || selection.resource.ends_with("depth") =>
        {
            ShowMode::Depth
        }
        ShowMode::Auto => match format {
            Some(IntermediateFormat::R8Unorm | IntermediateFormat::R16Float) => ShowMode::R,
            _ => ShowMode::Rgb,
        },
        other => other,
    };
    let gen_dir = pack.state_dir().join("gen");
    fs::create_dir_all(&gen_dir)?;
    let shader = debug_shader(&selection.resource, mode, selection.gain, selection.split);
    write_if_changed(&pack.root.join(DEBUG_SHADER), &shader)?;
    let mut filters = std::collections::BTreeMap::new();
    if selection.resource != "game_depth" {
        filters.insert(selection.resource.clone(), Filter::Linear);
    }
    manifest.passes.push(PassDecl {
        name: DEBUG_PASS.to_owned(),
        kind: PassKind::Graphics,
        shader: DEBUG_SHADER.to_owned(),
        inputs: vec![DEBUG_FINAL.to_owned(), selection.resource.clone()],
        outputs: vec!["swapchain".to_owned()],
        filters,
        scale: Scale::Full,
        format: IntermediateFormat::Rgba16Float,
        history: Vec::new(),
        mips: Default::default(),
    });
    // Round-trip through the validator: a bad splice is our bug, and should
    // say so here rather than inside the game.
    let text = manifest.to_toml_string();
    PackManifest::from_toml_str(&text).context("the spliced debug manifest does not validate")
}

fn write_if_changed(path: &Path, contents: &str) -> anyhow::Result<()> {
    if fs::read_to_string(path).ok().as_deref() != Some(contents) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, contents)?;
    }
    Ok(())
}

fn debug_shader(resource: &str, mode: ShowMode, gain: f32, split: bool) -> String {
    let sample = if resource.ends_with("_mips") {
        format!("{resource}.SampleLevel(uv, 0.0)")
    } else {
        format!("{resource}.Sample(uv)")
    };
    let map = match mode {
        ShowMode::Rgb | ShowMode::Auto => "v.rgb",
        ShowMode::R => "v.rrr",
        ShowMode::G => "v.ggg",
        ShowMode::B => "v.bbb",
        ShowMode::A => "v.aaa",
        // Reversed-Z: 1 at the near plane, toward 0 far away. log2 spreads
        // ~16 octaves of distance across the grey ramp.
        ShowMode::Depth => "(1.0 - saturate(log2(max(v.r, 1e-7)) / -16.0)).xxx",
    };
    format!(
        r#"// GENERATED by `ferridian debug show {resource}`: do not edit.
// Shows `{resource}` fullscreen{split_note}. Clear with `ferridian debug off`.

struct VsOut
{{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
}};

[shader("vertex")]
VsOut vs_main(uint vertexId: SV_VertexID)
{{
    VsOut output;
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    output.uv = uv;
    return output;
}}

[[vk::binding(0, 0)]]
Sampler2D {final_name};
[[vk::binding(1, 0)]]
Sampler2D {resource};

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target
{{
    float2 uv = input.uv;
    float4 final_color = {final_name}.Sample(uv);
    // Both bindings must survive slangc's dead-binding stripping, or the
    // engine rejects the pass (an unbound declared input).
    if ({split} || uv.x < -1.0)
    {{
        if (uv.x < 0.5)
            return final_color;
        if (uv.x < 0.502)
            return float4(1.0, 0.0, 1.0, 1.0);
    }}
    float4 v = {sample};
    float3 shown = {map} * {gain:.6};
    // NaN and infinity read as magenta and cyan, so a broken value is never
    // mistaken for black or white.
    if (any(isnan(shown)))
        return float4(1.0, 0.0, 1.0, 1.0);
    if (any(isinf(shown)))
        return float4(0.0, 1.0, 1.0, 1.0);
    return float4(saturate(shown), 1.0);
}}
"#,
        final_name = DEBUG_FINAL,
        split = if split { "true" } else { "false" },
        split_note = if split {
            " (right half; left half is the final image)"
        } else {
            ""
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const FERROUS_COMMENT: &str = "// 0 normal, 1 shadow visibility, 2 shadow map depth (top-left inset),\n// 3 normals, 4 lightmap (r = block, g = sky), 5 material id.\n#ifndef DEBUG_VIEW\n#define DEBUG_VIEW            0\n#endif\n";

    #[test]
    fn views_from_the_settings_comment() {
        let views = geometry_views(FERROUS_COMMENT);
        let names: Vec<(u32, &str)> = views.iter().map(|v| (v.value, v.name.as_str())).collect();
        assert_eq!(
            names,
            vec![
                (0, "normal"),
                (1, "shadow-visibility"),
                (2, "shadow-map-depth"),
                (3, "normals"),
                (4, "lightmap"),
                (5, "material-id"),
            ]
        );
        assert_eq!(views[4].label, "lightmap (r = block, g = sky)");
    }

    #[test]
    fn view_names_resolve() {
        let views = geometry_views(FERROUS_COMMENT);
        assert_eq!(resolve_view(&views, "3").unwrap(), 3);
        assert_eq!(resolve_view(&views, "lightmap").unwrap(), 4);
        assert_eq!(resolve_view(&views, "material").unwrap(), 5);
        assert_eq!(resolve_view(&views, "off").unwrap(), 0);
        assert!(resolve_view(&views, "shadow").is_err(), "ambiguous");
        assert!(resolve_view(&views, "bogus").is_err());
    }
}
