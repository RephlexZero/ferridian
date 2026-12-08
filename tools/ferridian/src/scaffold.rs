//! `ferridian new`: a pack that compiles, runs and teaches. Both halves, a
//! comment on everything an author touches first, editor setup, and the
//! contract-generated includes.

use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

use anyhow::{Context, bail};

use crate::editor;
use crate::project::{Pack, Repo};

const INCLUDE: &str = "resourcepack/assets/ferridian/shaders/include";

macro_rules! template {
    ($path:literal) => {
        ($path, include_str!(concat!("../template/", $path)))
    };
}

const TEMPLATES: &[(&str, &str)] = &[
    template!("README.md"),
    template!("pack.toml"),
    template!("shots.toml"),
    template!("shaders/fullscreen.slang"),
    template!("shaders/grade.slang"),
    template!("resourcepack/pack.mcmeta"),
    template!("resourcepack/assets/ferridian/shaders/include/settings.glsl"),
    template!("resourcepack/assets/ferridian/shaders/include/shadow.glsl"),
    template!("resourcepack/assets/ferridian/shaders/include/sodium.glsl"),
    template!("resourcepack/assets/ferridian/shaders/include/terrain_fragment.glsl"),
    template!("resourcepack/assets/minecraft/shaders/core/terrain.vsh"),
    template!("resourcepack/assets/minecraft/shaders/core/terrain.fsh"),
    template!("resourcepack/assets/minecraft/shaders/core/ferridian_shadow.vsh"),
    template!("resourcepack/assets/minecraft/shaders/core/ferridian_shadow.fsh"),
    template!("resourcepack/assets/minecraft/shaders/core/ferridian_entity_shadow.vsh"),
    template!("resourcepack/assets/minecraft/shaders/core/ferridian_entity_shadow.fsh"),
    template!("resourcepack/assets/sodium/shaders/blocks/block_layer_opaque.vsh"),
    template!("resourcepack/assets/sodium/shaders/blocks/block_layer_opaque.fsh"),
    template!("resourcepack/assets/sodium/shaders/blocks/ferridian_shadow.vsh"),
    template!("resourcepack/assets/sodium/shaders/blocks/ferridian_shadow.fsh"),
];

/// A pack name: what the directory is called, if it's a usable identifier.
pub fn pack_name(path: &Path) -> anyhow::Result<String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .context("the pack needs a directory name")?;
    let ok = !name.is_empty()
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !ok {
        bail!(
            "{name:?} can't be a pack name: use letters, digits, '-' and '_' (it names the directory and the pack)"
        );
    }
    Ok(name)
}

/// Every file of a new pack named `name`, relative to its root.
pub fn files(name: &str, author: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = TEMPLATES
        .iter()
        .map(|(path, text)| {
            (
                path.to_string(),
                text.replace("{{name}}", name).replace("{{author}}", author),
            )
        })
        .collect();
    out.push((
        ".gitignore".into(),
        include_str!("../template/gitignore").to_owned(),
    ));
    out.push((format!("{INCLUDE}/uniforms.glsl"), editor::uniforms_glsl()));
    out.push((format!("{INCLUDE}/material.glsl"), editor::material_glsl()));
    out.push(("shaders/camera.slang".into(), editor::camera_slang()));
    out
}

fn author() -> String {
    Command::new("git")
        .args(["config", "user.name"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().replace('"', "'"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "you".to_owned())
}

pub fn new(path: &Path, with_editor: bool) -> anyhow::Result<ExitCode> {
    let name = pack_name(path)?;
    if path.exists()
        && fs::read_dir(path)
            .map(|mut d| d.next().is_some())
            .unwrap_or(true)
    {
        bail!(
            "{} already exists and isn't empty; pick a new directory",
            path.display()
        );
    }
    for (relative, contents) in files(&name, &author()) {
        let target = path.join(&relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, contents).with_context(|| format!("writing {}", target.display()))?;
    }
    let pack = Pack::discover(Some(path))?;
    let repo = Repo::discover(Some(&pack)).ok();
    println!("created {} ({})", name, pack.root.display());
    println!(
        "  geometry  resourcepack/   terrain shaders with sun shadows; knobs in settings.glsl"
    );
    println!("  post      pack.toml       one `grade` pass (shaders/grade.slang)");
    if with_editor {
        editor::write(&pack, repo.as_ref(), false)?;
    } else {
        editor::write_reference(&pack)?;
    }
    println!();
    println!("next:");
    println!("  cd {}", path.display());
    println!("  ferridian check    # compile both halves offline");
    println!("  ferridian dev      # launch the game; edits reload as you save");
    if repo.is_none() {
        println!(
            "\n`check` and `dev` need a Ferridian checkout for vanilla's shaders and the game.\n{}",
            crate::project::no_checkout()
        );
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(pack_name(Path::new("/x/my-pack")).unwrap(), "my-pack");
        assert!(pack_name(Path::new("/x/my pack")).is_err());
        assert!(pack_name(Path::new("/x/-flag")).is_err());
    }

    #[test]
    fn files_are_filled_in() {
        let files = files("glow", "Ada");
        let manifest = &files.iter().find(|(p, _)| p == "pack.toml").unwrap().1;
        assert!(manifest.contains("name = \"glow\"") && manifest.contains("\"Ada\""));
        ferridian_pack_format::PackManifest::from_toml_str(manifest)
            .expect("the template manifest validates");
        for (path, text) in &files {
            assert!(!text.contains("{{"), "{path} has an unfilled placeholder");
        }
        let settings = &files
            .iter()
            .find(|(p, _)| p.ends_with("settings.glsl"))
            .unwrap()
            .1;
        let views = crate::debug::geometry_views(settings);
        assert_eq!(views.len(), 5);
        assert_eq!(crate::debug::resolve_view(&views, "normals").unwrap(), 2);
    }
}
