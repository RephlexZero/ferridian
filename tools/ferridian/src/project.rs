//! Where things are: the pack being worked on, its two halves, its tool
//! state, and the Ferridian checkout that can launch a game for it.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};

/// A shader pack on disk. Either half may be absent: a geometry-only pack has
/// no `pack.toml`, a post-only pack no `resourcepack/`.
#[derive(Debug, Clone)]
pub struct Pack {
    pub root: PathBuf,
}

impl Pack {
    /// The pack at `dir`, or (with no argument) the nearest pack at or above
    /// the working directory, so every command works from anywhere inside a
    /// pack.
    pub fn discover(dir: Option<&Path>) -> anyhow::Result<Pack> {
        if let Some(dir) = dir {
            let root = fs::canonicalize(dir)
                .with_context(|| format!("no such pack directory: {}", dir.display()))?;
            if !Pack::looks_like_pack(&root) {
                bail!(
                    "{} is not a Ferridian pack (no pack.toml and no resourcepack/pack.mcmeta); \
                     `ferridian new <name>` makes one",
                    root.display()
                );
            }
            return Ok(Pack { root });
        }
        let cwd = env::current_dir().context("reading the working directory")?;
        let mut at = Some(cwd.as_path());
        while let Some(dir) = at {
            if Pack::looks_like_pack(dir) {
                return Ok(Pack {
                    root: dir.to_owned(),
                });
            }
            at = dir.parent();
        }
        bail!(
            "not inside a Ferridian pack (looked for pack.toml or resourcepack/pack.mcmeta from {} up); \
             pass the pack directory, or `ferridian new <name>` to make one",
            cwd.display()
        )
    }

    pub fn looks_like_pack(dir: &Path) -> bool {
        dir.join("pack.toml").is_file() || dir.join("resourcepack/pack.mcmeta").is_file()
    }

    /// `pack.toml`, if the pack has a post chain.
    pub fn manifest(&self) -> Option<PathBuf> {
        Some(self.root.join("pack.toml")).filter(|path| path.is_file())
    }

    /// `resourcepack/`, if the pack has a geometry stage.
    pub fn resourcepack(&self) -> Option<PathBuf> {
        Some(self.root.join("resourcepack")).filter(|path| path.join("pack.mcmeta").is_file())
    }

    /// Where `ferridian build` writes the artifact the Vulkan layer loads.
    pub fn build_dir(&self) -> PathBuf {
        self.root.join("build")
    }

    /// Tool state: caches, the debug selection, the dev channel, captures.
    /// Never part of the pack itself (`ferridian new` gitignores it).
    pub fn state_dir(&self) -> PathBuf {
        self.root.join(".ferridian")
    }

    /// The directory the CLI and a running game talk through.
    pub fn dev_dir(&self) -> PathBuf {
        self.state_dir().join("dev")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.state_dir().join("cache")
    }

    /// The pack's `settings.glsl`, where its knobs (and `DEBUG_VIEW`) live.
    pub fn settings_glsl(&self) -> Option<PathBuf> {
        let rp = self.resourcepack()?;
        let assets = rp.join("assets");
        for entry in fs::read_dir(&assets).ok()?.flatten() {
            let candidate = entry.path().join("shaders/include/settings.glsl");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    /// `path` relative to the pack root when it is inside it.
    pub fn relative<'a>(&self, path: &'a Path) -> &'a Path {
        path.strip_prefix(&self.root).unwrap_or(path)
    }
}

/// The Ferridian checkout: the shim, the Vulkan layer, the dev save.
#[derive(Debug, Clone)]
pub struct Repo {
    pub root: PathBuf,
}

impl Repo {
    /// `$FERRIDIAN_HOME`, else the checkout containing the pack or the
    /// working directory, else the checkout this binary was built from
    /// (`cargo install --path tools/ferridian` bakes its path in), as long
    /// as it still is one.
    pub fn discover(pack: Option<&Pack>) -> anyhow::Result<Repo> {
        if let Some(home) = env::var_os("FERRIDIAN_HOME") {
            let root = PathBuf::from(home);
            if Repo::looks_like_repo(&root) {
                return Ok(Repo { root });
            }
            bail!("{}", no_checkout());
        }
        let mut starts = Vec::new();
        if let Some(pack) = pack {
            starts.push(pack.root.clone());
        }
        if let Ok(cwd) = env::current_dir() {
            starts.push(cwd);
        }
        for start in starts {
            let mut at = Some(start.as_path());
            while let Some(dir) = at {
                if Repo::looks_like_repo(dir) {
                    return Ok(Repo {
                        root: dir.to_owned(),
                    });
                }
                at = dir.parent();
            }
        }
        let built_from = built_from();
        if Repo::looks_like_repo(&built_from) {
            return Ok(Repo {
                root: fs::canonicalize(&built_from).unwrap_or(built_from),
            });
        }
        bail!("{}", no_checkout())
    }

    /// How `discover` found this checkout, for `doctor`.
    pub fn found_by(&self) -> &'static str {
        let same = |a: &Path, b: &Path| {
            fs::canonicalize(a)
                .ok()
                .is_some_and(|a| fs::canonicalize(b).ok() == Some(a))
        };
        if env::var_os("FERRIDIAN_HOME").is_some() {
            "from FERRIDIAN_HOME"
        } else if same(&self.root, &built_from()) {
            "the one this ferridian was built from"
        } else {
            "contains the pack or the working directory"
        }
    }

    pub fn looks_like_repo(dir: &Path) -> bool {
        dir.join("shim/settings.gradle.kts").is_file()
    }

    pub fn minecraft_version(&self) -> anyhow::Result<String> {
        let path = self.root.join("shim/gradle.properties");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        text.lines()
            .find_map(|line| line.strip_prefix("minecraft_version="))
            .map(|v| v.trim().to_owned())
            .with_context(|| format!("no minecraft_version in {}", path.display()))
    }

    /// The pinned Slang version (`ci/mesa.Dockerfile`'s `SLANG_VERSION`).
    pub fn slang_version(&self) -> Option<String> {
        let text = fs::read_to_string(self.root.join("ci/mesa.Dockerfile")).ok()?;
        text.lines()
            .find_map(|line| line.trim().strip_prefix("ARG SLANG_VERSION="))
            .map(|v| v.trim().to_owned())
    }

    pub fn target_dir(&self) -> PathBuf {
        env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| self.root.join("target"))
    }

    pub fn layer_lib(&self) -> PathBuf {
        self.target_dir().join("release/libferridian_vk_layer.so")
    }

    pub fn variants_file(&self) -> PathBuf {
        self.root.join("tools/shader-variants.toml")
    }

    /// The Loom-cached client jar vanilla shaders come out of.
    pub fn client_jar(&self) -> anyhow::Result<PathBuf> {
        let version = self.minecraft_version()?;
        let gradle = match env::var_os("GRADLE_USER_HOME") {
            Some(dir) => PathBuf::from(dir),
            None => home()?.join(".gradle"),
        };
        Ok(gradle.join(format!("caches/fabric-loom/{version}/minecraft-client.jar")))
    }

    /// The game's run directory (`shim/fabric/run`), where the dev save is.
    pub fn run_dir(&self) -> PathBuf {
        self.root.join("shim/fabric/run")
    }

    /// The save `dev` and `capture` open (`--quickPlaySingleplayer`).
    pub fn dev_save(&self) -> PathBuf {
        self.run_dir().join("saves/New World")
    }
}

/// How to make the dev save when there's none to copy: the game can't make
/// it by itself, but it gets you to the screen that does.
pub const MAKE_DEV_SAVE: &str = "run `ferridian dev`; the game opens on \"Failed to Quick Play\": \
     click Back to World List, then Create New World (it's already named \"New World\"), \
     and from then on `dev` and `capture` open it";

impl Repo {}

/// The checkout this binary was compiled in (`tools/ferridian/../..`).
pub fn built_from() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| manifest.join("../.."), Path::to_owned)
}

/// Why no checkout was found, and what to do about it. Commands that need
/// one (vanilla's shaders, the game) say this.
pub fn no_checkout() -> String {
    if let Some(home) = env::var_os("FERRIDIAN_HOME") {
        return format!(
            "FERRIDIAN_HOME={} is not a Ferridian checkout (no shim/settings.gradle.kts); \
             point it at your clone of the ferridian repository, or unset it",
            Path::new(&home).display()
        );
    }
    format!(
        "no Ferridian checkout found: none contains the pack or the working directory, and this \
         ferridian was built from {}, which isn't one any more. Reinstall it from your clone \
         (`cargo install --path tools/ferridian`) or set FERRIDIAN_HOME to the clone",
        built_from().display()
    )
}

pub fn home() -> anyhow::Result<PathBuf> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .context("HOME is not set")
}

/// Per-user tool cache (`$XDG_CACHE_HOME/ferridian`), where `doctor --fix`
/// installs the pinned slangc.
pub fn user_cache() -> anyhow::Result<PathBuf> {
    Ok(env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .map_or_else(|| home().map(|h| h.join(".cache")), Ok)?
        .join("ferridian"))
}

/// Find an executable on `PATH`.
pub fn which(name: &str) -> Option<PathBuf> {
    env::var_os("PATH").and_then(|paths| {
        env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cargo install --path tools/ferridian` finds its checkout with no
    /// FERRIDIAN_HOME through the path baked in here.
    #[test]
    fn built_from_is_the_checkout() {
        let root = built_from();
        assert!(Repo::looks_like_repo(&root), "{}", root.display());
        assert!(!root.components().any(|c| c.as_os_str() == ".."));
    }
}
