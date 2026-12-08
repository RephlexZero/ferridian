//! Consuming compiled pack artifacts, including hot reload (M3).
//!
//! The producer half lives in `ferridian-pack-compiler::serve`: every
//! successful `packc serve` rebuild writes the artifact files and *then*
//! atomically renames a new monotonic value into `<out>/generation`. This
//! module is the consumer: [`PackWatcher::poll`] notices a generation bump,
//! loads the artifact directory (manifest + one SPIR-V module per pass), and
//! re-derives the execution schedule from the dependency graph.
//!
//! Artifacts are untrusted input (packs get downloaded), so loading validates
//! everything it touches: the manifest structurally (via `pack-format`), the
//! graph for cycles/conflicts, and each module for SPIR-V shape. File I/O
//! lives only in [`load_pack`]/[`PackWatcher`]; unit tests stay pure so the
//! crate remains Miri-able (the I/O paths are covered by `tests/reload.rs`,
//! which Miri skips).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

// Re-exported so device-side executors (`ferridian-vk-rt`) can hold and
// pass around decoded texture data without a direct `pack-format`
// dependency — the same reuse the `exec` module already does for
// `Filter`/`ColorSpace`.
pub use ferridian_pack_format::texture::DecodedTexture;
// Likewise, so the compositor can encode live constant overrides.
pub use ferridian_pack_format::ConstantDecl;

use ferridian_pack_format::texture;
use ferridian_pack_format::{
    ManifestError, MipView, PackManifest, PassKind as ManifestPassKind, declared_mip_chains,
    history_read_name, mip_level_name, mip_ref,
};

use crate::{GraphError, PassGraph, PassKind, PassNode, ResourceId};

/// First word of every valid SPIR-V module (little-endian on disk).
const SPIRV_MAGIC: u32 = 0x0723_0203;

#[derive(Debug, thiserror::Error)]
pub enum ReloadError {
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error("pass {pass}: module is {len} bytes, not a whole number of SPIR-V words")]
    TruncatedSpirv { pass: String, len: usize },
    #[error("pass {pass}: module does not start with the SPIR-V magic number")]
    BadSpirvMagic { pass: String },
    #[error("texture {name}: {source}")]
    Texture {
        name: String,
        source: texture::TextureError,
    },
    #[error(
        "texture {name}: manifest declares {declared:?} but the artifact's own container says {stored:?} — the artifact is inconsistent with itself"
    )]
    TextureColorSpaceMismatch {
        name: String,
        declared: texture::ColorSpace,
        stored: texture::ColorSpace,
    },
}

/// A pass's SPIR-V, split by shader stage — a module mixing vertex and
/// fragment (or any two stages) is exactly the shape GPU-assisted validation
/// can't instrument, so the artifact never ships one; `packc build` compiles
/// each stage to its own module (`ferridian_pack_compiler::compile_pack`).
#[derive(Debug, Clone)]
pub enum PassModules {
    Graphics {
        vertex: Vec<u32>,
        fragment: Vec<u32>,
    },
    Compute {
        compute: Vec<u32>,
    },
}

/// A fully loaded pack artifact, ready to hand to the render graph.
#[derive(Debug)]
pub struct LoadedPack {
    /// The `generation` value this load corresponds to.
    pub generation: u64,
    pub manifest: PackManifest,
    /// Indices into `manifest.passes` in execution order (writers before
    /// readers) — re-derived from the graph, not manifest declaration order.
    pub execution_order: Vec<usize>,
    /// Stage modules per pass name.
    pub modules: BTreeMap<String, PassModules>,
    /// Decoded texture assets per declared texture name (`manifest.textures`
    /// re-read and re-validated from the artifact's own `<name>.texture`
    /// container — never trusted just because `packc` once wrote it).
    pub textures: BTreeMap<String, DecodedTexture>,
}

/// Build the engine pass graph from a validated manifest. Declared texture
/// assets are registered as externally-available reads (like the builtins)
/// — nothing in the graph ever writes one. A history read (`prev_<name>`,
/// for every `<name>` some pass declares in its own `history`) is
/// registered the same way and for the same reason: it's satisfied by *last*
/// frame's write, never *this* frame's schedule, so from this graph's point
/// of view it's exactly as unconditionally-available as a builtin. This is
/// what keeps a history resource — read and written in the same frame by
/// construction — from ever reaching [`PassGraph::execution_order`]'s
/// cycle/dependency logic as anything other than two ordinary, unrelated
/// resource names: the write side (`ao_accum`) goes through the normal
/// single-writer path below, and the read side (`prev_ao_accum`) never
/// creates a dependency edge back to that writer at all.
pub fn graph_from_manifest(manifest: &PackManifest) -> PassGraph {
    let mut graph = PassGraph::new();
    for texture in &manifest.textures {
        graph.add_external(texture.name.clone());
    }
    for pass in &manifest.passes {
        for name in &pass.history {
            graph.add_external(history_read_name(name));
        }
    }
    // A whole-chain read (`bloom_mips`) is a read of every level, so it is
    // scheduled after the writer of each one; every level is its own
    // resource node, which is what keeps a pyramid's passes single-writer.
    let chains = declared_mip_chains(manifest);
    for pass in &manifest.passes {
        let mut reads = Vec::with_capacity(pass.inputs.len());
        for input in &pass.inputs {
            match mip_ref(input) {
                (base, MipView::Chain) => {
                    let levels = chains.get(base).copied().unwrap_or(1);
                    reads.extend((0..levels).map(|level| ResourceId(mip_level_name(base, level))));
                }
                _ => reads.push(ResourceId(input.clone())),
            }
        }
        graph.add_pass(PassNode {
            name: pass.name.clone(),
            kind: match pass.kind {
                ManifestPassKind::Graphics => PassKind::Graphics,
                ManifestPassKind::Compute => PassKind::Compute,
            },
            reads,
            writes: pass.outputs.iter().cloned().map(ResourceId).collect(),
        });
    }
    graph
}

/// Decode an on-disk SPIR-V module into words, rejecting anything that is
/// not plausibly SPIR-V before it gets near a driver.
pub fn words_from_spirv_bytes(pass: &str, bytes: &[u8]) -> Result<Vec<u32>, ReloadError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(ReloadError::TruncatedSpirv {
            pass: pass.to_owned(),
            len: bytes.len(),
        });
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return Err(ReloadError::BadSpirvMagic {
            pass: pass.to_owned(),
        });
    }
    Ok(words)
}

/// Load one artifact directory as published by `packc build`/`serve`:
/// `manifest.toml` plus `<pass>.spv` per declared pass.
pub fn load_pack(out_dir: &Path, generation: u64) -> Result<LoadedPack, ReloadError> {
    let io_err = |path: &Path, source| ReloadError::Io {
        path: path.to_owned(),
        source,
    };
    let manifest_path = out_dir.join("manifest.toml");
    let text = fs::read_to_string(&manifest_path).map_err(|e| io_err(&manifest_path, e))?;
    // `from_toml_str` validates structurally, including that pass names are
    // benign single path components — which is what makes the join below safe
    // on an untrusted artifact.
    let manifest = PackManifest::from_toml_str(&text)?;
    let execution_order = graph_from_manifest(&manifest).execution_order()?;

    let mut modules = BTreeMap::new();
    for pass in &manifest.passes {
        let read_stage = |stage: &str| -> Result<Vec<u32>, ReloadError> {
            let spv_path = out_dir.join(format!("{}.{stage}.spv", pass.name));
            let bytes = fs::read(&spv_path).map_err(|e| io_err(&spv_path, e))?;
            words_from_spirv_bytes(&pass.name, &bytes)
        };
        let pass_modules = match pass.kind {
            ManifestPassKind::Graphics => PassModules::Graphics {
                vertex: read_stage("vertex")?,
                fragment: read_stage("fragment")?,
            },
            ManifestPassKind::Compute => PassModules::Compute {
                compute: read_stage("compute")?,
            },
        };
        modules.insert(pass.name.clone(), pass_modules);
    }

    let mut textures = BTreeMap::new();
    for decl in &manifest.textures {
        let texture_path = out_dir.join(format!("{}.texture", decl.name));
        let bytes = fs::read(&texture_path).map_err(|e| io_err(&texture_path, e))?;
        // Re-parsed and re-bounds-checked here, never trusted just because
        // `packc` once wrote it — the artifact is untrusted input the same
        // way `reflection.toml`/`.spv` are (a pack directory is something
        // someone downloaded, and this file could have been swapped out
        // after the honest build that produced everything next to it).
        let decoded = texture::decode(&bytes).map_err(|source| ReloadError::Texture {
            name: decl.name.clone(),
            source,
        })?;
        if decoded.color_space != decl.color_space {
            return Err(ReloadError::TextureColorSpaceMismatch {
                name: decl.name.clone(),
                declared: decl.color_space,
                stored: decoded.color_space,
            });
        }
        textures.insert(decl.name.clone(), decoded);
    }

    Ok(LoadedPack {
        generation,
        manifest,
        execution_order,
        modules,
        textures,
    })
}

/// Read the published generation, `None` if never published (or unreadable —
/// both mean "artifact not ready yet"). Format contract: the decimal value
/// written by `ferridian-pack-compiler::serve::write_generation`; the
/// `tests/reload.rs` round-trip pins the two ends together.
fn read_generation(out_dir: &Path) -> Option<u64> {
    fs::read_to_string(out_dir.join("generation"))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Polls an artifact directory and reloads when the producer publishes a new
/// generation. One `poll` call per frame (or timer tick) is the intended use.
#[derive(Debug)]
pub struct PackWatcher {
    out_dir: PathBuf,
    last_seen: Option<u64>,
}

impl PackWatcher {
    pub fn new(out_dir: impl Into<PathBuf>) -> PackWatcher {
        PackWatcher {
            out_dir: out_dir.into(),
            last_seen: None,
        }
    }

    /// `None` when nothing new is published; `Some(result)` exactly once per
    /// generation, whether it loaded or failed (a failed generation is not
    /// retried — the producer only ever moves forward, so the fix arrives as
    /// the *next* generation).
    pub fn poll(&mut self) -> Option<Result<LoadedPack, ReloadError>> {
        let generation = read_generation(&self.out_dir)?;
        if Some(generation) == self.last_seen {
            return None;
        }
        let loaded = load_pack(&self.out_dir, generation);
        // Torn-read guard: if the producer republished while we were reading,
        // the files we read may straddle two builds. Discard and let the next
        // poll settle on the newer generation.
        if read_generation(&self.out_dir) != Some(generation) {
            return None;
        }
        self.last_seen = Some(generation);
        match &loaded {
            Ok(pack) => tracing::info!(
                generation,
                passes = pack.manifest.passes.len(),
                "pack reloaded"
            ),
            Err(error) => tracing::warn!(generation, %error, "pack reload failed"),
        }
        Some(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(passes: &str) -> PackManifest {
        PackManifest::from_toml_str(&format!(
            "[pack]\nname = \"t\"\nversion = \"0.1.0\"\n{passes}"
        ))
        .expect("test manifest is valid")
    }

    #[test]
    fn graph_reorders_manifest_declaration_order() {
        // Declared consumer-first: manifest validation only sees builtins as
        // inputs here, but the graph must still schedule the writer first.
        let manifest = manifest(
            "[[pass]]\nname = \"lighting\"\nkind = \"compute\"\nshader = \"a.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"lit\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"b.slang\"\n\
             inputs = [\"lit\"]\noutputs = [\"swapchain\"]\n",
        );
        let order = graph_from_manifest(&manifest).execution_order().unwrap();
        assert_eq!(order, vec![0, 1]);
        let graph = graph_from_manifest(&manifest);
        assert_eq!(graph.passes()[0].kind, PassKind::Compute);
        assert_eq!(graph.passes()[1].kind, PassKind::Graphics);
    }

    /// A whole-chain read must depend on the writer of *every* level. Kept
    /// as one opaque name, `pyr_mips` has no writer at all and the graph
    /// rejects it as dangling; expanded to level 0 alone, the reader could
    /// be scheduled before the deeper levels exist. Manifest validation
    /// already insists on declaration order, so the edge set (`reads`) is
    /// what this pins, along with the order it yields.
    #[test]
    fn a_whole_chain_read_depends_on_every_level() {
        let manifest = manifest(
            "[[pass]]\nname = \"down0\"\nkind = \"graphics\"\nshader = \"d.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"pyr\"]\nmips = { pyr = 3 }\n\
             [[pass]]\nname = \"down1\"\nkind = \"graphics\"\nshader = \"d.slang\"\n\
             inputs = [\"pyr\"]\noutputs = [\"pyr_mip1\"]\n\
             [[pass]]\nname = \"down2\"\nkind = \"compute\"\nshader = \"d.slang\"\n\
             inputs = [\"pyr_mip1\"]\noutputs = [\"pyr_mip2\"]\n\
             [[pass]]\nname = \"use\"\nkind = \"graphics\"\nshader = \"u.slang\"\n\
             inputs = [\"pyr_mips\"]\noutputs = [\"swapchain\"]\n",
        );
        let graph = graph_from_manifest(&manifest);
        assert_eq!(graph.execution_order().unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(
            graph.passes()[3].reads,
            ["pyr", "pyr_mip1", "pyr_mip2"]
                .map(|name| ResourceId(name.to_owned()))
                .to_vec()
        );
    }

    /// A pass that both writes `ao_accum` (declared `history`) and reads
    /// `prev_ao_accum` — the exact same-pass self-reference shape the
    /// engine's cycle detection would reject if the read and write used the
    /// same resource name. Proves `graph_from_manifest` never lets this
    /// register as a dependency edge back onto itself.
    #[test]
    fn history_self_read_does_not_trip_cycle_detection() {
        let manifest = manifest(
            "[[pass]]\nname = \"accum\"\nkind = \"graphics\"\nshader = \"a.slang\"\n\
             inputs = [\"game_color\", \"prev_ao_accum\"]\noutputs = [\"ao_accum\"]\n\
             history = [\"ao_accum\"]\n\
             [[pass]]\nname = \"composite\"\nkind = \"graphics\"\nshader = \"c.slang\"\n\
             inputs = [\"ao_accum\"]\noutputs = [\"swapchain\"]\n",
        );
        let order = graph_from_manifest(&manifest).execution_order().unwrap();
        assert_eq!(order, vec![0, 1]);
    }

    /// A history read is available to a pass declared *before* its writer —
    /// order-independent, unlike an ordinary same-frame resource dependency.
    #[test]
    fn history_read_available_regardless_of_declaration_order() {
        let manifest = manifest(
            "[[pass]]\nname = \"reader\"\nkind = \"graphics\"\nshader = \"r.slang\"\n\
             inputs = [\"prev_ao_accum\"]\noutputs = [\"swapchain\"]\n\
             [[pass]]\nname = \"accum\"\nkind = \"graphics\"\nshader = \"a.slang\"\n\
             inputs = [\"game_color\"]\noutputs = [\"ao_accum\"]\nhistory = [\"ao_accum\"]\n",
        );
        let order = graph_from_manifest(&manifest).execution_order().unwrap();
        // Both orderings are valid (neither pass depends on the other in
        // this frame's schedule); the point is that it succeeds at all.
        assert_eq!(order.len(), 2);
    }

    #[test]
    fn spirv_decoding_validates_shape() {
        let good: Vec<u8> = [SPIRV_MAGIC, 0x0001_0500, 0, 1, 0]
            .iter()
            .flat_map(|w: &u32| w.to_le_bytes())
            .collect();
        let words = words_from_spirv_bytes("p", &good).unwrap();
        assert_eq!(words[0], SPIRV_MAGIC);
        assert_eq!(words.len(), 5);

        assert!(matches!(
            words_from_spirv_bytes("p", &good[..7]),
            Err(ReloadError::TruncatedSpirv { len: 7, .. })
        ));
        assert!(matches!(
            words_from_spirv_bytes("p", &[]),
            Err(ReloadError::TruncatedSpirv { len: 0, .. })
        ));
        assert!(matches!(
            words_from_spirv_bytes("p", &[0, 0, 0, 0]),
            Err(ReloadError::BadSpirvMagic { .. })
        ));
    }
}
