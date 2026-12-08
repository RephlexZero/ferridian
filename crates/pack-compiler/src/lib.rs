//! Pack compilation: Slang sources → SPIR-V + reflection, AOT at pack build
//! time. Errors surface at author time; the engine only ever loads a
//! compiled artifact.

mod serve;
mod slang;
mod texture;

// Reflection moved to `pack-format` (the engine re-reflects artifacts at load
// time); re-exported here so compiler-side callers keep one import path.
pub use ferridian_pack_format::{
    BindingReflection, EntryPointReflection, ShaderReflection, reflect_spirv,
};
pub use serve::{SourceSnapshot, read_generation, write_generation};
pub use slang::{SlangCompiler, resolve_slangc, slangc_stage};
pub use texture::{TextureDecodeError, compile_texture};

use std::fs;
use std::path::{Path, PathBuf};

use ferridian_pack_format::texture::{DecodedTexture, encode as encode_texture};
use ferridian_pack_format::{ManifestError, PackManifest, PassKind};

#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error(
        "slangc not found: install Slang (mise handles this in the devcontainer) or set FERRIDIAN_SLANGC"
    )]
    SlangcNotFound,
    #[error("slangc failed for pass {pass}:\n{stderr}")]
    Slangc { pass: String, stderr: String },
    #[error("pass {pass} produced invalid SPIR-V: {message}")]
    InvalidSpirv { pass: String, message: String },
    #[error("pass {pass}: expected exactly one {stage} entry point, found {count}")]
    StageEntryPoints {
        pass: String,
        stage: &'static str,
        count: usize,
    },
    #[error("texture {texture} file {path} escapes the pack directory")]
    TextureEscapesPack { texture: String, path: PathBuf },
    #[error("texture {texture} ({path}): {source}")]
    TextureDecode {
        texture: String,
        path: PathBuf,
        source: TextureDecodeError,
    },
}

/// One compiled stage: SPIR-V words for exactly one entry point, plus what we
/// learned re-reflecting that isolated module.
#[derive(Debug)]
pub struct StageModule {
    pub spirv: Vec<u32>,
    pub reflection: ShaderReflection,
}

/// A pass's compiled stage modules. Never a single mixed-stage blob — one
/// `VkShaderModule` per stage is what lets GPU-assisted validation
/// instrument the shaders at all.
#[derive(Debug)]
pub enum CompiledStages {
    Graphics {
        vertex: StageModule,
        fragment: StageModule,
    },
    Compute {
        compute: StageModule,
    },
}

/// One compiled pass: its stage modules.
#[derive(Debug)]
pub struct CompiledModule {
    pub pass: String,
    pub stages: CompiledStages,
}

/// A fully compiled pack, ready to be written out as the runtime artifact.
#[derive(Debug)]
pub struct PackArtifact {
    pub manifest: PackManifest,
    pub modules: Vec<CompiledModule>,
    /// Every declared texture, decoded to the artifact's canonical RGBA8
    /// layout, in manifest order.
    pub textures: Vec<(String, DecodedTexture)>,
}

/// Read + validate `pack.toml` from a pack directory. All manifest I/O lives
/// here so `pack-format` stays pure.
pub fn load_manifest(pack_dir: &Path) -> Result<PackManifest, CompileError> {
    let path = pack_dir.join("pack.toml");
    let text = fs::read_to_string(&path).map_err(|source| CompileError::Io {
        path: path.clone(),
        source,
    })?;
    Ok(PackManifest::from_toml_str(&text)?)
}

/// Validate a pack without compiling: manifest structure + shader files exist.
pub fn validate_pack(pack_dir: &Path) -> Result<PackManifest, CompileError> {
    let manifest = load_manifest(pack_dir)?;
    for pass in &manifest.passes {
        let shader = pack_dir.join(&pass.shader);
        if !shader.is_file() {
            return Err(CompileError::Io {
                path: shader,
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "shader source missing"),
            });
        }
    }
    for texture in &manifest.textures {
        let file = pack_dir.join(&texture.file);
        if !file.is_file() {
            return Err(CompileError::Io {
                path: file,
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "texture source missing"),
            });
        }
    }
    Ok(manifest)
}

/// Compile every pass of a pack to SPIR-V and reflect the results. Each
/// pass's entry points are compiled into their own isolated module — a
/// `-entry`-scoped `slangc` invocation per stage — after a discovery compile
/// (never shipped) locates their names.
pub fn compile_pack(
    pack_dir: &Path,
    compiler: &SlangCompiler,
) -> Result<PackArtifact, CompileError> {
    let manifest = validate_pack(pack_dir)?;
    compile_manifest(pack_dir, manifest, compiler)
}

/// [`compile_pack`] for a manifest already in hand (a tool may rewrite one,
/// e.g. to splice in a debug pass). Passes compile in parallel, one thread
/// per available core; the first failing pass in manifest order is the
/// error reported.
pub fn compile_manifest(
    pack_dir: &Path,
    manifest: PackManifest,
    compiler: &SlangCompiler,
) -> Result<PackArtifact, CompileError> {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(manifest.passes.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<Option<Result<CompiledModule, CompileError>>> =
        (0..manifest.passes.len()).map(|_| None).collect();
    let slots = std::sync::Mutex::new(&mut results);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(pass) = manifest.passes.get(index) else {
                        break;
                    };
                    let compiled = compile_pass(pack_dir, pass, compiler);
                    slots.lock().expect("compile result lock poisoned")[index] = Some(compiled);
                }
            });
        }
    });
    let mut modules = Vec::with_capacity(manifest.passes.len());
    for result in results {
        modules.push(result.expect("every pass index is claimed by exactly one worker")?);
    }
    let mut textures = Vec::with_capacity(manifest.textures.len());
    for decl in &manifest.textures {
        let decoded = compile_texture(pack_dir, decl)?;
        tracing::info!(
            texture = %decl.name,
            width = decoded.width,
            height = decoded.height,
            "texture compiled"
        );
        textures.push((decl.name.clone(), decoded));
    }
    Ok(PackArtifact {
        manifest,
        modules,
        textures,
    })
}

fn compile_pass(
    pack_dir: &Path,
    pass: &ferridian_pack_format::PassDecl,
    compiler: &SlangCompiler,
) -> Result<CompiledModule, CompileError> {
    {
        let source = pack_dir.join(&pass.shader);
        let discovery_spirv = compiler.compile_to_spirv(&source, &pass.name)?;
        let discovery =
            reflect_spirv(&discovery_spirv).map_err(|message| CompileError::InvalidSpirv {
                pass: pass.name.clone(),
                message,
            })?;
        let compile_stage_module = |stage: &'static str| -> Result<StageModule, CompileError> {
            let matches: Vec<_> = discovery
                .entry_points
                .iter()
                .filter(|entry| entry.stage == stage)
                .collect();
            let entry = match matches.as_slice() {
                [only] => *only,
                _ => {
                    return Err(CompileError::StageEntryPoints {
                        pass: pass.name.clone(),
                        stage,
                        count: matches.len(),
                    });
                }
            };
            let slangc_stage_flag =
                slangc_stage(stage).expect("only stages we ask slangc for reach this point");
            let spirv =
                compiler.compile_stage(&source, &pass.name, &entry.name, slangc_stage_flag)?;
            let reflection =
                reflect_spirv(&spirv).map_err(|message| CompileError::InvalidSpirv {
                    pass: pass.name.clone(),
                    message,
                })?;
            Ok(StageModule { spirv, reflection })
        };
        let stages = match pass.kind {
            PassKind::Graphics => CompiledStages::Graphics {
                vertex: compile_stage_module("Vertex")?,
                fragment: compile_stage_module("Fragment")?,
            },
            PassKind::Compute => CompiledStages::Compute {
                compute: compile_stage_module("GLCompute")?,
            },
        };
        tracing::info!(pass = %pass.name, "compiled");
        Ok(CompiledModule {
            pass: pass.name.clone(),
            stages,
        })
    }
}

/// Write an artifact directory: `manifest.toml`, one `.spv` per stage
/// (`<pass>.vertex.spv`/`<pass>.fragment.spv` or `<pass>.compute.spv`), and a
/// `reflection.toml` describing every stage module. Signing is a follow-up.
pub fn write_artifact(artifact: &PackArtifact, out_dir: &Path) -> Result<(), CompileError> {
    let io_err = |path: &Path, source| CompileError::Io {
        path: path.to_owned(),
        source,
    };
    fs::create_dir_all(out_dir).map_err(|e| io_err(out_dir, e))?;

    let manifest_path = out_dir.join("manifest.toml");
    fs::write(&manifest_path, artifact.manifest.to_toml_string())
        .map_err(|e| io_err(&manifest_path, e))?;

    let mut reflections = String::new();
    for module in &artifact.modules {
        let stage_modules: Vec<(&str, &StageModule)> = match &module.stages {
            CompiledStages::Graphics { vertex, fragment } => {
                vec![("vertex", vertex), ("fragment", fragment)]
            }
            CompiledStages::Compute { compute } => vec![("compute", compute)],
        };
        for (stage, stage_module) in stage_modules {
            let spv_path = out_dir.join(format!("{}.{stage}.spv", module.pass));
            let bytes: Vec<u8> = stage_module
                .spirv
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            fs::write(&spv_path, bytes).map_err(|e| io_err(&spv_path, e))?;

            reflections.push_str(&format!("[{}.{stage}]\n", toml_key(&module.pass)));
            reflections.push_str(
                &toml::to_string_pretty(&stage_module.reflection)
                    .expect("reflection always serializes"),
            );
            reflections.push('\n');
        }
    }
    let reflection_path = out_dir.join("reflection.toml");
    fs::write(&reflection_path, reflections).map_err(|e| io_err(&reflection_path, e))?;

    // One `<name>.texture` container per declared texture asset — the
    // manifest already restricted `name` to a benign path component (same
    // charset rule as pass names), so this join is as safe as the `.spv`
    // join above.
    for (name, decoded) in &artifact.textures {
        let texture_path = out_dir.join(format!("{name}.texture"));
        fs::write(&texture_path, encode_texture(decoded)).map_err(|e| io_err(&texture_path, e))?;
    }
    Ok(())
}

fn toml_key(raw: &str) -> String {
    if raw
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        raw.to_owned()
    } else {
        format!("{raw:?}")
    }
}
