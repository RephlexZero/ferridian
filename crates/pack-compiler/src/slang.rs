//! Invocation of the pinned `slangc` binary. The compiler itself is a tool
//! dependency (mise / the CI image), not a crate dependency.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::CompileError;

/// Locate `slangc`: explicit path, `FERRIDIAN_SLANGC`, then `$PATH`.
pub fn resolve_slangc(explicit: Option<PathBuf>) -> Result<PathBuf, CompileError> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    if let Some(path) = env::var_os("FERRIDIAN_SLANGC") {
        return Ok(PathBuf::from(path));
    }
    let exe = if cfg!(windows) {
        "slangc.exe"
    } else {
        "slangc"
    };
    env::var_os("PATH")
        .and_then(|paths| {
            env::split_paths(&paths)
                .map(|dir| dir.join(exe))
                .find(|candidate| candidate.is_file())
        })
        .ok_or(CompileError::SlangcNotFound)
}

#[derive(Debug)]
pub struct SlangCompiler {
    slangc: PathBuf,
    /// Extra arguments for every invocation (e.g. machine-readable
    /// diagnostics for a tool that parses them).
    extra_args: Vec<String>,
    /// Content-addressed SPIR-V cache: a hit skips slangc entirely.
    cache: Option<PathBuf>,
}

impl SlangCompiler {
    pub fn new(slangc: PathBuf) -> SlangCompiler {
        SlangCompiler {
            slangc,
            extra_args: Vec::new(),
            cache: None,
        }
    }

    /// The `slangc` this compiler runs.
    pub fn slangc(&self) -> &Path {
        &self.slangc
    }

    /// Report diagnostics in slangc's tab-separated machine-readable form
    /// (`code, severity, file, line, col, end line, end col, message`)
    /// instead of the human one, for tools that turn them into their own
    /// `file:line:col` errors.
    pub fn with_machine_readable_diagnostics(mut self) -> SlangCompiler {
        self.extra_args
            .push("-enable-machine-readable-diagnostics".to_owned());
        self
    }

    /// Cache compiled modules under `dir`, keyed by everything that can
    /// change the output: the slangc binary, the arguments, and the contents
    /// of every Slang source beside (and below) the compiled file, the only
    /// places a pass's `#include`/`import` can reach. A rebuild after editing
    /// one pass recompiles that pass; a rebuild after editing a shared
    /// include recompiles everything that could have seen it.
    pub fn with_cache(mut self, dir: PathBuf) -> SlangCompiler {
        self.cache = Some(dir);
        self
    }

    pub fn from_environment() -> Result<SlangCompiler, CompileError> {
        Ok(SlangCompiler::new(resolve_slangc(None)?))
    }

    /// Compile one Slang source file to a SPIR-V module containing every
    /// entry point it declares. Used only to *discover* what's in a pass's
    /// source (see [`SlangCompiler::compile_stage`] for what actually ships)
    /// — a module mixing vertex and fragment entry points is exactly the
    /// shape GPU-assisted validation can't instrument.
    pub fn compile_to_spirv(&self, source: &Path, pass: &str) -> Result<Vec<u32>, CompileError> {
        self.invoke(source, pass, &[])
    }

    /// Compile a single named entry point of `source` to its own SPIR-V
    /// module — the shape every pack artifact actually ships, one
    /// `VkShaderModule` per stage.
    pub fn compile_stage(
        &self,
        source: &Path,
        pass: &str,
        entry: &str,
        stage: &str,
    ) -> Result<Vec<u32>, CompileError> {
        self.invoke(source, pass, &["-entry", entry, "-stage", stage])
    }

    fn invoke(&self, source: &Path, pass: &str, extra: &[&str]) -> Result<Vec<u32>, CompileError> {
        let cached = self
            .cache
            .as_ref()
            .map(|dir| dir.join(format!("{}.spv", self.cache_key(source, extra))));
        if let Some(hit) = cached.as_ref().and_then(|path| std::fs::read(path).ok())
            && !hit.is_empty()
            && hit.len().is_multiple_of(4)
        {
            return Ok(words(&hit));
        }
        let out = tempfile_path(pass);
        let output = Command::new(&self.slangc)
            .arg(source)
            .args(["-target", "spirv"])
            .args(["-profile", "spirv_1_5"])
            .arg("-fvk-use-entrypoint-name")
            .args(extra)
            .args(&self.extra_args)
            .arg("-o")
            .arg(&out)
            .output()
            .map_err(|source| CompileError::Io {
                path: self.slangc.clone(),
                source,
            })?;
        if !output.status.success() {
            let _ = std::fs::remove_file(&out);
            return Err(CompileError::Slangc {
                pass: pass.to_owned(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }
        let bytes = std::fs::read(&out).map_err(|source| CompileError::Io {
            path: out.clone(),
            source,
        })?;
        let _ = std::fs::remove_file(&out);
        if bytes.len() % 4 != 0 {
            return Err(CompileError::InvalidSpirv {
                pass: pass.to_owned(),
                message: format!("byte length {} is not a multiple of 4", bytes.len()),
            });
        }
        if let Some(path) = &cached {
            // Best effort: a cache that cannot be written is just a slower
            // next build. Write-then-rename so a concurrent reader never sees
            // half a module.
            if let Some(dir) = path.parent()
                && std::fs::create_dir_all(dir).is_ok()
            {
                let temp = path.with_extension(format!("tmp{}", std::process::id()));
                if std::fs::write(&temp, &bytes).is_ok() {
                    let _ = std::fs::rename(&temp, path);
                }
            }
        }
        Ok(words(&bytes))
    }

    fn cache_key(&self, source: &Path, extra: &[&str]) -> String {
        let mut hash = sha1_smol::Sha1::new();
        hash.update(self.slangc.as_os_str().as_encoded_bytes());
        if let Ok(meta) = std::fs::metadata(&self.slangc) {
            hash.update(&meta.len().to_le_bytes());
            if let Ok(modified) = meta.modified()
                && let Ok(since) = modified.duration_since(std::time::UNIX_EPOCH)
            {
                hash.update(&since.as_nanos().to_le_bytes());
            }
        }
        for arg in extra
            .iter()
            .copied()
            .chain(self.extra_args.iter().map(String::as_str))
        {
            hash.update(arg.as_bytes());
            hash.update(&[0]);
        }
        hash.update(source.as_os_str().as_encoded_bytes());
        hash.update(&[0]);
        let mut files = Vec::new();
        if let Some(dir) = source.parent() {
            collect_sources(dir, &mut files);
        }
        files.sort();
        for file in files {
            hash.update(file.as_os_str().as_encoded_bytes());
            hash.update(&[0]);
            if let Ok(bytes) = std::fs::read(&file) {
                hash.update(&(bytes.len() as u64).to_le_bytes());
                hash.update(&bytes);
            }
        }
        hash.digest().to_string()
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Every Slang source under `dir`: what a pass compiled from `dir` can
/// `#include` or `import` by a relative name.
fn collect_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            // Tool state and build output never hold a pass's includes.
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with('.') && name != "build" && name != "target" {
                collect_sources(&path, out);
            }
        } else if path
            .extension()
            .is_some_and(|ext| ext == "slang" || ext == "slangh" || ext == "hlsl" || ext == "h")
        {
            out.push(path);
        }
    }
}

/// Map a reflected SPIR-V execution model name to slangc's `-stage` value.
pub fn slangc_stage(reflected_stage: &str) -> Option<&'static str> {
    match reflected_stage {
        "Vertex" => Some("vertex"),
        "Fragment" => Some("fragment"),
        "GLCompute" => Some("compute"),
        _ => None,
    }
}

fn tempfile_path(pass: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let sanitized: String = pass
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!(
        "ferridian-packc-{}-{}-{}.spv",
        std::process::id(),
        unique,
        sanitized
    ))
}
