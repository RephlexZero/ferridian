//! Compiling a pack's declared texture assets: decode the author's PNG once,
//! at build time, into the flat RGBA8 container the artifact ships
//! (`ferridian_pack_format::texture`) so the engine never has to run an
//! image decoder against untrusted artifact bytes at load time — decoding
//! (the actually hostile-input-shaped work: chunked, compressed, attacker-
//! controllable) happens exactly once, here, against a file the pack author
//! supplies locally, and the runtime-facing artifact only ever needs to
//! bounds-check a flat byte buffer. See that module's doc comment for the
//! full reasoning.
//!
//! Decoder choice: `png`, not the much larger `image` crate. It is already a
//! workspace dependency (`ferridian-testkit`'s golden-image I/O uses it), so
//! this reuses an already-audited decoder rather than pulling in a crate
//! that bundles a dozen codecs this project doesn't need. Scope is
//! deliberately narrow: 8-bit RGB or RGBA PNG only (the same subset
//! `RgbaImage::read_png` already commits to) — a defensible v1 for noise
//! tiles, LUTs and sky gradients, all of which round-trip losslessly through
//! plain 8-bit PNG.

use std::fs;
use std::path::{Path, PathBuf};

use ferridian_pack_format::TextureDecl;
use ferridian_pack_format::texture::{DecodedTexture, MAX_TEXTURE_BYTES, validate_dimensions};

use crate::CompileError;

#[derive(Debug, thiserror::Error)]
pub enum TextureDecodeError {
    #[error(transparent)]
    Png(#[from] png::DecodingError),
    #[error(transparent)]
    Bounds(#[from] ferridian_pack_format::texture::TextureError),
    #[error("only 8-bit RGB/RGBA PNG images are supported (got {0})")]
    UnsupportedFormat(String),
}

/// Resolve a manifest-declared texture path against the pack directory,
/// rejecting anything that would land outside it once symlinks are
/// resolved. `pack-format`'s manifest validation already rejects the
/// obvious string-shaped escapes (`../`, absolute paths) without touching
/// the filesystem; this is the filesystem-aware second check only an
/// I/O-capable crate can do — a symlink inside a downloaded pack can point
/// anywhere a plain string check can't see.
fn resolve_texture_path(pack_dir: &Path, decl: &TextureDecl) -> Result<PathBuf, CompileError> {
    let candidate = pack_dir.join(&decl.file);
    let canonical_pack = fs::canonicalize(pack_dir).map_err(|source| CompileError::Io {
        path: pack_dir.to_owned(),
        source,
    })?;
    let canonical_file = fs::canonicalize(&candidate).map_err(|source| CompileError::Io {
        path: candidate.clone(),
        source,
    })?;
    if !canonical_file.starts_with(&canonical_pack) {
        return Err(CompileError::TextureEscapesPack {
            texture: decl.name.clone(),
            path: candidate,
        });
    }
    Ok(canonical_file)
}

/// Decode one manifest-declared texture into the artifact's canonical RGBA8
/// layout. `pack_dir` scopes the file lookup; `decl.color_space` is carried
/// through untouched (it is a tag for how the *sampler* should interpret
/// the bytes, not something the decoder needs to act on).
pub fn compile_texture(
    pack_dir: &Path,
    decl: &TextureDecl,
) -> Result<DecodedTexture, CompileError> {
    let path = resolve_texture_path(pack_dir, decl)?;
    let bytes = fs::read(&path).map_err(|source| CompileError::Io {
        path: path.clone(),
        source,
    })?;
    decode_png(decl, &bytes, &path)
}

fn decode_png(
    decl: &TextureDecl,
    bytes: &[u8],
    path: &Path,
) -> Result<DecodedTexture, CompileError> {
    let texture_err = |source: TextureDecodeError| CompileError::TextureDecode {
        texture: decl.name.clone(),
        path: path.to_owned(),
        source,
    };
    // Bound decompression up front rather than trusting the file's own
    // idea of how large it's allowed to be — a decompression bomb is
    // exactly the shape of attack an "author supplies a texture" feature
    // invites. This is a local build tool (not runtime code inside a game),
    // but a downloaded pack's source assets are exactly as untrusted as
    // its manifest, so the same bound applies here as at load time.
    let limits = png::Limits {
        bytes: MAX_TEXTURE_BYTES,
    };
    let decoder = png::Decoder::new_with_limits(std::io::Cursor::new(bytes), limits);
    let mut reader = decoder
        .read_info()
        .map_err(TextureDecodeError::from)
        .map_err(texture_err)?;
    // Reject an oversized image before `output_buffer_size` is even asked to
    // allocate for it — the `png` crate's own `Limits` already bounds total
    // decompression, but checking our own, tighter, dimension-shaped bound
    // here gives one consistent error (and one consistent number) shared
    // with the artifact-side parser in `pack-format`.
    let info = reader.info();
    validate_dimensions(info.width, info.height)
        .map_err(TextureDecodeError::from)
        .map_err(texture_err)?;
    let buffer_size = reader
        .output_buffer_size()
        .ok_or(png::DecodingError::LimitsExceeded)
        .map_err(TextureDecodeError::from)
        .map_err(texture_err)?;
    let mut buffer = vec![0u8; buffer_size];
    let output = reader
        .next_frame(&mut buffer)
        .map_err(TextureDecodeError::from)
        .map_err(texture_err)?;
    buffer.truncate(output.buffer_size());
    let pixels = match (output.color_type, output.bit_depth) {
        (png::ColorType::Rgba, png::BitDepth::Eight) => buffer,
        (png::ColorType::Rgb, png::BitDepth::Eight) => buffer
            .chunks_exact(3)
            .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
            .collect(),
        (color, depth) => {
            return Err(texture_err(TextureDecodeError::UnsupportedFormat(format!(
                "{color:?}/{depth:?}"
            ))));
        }
    };
    Ok(DecodedTexture {
        width: output.width,
        height: output.height,
        color_space: decl.color_space,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
        let file = fs::File::create(path).unwrap();
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(rgba).unwrap();
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ferridian-texture-compile-{tag}-{}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn decodes_a_plain_rgba_png() {
        let dir = scratch_dir("ok");
        let png_path = dir.join("noise.png");
        let pixels: Vec<u8> = (0..(2 * 2 * 4)).map(|i| i as u8).collect();
        write_png(&png_path, 2, 2, &pixels);
        let decl = TextureDecl {
            name: "blue_noise".to_owned(),
            file: "noise.png".to_owned(),
            color_space: ferridian_pack_format::ColorSpace::Linear,
        };
        let decoded = compile_texture(&dir, &decl).expect("valid PNG decodes");
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 2);
        assert_eq!(decoded.pixels, pixels);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_a_path_that_escapes_the_pack_directory_via_symlink() {
        let dir = scratch_dir("escape");
        let outside = scratch_dir("escape-outside");
        let secret = outside.join("secret.png");
        write_png(&secret, 1, 1, &[1, 2, 3, 4]);
        let link = dir.join("noise.png");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&secret, &link).unwrap();
        #[cfg(unix)]
        {
            let decl = TextureDecl {
                name: "blue_noise".to_owned(),
                file: "noise.png".to_owned(),
                color_space: ferridian_pack_format::ColorSpace::Linear,
            };
            assert!(matches!(
                compile_texture(&dir, &decl),
                Err(CompileError::TextureEscapesPack { .. })
            ));
        }
        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn rejects_an_oversized_image_before_decoding_pixels() {
        let dir = scratch_dir("oversize");
        let png_path = dir.join("huge.png");
        // A real, validly-encoded PNG one texel over the per-side limit —
        // small enough to encode and hold in memory for a test (a few KB),
        // but must still be rejected by the dimension bound before the
        // (much larger, capped) pixel buffer for a *legitimate* oversized
        // image would ever be allocated.
        let width = ferridian_pack_format::texture::MAX_TEXTURE_DIMENSION + 1;
        let pixels = vec![0u8; width as usize * 4];
        write_png(&png_path, width, 1, &pixels);

        let decl = TextureDecl {
            name: "blue_noise".to_owned(),
            file: "huge.png".to_owned(),
            color_space: ferridian_pack_format::ColorSpace::Linear,
        };
        let error = compile_texture(&dir, &decl).unwrap_err();
        assert!(
            matches!(
                error,
                CompileError::TextureDecode {
                    source: TextureDecodeError::Bounds(_),
                    ..
                }
            ),
            "expected a bounds rejection, got {error:?}"
        );
        fs::remove_dir_all(&dir).ok();
    }
}
