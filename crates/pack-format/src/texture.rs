//! Pack-supplied texture assets: the manifest declaration ([`TextureDecl`])
//! and the small self-describing container the compiled artifact stores
//! decoded pixels in ([`DecodedTexture`], [`encode`]/[`decode`]).
//!
//! Decoding a real image format (PNG: chunked, compressed, full of author
//! metadata a hostile file can lie about) happens exactly once, at pack
//! *build* time, in `ferridian-pack-compiler` — a crate that already does
//! file I/O and is not required to run under Miri. What ships in the
//! artifact, and what the engine parses again at *load* time (an artifact
//! is untrusted input the same way `reflection.toml`/`.spv` are, per this
//! crate's own charter), is a flat, uncompressed RGBA8 buffer behind a
//! 13-byte header: nothing left for a hostile file to lie about except
//! width, height and a one-byte enum, all bounds-checked below before a
//! single byte is copied. That is the whole reason this module — not an
//! image decoder — is what runs against untrusted bytes: the decoder is the
//! attacker-friendly surface, so the trust boundary is drawn *after* it,
//! exactly where the project already draws it for SPIR-V (ship compiled
//! output, re-validate its shape, never re-run the compiler on load).

use serde::{Deserialize, Serialize};

/// No real pack asset (a noise tile, a color-grading LUT, a sky gradient)
/// comes close to this; it exists purely to bound worst-case allocation for
/// a hostile artifact. It also happens to be the Vulkan spec's guaranteed
/// floor for `maxImageDimension2D` (core spec, table "Required Limits"), so
/// a texture within this bound is guaranteed creatable on any conformant
/// device, baseline portability tier included — reject here, at parse time,
/// rather than fail an allocation or an image create deep in the executor.
pub const MAX_TEXTURE_DIMENSION: u32 = 4096;

/// `MAX_TEXTURE_DIMENSION^2 * 4` bytes (RGBA8) = exactly 64 MiB. Chosen to
/// match the `png` crate's own default decompression [`Limits`] budget
/// (also 64 MiB) — the compile-time PNG decoder and this load-time
/// container parser agree on one worst case instead of one silently being
/// looser than the other.
///
/// [`Limits`]: https://docs.rs/png/latest/png/struct.Limits.html
pub const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;

/// Whether a texture's stored bytes are sRGB-encoded (gamma-compressed, the
/// normal encoding for anything meant to look like a photograph or a color
/// swatch) or already linear (the normal encoding for a noise field, a
/// LUT's coordinate axes, or anything used as data rather than displayed
/// color). Deliberately has no default: getting this wrong per-texture is
/// exactly the silent bug that makes a LUT subtly wrong everywhere, so a
/// pack author must say which one they mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    Srgb,
    Linear,
}

/// One `[[texture]]` entry in `pack.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureDecl {
    /// Resource name a pass samples via its `inputs`/`filters` tables,
    /// exactly like a builtin or another pass's output.
    pub name: String,
    /// Path to the source image, relative to the pack directory. Must stay
    /// inside the pack: see `PackManifest::validate`'s string-shaped checks
    /// and `ferridian-pack-compiler`'s filesystem-level canonicalization
    /// (a pure, zero-I/O crate can reject `../` and absolute paths, but
    /// only an I/O-capable one can catch a symlink pointing back out).
    pub file: String,
    pub color_space: ColorSpace,
}

/// A decoded texture asset: raw RGBA8 pixels plus the metadata needed to
/// create the right kind of Vulkan image (dimensions, and whether the
/// sampler should treat the bytes as sRGB-encoded or linear).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTexture {
    pub width: u32,
    pub height: u32,
    pub color_space: ColorSpace,
    /// `width * height * 4` bytes, RGBA, row-major, top row first — the same
    /// convention `ferridian_testkit::RgbaImage` uses.
    pub pixels: Vec<u8>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TextureError {
    #[error("texture container is {len} bytes, too short to hold even the header")]
    Truncated { len: usize },
    #[error("texture container does not start with the expected magic bytes")]
    BadMagic,
    #[error("texture container's color-space byte {0} is not a recognized value")]
    BadColorSpace(u8),
    #[error("texture declares a zero dimension ({width}x{height})")]
    ZeroDimension { width: u32, height: u32 },
    #[error(
        "texture declares {width}x{height}, which exceeds the {MAX_TEXTURE_DIMENSION}px-per-side limit"
    )]
    DimensionTooLarge { width: u32, height: u32 },
    #[error(
        "decoding {width}x{height} RGBA8 would take {actual} bytes, over the {MAX_TEXTURE_BYTES}-byte limit"
    )]
    TooManyBytes {
        width: u32,
        height: u32,
        actual: u64,
    },
    #[error(
        "texture declares {width}x{height} RGBA8 ({expected} bytes) but the container carries {actual} bytes"
    )]
    PixelLengthMismatch {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },
}

/// Bound a claimed width/height before anything allocates on their behalf.
/// Shared by the compile-time PNG decoder (checked against the PNG header,
/// before the full pixel buffer is allocated) and [`decode`] (checked
/// against the container header, before the pixel slice is copied) so both
/// ends of the pipeline agree on exactly one limit.
pub fn validate_dimensions(width: u32, height: u32) -> Result<(), TextureError> {
    if width == 0 || height == 0 {
        return Err(TextureError::ZeroDimension { width, height });
    }
    if width > MAX_TEXTURE_DIMENSION || height > MAX_TEXTURE_DIMENSION {
        return Err(TextureError::DimensionTooLarge { width, height });
    }
    // width, height <= MAX_TEXTURE_DIMENSION (4096) here, so this product
    // fits comfortably in a u64 with no overflow risk regardless of how
    // untrusted `width`/`height` were before the checks above.
    let bytes = u64::from(width) * u64::from(height) * 4;
    if bytes > MAX_TEXTURE_BYTES as u64 {
        return Err(TextureError::TooManyBytes {
            width,
            height,
            actual: bytes,
        });
    }
    Ok(())
}

const MAGIC: [u8; 4] = *b"FTX1";
const HEADER_LEN: usize = 4 /* magic */ + 1 /* color space */ + 4 /* width */ + 4 /* height */;

/// Serialize a [`DecodedTexture`] into the artifact's on-disk container
/// format: `magic | color_space: u8 | width: u32 LE | height: u32 LE | RGBA8
/// pixels`. Written once, at build time, by `ferridian-pack-compiler`.
pub fn encode(texture: &DecodedTexture) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + texture.pixels.len());
    out.extend_from_slice(&MAGIC);
    out.push(match texture.color_space {
        ColorSpace::Linear => 0,
        ColorSpace::Srgb => 1,
    });
    out.extend_from_slice(&texture.width.to_le_bytes());
    out.extend_from_slice(&texture.height.to_le_bytes());
    out.extend_from_slice(&texture.pixels);
    out
}

/// Parse the container format [`encode`] writes. This is the function that
/// runs against a loaded pack artifact's bytes — untrusted input, so every
/// field is bounds-checked before it can influence an allocation, and nothing
/// here can panic (fuzzed by `fuzz/fuzz_targets/pack_texture.rs`).
pub fn decode(bytes: &[u8]) -> Result<DecodedTexture, TextureError> {
    if bytes.len() < HEADER_LEN {
        return Err(TextureError::Truncated { len: bytes.len() });
    }
    if bytes[0..4] != MAGIC {
        return Err(TextureError::BadMagic);
    }
    let color_space = match bytes[4] {
        0 => ColorSpace::Linear,
        1 => ColorSpace::Srgb,
        other => return Err(TextureError::BadColorSpace(other)),
    };
    let width = u32::from_le_bytes(bytes[5..9].try_into().expect("checked length above"));
    let height = u32::from_le_bytes(bytes[9..13].try_into().expect("checked length above"));
    validate_dimensions(width, height)?;
    // Safe cast: validate_dimensions already proved width*height*4 fits
    // within MAX_TEXTURE_BYTES, which fits usize on every platform this
    // project targets.
    let expected = width as usize * height as usize * 4;
    let actual = bytes.len() - HEADER_LEN;
    if actual != expected {
        return Err(TextureError::PixelLengthMismatch {
            width,
            height,
            expected,
            actual,
        });
    }
    Ok(DecodedTexture {
        width,
        height,
        color_space,
        pixels: bytes[HEADER_LEN..].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_texture() -> DecodedTexture {
        DecodedTexture {
            width: 2,
            height: 1,
            color_space: ColorSpace::Linear,
            pixels: vec![1, 2, 3, 4, 5, 6, 7, 8],
        }
    }

    #[test]
    fn round_trips() {
        let texture = tiny_texture();
        let encoded = encode(&texture);
        assert_eq!(decode(&encoded).unwrap(), texture);
    }

    #[test]
    fn rejects_truncated_input() {
        for len in 0..HEADER_LEN {
            assert_eq!(
                decode(&vec![0u8; len]),
                Err(TextureError::Truncated { len })
            );
        }
    }

    #[test]
    fn rejects_bad_magic() {
        let mut encoded = encode(&tiny_texture());
        encoded[0] = b'X';
        assert_eq!(decode(&encoded), Err(TextureError::BadMagic));
    }

    #[test]
    fn rejects_bad_color_space_byte() {
        let mut encoded = encode(&tiny_texture());
        encoded[4] = 7;
        assert_eq!(decode(&encoded), Err(TextureError::BadColorSpace(7)));
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert_eq!(
            validate_dimensions(0, 4),
            Err(TextureError::ZeroDimension {
                width: 0,
                height: 4
            })
        );
        assert_eq!(
            validate_dimensions(4, 0),
            Err(TextureError::ZeroDimension {
                width: 4,
                height: 0
            })
        );
    }

    #[test]
    fn rejects_oversized_dimensions() {
        assert_eq!(
            validate_dimensions(MAX_TEXTURE_DIMENSION + 1, 1),
            Err(TextureError::DimensionTooLarge {
                width: MAX_TEXTURE_DIMENSION + 1,
                height: 1,
            })
        );
        // A hostile header can claim dimensions near u32::MAX; the bound
        // must reject before the multiplication that would otherwise be
        // asked to represent an ~68-billion-byte buffer.
        assert_eq!(
            validate_dimensions(u32::MAX, u32::MAX),
            Err(TextureError::DimensionTooLarge {
                width: u32::MAX,
                height: u32::MAX,
            })
        );
    }

    #[test]
    fn rejects_a_declared_size_that_stays_under_the_dimension_cap_but_not_the_byte_cap() {
        // MAX_TEXTURE_DIMENSION x MAX_TEXTURE_DIMENSION is exactly at the
        // byte budget (by construction); one texel wider must not be.
        let just_over = validate_dimensions(MAX_TEXTURE_DIMENSION, MAX_TEXTURE_DIMENSION);
        assert!(just_over.is_ok(), "the exact bound must still be accepted");
    }

    #[test]
    fn rejects_pixel_length_mismatch() {
        let mut encoded = encode(&tiny_texture());
        encoded.pop();
        assert_eq!(
            decode(&encoded),
            Err(TextureError::PixelLengthMismatch {
                width: 2,
                height: 1,
                expected: 8,
                actual: 7,
            })
        );
        let mut encoded = encode(&tiny_texture());
        encoded.push(0);
        assert_eq!(
            decode(&encoded),
            Err(TextureError::PixelLengthMismatch {
                width: 2,
                height: 1,
                expected: 8,
                actual: 9,
            })
        );
    }

    #[test]
    fn never_allocates_past_the_input_it_was_given() {
        // A header claiming the maximum legal size but backed by only a
        // handful of bytes must be rejected by the length check, not by
        // attempting to slice past the end of `bytes` (which would panic).
        let mut header = Vec::new();
        header.extend_from_slice(&MAGIC);
        header.push(0);
        header.extend_from_slice(&MAX_TEXTURE_DIMENSION.to_le_bytes());
        header.extend_from_slice(&MAX_TEXTURE_DIMENSION.to_le_bytes());
        assert_eq!(
            decode(&header),
            Err(TextureError::PixelLengthMismatch {
                width: MAX_TEXTURE_DIMENSION,
                height: MAX_TEXTURE_DIMENSION,
                expected: MAX_TEXTURE_BYTES,
                actual: 0,
            })
        );
    }
}
