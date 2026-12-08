//! Contract-sync tests: the hand-written halves of the geometry contract
//! (the shim's Java, the house pack's includes) held to the tables in
//! `ferridian_contract::geometry` and `CameraUniforms::STD140_FIELDS`, which
//! the CLI renders `uniforms.glsl`, `material.glsl`, `camera.slang` and the
//! editor reference from. Add a uniform or a material in one place and
//! forget the other, and one of these names the file that disagrees.
//!
//! The comparison is structural (names, types, order, ids), so the
//! hand-written files keep their own comments and formatting.

use std::fs;
use std::path::PathBuf;

use ferridian_contract::geometry::{
    GlslType, MATERIALS, SAMPLERS, SHIM_DEFINES, UNIFORM_BLOCK, UNIFORMS, uniform_block_size,
};

use crate::editor;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(relative: &str) -> String {
    let path = repo().join(relative);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

const RENDERER: &str = "shim/fabric/src/main/java/io/ferridian/shim/render/FerridianRenderer.java";
const MATERIALS_JAVA: &str = "shim/fabric/src/main/java/io/ferridian/shim/render/Materials.java";
const FERROUS_INCLUDE: &str = "packs/ferrous/resourcepack/assets/ferridian/shaders/include";
const FERROUS_COMMON: &str = "packs/ferrous/shaders/common.slang";
const SHIM_JAVA: &str = "shim/fabric/src/main/java/io/ferridian/shim";

/// Every `.java` file under the Fabric shim, concatenated.
fn shim_java() -> String {
    fn walk(dir: &std::path::Path, out: &mut String) {
        let mut entries: Vec<_> = fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
            .flatten()
            .map(|entry| entry.path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "java") {
                out.push_str(&fs::read_to_string(&path).expect("readable java"));
            }
        }
    }
    let mut out = String::new();
    walk(&repo().join(SHIM_JAVA), &mut out);
    out
}

/// Samplers the shim binds for its own shaders (in `shim/common`'s assets),
/// which no pack shader sees: `DhDepth` is Distant Horizons' LOD depth,
/// read by `ferridian:core/dh_depth` (see `DhDepth.java`).
const SHIM_INTERNAL_SAMPLERS: &[&str] = &["DhDepth"];

/// Names the shim declares as `withUniform("Name", UniformType.COMBINED_IMAGE_SAMPLER)`
/// for pack shaders (everything but [`SHIM_INTERNAL_SAMPLERS`]).
fn shim_samplers(java: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = java;
    while let Some(at) = rest.find(".withUniform(\"") {
        rest = &rest[at + ".withUniform(\"".len()..];
        let Some(end) = rest.find('"') else { break };
        let name = &rest[..end];
        if rest[end..]
            .trim_start_matches(['"', ',', ' '])
            .starts_with("UniformType.COMBINED_IMAGE_SAMPLER")
            && !SHIM_INTERNAL_SAMPLERS.contains(&name)
        {
            names.push(name.to_owned());
        }
    }
    names.sort();
    names
}

/// `(type, name)` members of the first `{ ... }` after `opener`, with
/// comments stripped.
fn block_members(source: &str, opener: &str) -> Vec<(String, String)> {
    let start = source
        .find(opener)
        .unwrap_or_else(|| panic!("no `{opener}`"));
    let body = &source[start..];
    let open = body.find('{').expect("block has a body");
    let close = body[open..].find('}').expect("block is closed") + open;
    body[open + 1..close]
        .lines()
        .map(|line| line.split("//").next().unwrap_or("").trim())
        .filter(|line| !line.is_empty())
        .flat_map(|line| line.split(';'))
        .filter_map(|decl| {
            let mut words = decl.split_whitespace();
            Some((words.next()?.to_owned(), words.next()?.to_owned()))
        })
        .collect()
}

fn contract_uniforms() -> Vec<(String, String)> {
    UNIFORMS
        .iter()
        .map(|f| (f.ty.as_glsl().to_owned(), f.name.to_owned()))
        .collect()
}

#[test]
fn shim_uploads_the_contracts_uniform_block() {
    let java = read(RENDERER);
    let start = java
        .find("void writeUniforms")
        .expect("FerridianRenderer.writeUniforms");
    let body = &java[start..];
    let end = body
        .find(".get(")
        .or_else(|| body.find(".build("))
        .unwrap_or(body.len());
    let mut uploaded = Vec::new();
    let mut rest = &body[..end];
    while let Some(at) = rest.find(".put") {
        rest = &rest[at + 4..];
        if rest.starts_with("Mat4f(") {
            uploaded.push(GlslType::Mat4);
        } else if rest.starts_with("Vec4(") {
            uploaded.push(GlslType::Vec4);
        }
    }
    let expected: Vec<GlslType> = UNIFORMS.iter().map(|f| f.ty).collect();
    assert_eq!(
        uploaded, expected,
        "{RENDERER}: writeUniforms' put* sequence no longer matches ferridian_contract::geometry::UNIFORMS"
    );
    let mats = UNIFORMS.iter().filter(|f| f.ty == GlslType::Mat4).count();
    let vecs = UNIFORMS.len() - mats;
    assert!(
        java.contains(&format!("UBO_SIZE = {mats} * 64 + {vecs} * 16")),
        "{RENDERER}: UBO_SIZE should be {mats} * 64 + {vecs} * 16 = {} bytes",
        uniform_block_size()
    );
}

#[test]
fn shim_material_ids_match_the_contract() {
    let java = read(MATERIALS_JAVA);
    let declared: Vec<(String, u32)> = java
        .lines()
        .filter_map(|line| line.trim().strip_prefix("public static final int "))
        .filter_map(|rest| {
            let (name, value) = rest.trim_end_matches(';').split_once('=')?;
            Some((name.trim().to_owned(), value.trim().parse().ok()?))
        })
        .collect();
    let expected: Vec<(String, u32)> = MATERIALS
        .iter()
        .map(|m| (m.name.to_owned(), m.id))
        .collect();
    assert_eq!(
        declared, expected,
        "{MATERIALS_JAVA} disagrees with ferridian_contract::geometry::MATERIALS"
    );
}

#[test]
fn ferrous_uniforms_match_the_contract() {
    let source = read(&format!("{FERROUS_INCLUDE}/uniforms.glsl"));
    assert_eq!(
        block_members(&source, &format!("uniform {UNIFORM_BLOCK}")),
        contract_uniforms(),
        "{FERROUS_INCLUDE}/uniforms.glsl: FerridianUniforms disagrees with the contract (`ferridian reference` prints the generated block)"
    );
    // And the generated file says the same thing.
    assert_eq!(
        block_members(
            &editor::uniforms_glsl(),
            &format!("uniform {UNIFORM_BLOCK}")
        ),
        contract_uniforms()
    );
}

#[test]
fn ferrous_material_defines_match_the_contract() {
    let defines = |source: &str| -> Vec<(String, u32)> {
        source
            .lines()
            .filter_map(|line| line.trim().strip_prefix("#define MAT_"))
            .filter_map(|rest| {
                let mut words = rest.split_whitespace();
                Some((words.next()?.to_owned(), words.next()?.parse().ok()?))
            })
            .collect()
    };
    let expected: Vec<(String, u32)> = MATERIALS
        .iter()
        .map(|m| (m.name.to_owned(), m.id))
        .collect();
    assert_eq!(
        defines(&read(&format!("{FERROUS_INCLUDE}/material.glsl"))),
        expected,
        "{FERROUS_INCLUDE}/material.glsl: MAT_* defines disagree with the contract"
    );
    assert_eq!(defines(&editor::material_glsl()), expected);
}

#[test]
fn ferrous_camera_struct_matches_the_contract() {
    let expected: Vec<(String, String)> = editor::camera_members()
        .into_iter()
        .map(|m| (m.ty.to_owned(), m.name))
        .collect();
    assert_eq!(
        block_members(&read(FERROUS_COMMON), "struct Camera"),
        expected,
        "{FERROUS_COMMON}: struct Camera disagrees with CameraUniforms::STD140_FIELDS"
    );
    assert_eq!(
        block_members(&editor::camera_slang(), "struct Camera"),
        expected
    );
}

#[test]
fn shim_binds_the_contracts_samplers() {
    let mut expected: Vec<String> = SAMPLERS
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .collect();
    expected.sort();
    assert_eq!(
        shim_samplers(&shim_java()),
        expected,
        "{SHIM_JAVA}: the samplers the shim's bind group layouts declare disagree with ferridian_contract::geometry::SAMPLERS"
    );
}

#[test]
fn shim_adds_the_contracts_defines() {
    let java = shim_java();
    for define in SHIM_DEFINES {
        assert!(
            java.contains(&format!("\"{}\"", define.name)),
            "{SHIM_JAVA}: no shim code adds the contract's {} define",
            define.name
        );
    }
}

#[test]
fn ferrous_declares_the_contracts_samplers() {
    let source = read(&format!("{FERROUS_INCLUDE}/uniforms.glsl"));
    for (name, _) in SAMPLERS {
        assert!(
            source.contains(&format!("uniform sampler2D {name};")),
            "{FERROUS_INCLUDE}/uniforms.glsl does not declare the contract's {name} sampler"
        );
    }
}

#[test]
fn parser_sees_a_drifted_block() {
    let drifted = "layout(std140) uniform FerridianUniforms {\n    mat4 ShadowView; // x\n    vec4 Extra;\n};";
    assert_eq!(
        block_members(drifted, "uniform FerridianUniforms"),
        vec![
            ("mat4".into(), "ShadowView".into()),
            ("vec4".into(), "Extra".into())
        ]
    );
    assert_ne!(
        block_members(drifted, "uniform FerridianUniforms"),
        contract_uniforms()
    );
}
