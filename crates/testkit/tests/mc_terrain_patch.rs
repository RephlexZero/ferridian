//! Does a hand-patched Minecraft 26.2 `terrain.vsh`/`terrain.fsh` compile,
//! and does it produce the signals `TIER3-ROUTES.md` §2.3 says route 3a can
//! reach? This is the standalone experiment §5 names as the biggest gap
//! between "argued" and "known" in that document.
//!
//! The shaders are **not** in this repository (Mojang's GLSL is never
//! committed). `tools/mc-terrain-patch/build.sh` reads them out of a local
//! 26.2 client jar, splices in the patches, and compiles every variant
//! through the game's own Blaze3D classes — `GlslPreprocessor`,
//! `GlslCompiler.createIntermediary` (LWJGL's shaderc with the game's own
//! options), and the rebinding `GlslCompiler.compile` performs before it
//! touches Vulkan — writing rebound SPIR-V to `target/mc-terrain-patch`.
//! These tests consume that output. Without it they skip, loudly; with
//! `FERRIDIAN_MC_TERRAIN_SPV` set they require it.
//!
//! What this file restates by hand, because it is the one step the tool
//! cannot run without a live `VulkanDevice` (`VulkanRenderPipeline.compile`):
//! the pipeline state. Every piece is either read from the tool's
//! `<pipeline>.pipeline` dump of the real `RenderPipeline` object (vertex
//! format, cull, depth test — checked against what this file hardcodes) or
//! from `javap -c` on 26.2's Vulkan backend: a positive-height viewport
//! (`VulkanRenderPass`), `VK_FRONT_FACE_CLOCKWISE` with back-face culling
//! (`VulkanRenderPipeline`), an un-flipped projection matrix
//! (`Projection.getMatrix` calls JOML `setPerspective` with far/near swapped —
//! reversed-Z, no Y flip), and Mojang's quad index pattern `0,1,2,2,3,0`
//! (`RenderSystem$AutoStorageIndexBuffer`). The fragment outputs go to
//! `R32G32B32A32_SFLOAT` attachments rather than the game's single
//! `RGBA8_UNORM` one, so values can be compared at full precision.
//!
//! The scene is block-shaped on purpose: a unit cube resting on a 3×3 floor
//! of separate one-block quads, all in Minecraft's 28-byte `BLOCK` vertex
//! format, offset by a non-zero `ChunkPosition`, viewed from a camera with a
//! fractional position so `CameraBlockPos`/`CameraOffset` are exercised.
//! Every expectation is computed on the CPU by ray-casting the same camera
//! through the same geometry — never read back from another GPU output —
//! so a sabotaged signal cannot vouch for itself.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use ash::vk;
use ferridian_contract::{Mat4, perspective_reversed_z};
use ferridian_testkit::{
    DEPTH_FORMAT, GpuImage, RgbaImage, TestGpu, create_target_with_format, gpu_tests_enabled,
    read_back_f32, upload_texture,
};
use ferridian_vk_rt::VkRuntime;

const WIDTH: u32 = 384;
const HEIGHT: u32 = 320;
const SUBMIT_TIMEOUT_NS: u64 = 10_000_000_000;

// ---------------------------------------------------------------------------
// Locating the compiled variants
// ---------------------------------------------------------------------------

fn spv_root() -> Option<PathBuf> {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if let Some(dir) = std::env::var_os("FERRIDIAN_MC_TERRAIN_SPV") {
        // Relative paths are relative to the workspace root, not to the
        // crate directory nextest runs the binary in.
        let dir = workspace.join(PathBuf::from(dir));
        assert!(
            dir.join("report.txt").is_file(),
            "FERRIDIAN_MC_TERRAIN_SPV={} has no report.txt — run tools/mc-terrain-patch/build.sh",
            dir.display()
        );
        return Some(dir);
    }
    let default = workspace.join("target/mc-terrain-patch");
    default.join("report.txt").is_file().then_some(default)
}

macro_rules! require_terrain_spv {
    () => {
        match spv_root() {
            Some(root) => root,
            None => {
                eprintln!(
                    "skipped: no patched Minecraft terrain SPIR-V — run tools/mc-terrain-patch/build.sh \
                     (needs a local 26.2 client jar), or set FERRIDIAN_MC_TERRAIN_SPV"
                );
                return;
            }
        }
    };
}

macro_rules! require_gpu_and_spv {
    () => {{
        if !gpu_tests_enabled() {
            eprintln!("skipped: set FERRIDIAN_GPU_TESTS=1 to run GPU tests");
            return;
        }
        require_terrain_spv!()
    }};
}

const PIPELINES: [&str; 3] = ["solid_terrain", "cutout_terrain", "translucent_terrain"];

const VARIANTS: [&str; 11] = [
    "vanilla",
    "fragment-only",
    "fragment-only-written-first",
    "fragment-only-written-first-explicit-locations",
    "full",
    "full-varying-declared-first",
    "sabotage-normal-swapped-derivatives",
    "sabotage-normal-flat-varying",
    "sabotage-albedo-after-lighting",
    "sabotage-light-includes-texture",
    "sabotage-material-dropped",
];

// ---------------------------------------------------------------------------
// A minimal SPIR-V interface walker: names, locations, bindings, block member
// offsets. Only what this test needs; the input is our own build output.
// ---------------------------------------------------------------------------

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const DECORATION_BUILTIN: u32 = 11;
const DECORATION_LOCATION: u32 = 30;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_OUTPUT: u32 = 3;

#[derive(Default, Debug)]
struct Interface {
    names: BTreeMap<u32, String>,
    member_names: BTreeMap<(u32, u32), String>,
    member_offsets: BTreeMap<(u32, u32), u32>,
    decorations: BTreeMap<(u32, u32), u32>,
    pointee: BTreeMap<u32, u32>,
    /// Struct types with a BuiltIn member (gl_PerVertex and friends).
    builtin_blocks: BTreeSet<u32>,
    variables: Vec<(u32, u32, u32)>, // (id, storage class, pointer type)
}

fn spirv_string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

impl Interface {
    fn parse(words: &[u32]) -> Interface {
        assert_eq!(words[0], 0x0723_0203, "not a SPIR-V module");
        let mut out = Interface::default();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            let op = words[at] & 0xffff;
            assert!(count > 0 && at + count <= words.len(), "truncated SPIR-V");
            let operands = &words[at + 1..at + count];
            match op {
                OP_NAME => {
                    out.names.insert(operands[0], spirv_string(&operands[1..]));
                }
                OP_MEMBER_NAME => {
                    out.member_names
                        .insert((operands[0], operands[1]), spirv_string(&operands[2..]));
                }
                OP_TYPE_POINTER => {
                    out.pointee.insert(operands[0], operands[2]);
                }
                OP_VARIABLE => out.variables.push((operands[1], operands[2], operands[0])),
                OP_DECORATE if operands.len() >= 2 => {
                    let value = operands.get(2).copied().unwrap_or(0);
                    out.decorations.insert((operands[0], operands[1]), value);
                }
                OP_MEMBER_DECORATE if operands[2] == DECORATION_OFFSET => {
                    out.member_offsets
                        .insert((operands[0], operands[1]), operands[3]);
                }
                OP_MEMBER_DECORATE if operands[2] == DECORATION_BUILTIN => {
                    out.builtin_blocks.insert(operands[0]);
                }
                _ => {}
            }
            at += count;
        }
        out
    }

    /// The name Blaze3D (via SPIRV-Cross) knows a variable by: its own name,
    /// or for an anonymous-instance uniform block, the block type's name.
    fn resource_name(&self, id: u32, pointer_type: u32) -> String {
        match self.names.get(&id) {
            Some(name) if !name.is_empty() => name.clone(),
            _ => self
                .pointee
                .get(&pointer_type)
                .and_then(|ty| self.names.get(ty))
                .cloned()
                .unwrap_or_default(),
        }
    }

    /// Non-builtin stage variables of `storage` (Input/Output), name -> location.
    fn stage_locations(&self, storage: u32) -> BTreeMap<String, u32> {
        self.variables
            .iter()
            .filter(|(id, class, ty)| {
                *class == storage
                    && !self.decorations.contains_key(&(*id, DECORATION_BUILTIN))
                    && !self
                        .pointee
                        .get(ty)
                        .is_some_and(|t| self.builtin_blocks.contains(t))
            })
            .map(|(id, _, ty)| {
                let location = *self
                    .decorations
                    .get(&(*id, DECORATION_LOCATION))
                    .unwrap_or_else(|| panic!("stage variable %{id} has no Location"));
                (self.resource_name(*id, *ty), location)
            })
            .collect()
    }

    /// Descriptor resources, name -> (set, binding, storage class).
    fn resources(&self) -> BTreeMap<String, (u32, u32, u32)> {
        self.variables
            .iter()
            .filter(|(_, class, _)| *class == STORAGE_UNIFORM || *class == STORAGE_UNIFORM_CONSTANT)
            .map(|(id, class, ty)| {
                let set = self.decorations[&(*id, DECORATION_DESCRIPTOR_SET)];
                let binding = self.decorations[&(*id, DECORATION_BINDING)];
                (self.resource_name(*id, *ty), (set, binding, *class))
            })
            .collect()
    }

    /// Member name -> byte offset for the uniform block named `block`.
    fn block_offsets(&self, block: &str) -> Option<BTreeMap<String, u32>> {
        let struct_id = self
            .names
            .iter()
            .find(|(id, name)| {
                name.as_str() == block && self.member_offsets.keys().any(|(sid, _)| sid == *id)
            })
            .map(|(id, _)| *id)?;
        Some(
            self.member_offsets
                .iter()
                .filter(|((sid, _), _)| *sid == struct_id)
                .map(|((sid, member), offset)| {
                    (self.member_names[&(*sid, *member)].clone(), *offset)
                })
                .collect(),
        )
    }
}

struct Modules {
    variant: String,
    pipeline: String,
    vertex: Vec<u32>,
    fragment: Vec<u32>,
    vi: Interface,
    fi: Interface,
    /// `index TYPE name` lines: the bind-group entry list Blaze3D built.
    bindings: Vec<(u32, String, String)>,
    /// The tool's dump of the real `RenderPipeline` object.
    pipeline_state: String,
}

fn read_words(path: &Path) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{} is not word-aligned", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load(root: &Path, variant: &str, pipeline: &str) -> Modules {
    let dir = root.join(variant);
    let vertex = read_words(&dir.join(format!("{pipeline}.vsh.spv")));
    let fragment = read_words(&dir.join(format!("{pipeline}.fsh.spv")));
    let bindings = std::fs::read_to_string(dir.join(format!("{pipeline}.bindings")))
        .expect("bindings dump")
        .lines()
        .map(|line| {
            let mut parts = line.split_whitespace();
            (
                parts.next().unwrap().parse().unwrap(),
                parts.next().unwrap().to_owned(),
                parts.next().unwrap().to_owned(),
            )
        })
        .collect();
    Modules {
        variant: variant.to_owned(),
        pipeline: pipeline.to_owned(),
        vi: Interface::parse(&vertex),
        fi: Interface::parse(&fragment),
        vertex,
        fragment,
        bindings,
        pipeline_state: std::fs::read_to_string(dir.join(format!("{pipeline}.pipeline")))
            .expect("pipeline dump"),
    }
}

/// What `rebind` + `createFromSpirv` actually produced, checked for the
/// properties a working pipeline needs. Returns the fragment output map.
fn check_interface(m: &Modules) -> Result<BTreeMap<String, u32>, String> {
    let mut problems = Vec::new();

    // Vertex inputs follow the pipeline's vertex-format element order.
    let inputs = m.vi.stage_locations(STORAGE_INPUT);
    let elements: Vec<&str> = m
        .pipeline_state
        .lines()
        .filter_map(|l| l.strip_prefix("vertex_element "))
        .map(|l| l.split_whitespace().next().unwrap())
        .collect();
    for (index, name) in elements.iter().enumerate() {
        if inputs.get(*name) != Some(&(index as u32)) {
            problems.push(format!(
                "vertex input {name} at {:?}, expected {index}",
                inputs.get(*name)
            ));
        }
    }

    // Every fragment input must land on the vertex output of the same name.
    let vs_out = m.vi.stage_locations(STORAGE_OUTPUT);
    for (name, location) in m.fi.stage_locations(STORAGE_INPUT) {
        match vs_out.get(&name) {
            Some(vs_location) if *vs_location == location => {}
            other => problems.push(format!(
                "fsh input {name}@{location} vs vsh output {other:?}"
            )),
        }
    }

    // Every resource sits at its bind-group index, set 0, in whichever stage uses it.
    let mut resources = m.vi.resources();
    resources.extend(m.fi.resources());
    for (index, _kind, name) in &m.bindings {
        match resources.get(name) {
            Some((0, binding, _)) if binding == index => {}
            other => problems.push(format!(
                "resource {name} at {other:?}, expected (0, {index})"
            )),
        }
    }

    // pack-format's reflection (the code §2.2/§2.6 say a reflection-keyed
    // patch would reuse) must accept a real compiled terrain module.
    for (stage, words) in [("vsh", &m.vertex), ("fsh", &m.fragment)] {
        if let Err(e) = ferridian_pack_format::reflect_spirv(words) {
            problems.push(format!("pack-format reflection rejected {stage}: {e}"));
        }
    }

    if problems.is_empty() {
        Ok(m.fi.stage_locations(STORAGE_OUTPUT))
    } else {
        Err(problems.join("; "))
    }
}

// ---------------------------------------------------------------------------
// The scene: block-shaped geometry in the BLOCK vertex format
// ---------------------------------------------------------------------------

type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(a: V3) -> V3 {
    scale(a, 1.0 / dot(a, a).sqrt())
}

/// Section origin in world blocks — deliberately not zero.
const CHUNK_POSITION: [i32; 3] = [16, 64, -32];
/// Camera in world space, deliberately fractional.
const CAMERA: V3 = [16.0 + 1.37, 64.0 + 3.11, -32.0 + 8.93];
const LOOK_AT: V3 = [16.0 + 4.6, 64.0 + 0.45, -32.0 + 4.4];
const FOV_Y_DEGREES: f64 = 70.0;
const NEAR: f32 = 0.05;
const FAR: f32 = 256.0;
const ATLAS_SIZE: u32 = 64;
const TILE: u32 = 16; // 4x4 tiles of 16x16 texels
const LIGHTMAP_SIZE: u32 = 16;

/// One Minecraft-style face quad: corners `o, o+a, o+a+b, o+b`,
/// counter-clockwise seen from outside (`a × b` is the outward normal).
#[derive(Clone, Copy, Debug)]
struct Face {
    origin: V3, // section-local
    a: V3,
    b: V3,
    tile: u32,
    /// Per-face vertex colour, as the mesher bakes it (shade × tint).
    color: [u8; 4],
    /// Lightmap coordinate (block, sky) × 16, i.e. texel × 16.
    uv2: [i16; 2],
}

impl Face {
    fn normal(&self) -> V3 {
        normalize(cross(self.a, self.b))
    }
    fn uv_origin(&self) -> [f64; 2] {
        [
            f64::from(self.tile % 4) * 0.25,
            f64::from(self.tile / 4) * 0.25,
        ]
    }
}

#[derive(Clone)]
struct Scene {
    faces: Vec<Face>,
    view: Mat4, // row-major world(camera-relative) -> view rotation
    projection: Mat4,
    camera_block: [i32; 3],
    camera_offset: [f32; 3],
}

fn shade_tint(shade: f64, tint: [u8; 3]) -> [u8; 4] {
    let s = |c: u8| (f64::from(c) * shade).round() as u8;
    [s(tint[0]), s(tint[1]), s(tint[2]), 255]
}

/// `lighting` selects one of two baked-lighting setups (vertex colours and
/// lightmap coordinates) — the albedo must not care which.
fn scene(lighting: u32) -> Scene {
    let x = [1.0, 0.0, 0.0];
    let y = [0.0, 1.0, 0.0];
    let z = [0.0, 0.0, 1.0];
    let tints: [[u8; 3]; 2] = [[255, 255, 255], [214, 236, 180]];
    let tint = tints[lighting as usize];
    let mut faces = Vec::new();
    // The cube, [4,5] x [0,1] x [4,5]: (origin, a, b, Minecraft face shade).
    let cube = [
        ([4.0, 1.0, 4.0], z, x, 1.0), // +Y
        ([4.0, 0.0, 4.0], x, z, 0.5), // -Y
        ([4.0, 0.0, 5.0], x, y, 0.8), // +Z
        ([4.0, 0.0, 4.0], y, x, 0.8), // -Z
        ([5.0, 0.0, 4.0], y, z, 0.6), // +X
        ([4.0, 0.0, 4.0], z, y, 0.6), // -X
    ];
    for (origin, a, b, shade) in cube {
        faces.push((origin, a, b, shade));
    }
    // A 3x3 floor of separate one-block top faces at y = 0.
    for j in 0..3 {
        for i in 0..3 {
            faces.push(([3.0 + f64::from(i), 0.0, 3.0 + f64::from(j)], z, x, 1.0));
        }
    }
    let faces = faces
        .into_iter()
        .enumerate()
        .map(|(index, (origin, a, b, shade))| {
            let index = index as i16;
            let (block, sky) = if lighting == 0 {
                ((index * 5) % 16, 15 - (index * 3) % 16)
            } else {
                ((index * 7 + 3) % 16, (index * 11 + 1) % 16)
            };
            let shade = if lighting == 0 { shade } else { shade * 0.9 };
            Face {
                origin,
                a,
                b,
                tile: index as u32,
                color: shade_tint(shade, tint),
                uv2: [block * 16, sky * 16],
            }
        })
        .collect();

    let forward = normalize(sub(LOOK_AT, CAMERA));
    let right = normalize(cross(forward, [0.0, 1.0, 0.0]));
    let up = cross(right, forward);
    let back = scale(forward, -1.0);
    let row = |v: V3| [v[0] as f32, v[1] as f32, v[2] as f32];
    let (r, u, k) = (row(right), row(up), row(back));
    let view: Mat4 = [
        r[0], r[1], r[2], 0.0, //
        u[0], u[1], u[2], 0.0, //
        k[0], k[1], k[2], 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let projection = perspective_reversed_z(
        FOV_Y_DEGREES.to_radians() as f32,
        WIDTH as f32 / HEIGHT as f32,
        NEAR,
        FAR,
    );
    let camera_block = [
        CAMERA[0].floor() as i32,
        CAMERA[1].floor() as i32,
        CAMERA[2].floor() as i32,
    ];
    // pos = Position + (ChunkPosition - CameraBlockPos) + CameraOffset must
    // equal world - camera, so CameraOffset = CameraBlockPos - camera.
    let camera_offset = [
        (f64::from(camera_block[0]) - CAMERA[0]) as f32,
        (f64::from(camera_block[1]) - CAMERA[1]) as f32,
        (f64::from(camera_block[2]) - CAMERA[2]) as f32,
    ];
    Scene {
        faces,
        view,
        projection,
        camera_block,
        camera_offset,
    }
}

/// 28-byte `DefaultVertexFormat.BLOCK` vertices plus Mojang's quad indices.
fn vertex_data(scene: &Scene) -> (Vec<u8>, Vec<u32>) {
    let mut bytes = Vec::new();
    let mut indices = Vec::new();
    for (q, face) in scene.faces.iter().enumerate() {
        let [u0, v0] = face.uv_origin();
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        for (s, t) in corners {
            let p = add(face.origin, add(scale(face.a, s), scale(face.b, t)));
            for c in p {
                bytes.extend_from_slice(&(c as f32).to_le_bytes());
            }
            bytes.extend_from_slice(&face.color);
            bytes.extend_from_slice(&((u0 + s * 0.25) as f32).to_le_bytes());
            bytes.extend_from_slice(&((v0 + t * 0.25) as f32).to_le_bytes());
            for c in face.uv2 {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let base = (q * 4) as u32;
        indices.extend([0, 1, 2, 2, 3, 0].map(|i| base + i));
    }
    assert_eq!(bytes.len(), scene.faces.len() * 4 * 28);
    (bytes, indices)
}

fn hash(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

fn channel(seed: u32) -> u8 {
    40 + (hash(seed) % 190) as u8
}

/// The block atlas: 4x4 tiles, each a 2x2 grid of 8x8-texel blocks, every
/// block a distinct colour (so a face's albedo is not constant).
fn atlas_texel(seed: u32, x: u32, y: u32) -> [u8; 4] {
    let tile = x / TILE + 4 * (y / TILE);
    let block = (x % TILE) / 8 + 2 * ((y % TILE) / 8);
    let key = seed * 1_000 + tile * 4 + block;
    [
        channel(key * 3),
        channel(key * 3 + 1),
        channel(key * 3 + 2),
        255,
    ]
}

fn lightmap_texel(seed: u32, x: u32, y: u32) -> [u8; 4] {
    let key = 50_000 + seed * 1_000 + x + 16 * y;
    [
        channel(key * 3),
        channel(key * 3 + 1),
        channel(key * 3 + 2),
        255,
    ]
}

fn image(size: u32, texel: impl Fn(u32, u32) -> [u8; 4]) -> RgbaImage {
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            pixels.extend_from_slice(&texel(x, y));
        }
    }
    RgbaImage::from_pixels(size, size, pixels)
}

fn unorm(c: [u8; 4]) -> [f64; 4] {
    c.map(|v| f64::from(v) / 255.0)
}

// ---------------------------------------------------------------------------
// CPU reference: ray-cast every pixel centre through the same camera
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Hit {
    face: usize,
    s: f64,
    t: f64,
    distance: f64,
}

/// The world-space (camera-relative) direction through a pixel centre.
fn pixel_ray(scene: &Scene, px: u32, py: u32) -> V3 {
    let p00 = f64::from(scene.projection[0]);
    let p11 = f64::from(scene.projection[5]);
    let row = |r: usize| {
        [
            f64::from(scene.view[r * 4]),
            f64::from(scene.view[r * 4 + 1]),
            f64::from(scene.view[r * 4 + 2]),
        ]
    };
    let (right, up, back) = (row(0), row(1), row(2));
    // Positive-height viewport: framebuffer y grows with NDC y, and this
    // projection does not flip, so NDC y is view-space up.
    let nx = (f64::from(px) + 0.5) / f64::from(WIDTH) * 2.0 - 1.0;
    let ny = (f64::from(py) + 0.5) / f64::from(HEIGHT) * 2.0 - 1.0;
    add(
        add(scale(right, nx / p00), scale(up, ny / p11)),
        scale(back, -1.0),
    )
}

/// Where a ray meets a face's *plane* (unbounded `s`, `t`), if in front of
/// the camera and front-facing — the same extrapolation a helper
/// invocation outside the face performs.
fn plane_hit(face: &Face, dir: V3) -> Option<Hit> {
    let n = face.normal();
    let denom = dot(dir, n);
    if denom >= 0.0 {
        return None; // back-facing: culled
    }
    let origin = sub(add(face.origin, CHUNK_POSITION.map(f64::from)), CAMERA);
    let t_ray = dot(origin, n) / denom;
    if t_ray <= 0.0 {
        return None;
    }
    let local = sub(scale(dir, t_ray), origin);
    Some(Hit {
        face: usize::MAX,
        s: dot(local, face.a),
        t: dot(local, face.b),
        distance: t_ray * dot(dir, dir).sqrt(),
    })
}

fn ray_cast(scene: &Scene) -> Vec<Option<Hit>> {
    let mut hits = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for py in 0..HEIGHT {
        for px in 0..WIDTH {
            let dir = pixel_ray(scene, px, py);
            let mut best: Option<Hit> = None;
            for (index, face) in scene.faces.iter().enumerate() {
                let Some(hit) = plane_hit(face, dir) else {
                    continue;
                };
                if !(0.0..=1.0).contains(&hit.s) || !(0.0..=1.0).contains(&hit.t) {
                    continue;
                }
                if best.is_none_or(|b| hit.distance < b.distance) {
                    best = Some(Hit { face: index, ..hit });
                }
            }
            hits.push(best);
        }
    }
    hits
}

/// A pixel centre so close to a face edge that the rasterizer's tie-break,
/// not geometry, decides which face covers it.
fn ambiguous(hit: &Hit) -> bool {
    const EPS: f64 = 1e-4;
    hit.s < EPS || hit.s > 1.0 - EPS || hit.t < EPS || hit.t > 1.0 - EPS
}

fn hit_uv(scene: &Scene, hit: &Hit) -> [f64; 2] {
    let [u0, v0] = scene.faces[hit.face].uv_origin();
    [u0 + hit.s * 0.25, v0 + hit.t * 0.25]
}

/// Which 8x8 colour block of the atlas a UV lands in (stable across a
/// sampleNearest transition band only when all neighbours agree).
fn atlas_block(uv: [f64; 2]) -> (u32, u32) {
    let size = f64::from(ATLAS_SIZE);
    let texel = |c: f64| ((c * size).floor().max(0.0) as u32).min(ATLAS_SIZE - 1);
    (texel(uv[0]) / 8, texel(uv[1]) / 8)
}

/// The atlas UVs of a pixel and its eight neighbours, all on the pixel's
/// own face plane (extrapolated past the face's edges, into whatever atlas
/// tile lies beyond). `sampleNearest` blends linearly across a texel edge
/// within about half a screen pixel of it, so if these UVs span more than
/// one 8x8 colour block the pixel may legitimately be a blend of them.
fn footprint(reference: &Reference, index: usize, hit: &Hit) -> Vec<[f64; 2]> {
    let face = &reference.scene.faces[hit.face];
    let [u0, v0] = face.uv_origin();
    let (x, y) = ((index as u32 % WIDTH) as i64, (index as u32 / WIDTH) as i64);
    let mut uvs = Vec::with_capacity(9);
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= i64::from(WIDTH) || ny >= i64::from(HEIGHT) {
                continue;
            }
            let dir = pixel_ray(&reference.scene, nx as u32, ny as u32);
            if let Some(h) = plane_hit(face, dir) {
                uvs.push([u0 + h.s * 0.25, v0 + h.t * 0.25]);
            }
        }
    }
    uvs
}

// ---------------------------------------------------------------------------
// Rendering through the patched pipeline
// ---------------------------------------------------------------------------

struct Textures {
    atlas: GpuImage,
    lightmap: GpuImage,
    atlas_seed: u32,
    lightmap_seed: u32,
}

impl Textures {
    fn new(runtime: &VkRuntime, atlas_seed: u32, lightmap_seed: u32) -> Textures {
        Textures {
            atlas: upload_texture(
                runtime,
                &image(ATLAS_SIZE, |x, y| atlas_texel(atlas_seed, x, y)),
            ),
            lightmap: upload_texture(
                runtime,
                &image(LIGHTMAP_SIZE, |x, y| lightmap_texel(lightmap_seed, x, y)),
            ),
            atlas_seed,
            lightmap_seed,
        }
    }

    fn destroy(&mut self, device: &ash::Device) {
        self.atlas.destroy(device);
        self.lightmap.destroy(device);
    }
}

/// Every fragment output, by name, as `WIDTH * HEIGHT` RGBA32F texels.
type Frame = BTreeMap<String, Vec<[f32; 4]>>;

fn memory_type(runtime: &VkRuntime, bits: u32, wanted: vk::MemoryPropertyFlags) -> u32 {
    // SAFETY: plain property query on a live physical device.
    let props = unsafe {
        runtime
            .instance()
            .get_physical_device_memory_properties(runtime.physical_device())
    };
    (0..props.memory_type_count)
        .find(|&i| {
            bits & (1 << i) != 0
                && props.memory_types[i as usize]
                    .property_flags
                    .contains(wanted)
        })
        .expect("no suitable memory type")
}

fn host_buffer(
    runtime: &VkRuntime,
    usage: vk::BufferUsageFlags,
    data: &[u8],
) -> (vk::Buffer, vk::DeviceMemory) {
    let device = runtime.device();
    // SAFETY: create/allocate/bind/map/copy/unmap on a live device; the
    // mapped range is exactly the allocation and outlives the copy.
    unsafe {
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(data.len() as u64)
                    .usage(usage),
                None,
            )
            .expect("create buffer");
        let requirements = device.get_buffer_memory_requirements(buffer);
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type(
                        runtime,
                        requirements.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )),
                None,
            )
            .expect("allocate buffer memory");
        device
            .bind_buffer_memory(buffer, memory, 0)
            .expect("bind buffer memory");
        let mapped = device
            .map_memory(memory, 0, data.len() as u64, vk::MemoryMapFlags::empty())
            .expect("map buffer");
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
        device.unmap_memory(memory);
        (buffer, memory)
    }
}

/// Fill a std140 uniform block by the member offsets the compiled module
/// itself declares — so the CPU side cannot drift from the shader's layout.
struct BlockWriter {
    offsets: BTreeMap<String, u32>,
    bytes: Vec<u8>,
    written: BTreeSet<String>,
}

impl BlockWriter {
    fn new(m: &Modules, block: &str) -> BlockWriter {
        let offsets =
            m.vi.block_offsets(block)
                .or_else(|| m.fi.block_offsets(block))
                .unwrap_or_else(|| panic!("no uniform block {block} in either stage"));
        BlockWriter {
            offsets,
            bytes: vec![0; 256],
            written: BTreeSet::new(),
        }
    }

    fn put(&mut self, member: &str, words: &[[u8; 4]]) -> &mut Self {
        let at = self.offsets[member] as usize;
        for (i, w) in words.iter().enumerate() {
            self.bytes[at + i * 4..at + i * 4 + 4].copy_from_slice(w);
        }
        self.written.insert(member.to_owned());
        self
    }
    fn f32s(&mut self, member: &str, values: &[f32]) -> &mut Self {
        let words: Vec<[u8; 4]> = values.iter().map(|v| v.to_le_bytes()).collect();
        self.put(member, &words)
    }
    fn i32s(&mut self, member: &str, values: &[i32]) -> &mut Self {
        let words: Vec<[u8; 4]> = values.iter().map(|v| v.to_le_bytes()).collect();
        self.put(member, &words)
    }
    /// GLSL mat4 is column-major; `Mat4` is row-major.
    fn mat4(&mut self, member: &str, m: &Mat4) -> &mut Self {
        let mut columns = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                columns[c * 4 + r] = m[r * 4 + c];
            }
        }
        self.f32s(member, &columns)
    }
    fn finish(&self, block: &str) -> Vec<u8> {
        let missing: Vec<_> = self
            .offsets
            .keys()
            .filter(|k| !self.written.contains(*k))
            .collect();
        assert!(
            missing.is_empty(),
            "{block}: members left unset: {missing:?}"
        );
        self.bytes.clone()
    }
}

/// Fog that is actually visible (environmental fog over 0..48 blocks), so
/// "albedo before fog" is a real distinction rather than a vacuous one.
const FOG_COLOR: [f32; 4] = [0.62, 0.71, 0.93, 1.0];
const FOG_END: f32 = 48.0;

fn uniform_blocks(m: &Modules, scene: &Scene) -> BTreeMap<String, Vec<u8>> {
    let mut blocks = BTreeMap::new();
    let mut chunk = BlockWriter::new(m, "ChunkSection");
    chunk
        .mat4("ModelViewMat", &scene.view)
        .f32s("ChunkVisibility", &[1.0])
        .i32s("TextureSize", &[ATLAS_SIZE as i32, ATLAS_SIZE as i32])
        .i32s("ChunkPosition", &CHUNK_POSITION);
    blocks.insert("ChunkSection".to_owned(), chunk.finish("ChunkSection"));
    let mut globals = BlockWriter::new(m, "Globals");
    globals
        .i32s("CameraBlockPos", &scene.camera_block)
        .f32s("CameraOffset", &scene.camera_offset)
        .f32s("ScreenSize", &[WIDTH as f32, HEIGHT as f32])
        .f32s("GlintAlpha", &[0.0])
        .f32s("GameTime", &[0.0])
        .i32s("MenuBlurRadius", &[0])
        .i32s("UseRgss", &[0]);
    blocks.insert("Globals".to_owned(), globals.finish("Globals"));
    let mut projection = BlockWriter::new(m, "Projection");
    projection.mat4("ProjMat", &scene.projection);
    blocks.insert("Projection".to_owned(), projection.finish("Projection"));
    let mut fog = BlockWriter::new(m, "Fog");
    fog.f32s("FogColor", &FOG_COLOR)
        .f32s("FogEnvironmentalStart", &[0.0])
        .f32s("FogEnvironmentalEnd", &[FOG_END])
        .f32s("FogRenderDistanceStart", &[1000.0])
        .f32s("FogRenderDistanceEnd", &[2000.0])
        .f32s("FogSkyEnd", &[1000.0])
        .f32s("FogCloudsEnd", &[1000.0]);
    blocks.insert("Fog".to_owned(), fog.finish("Fog"));
    blocks
}

fn vk_format(gpu_format: &str) -> vk::Format {
    match gpu_format {
        "RGB32_FLOAT" => vk::Format::R32G32B32_SFLOAT,
        "RGBA8_UNORM" => vk::Format::R8G8B8A8_UNORM,
        "RG32_FLOAT" => vk::Format::R32G32_SFLOAT,
        "RG16_SINT" => vk::Format::R16G16_SINT,
        other => panic!("vertex element format {other} not mapped"),
    }
}

/// Assert the real `RenderPipeline` dump says what `render` hardcodes.
fn check_pipeline_state(m: &Modules) {
    for expected in [
        "vertex_stride 28",
        "topology QUADS",
        "cull true",
        "polygon_mode FILL",
        "depthTest=GREATER_THAN_OR_EQUAL, writeDepth=true",
        "format=RGBA8_UNORM, writeMask=15",
    ] {
        assert!(
            m.pipeline_state.contains(expected),
            "{}: pipeline dump no longer says {expected:?} — this harness restates stale state:\n{}",
            m.variant,
            m.pipeline_state
        );
    }
    // Solid and cutout draw unblended; translucent blends, which `render`
    // does not restate — it only ever compiles-and-links translucent.
    let blended = !m.pipeline_state.contains("blendFunction=Optional.empty");
    assert_eq!(
        blended,
        m.pipeline == "translucent_terrain",
        "{}/{}: unexpected blend state:\n{}",
        m.variant,
        m.pipeline,
        m.pipeline_state
    );
}

fn render(gpu: &TestGpu, m: &Modules, scene: &Scene, textures: &Textures) -> Frame {
    check_pipeline_state(m);
    assert_ne!(
        m.pipeline, "translucent_terrain",
        "render() restates unblended state only"
    );
    let outputs = check_interface(m).unwrap_or_else(|e| panic!("{}: {e}", m.variant));
    let runtime = gpu.runtime();
    let device = runtime.device();
    let extent = vk::Extent2D {
        width: WIDTH,
        height: HEIGHT,
    };
    let attachment_count = outputs.len() as u32;
    let mut by_location: Vec<&str> = vec![""; outputs.len()];
    for (name, location) in &outputs {
        assert!(
            (*location as usize) < outputs.len(),
            "{}: fragment output locations are not contiguous: {outputs:?}",
            m.variant
        );
        by_location[*location as usize] = name;
    }

    let (vertices, indices) = vertex_data(scene);
    let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    let blocks = uniform_blocks(m, scene);

    // SAFETY: one linear sequence of Vulkan calls on a live device; every
    // create is destroyed in reverse at the end after a fence wait; create
    // infos only borrow locals that outlive the calls.
    unsafe {
        let (vertex_buffer, vertex_memory) =
            host_buffer(runtime, vk::BufferUsageFlags::VERTEX_BUFFER, &vertices);
        let (index_buffer, index_memory) =
            host_buffer(runtime, vk::BufferUsageFlags::INDEX_BUFFER, &index_bytes);
        let mut uniform_buffers = BTreeMap::new();
        for (name, bytes) in &blocks {
            uniform_buffers.insert(
                name.clone(),
                host_buffer(runtime, vk::BufferUsageFlags::UNIFORM_BUFFER, bytes),
            );
        }

        let sampler = |filter: vk::Filter| {
            device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(filter)
                        .min_filter(filter)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
                .expect("create sampler")
        };
        // Both as the game binds them (javap): LevelRenderer creates the
        // chunk-layer sampler clamp-to-edge with LINEAR min and mag filters
        // (Mojang's `sampleNearest` relies on that to antialias texel
        // edges), and ChunkSectionsToRender binds Sampler2 through
        // `SamplerCache.getClampToEdge(FilterMode.LINEAR)`. The atlas here
        // has no mip chain, unlike the game's.
        let atlas_sampler = sampler(vk::Filter::LINEAR);
        let lightmap_sampler = sampler(vk::Filter::LINEAR);

        // Descriptor set 0: exactly the bind-group entry list Blaze3D built.
        let set_bindings: Vec<vk::DescriptorSetLayoutBinding> = m
            .bindings
            .iter()
            .map(|(index, kind, _)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(*index)
                    .descriptor_type(match kind.as_str() {
                        "UNIFORM_BUFFER" => vk::DescriptorType::UNIFORM_BUFFER,
                        "SAMPLED_IMAGE" => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        other => panic!("bind group entry type {other} not mapped"),
                    })
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
        let set_layout = device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings),
                None,
            )
            .expect("create descriptor set layout");
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 8,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 8,
            },
        ];
        let pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .expect("create descriptor pool");
        let set_layouts = [set_layout];
        let set = device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&set_layouts),
            )
            .expect("allocate descriptor set")[0];
        let buffer_infos: Vec<(u32, [vk::DescriptorBufferInfo; 1])> = m
            .bindings
            .iter()
            .filter(|(_, kind, _)| kind == "UNIFORM_BUFFER")
            .map(|(index, _, name)| {
                let (buffer, _) = uniform_buffers
                    .get(name)
                    .unwrap_or_else(|| panic!("no data for uniform block {name}"));
                (
                    *index,
                    [vk::DescriptorBufferInfo::default()
                        .buffer(*buffer)
                        .range(vk::WHOLE_SIZE)],
                )
            })
            .collect();
        let image_infos: Vec<(u32, [vk::DescriptorImageInfo; 1])> = m
            .bindings
            .iter()
            .filter(|(_, kind, _)| kind == "SAMPLED_IMAGE")
            .map(|(index, _, name)| {
                let (view, sampler) = match name.as_str() {
                    "Sampler0" => (textures.atlas.view, atlas_sampler),
                    "Sampler2" => (textures.lightmap.view, lightmap_sampler),
                    other => panic!("no texture for sampler {other}"),
                };
                (
                    *index,
                    [vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .sampler(sampler)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                )
            })
            .collect();
        let mut writes = Vec::new();
        for (binding, info) in &buffer_infos {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(info),
            );
        }
        for (binding, info) in &image_infos {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(info),
            );
        }
        device.update_descriptor_sets(&writes, &[]);

        // One RGBA32F target per fragment output, at that output's location.
        let mut targets: Vec<GpuImage> = (0..attachment_count)
            .map(|_| {
                create_target_with_format(
                    runtime,
                    WIDTH,
                    HEIGHT,
                    vk::Format::R32G32B32A32_SFLOAT,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                )
            })
            .collect();
        let depth_image = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(DEPTH_FORMAT)
                    .extent(extent.into())
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .expect("create depth image");
        let depth_requirements = device.get_image_memory_requirements(depth_image);
        let depth_memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(depth_requirements.size)
                    .memory_type_index(memory_type(
                        runtime,
                        depth_requirements.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    )),
                None,
            )
            .expect("allocate depth memory");
        device
            .bind_image_memory(depth_image, depth_memory, 0)
            .expect("bind depth memory");
        let depth_view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(depth_image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(DEPTH_FORMAT)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
            .expect("create depth view");

        let mut attachments: Vec<vk::AttachmentDescription> = (0..attachment_count)
            .map(|_| {
                vk::AttachmentDescription::default()
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            })
            .collect();
        attachments.push(
            vk::AttachmentDescription::default()
                .format(DEPTH_FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        );
        let color_refs: Vec<vk::AttachmentReference> = (0..attachment_count)
            .map(|i| {
                vk::AttachmentReference::default()
                    .attachment(i)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            })
            .collect();
        let depth_ref = vk::AttachmentReference::default()
            .attachment(attachment_count)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs)
            .depth_stencil_attachment(&depth_ref)];
        let fragment_stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        let fragment_writes = vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(fragment_stages)
                .dst_stage_mask(fragment_stages)
                .dst_access_mask(fragment_writes),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
        ];
        let render_pass = device
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&dependencies),
                None,
            )
            .expect("create render pass");
        let mut framebuffer_views: Vec<vk::ImageView> = targets.iter().map(|t| t.view).collect();
        framebuffer_views.push(depth_view);
        let framebuffer = device
            .create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&framebuffer_views)
                    .width(WIDTH)
                    .height(HEIGHT)
                    .layers(1),
                None,
            )
            .expect("create framebuffer");

        let vertex_module = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&m.vertex), None)
            .expect("create vertex module from the game-compiled SPIR-V");
        let fragment_module = device
            .create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&m.fragment),
                None,
            )
            .expect("create fragment module from the game-compiled SPIR-V");
        let entry = CString::new("main").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex_module)
                .name(&entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment_module)
                .name(&entry),
        ];
        // Vertex input: the real BLOCK format from the pipeline dump, each
        // element at the location rebind() gave the input of that name.
        let vertex_inputs = m.vi.stage_locations(STORAGE_INPUT);
        let attributes: Vec<vk::VertexInputAttributeDescription> = m
            .pipeline_state
            .lines()
            .filter_map(|l| l.strip_prefix("vertex_element "))
            .map(|l| {
                let parts: Vec<&str> = l.split_whitespace().collect();
                vk::VertexInputAttributeDescription::default()
                    .location(vertex_inputs[parts[0]])
                    .binding(0)
                    .format(vk_format(parts[1]))
                    .offset(parts[2].parse().unwrap())
            })
            .collect();
        let vertex_bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(28)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_bindings)
            .vertex_attribute_descriptions(&attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: WIDTH as f32,
            height: HEIGHT as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        }];
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::BACK)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = (0..attachment_count)
            .map(|_| {
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)
            })
            .collect();
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
        let pipeline_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            )
            .expect("create pipeline layout");
        let pipeline = device
            .create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&input_assembly)
                    .viewport_state(&viewport_state)
                    .rasterization_state(&rasterization)
                    .multisample_state(&multisample)
                    .color_blend_state(&color_blend)
                    .depth_stencil_state(&depth_stencil)
                    .layout(pipeline_layout)
                    .render_pass(render_pass)
                    .subpass(0)],
                None,
            )
            .expect("create graphics pipeline")[0];

        let command_pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(runtime.queue_family_index()),
                None,
            )
            .expect("create command pool");
        let command_buffer = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .expect("allocate command buffer")[0];
        device
            .begin_command_buffer(
                command_buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin command buffer");
        let mut clear_values: Vec<vk::ClearValue> = (0..attachment_count)
            .map(|_| vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            })
            .collect();
        // Reversed-Z: far is 0.
        clear_values.push(vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            },
        });
        device.cmd_begin_render_pass(
            command_buffer,
            &vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(&clear_values),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_bind_descriptor_sets(
            command_buffer,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline_layout,
            0,
            &[set],
            &[],
        );
        device.cmd_bind_vertex_buffers(command_buffer, 0, &[vertex_buffer], &[0]);
        device.cmd_bind_index_buffer(command_buffer, index_buffer, 0, vk::IndexType::UINT32);
        device.cmd_draw_indexed(command_buffer, indices.len() as u32, 1, 0, 0, 0);
        device.cmd_end_render_pass(command_buffer);
        device
            .end_command_buffer(command_buffer)
            .expect("end command buffer");
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("create fence");
        let command_buffers = [command_buffer];
        device
            .queue_submit(
                runtime.queue(),
                &[vk::SubmitInfo::default().command_buffers(&command_buffers)],
                fence,
            )
            .expect("submit");
        device
            .wait_for_fences(&[fence], true, SUBMIT_TIMEOUT_NS)
            .expect("render did not finish within 10s");

        let mut frame = Frame::new();
        for (location, name) in by_location.iter().enumerate() {
            frame.insert(
                (*name).to_owned(),
                read_back_f32(runtime, targets[location].image, WIDTH, HEIGHT),
            );
        }
        // Also keep location 0 under its own key: it is what the game's one
        // colour attachment would receive, whichever output that is.
        frame.insert("@location0".to_owned(), frame[by_location[0]].clone());

        device.destroy_fence(fence, None);
        device.destroy_command_pool(command_pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_shader_module(vertex_module, None);
        device.destroy_shader_module(fragment_module, None);
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        device.destroy_image_view(depth_view, None);
        device.destroy_image(depth_image, None);
        device.free_memory(depth_memory, None);
        for target in &mut targets {
            target.destroy(device);
        }
        device.destroy_descriptor_pool(pool, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_sampler(atlas_sampler, None);
        device.destroy_sampler(lightmap_sampler, None);
        for (buffer, memory) in uniform_buffers.values() {
            device.destroy_buffer(*buffer, None);
            device.free_memory(*memory, None);
        }
        device.destroy_buffer(index_buffer, None);
        device.free_memory(index_memory, None);
        device.destroy_buffer(vertex_buffer, None);
        device.free_memory(vertex_memory, None);
        frame
    }
}

// ---------------------------------------------------------------------------
// The checks — one per §2.3 signal, each against the CPU reference only
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Check {
    name: &'static str,
    checked: usize,
    failures: usize,
    max_error: f64,
    detail: String,
}

impl Check {
    fn passed(&self) -> bool {
        self.checked > 0 && self.failures == 0
    }
}

impl std::fmt::Display for Check {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:<9} {:<4} checked {:>5} px, failing {:>5}, max error {:.3e}{}",
            self.name,
            if self.passed() { "PASS" } else { "FAIL" },
            self.checked,
            self.failures,
            self.max_error,
            self.detail
        )
    }
}

struct Reference {
    scene: Scene,
    hits: Vec<Option<Hit>>,
}

impl Reference {
    fn new(scene: Scene) -> Reference {
        let hits = ray_cast(&scene);
        Reference { scene, hits }
    }

    /// Pixels a check may use: covered, and not a rasterizer tie.
    fn usable(&self) -> impl Iterator<Item = (usize, Hit)> + '_ {
        self.hits
            .iter()
            .enumerate()
            .filter_map(|(i, h)| h.filter(|h| !ambiguous(h)).map(|h| (i, h)))
    }
}

/// `error <= tolerance`, false for NaN — so a NaN output counts as a failure.
fn within(error: f64, tolerance: f64) -> bool {
    error <= tolerance
}

fn max_abs(a: [f32; 4], b: [f64; 4]) -> f64 {
    (0..4)
        .map(|c| (f64::from(a[c]) - b[c]).abs())
        .fold(0.0, f64::max)
}

/// The atlas colour of the 8x8 block a UV falls in.
fn block_color(atlas_seed: u32, uv: [f64; 2]) -> [f64; 4] {
    let (bx, by) = atlas_block(uv);
    unorm(atlas_texel(atlas_seed, bx * 8, by * 8))
}

/// Albedo = the bound atlas texel at the pixel's UV, untouched by lighting or
/// fog. Exact wherever the pixel and its same-face neighbours all sample one
/// 8x8 colour block. Where they straddle two (`sampleNearest`'s linear blend
/// band at a texel edge), the albedo must instead be a blend *of those
/// blocks' colours only* — inside their per-channel bounds — which still
/// rules out any lighting, tint or fog leaking in.
fn check_albedo(frame: &Frame, reference: &Reference, atlas_seed: u32) -> Check {
    let albedo = &frame["ferridianAlbedo"];
    let (mut checked, mut failures, mut max_error, mut banded) = (0, 0, 0.0f64, 0);
    for (index, hit) in reference.usable() {
        let uv = hit_uv(&reference.scene, &hit);
        let block = atlas_block(uv);
        let same_face = footprint(reference, index, &hit);
        if same_face.iter().any(|n| atlas_block(*n) != block) {
            banded += 1;
            checked += 1;
            let colors: Vec<[f64; 4]> = same_face
                .iter()
                .map(|n| block_color(atlas_seed, *n))
                .collect();
            let outside = (0..4)
                .map(|c| {
                    let lo = colors.iter().map(|k| k[c]).fold(f64::INFINITY, f64::min);
                    let hi = colors
                        .iter()
                        .map(|k| k[c])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let v = f64::from(albedo[index][c]);
                    (lo - v).max(v - hi).max(0.0)
                })
                .fold(0.0, f64::max);
            max_error = max_error.max(outside);
            if !within(outside, 1e-6) {
                failures += 1;
            }
            continue;
        }
        let texel = (
            ((uv[0] * f64::from(ATLAS_SIZE)) as u32).min(ATLAS_SIZE - 1),
            ((uv[1] * f64::from(ATLAS_SIZE)) as u32).min(ATLAS_SIZE - 1),
        );
        let expected = unorm(atlas_texel(atlas_seed, texel.0, texel.1));
        let error = max_abs(albedo[index], expected);
        checked += 1;
        max_error = max_error.max(error);
        if !within(error, 1e-6) {
            failures += 1;
        }
    }
    Check {
        name: "albedo",
        checked,
        failures,
        max_error,
        detail: format!(" ({banded} of them in a texel-edge blend band, bounds-checked)"),
    }
}

fn expected_light(scene: &Scene, face: usize, lightmap_seed: u32) -> [f64; 4] {
    let f = &scene.faces[face];
    let texel = lightmap_texel(
        lightmap_seed,
        (f.uv2[0] / 16) as u32,
        (f.uv2[1] / 16) as u32,
    );
    let (color, light) = (unorm(f.color), unorm(texel));
    [0, 1, 2, 3].map(|c| color[c] * light[c])
}

/// Lighting term = the baked vertex colour × lightmap(UV2), i.e. exactly
/// vertexColor, independent of the atlas.
fn check_light(frame: &Frame, reference: &Reference, lightmap_seed: u32) -> Check {
    let light = &frame["ferridianLight"];
    let (mut checked, mut failures, mut max_error) = (0, 0, 0.0f64);
    for (index, hit) in reference.usable() {
        let error = max_abs(
            light[index],
            expected_light(&reference.scene, hit.face, lightmap_seed),
        );
        checked += 1;
        max_error = max_error.max(error);
        // Linear lightmap filtering at an exact texel centre, then an
        // 8-bit x 8-bit product: allow a few float ulps of filtering error.
        if !within(error, 1e-4) {
            failures += 1;
        }
    }
    Check {
        name: "light",
        checked,
        failures,
        max_error,
        detail: String::new(),
    }
}

/// Material proxy = the atlas UV, which names the sampled tile — checked as
/// both the raw coordinate and the tile it identifies.
fn check_material(frame: &Frame, reference: &Reference) -> Check {
    let material = &frame["ferridianMaterial"];
    let (mut checked, mut failures, mut max_error, mut wrong_tile) = (0, 0, 0.0f64, 0);
    for (index, hit) in reference.usable() {
        let uv = hit_uv(&reference.scene, &hit);
        let got = material[index];
        let error = (f64::from(got[0]) - uv[0])
            .abs()
            .max((f64::from(got[1]) - uv[1]).abs());
        let tile =
            (f64::from(got[0]) * 4.0).floor() as i64 + 4 * (f64::from(got[1]) * 4.0).floor() as i64;
        checked += 1;
        max_error = max_error.max(error);
        let tile_ok = tile == i64::from(reference.scene.faces[hit.face].tile);
        if !tile_ok {
            wrong_tile += 1;
        }
        if !within(error, 2e-4) || !tile_ok {
            failures += 1;
        }
    }
    Check {
        name: "material",
        checked,
        failures,
        max_error,
        detail: format!(" ({wrong_tile} px identify the wrong tile)"),
    }
}

/// Which kind of 2x2 derivative quad a pixel sits in, by the CPU reference.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum QuadKind {
    /// All four pixels on one triangle of one face.
    OneTriangle,
    /// One face, but the quad straddles its two triangles' shared diagonal.
    AcrossDiagonal,
    /// Different face quads in the same plane (floor tiles: a UV seam).
    AcrossCoplanarFaces,
    /// A convex/concave block edge, or the silhouette against the sky.
    AcrossCreaseOrSilhouette,
}

fn triangle_of(hit: &Hit) -> u8 {
    // Indices 0,1,2 / 2,3,0 over corners (0,0),(1,0),(1,1),(0,1): the first
    // triangle is the s >= t half.
    u8::from(hit.t > hit.s)
}

fn quad_kind(reference: &Reference, index: usize) -> QuadKind {
    let (x, y) = ((index as u32 % WIDTH) & !1, (index as u32 / WIDTH) & !1);
    let members: Vec<Option<Hit>> = [(0, 0), (1, 0), (0, 1), (1, 1)]
        .iter()
        .map(|(dx, dy)| reference.hits[((y + dy) * WIDTH + x + dx) as usize])
        .collect();
    if members.iter().any(Option::is_none) {
        return QuadKind::AcrossCreaseOrSilhouette;
    }
    let hits: Vec<Hit> = members.into_iter().flatten().collect();
    let faces: BTreeSet<usize> = hits.iter().map(|h| h.face).collect();
    if faces.len() == 1 {
        let triangles: BTreeSet<u8> = hits.iter().map(triangle_of).collect();
        return if triangles.len() == 1 {
            QuadKind::OneTriangle
        } else {
            QuadKind::AcrossDiagonal
        };
    }
    let n0 = reference.scene.faces[hits[0].face].normal();
    if hits
        .iter()
        .all(|h| dot(reference.scene.faces[h.face].normal(), n0) > 0.999_999)
    {
        QuadKind::AcrossCoplanarFaces
    } else {
        QuadKind::AcrossCreaseOrSilhouette
    }
}

const NORMAL_TOLERANCE_DEGREES: f64 = 0.05;

/// Derivative normal = the face's analytic normal, everywhere a face is
/// visible — with the angular error broken down by 2x2-quad kind, since
/// §2.3/§5 predicted degradation where a quad straddles two primitives.
fn check_normal(frame: &Frame, reference: &Reference) -> Check {
    let normal = &frame["ferridianNormal"];
    let mut per_kind: BTreeMap<QuadKind, (usize, f64, f64)> = BTreeMap::new();
    let (mut checked, mut failures, mut max_error) = (0, 0, 0.0f64);
    for (index, hit) in reference.usable() {
        let n = normal[index];
        let got = [f64::from(n[0]), f64::from(n[1]), f64::from(n[2])];
        let expected = reference.scene.faces[hit.face].normal();
        let cosine = dot(got, expected) / dot(got, got).sqrt();
        let degrees = cosine.clamp(-1.0, 1.0).acos().to_degrees();
        let degrees = if degrees.is_nan() { 180.0 } else { degrees };
        checked += 1;
        max_error = max_error.max(degrees);
        if !within(degrees, NORMAL_TOLERANCE_DEGREES) {
            failures += 1;
        }
        let entry = per_kind
            .entry(quad_kind(reference, index))
            .or_insert((0, 0.0, 0.0));
        entry.0 += 1;
        entry.1 = entry.1.max(degrees);
        entry.2 += degrees;
    }
    let mut detail = String::from(" degrees; by 2x2 quad:");
    for (kind, (count, max, sum)) in &per_kind {
        let _ = write!(
            detail,
            "\n            {kind:?}: {count} px, max {max:.2e} deg, mean {:.2e} deg",
            sum / *count as f64
        );
    }
    Check {
        name: "normal",
        checked,
        failures,
        max_error,
        detail,
    }
}

/// The patch must not change what the game itself draws: fragColor
/// bit-identical to the unpatched shader's on every pixel.
fn check_frag_color_unchanged(frame: &Frame, vanilla: &Frame) -> Check {
    let (a, b) = (&frame["fragColor"], &vanilla["fragColor"]);
    let failures = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let max_error = a
        .iter()
        .zip(b)
        .map(|(x, y)| max_abs(*x, y.map(f64::from)))
        .fold(0.0, f64::max);
    Check {
        name: "fragColor",
        checked: a.len(),
        failures,
        max_error,
        detail: " (vs. the unpatched shader, bitwise)".to_owned(),
    }
}

/// The harness itself, validated on the unpatched shader: fragColor must
/// be albedo × light pushed toward FogColor by one scalar per pixel, and
/// that scalar must be the linear fog of the pixel's distance.
fn check_vanilla_shading(frame: &Frame, reference: &Reference, seeds: (u32, u32)) -> Check {
    let color = &frame["fragColor"];
    let (mut checked, mut failures, mut max_error) = (0, 0, 0.0f64);
    for (index, hit) in reference.usable() {
        let uv = hit_uv(&reference.scene, &hit);
        let block = atlas_block(uv);
        if footprint(reference, index, &hit)
            .iter()
            .any(|n| atlas_block(*n) != block)
        {
            continue;
        }
        let texel = (
            ((uv[0] * f64::from(ATLAS_SIZE)) as u32).min(ATLAS_SIZE - 1),
            ((uv[1] * f64::from(ATLAS_SIZE)) as u32).min(ATLAS_SIZE - 1),
        );
        let albedo = unorm(atlas_texel(seeds.0, texel.0, texel.1));
        let light = expected_light(&reference.scene, hit.face, seeds.1);
        // Fog distance is interpolated per vertex, not per pixel, so allow a
        // small slack against the CPU's exact per-pixel distance.
        let fog = (hit.distance / f64::from(FOG_END)).clamp(0.0, 1.0);
        let expected: Vec<f64> = (0..3)
            .map(|c| {
                let lit = albedo[c] * light[c];
                lit + (f64::from(FOG_COLOR[c]) - lit) * fog
            })
            .collect();
        let error = (0..3)
            .map(|c| (f64::from(color[index][c]) - expected[c]).abs())
            .fold(0.0, f64::max);
        checked += 1;
        max_error = max_error.max(error);
        if !within(error, 5e-3) {
            failures += 1;
        }
    }
    Check {
        name: "vanilla",
        checked,
        failures,
        max_error,
        detail: " (fragColor vs CPU albedo*light+fog)".to_owned(),
    }
}

fn coverage_report(frame: &Frame, reference: &Reference) -> (usize, usize, usize) {
    // vertexColor.a is 1 wherever geometry was drawn; the clear is 0.
    let drawn = &frame["@location0"];
    let mut mismatched = 0;
    for (index, hit) in reference.hits.iter().enumerate() {
        if hit.is_some() != (drawn[index][3] > 0.5) {
            mismatched += 1;
        }
    }
    let covered = reference.hits.iter().filter(|h| h.is_some()).count();
    let ties = reference
        .hits
        .iter()
        .flatten()
        .filter(|h| ambiguous(h))
        .count();
    (covered, mismatched, ties)
}

fn run_checks(
    frame: &Frame,
    vanilla: Option<&Frame>,
    reference: &Reference,
    textures: &Textures,
) -> Vec<Check> {
    let mut checks = Vec::new();
    if frame.contains_key("ferridianAlbedo") {
        checks.push(check_albedo(frame, reference, textures.atlas_seed));
        checks.push(check_light(frame, reference, textures.lightmap_seed));
        checks.push(check_material(frame, reference));
    }
    if frame.contains_key("ferridianNormal") {
        checks.push(check_normal(frame, reference));
    }
    if let Some(vanilla) = vanilla {
        checks.push(check_frag_color_unchanged(frame, vanilla));
    }
    checks
}

fn print_checks(label: &str, checks: &[Check]) {
    eprintln!("[{label}]");
    for check in checks {
        eprintln!("  {check}");
    }
}

fn find<'a>(checks: &'a [Check], name: &str) -> &'a Check {
    checks
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("no {name} check"))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Every variant, for all three terrain pipelines, compiled through the
/// game's toolchain; and the rebinding Blaze3D did produces a consistent
/// interface. No GPU needed. Records — and pins — where each fragment
/// output landed, because that turned out to be decided by write order.
#[test]
fn every_variant_compiles_and_links_through_blaze3d_rebinding() {
    let root = require_terrain_spv!();
    let report = std::fs::read_to_string(root.join("report.txt")).unwrap();
    assert!(
        !report.contains("FAILED"),
        "a variant failed to compile:\n{report}"
    );
    for variant in VARIANTS {
        for pipeline in PIPELINES {
            let m = load(&root, variant, pipeline);
            check_pipeline_state(&m);
            let outputs =
                check_interface(&m).unwrap_or_else(|e| panic!("{variant}/{pipeline}: {e}"));
            eprintln!("{variant:<48} {pipeline:<20} fragment outputs {outputs:?}");
            let written_first = variant.starts_with("fragment-only-written-first");
            if written_first {
                // Measured: the patch's first-written output takes location 0
                // and fragColor is pushed behind it — with or without a
                // layout(location) qualifier, which Blaze3D overwrites.
                assert_eq!(outputs.get("ferridianAlbedo"), Some(&0), "{variant}");
                assert_eq!(outputs.get("fragColor"), Some(&3), "{variant}");
            } else {
                assert_eq!(outputs.get("fragColor"), Some(&0), "{variant}: {outputs:?}");
                if outputs.contains_key("ferridianAlbedo") {
                    assert_eq!(outputs["ferridianAlbedo"], 1);
                    assert_eq!(outputs["ferridianLight"], 2);
                    assert_eq!(outputs["ferridianMaterial"], 3);
                }
                if outputs.contains_key("ferridianNormal") {
                    assert_eq!(outputs["ferridianNormal"], 4);
                }
            }
        }
    }
}

/// The harness reproduces the game's own shading on the unpatched shader,
/// and the fragment-only patch (vertex shader untouched) yields albedo,
/// lighting and material — while leaving fragColor bit-identical.
#[test]
fn fragment_only_patch_yields_albedo_light_and_material() {
    let root = require_gpu_and_spv!();
    let gpu = TestGpu::new();
    let mut textures = Textures::new(gpu.runtime(), 1, 1);
    let reference = Reference::new(scene(0));

    let vanilla = render(
        &gpu,
        &load(&root, "vanilla", "solid_terrain"),
        &reference.scene,
        &textures,
    );
    let (covered, mismatched, ties) = coverage_report(&vanilla, &reference);
    eprintln!(
        "coverage: {covered} px covered by the CPU reference, {mismatched} disagree with the GPU, {ties} rasterizer ties excluded"
    );
    assert_eq!(mismatched, 0, "GPU coverage differs from the CPU ray cast");
    let shading = check_vanilla_shading(&vanilla, &reference, (1, 1));
    print_checks("vanilla", std::slice::from_ref(&shading));
    assert!(shading.passed(), "{shading}");

    let pristine_vertex = load(&root, "vanilla", "solid_terrain").vertex;
    let fragment_only = load(&root, "fragment-only", "solid_terrain");
    assert_eq!(
        fragment_only.vertex, pristine_vertex,
        "the fragment-only variant must ship the unmodified vertex shader"
    );
    let frame = render(&gpu, &fragment_only, &reference.scene, &textures);
    let checks = run_checks(&frame, Some(&vanilla), &reference, &textures);
    print_checks("fragment-only", &checks);
    for check in &checks {
        assert!(check.passed(), "{check}");
    }
    textures.destroy(gpu.device());
}

/// The two-shader patch: the derivative normal against every visible face's
/// analytic normal, plus independence — albedo unchanged when the lighting
/// changes, lighting unchanged when the atlas changes.
#[test]
fn two_shader_patch_yields_exact_derivative_normals() {
    let root = require_gpu_and_spv!();
    let gpu = TestGpu::new();
    let mut base = Textures::new(gpu.runtime(), 1, 1);
    let reference = Reference::new(scene(0));

    // cutout_terrain is the same shader compiled with ALPHA_CUTOUT=0.5; the
    // atlas here is opaque, so it must give the same answers as solid.
    for pipeline in ["cutout_terrain", "solid_terrain"] {
        let vanilla = render(
            &gpu,
            &load(&root, "vanilla", pipeline),
            &reference.scene,
            &base,
        );
        let frame = render(
            &gpu,
            &load(&root, "full", pipeline),
            &reference.scene,
            &base,
        );
        let checks = run_checks(&frame, Some(&vanilla), &reference, &base);
        print_checks(&format!("full, {pipeline}"), &checks);
        for check in &checks {
            assert!(check.passed(), "{pipeline}: {check}");
        }
    }
    let full = load(&root, "full", "solid_terrain");
    let frame = render(&gpu, &full, &reference.scene, &base);

    // Different baked lighting: new vertex colours, new lightmap coords,
    // a different lightmap texture. Albedo must not move a bit.
    let mut relit_textures = Textures::new(gpu.runtime(), 1, 2);
    let relit = Reference::new(scene(1));
    let relit_frame = render(&gpu, &full, &relit.scene, &relit_textures);
    let relit_checks = run_checks(&relit_frame, None, &relit, &relit_textures);
    print_checks("full, relit", &relit_checks);
    for check in &relit_checks {
        assert!(check.passed(), "{check}");
    }
    assert_eq!(
        relit_frame["ferridianAlbedo"], frame["ferridianAlbedo"],
        "albedo changed when only the lighting changed"
    );
    assert_ne!(relit_frame["ferridianLight"], frame["ferridianLight"]);

    // A different atlas: lighting must not move a bit.
    let mut retextured = Textures::new(gpu.runtime(), 2, 1);
    let retextured_frame = render(&gpu, &full, &reference.scene, &retextured);
    let retextured_checks = run_checks(&retextured_frame, None, &reference, &retextured);
    print_checks("full, retextured", &retextured_checks);
    for check in &retextured_checks {
        assert!(check.passed(), "{check}");
    }
    assert_eq!(
        retextured_frame["ferridianLight"], frame["ferridianLight"],
        "lighting changed when only the texture changed"
    );
    assert_ne!(
        retextured_frame["ferridianAlbedo"],
        frame["ferridianAlbedo"]
    );

    for t in [&mut base, &mut relit_textures, &mut retextured] {
        t.destroy(gpu.device());
    }
}

/// Fragment inputs are rebound by *name* to the vertex shader's reflected
/// output order, so declaring the new varying first in one stage and last
/// in the other still links.
#[test]
fn varying_declaration_order_does_not_matter() {
    let root = require_gpu_and_spv!();
    let gpu = TestGpu::new();
    let mut textures = Textures::new(gpu.runtime(), 1, 1);
    let reference = Reference::new(scene(0));
    let vanilla = render(
        &gpu,
        &load(&root, "vanilla", "solid_terrain"),
        &reference.scene,
        &textures,
    );
    let frame = render(
        &gpu,
        &load(&root, "full-varying-declared-first", "solid_terrain"),
        &reference.scene,
        &textures,
    );
    let checks = run_checks(&frame, Some(&vanilla), &reference, &textures);
    print_checks("full-varying-declared-first", &checks);
    for check in &checks {
        assert!(check.passed(), "{check}");
    }
    textures.destroy(gpu.device());
}

/// The trap the experiment found: write the new outputs before fragColor's
/// store and the game's one colour attachment (location 0) receives the raw
/// albedo instead of the shaded, fogged pixel — even with an explicit
/// layout(location) on every new output.
#[test]
fn outputs_written_before_frag_color_steal_location_zero() {
    let root = require_gpu_and_spv!();
    let gpu = TestGpu::new();
    let mut textures = Textures::new(gpu.runtime(), 1, 1);
    let reference = Reference::new(scene(0));
    let vanilla = render(
        &gpu,
        &load(&root, "vanilla", "solid_terrain"),
        &reference.scene,
        &textures,
    );
    for variant in [
        "fragment-only-written-first",
        "fragment-only-written-first-explicit-locations",
    ] {
        let frame = render(
            &gpu,
            &load(&root, variant, "solid_terrain"),
            &reference.scene,
            &textures,
        );
        let differing = frame["@location0"]
            .iter()
            .zip(&vanilla["fragColor"])
            .filter(|(a, b)| a != b)
            .count();
        let mut as_albedo = frame.clone();
        as_albedo.insert("ferridianAlbedo".to_owned(), frame["@location0"].clone());
        let albedo_at_zero = check_albedo(&as_albedo, &reference, 1);
        eprintln!(
            "[{variant}] location 0 differs from vanilla fragColor on {differing} px; read as albedo: {albedo_at_zero}"
        );
        assert!(differing > 0);
        assert!(albedo_at_zero.passed(), "{albedo_at_zero}");
    }
    textures.destroy(gpu.device());
}

/// Every sabotage still compiles through the game's toolchain, and every one
/// fails exactly the check aimed at it — so the checks above have teeth.
#[test]
fn each_sabotage_fails_the_check_it_targets() {
    let root = require_gpu_and_spv!();
    let gpu = TestGpu::new();
    let mut textures = Textures::new(gpu.runtime(), 1, 1);
    let reference = Reference::new(scene(0));
    let vanilla = render(
        &gpu,
        &load(&root, "vanilla", "solid_terrain"),
        &reference.scene,
        &textures,
    );
    for (variant, target) in [
        ("sabotage-normal-swapped-derivatives", "normal"),
        ("sabotage-normal-flat-varying", "normal"),
        ("sabotage-albedo-after-lighting", "albedo"),
        ("sabotage-light-includes-texture", "light"),
        ("sabotage-material-dropped", "material"),
    ] {
        let frame = render(
            &gpu,
            &load(&root, variant, "solid_terrain"),
            &reference.scene,
            &textures,
        );
        let checks = run_checks(&frame, Some(&vanilla), &reference, &textures);
        print_checks(variant, &checks);
        assert!(
            !find(&checks, target).passed(),
            "{variant}: the {target} check did not catch it"
        );
        for check in checks.iter().filter(|c| c.name != target) {
            assert!(check.passed(), "{variant}: collateral failure in {check}");
        }
    }
    textures.destroy(gpu.device());
}
