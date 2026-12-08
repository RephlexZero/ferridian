//! Single source of truth for the Java↔Rust contract.
//!
//! The Fabric shim publishes pass metadata (which game pipeline corresponds to
//! terrain, entities, …) to the engine over this versioned contract. The Java
//! side of the contract is *generated* from these definitions by
//! `tools/shim-codegen`; nothing else may define the wire format.
//!
//! The contract is regenerated per Minecraft version — mechanically, from the
//! unobfuscated sources — so version drift is detected, never guessed at.

pub mod geometry;

use serde::{Deserialize, Serialize};

/// Bumped whenever the wire format or the meaning of any field changes.
/// Both sides refuse to talk across a version mismatch.
pub const CONTRACT_VERSION: u32 = 1;

/// Semantic classification of a game render pass, as published by the shim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GamePassKind {
    Sky,
    Terrain,
    Entities,
    BlockEntities,
    Particles,
    Weather,
    Translucent,
    Hand,
    Gui,
    /// A pass the shim could not classify. The engine must render it
    /// unmodified — unknown never means "drop".
    Unknown,
}

impl GamePassKind {
    /// Every variant, in wire order. Codegen and exhaustiveness tests key off this.
    pub const ALL: [GamePassKind; 10] = [
        GamePassKind::Sky,
        GamePassKind::Terrain,
        GamePassKind::Entities,
        GamePassKind::BlockEntities,
        GamePassKind::Particles,
        GamePassKind::Weather,
        GamePassKind::Translucent,
        GamePassKind::Hand,
        GamePassKind::Gui,
        GamePassKind::Unknown,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            GamePassKind::Sky => "sky",
            GamePassKind::Terrain => "terrain",
            GamePassKind::Entities => "entities",
            GamePassKind::BlockEntities => "block_entities",
            GamePassKind::Particles => "particles",
            GamePassKind::Weather => "weather",
            GamePassKind::Translucent => "translucent",
            GamePassKind::Hand => "hand",
            GamePassKind::Gui => "gui",
            GamePassKind::Unknown => "unknown",
        }
    }
}

/// One pass the shim knows how to identify in the current Minecraft version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassDescriptor {
    pub kind: GamePassKind,
    /// The game-side anchor the shim uses to identify this pass (a render
    /// pipeline/stage name in the unobfuscated sources). Regenerated per
    /// Minecraft version by upstream tooling.
    pub game_anchor: String,
}

/// The full contract document exchanged between shim and engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contract {
    pub version: u32,
    /// Minecraft version(s) the `game_anchor`s were derived from.
    pub minecraft_version: String,
    pub passes: Vec<PassDescriptor>,
}

/// Row-major-flattened 4x4 matrix: element `[r*4+c]` is `M[row r][col c]`.
///
/// Why row-major: it is not a free choice, it is what `slangc` actually
/// emits. A plain `float4x4` member of a `ConstantBuffer<T>` targeting
/// `spirv_1_5` (exactly the flags `crates/pack-compiler/src/slang.rs` invokes)
/// gets `OpMemberDecorate ... RowMajor` and `MatrixStride 16` — verified by
/// compiling a probe struct with `slangc -target spirv -profile spirv_1_5
/// -fvk-use-entrypoint-name` and reading the decorations back with
/// `spirv-dis`, not assumed from HLSL folklore. `RowMajor` + stride 16 means
/// each *row* of the matrix is one contiguous `float4` at `base + row*16`,
/// which is exactly this array's layout, and `spirv-dis` confirms the
/// decoration correctly reconstructs this array's intended matrix as the
/// SPIR-V logical value: reading `camera.view_matrix[0]` in a shader really
/// does read row 0.
///
/// **The multiply direction is the opposite of HLSL folklore, and this was
/// gotten wrong once already in this codebase's history — read this before
/// writing `mul(...)` against a [`Mat4`]-shaped uniform.** The naive
/// `mul(matrix, vector)` — matrix first, meant to read as `M * v` — instead
/// compiles, for a `RowMajor` `ConstantBuffer` member, to SPIR-V's
/// `OpVectorTimesMatrix %vector %matrix`, **not** `OpMatrixTimesVector`.
/// `OpVectorTimesMatrix` computes `Result[j] = dot(vector, column_j(matrix))`
/// — a row-vector-on-the-left product — which for our correctly-loaded
/// logical matrix `M` evaluates to `M^T * v`, not `M * v`. A test built
/// exactly to catch this (`crates/testkit/tests/pack_camera_matrices.rs`,
/// reconstructing world position from depth with a deliberately-asymmetric
/// view rotation and a non-square projection) caught it: `mul(camera.
/// inverse_projection_matrix, clipish)` reproducibly reconstructed the wrong
/// point, matching `M^T * v` component-for-component with the real GPU
/// output, confirmed by disassembling the actual compiled shader
/// (`OpVectorTimesMatrix`) and independently re-deriving that opcode's
/// semantics against the SPIR-V spec — not a guess from the symptom alone.
/// Swapping the call to **`mul(vector, matrix)`** — vector first — compiles
/// to `OpMatrixTimesVector` instead (verified the same way) and produces the
/// mathematically correct `M * v`. So: **every shader consuming a [`Mat4`]
/// field must call `mul(v, M)`, vector argument first**, to get `M * v`;
/// `mul(M, v)` silently computes `M^T * v` instead. This is *only* about
/// argument order at the call site — the byte layout above is unaffected and
/// still exactly what [`CameraUniforms::to_std140_bytes`] writes.
pub type Mat4 = [f32; 16];

const MAT4_IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// Row-major 4x4 matrix product `a * b` (i.e. `(a*b)*v == a*(b*v)` for a
/// column vector `v`), matching [`Mat4`]'s layout. This is a CPU-side
/// composition, done before upload, so it is unaffected by the shader-side
/// `mul(v, M)` argument-order gotcha [`Mat4`]'s doc describes.
pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0f32;
            for k in 0..4 {
                sum += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = sum;
        }
    }
    out
}

/// Apply a row-major [`Mat4`] to a homogeneous column vector: `M * v`. The
/// shader equivalent is `mul(v, M)` — vector first — not `mul(M, v)`; see
/// [`Mat4`]'s doc for why the argument order is load-bearing.
pub fn mat4_transform(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for r in 0..4 {
        out[r] = m[r * 4] * v[0] + m[r * 4 + 1] * v[1] + m[r * 4 + 2] * v[2] + m[r * 4 + 3] * v[3];
    }
    out
}

/// A reversed-Z, zero-to-one perspective projection: hardware depth `1.0` at
/// `near`, `0.0` at `far`. This is the convention `game_depth` already uses
/// throughout this codebase (`packs/reference/shaders/common.slang`'s
/// `linearize_depth`, verified live against Minecraft 26.2's real Vulkan
/// backend — see the README). It is deliberately **not** the matrix
/// Minecraft's own `Camera`/`Projection` classes construct: `javap`-reading
/// `net.minecraft.client.renderer.Projection.getMatrix` shows it calling
/// `Matrix4f.setPerspective(fovy, aspect, zNear, zFar, zZeroToOne)` in plain
/// (near, far) order, which is the textbook *non-reversed* mapping
/// (near -> 0, far -> 1) — confirmed empirically too, by feeding the real
/// `org.joml:joml:1.10.8` jar the exact same arguments and reading back the
/// NDC z it produces for view-space points at `-near` and `-far`. Publishing
/// that matrix verbatim would silently hand packs a projection inconsistent
/// with the `game_depth` they actually sample, which is worse than not
/// publishing one at all. So this function builds the matrix from real,
/// live inputs (fov, aspect, near, far all read from the game) using the
/// reversed-Z formula instead of trusting `Projection.getMatrix()`'s output
/// byte-for-byte.
///
/// Derivation (right-handed, view space looks down -Z, `d_view = -z_view` is
/// the positive forward distance): a perspective matrix's z/w rows have the
/// form `clip.z = A*z_view + B`, `clip.w = -z_view`, so
/// `depth = clip.z/clip.w = -A + B/d_view`. Solving `depth(near) = 1` and
/// `depth(far) = 0` gives `A = near/(far-near)`, `B = near*far/(far-near)`.
/// Substituting back: `depth = near*far / (near + depth_lerp...)` — this is
/// exactly the inverse of `linearize_depth`'s own formula
/// (`z = near*far / (near + depth*(far-near))`), so the two are consistent
/// by construction, not by coincidence.
///
/// Cross-checked against JOML directly: `new Matrix4f().setPerspective(fovy,
/// aspect, far, near, true)` — i.e. the *same* standard, non-reversed JOML
/// call Mojang's own code uses, but with `near`/`far` swapped — produces
/// this exact matrix (empirically: NDC z came back `1.0` at the near plane
/// and `~0.0` at the far plane, both to float32 precision). The shim
/// (`CameraPublisher.java`) uses that swapped-argument JOML call rather than
/// re-deriving the closed form in Java, so both sides are trivially provable
/// to agree; this Rust copy exists for the placeholder and for tests that
/// want the matrix without a JVM.
pub fn perspective_reversed_z(fovy_radians: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fovy_radians * 0.5).tan();
    let a = near / (far - near);
    let b = near * far / (far - near);
    [
        f / aspect,
        0.0,
        0.0,
        0.0, //
        0.0,
        f,
        0.0,
        0.0, //
        0.0,
        0.0,
        a,
        b, //
        0.0,
        0.0,
        -1.0,
        0.0,
    ]
}

/// The analytic inverse of [`perspective_reversed_z`] with the same
/// parameters — a closed form, not a general 4x4 inverse, because the
/// matrix's block structure (diagonal x/y, a 2x2 z/w block) makes one cheap
/// and exact rather than numerically approximate.
///
/// Derived by solving `clip = M * view` for `view` given `clip`: `x = clip.x
/// / sx`, `y = clip.y / sy`, and from `clip.z = A*z + B`, `clip.w = -z`:
/// `z = -clip.w` and `w = (clip.z + A*clip.w) / B`. Sanity-checked against
/// `linearize_depth`: unprojecting `(ndc, 1)` and dividing by the result's
/// own `w` gives `view.w`'s reciprocal `1/B * (ndc.z + A)`, which algebra
/// shows equals `1/d_view` for the same `d_view = linearize_depth(ndc.z)` —
/// i.e. reconstructing through this inverse and through `linearize_depth`
/// agree, and [`crates/contract`]'s tests assert exactly that.
pub fn perspective_reversed_z_inverse(fovy_radians: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fovy_radians * 0.5).tan();
    let sx = f / aspect;
    let sy = f;
    let a = near / (far - near);
    let b = near * far / (far - near);
    [
        1.0 / sx,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.0 / sy,
        0.0,
        0.0, //
        0.0,
        0.0,
        0.0,
        -1.0, //
        0.0,
        0.0,
        1.0 / b,
        a / b,
    ]
}

/// Per-frame camera and sun state the shim publishes to the engine, and the
/// engine uploads to packs as the `camera` uniform block.
///
/// The GPU-side layout is **std140** and is part of the contract: pack
/// shaders declare `ConstantBuffer<Camera>` with exactly these members in
/// this order, and [`CameraUniforms::to_std140_bytes`] is the one encoder
/// (offsets 0 / 12 / 16 / 20 / 32 — a `float3` aligns to 16, the following
/// scalar packs into its tail, and the second `float3` starts a fresh
/// 16-byte slot). The Java mirror is generated by `tools/shim-codegen`;
/// transport from the shim lands with the shim IPC, so nothing here changes
/// the current wire format.
///
/// **Matrices (added after the original 48-byte block; every original
/// offset is untouched — new fields only ever append).** At minimum a pack
/// needs the view and projection matrices and the projection's inverse to
/// reconstruct a real world/view position from `game_depth` instead of the
/// unit-focal proxy every pack currently fakes. Included here, and why:
///
/// - [`CameraUniforms::view_matrix`] — real, verified (see its own doc).
/// - [`CameraUniforms::projection_matrix`] /
///   [`CameraUniforms::inverse_projection_matrix`] — real inputs (fov,
///   aspect, near, far), built with the reversed-Z convention `game_depth`
///   actually uses (see [`perspective_reversed_z`] for why that is *not*
///   the same as forwarding Minecraft's own projection matrix verbatim).
/// - [`CameraUniforms::previous_view_projection_matrix`] — the prerequisite
///   for reprojection (Tier 2 of `QUALITY-ROADMAP.md`: history buffers,
///   temporal AO/shadows). Almost free once the current matrices are being
///   published every frame regardless, and it is the one piece of *this*
///   frame's contract that a future frame cannot recover on its own.
/// - [`CameraUniforms::previous_camera_world_position`] — the other half of
///   that prerequisite, and the reason reprojection is now exact rather
///   than approximate for a *translating* camera. The view-projection above
///   carries no translation at all (see [`CameraUniforms::view_matrix`]:
///   Minecraft renders camera-relative), so a pack holding a world offset
///   measured from *this* frame's camera has no way to restate it as an
///   offset from *last* frame's camera without knowing where that camera
///   was. This field is that missing subtrahend.
/// - [`CameraUniforms::camera_world_position`] — needed for *this* frame's
///   absolute world-space reconstruction (view_position + this rotation's
///   inverse alone only recovers a camera-relative position), e.g. the
///   height-based fog/volumetrics `packs/reference/shaders/volumetric.slang`
///   already says are blocked on "world-space transforms". Not the camera's
///   full pose beyond that — yaw/pitch as such stay unpublished, matching
///   the existing `sun_view_direction` doc's stance that a direction is
///   published where one suffices rather than a redundant full transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraUniforms {
    /// Unit vector toward the sun, **world space**, +Y up.
    ///
    /// Minecraft's sun rides one great circle about the horizon axis, so `z`
    /// is structurally always `0.0` here — the shim hardcodes it. This is
    /// the vector to use for anything keyed on the sun's *elevation*
    /// (time-of-day tinting, ambient, exposure), because elevation is a
    /// world-space question that must not swing as the player turns.
    pub sun_direction: [f32; 3],
    /// Seconds since level load; drives animated effects.
    pub time_seconds: f32,
    pub near_plane: f32,
    pub far_plane: f32,
    /// The same unit vector toward the sun, rotated into **view space** by
    /// the camera's own orientation: +X right, +Y up, −Z forward.
    ///
    /// This is what a screen-space march needs. `(x, -y)` is the direction
    /// to step across the screen (screen +Y runs down), and `z` carries what
    /// a packed 2-component screen direction would have thrown away: its
    /// sign says whether the sun is in front of the camera (`z < 0`) or
    /// behind it, and its magnitude relative to `length(xy)` gives the
    /// per-step view-depth advance along the ray.
    ///
    /// Declared before the matrices below because std140 starts it in a
    /// fresh 16-byte slot at offset 32, ending the original 48-byte block;
    /// this order is the shader's, the table's and the generated Java's
    /// alike.
    pub sun_view_direction: [f32; 3],
    /// World -> view **rotation only** — Minecraft renders camera-relative
    /// (vertices are translated by `-cameraPos` in double precision on the
    /// CPU before this matrix ever applies), so there is no translation to
    /// carry. This is exactly `Camera.getViewRotationMatrix`, the same call
    /// this contract already trusts for `sun_view_direction` (verified
    /// there to 1.2e-7 against the real 26.2 client jar); publishing the
    /// matrix itself rather than re-deriving directions from it is what
    /// lets a pack recover more than one direction's worth of orientation.
    /// Row-major, see [`Mat4`].
    pub view_matrix: Mat4,
    /// View -> clip, reversed-Z. See [`perspective_reversed_z`] for why this
    /// is built from real scalar inputs rather than Minecraft's own
    /// `Projection.getMatrix()` forwarded as-is. Row-major, see [`Mat4`].
    pub projection_matrix: Mat4,
    /// The analytic inverse of [`CameraUniforms::projection_matrix`]. See
    /// [`perspective_reversed_z_inverse`].
    pub inverse_projection_matrix: Mat4,
    /// `projection_matrix * view_matrix` **from the previous published
    /// frame** — see the struct-level doc for what this does and does not
    /// yet enable.
    pub previous_view_projection_matrix: Mat4,
    /// The camera's world-space position, **world space**, +Y up — the same
    /// axes `sun_direction` uses. Float32, so subject to the same precision
    /// ceiling every Iris/OptiFine-lineage pack's `cameraPosition` uniform
    /// already lives with at extreme world coordinates; used for *relative*
    /// offsets (world position minus this), not as an absolute high-
    /// precision coordinate.
    pub camera_world_position: [f32; 3],
    /// [`CameraUniforms::camera_world_position`] **from the previous
    /// published frame** — the translational companion to
    /// [`CameraUniforms::previous_view_projection_matrix`], and what makes
    /// reprojecting a moving camera exact rather than rotation-only plus an
    /// approximation.
    ///
    /// A pack reconstructs a surface as an offset from *this* frame's
    /// camera (unproject depth, rotate by this frame's inverse view
    /// rotation). To push that offset through last frame's view-projection
    /// it must first become an offset from *last* frame's camera, which is
    /// the same offset plus `camera_world_position -
    /// previous_camera_world_position`. Consumers should form that
    /// difference and add it, rather than reconstructing an absolute world
    /// position and subtracting one there: the difference is one frame of
    /// camera motion — a couple of blocks at most — so it keeps its
    /// significant figures out at world coordinates where the two float32
    /// absolutes have already lost theirs.
    ///
    /// On the first frame ever published there is no previous frame, and
    /// the publisher seeds this with the current position. That is a zero
    /// translation delta, which degrades reprojection to exactly the
    /// rotation-only behaviour for one frame rather than teleporting the
    /// camera in from the origin.
    pub previous_camera_world_position: [f32; 3],
    /// What the camera's eye is inside, as the game's fog sees it: `0.0`
    /// air (or anything else), `1.0` water, `2.0` lava, `3.0` powder snow —
    /// the same encoding as Iris's `isEyeInWater` and as the geometry
    /// stage's `CameraPositionWrapped.w`. A float so the block stays one
    /// table of `f32`s; compare it with a tolerance or round it. It packs
    /// into `previous_camera_world_position`'s 4-byte tail at offset 332
    /// (std140 lets a scalar follow a `float3` in the same 16-byte slot,
    /// exactly as `time_seconds` follows `sun_direction`), so it takes no
    /// space of its own.
    pub eye_in_water: f32,
    /// The sub-pixel offset this frame's world was rasterised with, in
    /// **pixels**, in the post chain's uv orientation (+x toward increasing
    /// `uv.x`, +y toward increasing `uv.y`; the game stores its target
    /// bottom row first, so +y is up in the view):
    /// a point that would have landed on pixel position `p` lands on
    /// `p + jitter`, so the sample at a pixel's centre `c` saw the scene at
    /// `c - jitter`. `[0, 0]` when the shim does not jitter.
    ///
    /// The shim cycles this through a Halton sequence (temporal AA: a still
    /// camera's frames then sample different points inside each pixel, and
    /// a temporal resolve that averages them converges toward a
    /// supersampled image). Every matrix above is the **unjittered** one,
    /// so reprojection sees a still camera as still; only a pass that wants
    /// the exact sample positions (a temporal resolve un-jittering its
    /// input) reads this.
    pub jitter: [f32; 2],
}

/// [`CameraUniforms::eye_in_water`]'s values.
pub mod eye_in_water {
    pub const AIR: f32 = 0.0;
    pub const WATER: f32 = 1.0;
    pub const LAVA: f32 = 2.0;
    pub const POWDER_SNOW: f32 = 3.0;
}

impl CameraUniforms {
    /// std140 size of the `Camera` block. The original scalar block ends at
    /// byte 44 and rounds up to 48; four appended `float4x4`s (64 bytes
    /// each, already 16-byte aligned since 48 is a multiple of 16) take it
    /// to 304, and two appended `float3`s each claim a fresh 16-byte slot
    /// (304 and 320) with the last one rounding the tail back up to a
    /// 16-byte multiple, bringing it to 336. A `float3` is 12 bytes but
    /// aligns to 16, so the two of them cannot share a slot however
    /// adjacent they look in the declaration. `eye_in_water`, a scalar,
    /// then fills the last one's 4-byte tail at 332. The appended `float2`
    /// jitter aligns to 8, so it starts at 336 and the block rounds up to
    /// 352. Every original offset is untouched — see
    /// [`CameraUniforms::STD140_FIELDS`].
    pub const STD140_SIZE: usize = 352;

    /// How many `f32`s a `Camera` block is: 9 original scalars, four 16-float
    /// matrices, two `float3`s, one scalar and one `float2`.
    const FIELD_COUNT: usize = 9 + 16 * 4 + 3 + 3 + 1 + 2;

    /// The block's scalar fields in declaration order with their std140 byte
    /// offsets. [`CameraUniforms::to_std140_bytes`] writes through this table
    /// and `tools/shim-codegen` renders the Java mirror (record, native
    /// bridge) from it, so the three encoders cannot drift. New fields are
    /// **appended only** — moving an existing offset would silently corrupt
    /// every field after it on both sides of the shim/layer version pin.
    ///
    /// Matrix fields are named `{matrix}_{row}_{col}` and laid out row-major
    /// (see [`Mat4`]): `{matrix}_0_0..0_3` is row 0 at the matrix's base
    /// offset, `{matrix}_1_0..1_3` is row 1 at `base+16`, and so on — this is
    /// what makes each row a contiguous, 16-byte-aligned `float4`, matching
    /// slangc's `RowMajor`/`MatrixStride 16` decoration for a plain
    /// `float4x4` (verified against the actual compiled SPIR-V, see
    /// [`Mat4`]'s doc).
    #[rustfmt::skip]
    pub const STD140_FIELDS: [(&'static str, usize); CameraUniforms::FIELD_COUNT] = [
        ("sun_direction_x", 0),
        ("sun_direction_y", 4),
        ("sun_direction_z", 8),
        ("time_seconds", 12),
        ("near_plane", 16),
        ("far_plane", 20),
        ("sun_view_direction_x", 32),
        ("sun_view_direction_y", 36),
        ("sun_view_direction_z", 40),
        ("view_matrix_0_0", 48), ("view_matrix_0_1", 52), ("view_matrix_0_2", 56), ("view_matrix_0_3", 60),
        ("view_matrix_1_0", 64), ("view_matrix_1_1", 68), ("view_matrix_1_2", 72), ("view_matrix_1_3", 76),
        ("view_matrix_2_0", 80), ("view_matrix_2_1", 84), ("view_matrix_2_2", 88), ("view_matrix_2_3", 92),
        ("view_matrix_3_0", 96), ("view_matrix_3_1", 100), ("view_matrix_3_2", 104), ("view_matrix_3_3", 108),
        ("projection_matrix_0_0", 112), ("projection_matrix_0_1", 116), ("projection_matrix_0_2", 120), ("projection_matrix_0_3", 124),
        ("projection_matrix_1_0", 128), ("projection_matrix_1_1", 132), ("projection_matrix_1_2", 136), ("projection_matrix_1_3", 140),
        ("projection_matrix_2_0", 144), ("projection_matrix_2_1", 148), ("projection_matrix_2_2", 152), ("projection_matrix_2_3", 156),
        ("projection_matrix_3_0", 160), ("projection_matrix_3_1", 164), ("projection_matrix_3_2", 168), ("projection_matrix_3_3", 172),
        ("inverse_projection_matrix_0_0", 176), ("inverse_projection_matrix_0_1", 180), ("inverse_projection_matrix_0_2", 184), ("inverse_projection_matrix_0_3", 188),
        ("inverse_projection_matrix_1_0", 192), ("inverse_projection_matrix_1_1", 196), ("inverse_projection_matrix_1_2", 200), ("inverse_projection_matrix_1_3", 204),
        ("inverse_projection_matrix_2_0", 208), ("inverse_projection_matrix_2_1", 212), ("inverse_projection_matrix_2_2", 216), ("inverse_projection_matrix_2_3", 220),
        ("inverse_projection_matrix_3_0", 224), ("inverse_projection_matrix_3_1", 228), ("inverse_projection_matrix_3_2", 232), ("inverse_projection_matrix_3_3", 236),
        ("previous_view_projection_matrix_0_0", 240), ("previous_view_projection_matrix_0_1", 244), ("previous_view_projection_matrix_0_2", 248), ("previous_view_projection_matrix_0_3", 252),
        ("previous_view_projection_matrix_1_0", 256), ("previous_view_projection_matrix_1_1", 260), ("previous_view_projection_matrix_1_2", 264), ("previous_view_projection_matrix_1_3", 268),
        ("previous_view_projection_matrix_2_0", 272), ("previous_view_projection_matrix_2_1", 276), ("previous_view_projection_matrix_2_2", 280), ("previous_view_projection_matrix_2_3", 284),
        ("previous_view_projection_matrix_3_0", 288), ("previous_view_projection_matrix_3_1", 292), ("previous_view_projection_matrix_3_2", 296), ("previous_view_projection_matrix_3_3", 300),
        ("camera_world_position_x", 304),
        ("camera_world_position_y", 308),
        ("camera_world_position_z", 312),
        ("previous_camera_world_position_x", 320),
        ("previous_camera_world_position_y", 324),
        ("previous_camera_world_position_z", 328),
        ("eye_in_water", 332),
        ("jitter_x", 336),
        ("jitter_y", 340),
    ];

    /// Scalar values in [`CameraUniforms::STD140_FIELDS`] order.
    pub fn scalars(&self) -> [f32; CameraUniforms::FIELD_COUNT] {
        let mut out = [0.0f32; CameraUniforms::FIELD_COUNT];
        let mut i = 0;
        for value in [
            self.sun_direction[0],
            self.sun_direction[1],
            self.sun_direction[2],
            self.time_seconds,
            self.near_plane,
            self.far_plane,
            self.sun_view_direction[0],
            self.sun_view_direction[1],
            self.sun_view_direction[2],
        ] {
            out[i] = value;
            i += 1;
        }
        for matrix in [
            &self.view_matrix,
            &self.projection_matrix,
            &self.inverse_projection_matrix,
            &self.previous_view_projection_matrix,
        ] {
            for value in matrix {
                out[i] = *value;
                i += 1;
            }
        }
        for value in self
            .camera_world_position
            .into_iter()
            .chain(self.previous_camera_world_position)
            .chain([self.eye_in_water])
            .chain(self.jitter)
        {
            out[i] = value;
            i += 1;
        }
        debug_assert_eq!(i, CameraUniforms::FIELD_COUNT);
        out
    }

    /// The values packs were built against before the shim publishes real
    /// state: a fixed high sun and Minecraft-shaped clip planes.
    ///
    /// `sun_view_direction` equals `sun_direction` here, and that is a real
    /// camera pose rather than a fudge: it is the camera whose view basis
    /// coincides with the world axes (looking down world −Z, +Y up, +X
    /// right), for which the world→view rotation is the identity and the two
    /// vectors are the same vector.
    pub fn placeholder() -> CameraUniforms {
        let sun = [0.35f32, 0.9, 0.2];
        let len = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
        let unit = [sun[0] / len, sun[1] / len, sun[2] / len];
        let near = 0.05f32;
        let far = 512.0f32;
        // Arbitrary but real-shaped: a plausible fov/aspect, not zero or
        // degenerate. The camera pose is identity (see the doc above on
        // `sun_view_direction`), so `view_matrix` is the identity and
        // `previous_view_projection_matrix` collapses to exactly
        // `projection_matrix * identity == projection_matrix` — this is the
        // one place that product can be written without a matmul helper.
        let fovy_radians = 70.0f32.to_radians();
        let aspect = 16.0 / 9.0;
        let projection_matrix = perspective_reversed_z(fovy_radians, aspect, near, far);
        let inverse_projection_matrix =
            perspective_reversed_z_inverse(fovy_radians, aspect, near, far);
        CameraUniforms {
            sun_direction: unit,
            time_seconds: 0.0,
            near_plane: near,
            far_plane: far,
            sun_view_direction: unit,
            view_matrix: MAT4_IDENTITY,
            projection_matrix,
            inverse_projection_matrix,
            previous_view_projection_matrix: projection_matrix,
            camera_world_position: [0.0, 0.0, 0.0],
            // Equal to `camera_world_position`, for the same reason
            // `previous_view_projection_matrix` equals `projection_matrix`
            // here: the placeholder is one motionless camera, so last
            // frame's pose is this frame's pose.
            previous_camera_world_position: [0.0, 0.0, 0.0],
            eye_in_water: eye_in_water::AIR,
            jitter: [0.0, 0.0],
        }
    }

    /// Encode for upload to a uniform buffer, little-endian std140.
    pub fn to_std140_bytes(&self) -> [u8; CameraUniforms::STD140_SIZE] {
        let mut bytes = [0u8; CameraUniforms::STD140_SIZE];
        for ((_, offset), value) in CameraUniforms::STD140_FIELDS.iter().zip(self.scalars()) {
            bytes[*offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ContractError {
    #[error("failed to parse contract: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("failed to serialize contract: {0}")]
    Serialize(#[from] toml::ser::Error),
    #[error("contract version mismatch: ours {ours}, theirs {theirs}")]
    VersionMismatch { ours: u32, theirs: u32 },
}

/// The label of the marker render pass the Fabric shim opens once the world
/// has finished drawing into the main target — see [`Contract::current`].
pub const COMPOSITE_ANCHOR: &str = "Ferridian composite";

impl Contract {
    /// The canonical contract for the Minecraft version we currently track.
    ///
    /// `game_anchor` values below are exact `VK_EXT_debug_utils` label
    /// strings, matched by [`ferridian_engine::frame`] via exact string
    /// equality against the innermost open label at render-pass begin.
    ///
    /// Minecraft 26.3 draws the whole world in one "Main" pass (or "Solid"
    /// plus OIT passes under improved transparency), so there is no longer a
    /// vanilla label that marks "the world is done". The Fabric shim opens an
    /// empty render pass labelled [`COMPOSITE_ANCHOR`] on the main target
    /// after the level renders and before the hand: that is the
    /// [`GamePassKind::Translucent`] anchor, where the layer composites.
    /// Kinds with no stable 26.3 label keep a `todo/` placeholder rather than
    /// a guessed string.
    pub fn current() -> Contract {
        fn anchor(kind: GamePassKind) -> String {
            match kind {
                GamePassKind::Sky => "Sky".to_owned(),
                GamePassKind::Terrain => "Main".to_owned(),
                GamePassKind::Translucent => COMPOSITE_ANCHOR.to_owned(),
                GamePassKind::Hand => "Item in hand".to_owned(),
                GamePassKind::Gui => "GUI after blur".to_owned(),
                GamePassKind::Entities
                | GamePassKind::BlockEntities
                | GamePassKind::Particles
                | GamePassKind::Weather
                | GamePassKind::Unknown => format!("todo/{}", kind.as_str()),
            }
        }
        Contract {
            version: CONTRACT_VERSION,
            minecraft_version: "26.3".to_owned(),
            passes: GamePassKind::ALL
                .iter()
                .map(|&kind| PassDescriptor {
                    kind,
                    game_anchor: anchor(kind),
                })
                .collect(),
        }
    }

    pub fn to_toml(&self) -> Result<String, ContractError> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn from_toml(text: &str) -> Result<Contract, ContractError> {
        let contract: Contract = toml::from_str(text)?;
        if contract.version != CONTRACT_VERSION {
            return Err(ContractError::VersionMismatch {
                ours: CONTRACT_VERSION,
                theirs: contract.version,
            });
        }
        Ok(contract)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_toml() {
        let contract = Contract::current();
        let text = contract.to_toml().unwrap();
        assert_eq!(Contract::from_toml(&text).unwrap(), contract);
    }

    #[test]
    fn rejects_version_mismatch() {
        let mut contract = Contract::current();
        contract.version = CONTRACT_VERSION + 1;
        let text = toml::to_string_pretty(&contract).unwrap();
        assert!(matches!(
            Contract::from_toml(&text),
            Err(ContractError::VersionMismatch { .. })
        ));
    }

    #[test]
    fn camera_encodes_at_the_contract_std140_offsets() {
        // Every matrix gets a distinct, round base so a miswired offset (or
        // a row/column swap) reads back a value from the wrong hundred
        // rather than coincidentally matching.
        let matrix_from = |base: f32| -> Mat4 {
            let mut m = [0.0f32; 16];
            for (i, slot) in m.iter_mut().enumerate() {
                *slot = base + i as f32;
            }
            m
        };
        let camera = CameraUniforms {
            sun_direction: [1.0, 2.0, 3.0],
            time_seconds: 4.0,
            near_plane: 5.0,
            far_plane: 6.0,
            sun_view_direction: [7.0, 8.0, 9.0],
            view_matrix: matrix_from(100.0),
            projection_matrix: matrix_from(200.0),
            inverse_projection_matrix: matrix_from(300.0),
            previous_view_projection_matrix: matrix_from(400.0),
            camera_world_position: [500.0, 501.0, 502.0],
            previous_camera_world_position: [600.0, 601.0, 602.0],
            eye_in_water: 700.0,
            jitter: [701.0, 702.0],
        };
        let bytes = camera.to_std140_bytes();
        assert_eq!(bytes.len(), CameraUniforms::STD140_SIZE);
        // Offsets are the contract: slangc lays `Camera` out exactly so
        // (verified against compiled SPIR-V OpMemberDecorate Offsets).
        let read = |offset: usize| {
            f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
        };
        assert_eq!(read(0), 1.0);
        assert_eq!(read(4), 2.0);
        assert_eq!(read(8), 3.0);
        assert_eq!(read(12), 4.0);
        assert_eq!(read(16), 5.0);
        assert_eq!(read(20), 6.0);
        // `sun_view_direction` is a float3, so std140 aligns it to 16 and it
        // starts a fresh slot at 32 rather than packing into 24.
        assert_eq!(read(32), 7.0);
        assert_eq!(read(36), 8.0);
        assert_eq!(read(40), 9.0);
        // Both gaps are padding, deterministically zero: 24..32 skipped by
        // the float3's alignment, 44..48 by the first matrix's 16-byte
        // alignment (the original block's own "tail rounding" from before
        // any matrix existed).
        assert_eq!(&bytes[24..32], &[0u8; 8]);
        assert_eq!(&bytes[44..48], &[0u8; 4]);
        // Each matrix is a contiguous, row-major 64 bytes from its base
        // offset: element i (row i/4, col i%4) reads back at base + i*4.
        for (base_offset, base_value) in [(48, 100.0), (112, 200.0), (176, 300.0), (240, 400.0)] {
            for i in 0..16 {
                assert_eq!(
                    read(base_offset + i * 4),
                    base_value + i as f32,
                    "matrix at base offset {base_offset}, element {i}"
                );
            }
        }
        assert_eq!(read(304), 500.0);
        assert_eq!(read(308), 501.0);
        assert_eq!(read(312), 502.0);
        // The second `float3` cannot pack into the first one's 4-byte tail,
        // however adjacent the two look in the declaration: std140 aligns a
        // float3 to 16, so it starts a fresh slot at 320, and 316..320 is
        // padding between them.
        assert_eq!(&bytes[316..320], &[0u8; 4]);
        assert_eq!(read(320), 600.0);
        assert_eq!(read(324), 601.0);
        assert_eq!(read(328), 602.0);
        // A scalar after a float3 packs into its 4-byte tail (as
        // `time_seconds` does after `sun_direction` at 12): `eye_in_water`
        // sits at 332. A float2 aligns to 8, so the jitter is 336..344, and
        // the block's tail rounds 344 up to 352.
        assert_eq!(read(332), 700.0);
        assert_eq!(read(336), 701.0);
        assert_eq!(read(340), 702.0);
        assert_eq!(&bytes[344..352], &[0u8; 8]);
    }

    #[test]
    fn placeholder_camera_sun_is_a_unit_vector() {
        let camera = CameraUniforms::placeholder();
        for (label, sun) in [
            ("world", camera.sun_direction),
            ("view", camera.sun_view_direction),
        ] {
            let len = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-6, "{label} sun length {len}");
        }
    }

    /// The placeholder's two sun vectors describe one sun seen from a camera
    /// whose view basis is the world basis, so a world→view rotation of
    /// identity must leave them equal. A future edit that moves one literal
    /// without the other would silently give the placeholder a camera that
    /// is turned away from its own sun.
    #[test]
    fn placeholder_camera_is_oriented_with_the_world_axes() {
        let camera = CameraUniforms::placeholder();
        assert_eq!(camera.sun_direction, camera.sun_view_direction);
    }

    #[test]
    fn all_variants_have_unique_wire_names() {
        let mut names: Vec<_> = GamePassKind::ALL.iter().map(|k| k.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), GamePassKind::ALL.len());
    }

    fn approx_eq(a: f32, b: f32, epsilon: f32) -> bool {
        (a - b).abs() <= epsilon
    }

    /// `perspective_reversed_z` must actually be reversed: hardware depth
    /// `1.0` at the near plane, `0.0` at the far plane. Getting this
    /// backwards is exactly the bug the task warns about, and it is cheap to
    /// pin down without a GPU: transform a view-space point sitting exactly
    /// on each clip plane and read back NDC z after the perspective divide.
    #[test]
    fn reversed_z_projection_maps_near_to_one_and_far_to_zero() {
        let near = 0.05f32;
        let far = 512.0f32;
        let m = perspective_reversed_z(70f32.to_radians(), 16.0 / 9.0, near, far);
        let at_near = mat4_transform(&m, [0.0, 0.0, -near, 1.0]);
        let at_far = mat4_transform(&m, [0.0, 0.0, -far, 1.0]);
        assert!(
            approx_eq(at_near[2] / at_near[3], 1.0, 1e-4),
            "near-plane NDC z should be 1.0 (reversed-Z), got {}",
            at_near[2] / at_near[3]
        );
        assert!(
            approx_eq(at_far[2] / at_far[3], 0.0, 1e-4),
            "far-plane NDC z should be 0.0 (reversed-Z), got {}",
            at_far[2] / at_far[3]
        );
    }

    /// `perspective_reversed_z_inverse` really is the inverse: composing the
    /// two, in either order, must be the identity. This is the algebraic
    /// half of the "would fail if transposed or the convention were wrong"
    /// bar — a transposed or reversed-vs-forward projection would not invert
    /// to the identity.
    #[test]
    fn projection_and_its_inverse_compose_to_identity() {
        let (fovy, aspect, near, far) = (70f32.to_radians(), 16.0 / 9.0, 0.05f32, 512.0f32);
        let p = perspective_reversed_z(fovy, aspect, near, far);
        let inv = perspective_reversed_z_inverse(fovy, aspect, near, far);
        for m in [mat4_mul(&p, &inv), mat4_mul(&inv, &p)] {
            for r in 0..4 {
                for c in 0..4 {
                    let expected = if r == c { 1.0 } else { 0.0 };
                    assert!(
                        approx_eq(m[r * 4 + c], expected, 1e-3),
                        "[{r}][{c}] = {}, expected {expected}",
                        m[r * 4 + c]
                    );
                }
            }
        }
    }

    /// `perspective_reversed_z_inverse` must agree with `linearize_depth`'s
    /// already hardware-verified formula (see `packs/reference/shaders/
    /// common.slang`): unprojecting a raw hardware depth `d` and dividing by
    /// the result's own `w` must reproduce the same view-space distance
    /// `near*far / (near + d*(far-near))`. This is the check that ties the
    /// new matrix to the convention this codebase already proved correct on
    /// real hardware, rather than to a convention invented fresh here.
    #[test]
    fn inverse_projection_agrees_with_linearize_depth() {
        let (fovy, aspect, near, far) = (70f32.to_radians(), 16.0 / 9.0, 0.05f32, 512.0f32);
        let inv = perspective_reversed_z_inverse(fovy, aspect, near, far);
        for raw_depth in [0.0f32, 1e-4, 0.1, 0.5, 0.9, 1.0] {
            let expected_view_z = near * far / (near + raw_depth * (far - near));
            // NDC xy = 0 isolates the z/w block this test cares about.
            let unprojected = mat4_transform(&inv, [0.0, 0.0, raw_depth, 1.0]);
            let view_z = -unprojected[2] / unprojected[3];
            assert!(
                approx_eq(view_z, expected_view_z, expected_view_z * 1e-4 + 1e-5),
                "raw depth {raw_depth}: inverse-projection view z {view_z}, \
                 linearize_depth view z {expected_view_z}"
            );
        }
    }

    /// The placeholder's identity camera pose must make its
    /// previous-view-projection collapse to exactly today's
    /// projection*identity — the shortcut `placeholder()` takes instead of a
    /// general matmul.
    #[test]
    fn placeholder_previous_view_projection_matches_projection_times_identity_view() {
        let camera = CameraUniforms::placeholder();
        assert_eq!(camera.view_matrix, MAT4_IDENTITY);
        let expected = mat4_mul(&camera.projection_matrix, &camera.view_matrix);
        assert_eq!(camera.previous_view_projection_matrix, expected);
    }

    /// The placeholder is one motionless camera, so its two poses must be
    /// the same pose in *both* halves: a previous view-projection that is
    /// this frame's (checked above) and a previous position that is this
    /// frame's. A placeholder whose halves disagreed would hand every pack
    /// a camera that rotated nowhere but teleported, which reprojection —
    /// now that it subtracts a translation — would faithfully act on.
    #[test]
    fn placeholder_camera_has_not_moved_since_its_own_previous_frame() {
        let camera = CameraUniforms::placeholder();
        assert_eq!(
            camera.previous_camera_world_position,
            camera.camera_world_position
        );
    }
}
