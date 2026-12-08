// Shared scaffolding for every ferrous pass: the contract camera block, the
// reversed-Z helpers, the sky test, the NaN scrub, and the pack's colour
// vocabulary.
//
// Included (not imported) so each pass module stays self-contained — packc
// compiles one module per pass, and an unused declaration is simply stripped
// by slangc rather than becoming a binding the engine has to wire.
//
// ---------------------------------------------------------------------------
// WHAT A PACK CAN SEE, AND WHY THIS FILE LOOKS LIKE IT DOES
// ---------------------------------------------------------------------------
// The whole per-frame state is the 352-byte block below plus two images:
// `game_color` (Minecraft's already-lit, already-composited frame, tapped at
// the Translucent pass boundary) and `game_depth` (hardware depth, reversed-Z).
// There is no G-buffer and no pack-supplied textures — see
// docs/src/internals/pack-capabilities.md for the audit. There IS now a real
// view matrix, a real projection matrix (and its analytic inverse), the
// previous frame's view-projection product, and the camera's world position
// this frame and last (`ferridian_contract::CameraUniforms`) — every pass
// below that needs a screen pixel's actual view- or world-space position
// uses them, rather than the unit-focal/screen-Y-elevation proxies this file
// used to describe here.
// And this pack now keeps its own history: `ao_temporal.slang`/
// `ao_temporal_depth.slang` accumulate the AO estimate across frames using
// the reprojection helper below, `reproject_to_previous_frame` — the Tier 2
// item `QUALITY-ROADMAP.md` calls the single highest-leverage thing on that
// page.
//
// One consequence still runs through every shader in this pack: `game_color`
// is already lit. Anything multiplied into it darkens a second time. Naive
// night ambient drove the reference pack's frame to near-black for exactly
// this reason. So in this pack the occlusion terms are *gains normalised to
// 1.0 in the open*, and the floor they fall to RISES at night (a moonlight
// boost) instead of falling. See `ferrous_ambient` below.

struct Camera
{
    // World space, +Y up. Minecraft's sun orbits in the x-y plane, so z is
    // structurally 0. Use this for anything keyed on the sun's *elevation*
    // (the palette blend, the ambient floor, the exposure curve) — elevation
    // is a world-space question and must not swing as the player turns.
    float3 sun_direction;
    float time_seconds;
    float near_plane;
    float far_plane;
    // The same sun rotated into view space by the camera's orientation:
    // +X right, +Y up, -Z forward. This is the one to use for a screen-space
    // march — `(x, -y)` is the screen direction toward the sun, and `z` says
    // whether the sun is in front of the camera (`z < 0`) or behind it, and
    // by how much, which is what gives the march its per-step depth advance.
    // std140 aligns a float3 to 16, so this starts at offset 32 and the
    // original scalar block ends at 48 bytes; everything below is appended
    // after it, at offsets 48 and up (see
    // `ferridian_contract::CameraUniforms::STD140_FIELDS`, the one table that
    // drives this layout, the Rust encoder and the generated Java mirror —
    // getting this order or these types wrong reads the wrong bytes silently,
    // it does not fail to compile or to link).
    float3 sun_view_direction;
    // World -> view, rotation only (Minecraft renders camera-relative, so
    // there is no translation to carry). Row-major on the wire — see
    // `ferridian_contract::Mat4`'s doc comment for the full derivation — and
    // **every multiply against it must be `mul(v, M)`, vector first**:
    // `mul(M, v)` silently compiles to the transpose product for a
    // `RowMajor`-decorated `ConstantBuffer` matrix. Since this is a pure
    // rotation, its inverse is its transpose, which is how the temporal
    // reprojection below recovers a world-oriented offset from a view-space one.
    float4x4 view_matrix;
    // View -> clip, reversed-Z (`ferridian_contract::perspective_reversed_z`).
    // Built from the camera's real fov/aspect/near/far, not Minecraft's own
    // (non-reversed) projection matrix forwarded as-is.
    float4x4 projection_matrix;
    // The analytic inverse of `projection_matrix`. This is what
    // `view_position` below unprojects `game_depth` with, in place of the
    // unit-focal reconstruction this pack used to do.
    float4x4 inverse_projection_matrix;
    // `projection_matrix * view_matrix` from the previous published frame.
    // Read by `reproject_to_previous_frame` below, which `ao_temporal.slang`
    // uses to find where this frame's surface sat on screen last frame.
    // Rotation only, same as `view_matrix` — Minecraft renders
    // camera-relative, so there is no translation in this product either.
    // The translation last frame's camera *did* have is carried separately,
    // by `previous_camera_world_position` below.
    float4x4 previous_view_projection_matrix;
    // The camera's absolute world-space position, +Y up. Read only as one
    // half of the pair below — everything in this pack that wants a position
    // wants a camera-relative or view-space one, never an absolute world one,
    // and a float32 absolute is the wrong thing to want out at Minecraft's
    // world coordinates anyway.
    float3 camera_world_position;
    // The same, from the previous published frame. The only thing this pack
    // does with either is take their difference — one frame of camera
    // translation — which is what lets `reproject_to_previous_frame` restate
    // a this-frame-relative offset as a last-frame-relative one and so
    // reproject a *translating* camera exactly, not just a rotating one.
    float3 previous_camera_world_position;
    // What the eye is in: 0 air, 1 water, 2 lava, 3 powder snow (Iris's
    // `isEyeInWater`). Packs into the float3 above's 4-byte tail (offset
    // 332). Read it through `eye_in()` below, never with `==`.
    float eye_in_water;
    // The sub-pixel offset the shim rasterised this frame's world with, in
    // pixels (+x, +y toward increasing uv.x, uv.y): the sample at a pixel's
    // centre `c` saw the scene at `c - jitter`. Zero when the shim does not
    // jitter. Every matrix above is the unjittered one, so only
    // `aa_temporal` (which un-jitters its input) reads this.
    float2 jitter;
};

// The engine wires this by variable name, on any free slot; 7 sits above
// every pass's sampler range so the shared declaration can never collide
// with a per-pass binding.
[[vk::binding(7, 0)]]
ConstantBuffer<Camera> camera;

// `camera.eye_in_water`'s values.
static const float EYE_IN_AIR = 0.0;
static const float EYE_IN_WATER = 1.0;
static const float EYE_IN_LAVA = 2.0;
static const float EYE_IN_POWDER_SNOW = 3.0;

// Whether the eye is in `medium` (one of the EYE_IN_* above). The field is
// a float carrying a small integer, so compare with a tolerance.
bool eye_in(float medium)
{
    return abs(camera.eye_in_water - medium) < 0.5;
}

// ---------------------------------------------------------------------------
// Depth
// ---------------------------------------------------------------------------

// Reversed-Z [0,1] hardware depth to view-space distance.
//
// Minecraft 26.2's Vulkan backend is reversed-Z: depth clears to 0.0 and
// writes 1.0 at the near plane. Substituting `d -> 1-d` into the textbook
// `z = near*far / (far - d*(far-near))` and simplifying gives the form
// below. Check: `d=1` (near plane) -> `near*far/far = near`. `d=0` (far
// plane, and the empty-sky clear) -> `near*far/near = far`.
float linearize_depth(float depth)
{
    return camera.near_plane * camera.far_plane
        / (camera.near_plane + depth * (camera.far_plane - camera.near_plane));
}

// Sky pixels are the ones the game never drew over, so they still hold the
// reversed-Z clear value 0.0. The epsilon is not cosmetic: it decides how
// much of the far field gets treated as sky. At Minecraft's own far plane
// (`renderDistance * 16 * 4`) real terrain stops a quarter of the way out,
// which under the reversed-Z hyperbola sits around d = 3e-4 — an order of
// magnitude above this threshold, so no real geometry is ever mistaken for
// sky, while the genuinely-at-the-far-plane band is.
static const float SKY_DEPTH_EPS = 2e-5;

bool is_sky(float depth)
{
    return depth <= SKY_DEPTH_EPS;
}

// Soft version, for terms that want to fade rather than switch.
float sky_mask(float depth)
{
    return 1.0 - smoothstep(0.0, SKY_DEPTH_EPS, depth);
}

// Real view-space position, unprojected from hardware depth with the
// contract's own `inverse_projection_matrix` — the same technique
// `crates/testkit/tests/pack_camera_matrices.rs` proves end to end on a real
// device. This used to assume a unit focal length (no projection matrix was
// available); now it uses the camera's actual fov/aspect, so a view-space
// length this pack computes from it is Minecraft's real length, not one off
// by a constant factor.
//
// Standard view-space convention, matching `camera.view_matrix` and
// `sun_view_direction`: +X right, +Y up, camera looks down -Z, so a point in
// front of the camera has a NEGATIVE z. `ssao.slang` still wants a plain
// positive forward *distance* in several places (the edge-detection
// threshold, the radius-to-uv projection) — that is `linearize_depth(depth)`
// directly (equivalently `-view_position(uv, depth).z`), not this
// function's `z` component.
//
// `mul(clipish, camera.inverse_projection_matrix)` — vector first — is
// required here, not the HLSL-idiomatic `mul(matrix, vector)`; see
// `ferridian_contract::Mat4`'s doc comment for why a `RowMajor`
// `ConstantBuffer` matrix silently computes the transpose product for the
// opposite argument order.
//
// `ndc.y` is `uv.y` directly (`ndc = uv * 2 - 1` on both axes), which is
// how the game's own render lays `game_depth` out against this matrix. The
// shim builds `camera.projection_matrix` itself
// (`CameraPublisher.perspectiveReversedZ`, a port of
// `ferridian_contract::perspective_reversed_z`) with JOML's OpenGL
// handedness, element [1][1] = `+f`, so +Y in its NDC is view-space up; the
// game draws with a positive-height viewport and no flip in its projection,
// so framebuffer row 0 is NDC y = -1, the bottom of the view (the target is
// stored upside down and flipped at the final blit; the geometry stage's
// `water.glsl` relies on the same layout). Every image in the post chain
// shares that layout, so uv and this matrix's NDC agree.
//
// Checked in game, not just argued: a temporary composite that painted the
// pixels whose world height, reconstructed through this function, the view
// matrix and the camera position, is a whole number lit every flat block
// top with this mapping, at pitches from 60 degrees down to 30 up, and
// almost none with `uv.y` flipped. (An earlier version flipped it, from
// reasoning about the viewport alone; the GPU tests synthesise their depth
// with whatever mapping this function uses, so they could not tell.)
//
// The sign is invisible to `ssao.slang`'s use of this function: every
// consumer there only ever takes a *difference* or a *dot product* between
// two calls, and flipping one axis is a reflection — it preserves lengths
// and angles, only handedness (a cross product's sign), which the
// `dot(normal, origin) > 0.0` face-forward check already corrects for. It
// stops being invisible the moment a caller wants an absolute direction:
// the temporal reprojection below rotates a view-space position into world
// space, and the shafts put the sun on screen.
float3 view_position(float2 uv, float depth)
{
    float2 ndc = uv * 2.0 - 1.0;
    float4 clipish = float4(ndc, depth, 1.0);
    float4 unprojected = mul(clipish, camera.inverse_projection_matrix);
    return unprojected.xyz / unprojected.w;
}

// ---------------------------------------------------------------------------
// Temporal reprojection — camera motion only
// ---------------------------------------------------------------------------
// Where did this frame's surface at `uv`/`depth` sit on screen last frame?
// `ao_temporal.slang` uses this to look up last frame's accumulated AO at the
// right place instead of at this frame's own `uv`, which is only correct if
// the camera never moves.
//
// **This corrects for the camera's own motion and nothing else.** An object
// that moved independently of the camera — any entity — carries no
// per-object motion vector (this engine has no G-buffer to derive one from;
// see `docs/src/internals/pack-capabilities.md`), so this function has no
// way to distinguish "the camera moved" from "the thing I'm looking at
// moved". A moving entity's accumulated AO will ghost/smear behind it for a
// few frames. That is a stated, permanent limitation of screen-space-only
// reprojection, not a bug — see `QUALITY-ROADMAP.md`'s Tier 2 entry.
//
// **Camera rotation AND camera translation are both handled exactly.**
// `camera.previous_view_projection_matrix` is rotation only — Minecraft
// renders camera-relative, so that product has no translation in it — but
// the contract now also publishes `previous_camera_world_position`, so the
// translation the matrix is missing is available as a separate vector:
//
//   1. Unproject `uv`/`depth` to this frame's view-space position
//      (`view_position`), then rotate it by this frame's own inverse
//      rotation (`transpose(view_matrix)`, exact since a view matrix is
//      orthonormal) to get a world-*oriented* offset from the camera.
//      This offset is measured from where the
//      camera is NOW.
//   2. Restate it as an offset from where the camera was LAST frame, by
//      adding the frame's camera translation
//      `camera_world_position - previous_camera_world_position`. Both terms
//      are float32 absolutes that have lost precision far from the origin,
//      but their difference is one frame of camera motion — a couple of
//      blocks at worst — so it keeps its significant figures where an
//      absolute world position would not. That is why this subtracts the
//      two published positions rather than building an absolute world
//      position out of one of them.
//   3. Push *that* offset through last frame's rotation-only
//      view-projection, which is now being fed exactly the camera-relative
//      quantity it was built to consume.
//
// Step 2 is the whole of the fix; steps 1 and 3 are what this function
// always did. Before it existed this reprojected under the approximation
// that the camera's position never changed between frames, and its error
// was then exactly the translation it had ignored — measured at 0.33 blocks
// for a walking step and 4.39 for elytra speed.
//
// What that cost is worth stating precisely, because it is not the obvious
// thing. Above about a block of motion per frame the error outgrows
// `ao_edge_limit` and `ao_temporal.slang` rejects the history outright —
// 100% of the frame at elytra speed, on a scene where nothing had moved but
// the camera. *Below* that it did something quieter and arguably worse: the
// error stayed inside the tolerance, so the reject never fired and the
// pack blended in history it had fetched from a pixel a third of a block
// off the right one, every frame, with no symptom the reject could catch.
//
// Exactness here is measured, not asserted:
// `crates/testkit/tests/pack_camera_reprojection.rs` renders this function
// over an analytic ground plane on a real device and compares where it
// lands against where that plane actually was, as seen from last frame's
// camera — a ground truth this function has no access to. See that file for
// the numbers, including the same measurement with the translation term
// suppressed, which is what this used to do.
//
// One thing this still cannot do: a *moving object* carries no motion
// vector (see above) — translation here means the camera's, not the
// world's.
//
// Returns `expected_linear_depth` alongside the uv because it falls out of
// the same unprojection at no extra cost: `previous_view_projection_matrix`
// is built the same way `projection_matrix` is (`perspective_reversed_z`),
// whose own w-row is `[0, 0, -1, 0]` — so `prev_clip.w` is exactly
// `-view_z`, the linear forward distance this surface point had as seen by
// *last* frame's camera. That is the other half of disocclusion rejection:
// what depth was actually stored there last frame versus what depth this
// reprojection expects. It is worth noting that this value moved with the
// fix too — under the old position-is-unchanged approximation it was the
// distance from *this* frame's camera wearing last frame's label, which is
// what made a forward-moving camera's depth check wrong on surfaces that
// had not changed at all: wrong by the translation, and so wrong enough to
// trip the check only once the camera was moving faster than roughly a
// block a frame.
struct Reprojection
{
    float2 uv;
    float expected_linear_depth;
    // False when the reprojected point falls outside the frame, or lands
    // behind the previous camera (a large rotation, or walking past
    // something, can do this) — either way there is nothing sane at `uv` to
    // read.
    bool valid;
};

Reprojection reproject_to_previous_frame(float2 uv, float depth)
{
    float3 view_pos = view_position(uv, depth);
    // Offset from THIS frame's camera, world-oriented.
    float3 world_relative = mul(float4(view_pos, 0.0), transpose(camera.view_matrix)).xyz;
    // ...restated as an offset from LAST frame's camera. See this function's
    // doc comment, step 2: the difference of the two published positions,
    // never an absolute world position built from either one.
    float3 camera_translation =
        camera.camera_world_position - camera.previous_camera_world_position;
    float3 prev_relative = world_relative + camera_translation;
    float4 prev_clip = mul(float4(prev_relative, 1.0), camera.previous_view_projection_matrix);

    Reprojection result;
    result.expected_linear_depth = prev_clip.w;
    if (!(prev_clip.w > 0.0))
    {
        result.uv = float2(-1.0, -1.0);
        result.valid = false;
        return result;
    }
    float2 prev_ndc = prev_clip.xy / prev_clip.w;
    // Inverse of `view_position`'s own `uv -> ndc` mapping (see its doc comment).
    result.uv = prev_ndc * 0.5 + 0.5;
    result.valid = !(any(result.uv < 0.0) || any(result.uv > 1.0));
    return result;
}

// As `reproject_to_previous_frame`, for a pixel with no surface: the sky.
// There is no depth to unproject (the reversed-Z clear is the far plane at
// infinity, where `view_position`'s `w` goes to zero), so this reprojects
// the pixel's *ray* instead, as a point at infinity (`w = 0`). That is
// also the right answer: something infinitely far away does not move when
// the camera translates, only when it turns, and a `w = 0` direction drops
// both the translation term and the matrix's (absent) translation. Any point
// on the ray serves to find its direction; the near plane (`depth = 1`)
// unprojects cleanly.
//
// `expected_linear_depth` is meaningless here and returned as 0.
Reprojection reproject_direction_to_previous_frame(float2 uv)
{
    float3 view_dir = view_position(uv, 1.0);
    float3 world_dir = mul(float4(view_dir, 0.0), transpose(camera.view_matrix)).xyz;
    float4 prev_clip = mul(float4(world_dir, 0.0), camera.previous_view_projection_matrix);

    Reprojection result;
    result.expected_linear_depth = 0.0;
    if (!(prev_clip.w > 0.0))
    {
        result.uv = float2(-1.0, -1.0);
        result.valid = false;
        return result;
    }
    float2 prev_ndc = prev_clip.xy / prev_clip.w;
    result.uv = prev_ndc * 0.5 + 0.5;
    result.valid = !(any(result.uv < 0.0) || any(result.uv > 1.0));
    return result;
}

// ---------------------------------------------------------------------------
// What counts as an edge
// ---------------------------------------------------------------------------
// A neighbour further than this (relative to the pixel's own depth, plus an
// absolute floor for near geometry) is a different surface, not this one.
//
// The relative term is the load-bearing one and it is correctly scaled:
// rendering the reference pack's graded cutout fixture with the whole scene
// pushed a hundredfold further from the camera leaves an equivalent guard's
// accept/reject decision unchanged on every pixel, because a pixel's
// perspective footprint is `2*z*texel` while the threshold is proportional to
// `z`, so their ratio has no depth in it at all.
//
// This lives here rather than in `ssao.slang` because two passes now depend
// on it: the AO pass uses it to decide which neighbour can furnish a tangent,
// and the AO blur uses it to decide which neighbour's occlusion may be
// averaged in. Those two have to be the *same* decision — a blur that
// considered a wider set of pixels "the same surface" than the pass that
// produced them would smear across exactly the silhouettes the reconstruction
// guard spent its effort respecting. One definition, one edge.
static const float AO_EDGE_RELATIVE = 0.04;
static const float AO_EDGE_ABSOLUTE = 0.03;

// The linear-depth distance, at view depth `view_z`, beyond which a
// neighbouring pixel is a different surface.
float ao_edge_limit(float view_z)
{
    return view_z * AO_EDGE_RELATIVE + AO_EDGE_ABSOLUTE;
}

// The AO chain runs at half resolution. Each of its texels stands for one
// full-resolution texel, the top-left of its 2x2 block, rather than for the
// block's centre: a half-resolution texel centre falls exactly on the corner
// between four full-resolution texels, where a nearest read of `game_depth`
// could pick any of them. A quarter of a half-resolution texel up and left
// lands on that texel's own centre. `ssao`, `ao_temporal_depth` and
// `ao_temporal` all read depth there, so the occlusion, the linear depth in
// `ao_depth_history` and the reprojection describe the same point, and
// `composite`'s upsample (`ao_upsample`) weighs each texel by that point's
// depth.
float2 ao_half_res_uv(float2 uv, float2 half_texel)
{
    return uv - 0.25 * half_texel;
}

// Joint bilateral upsample of the half-resolution AO (`ao_history`) to the
// full-resolution pixel at `uv` with linear depth `centre_z`, guided by the
// half-resolution linear depth `ao_depth_history` (0 on sky). The 2x2
// half-resolution texels around the pixel are weighted bilinearly, by where
// their full-resolution texels lie (see `ao_half_res_uv`), and by depth
// agreement on the AO chain's own edge model, so occlusion never crosses a
// silhouette on the way up. A pixel none of the four agrees with (a sliver
// one pixel across, which the half-resolution chain never sampled) takes
// the texel nearest it in depth: on a leaf edge that is the leaf or the
// ground behind it, whichever the pixel belongs to more nearly, instead of
// the unoccluded 1.0, which would light a seam along every such edge.
float ao_upsample(Sampler2D ao, Sampler2D ao_depth, float2 uv, float centre_z)
{
    uint width, height;
    ao_depth.GetDimensions(width, height);
    float2 size = float2(width, height);
    // Texel i's sample sits at half-resolution coordinate i + 0.25.
    float2 f = uv * size - 0.25;
    float2 base = floor(f);
    float2 t = f - base;
    float edge_limit = ao_edge_limit(centre_z);

    float sum = 0.0;
    float total = 0.0;
    float best_ao = 1.0;
    float best_delta = 3.4e38;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        float2 offset = float2(float(i & 1), float(i >> 1));
        float2 tap = (base + offset + 0.5) / size;
        float tap_z = ao_depth.SampleLevel(tap, 0.0).r;
        float tap_ao = ao.SampleLevel(tap, 0.0).r;
        float2 w2 = lerp(1.0 - t, t, offset);
        float delta = tap_z > 0.0 ? abs(tap_z - centre_z) : 3.0e38;
        float weight = w2.x * w2.y * saturate(1.0 - delta / edge_limit) + 1e-6 * step(delta, edge_limit);
        sum += tap_ao * weight;
        total += weight;
        if (delta < best_delta)
        {
            best_delta = delta;
            best_ao = tap_ao;
        }
    }
    return total > 0.0 ? sum / total : best_ao;
}

// ---------------------------------------------------------------------------
// Numerics
// ---------------------------------------------------------------------------

// Intermediates and the swapchain are float formats, and an f16 attachment
// carries NaN/Inf perfectly happily — it reads back as black or as garbage
// rather than failing loudly. (The reference pack renders a real Minecraft
// sky pure black for exactly this reason: `normalize(cross(ddy, ddx))` over
// a constant-depth sky plateau is `normalize(0,0,0)`.) Every pass in ferrous
// returns through this function.
//
// `!(x >= 0.0)` is the load-bearing detail: it is true for NaN as well as
// for negatives, where `x < 0.0` would be false for NaN and let it through.
static const float SCRUB_CEILING = 64.0;

float scrub1(float x)
{
    return !(x >= 0.0) ? 0.0 : min(x, SCRUB_CEILING);
}

float3 scrub(float3 c)
{
    return float3(scrub1(c.r), scrub1(c.g), scrub1(c.b));
}

float4 scrub_rgba(float3 c, float a)
{
    return float4(scrub(c), scrub1(a));
}

// Rec.709 luminance. Used for bright-pass extraction and for the saturation
// pivot in the grade.
float luma(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// Integer hash -> [0,1). An xorshift/multiply mix over the pixel coordinates:
// no trigonometry (the `fract(sin(dot(...)))` idiom is notoriously
// driver-dependent), and no texture — a pack cannot ship a blue-noise image,
// so procedural is the only option available.
//
// Deliberately a function of the pixel coordinate ALONE and not of
// `camera.time_seconds`: `composite.slang`'s output dither is the one
// remaining caller, and a still screenshot is still the deliverable there —
// a time-varying hash would make the dither shimmer frame to frame with
// nothing downstream to accumulate it away. `ssao.slang` used to share this
// function for its own sample rotation for the identical reason, back when
// its estimate was thrown away every frame; now that it accumulates
// (`ao_temporal.slang`), it deliberately wants the opposite property and
// uses `hash_pixel_frame` below instead.
float hash_pixel(uint2 p)
{
    uint h = p.x * 73856093u ^ p.y * 19349663u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return float(h & 0x00ffffffu) / float(0x01000000u);
}

// As `hash_pixel`, but folds in `frame_salt` so successive frames draw a
// *different* pseudo-random value at the same pixel — for a temporally
// accumulated estimate whose whole point is that consecutive frames sample
// different directions, so accumulating them measures new information each
// time instead of re-measuring the same single frame's estimate over and
// over. See `ssao.slang`'s call site for where `frame_salt` comes from and
// why (there is no frame index or seed in the contract).
float hash_pixel_frame(uint2 p, uint frame_salt)
{
    uint h = p.x * 73856093u ^ p.y * 19349663u ^ frame_salt * 83492791u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return float(h & 0x00ffffffu) / float(0x01000000u);
}

// ---------------------------------------------------------------------------
// Light shafts: which light, where it sits on screen, how visible it is
// ---------------------------------------------------------------------------
// Shared by `shaft_mask.slang`, `shafts.slang` and `composite.slang`, so the
// three agree on one light: the mask is built around it, the radial blur
// marches toward it, and the composite tints by it.
//
// Minecraft's moon sits exactly opposite the sun, so "the light" is the sun
// while it is above the horizon and the moon (`-sun`) otherwise. Elevation is
// read from the world-space `sun_direction`, never the view-space one, so the
// choice does not swing as the player looks up or down.
//
// Both fade to zero AT the horizon (`elevation = 0`), so the hand-over from
// sun to moon is continuous: neither contributes anything at the moment the
// light switches.
static const float SHAFT_HORIZON_FADE = 0.08;
static const float SHAFT_MOON_STRENGTH = 0.35;

struct ShaftLight
{
    // Unit vector toward the light, view space (+X right, +Y up, -Z forward).
    float3 view_dir;
    // World-space elevation of the chosen light, `sin(altitude)`, >= 0.
    float elevation;
    // Horizon fade times the moon's reduction; 0 when neither light is up.
    float strength;
    bool is_moon;
};

ShaftLight shaft_light()
{
    ShaftLight light;
    light.is_moon = camera.sun_direction.y < 0.0;
    light.elevation = abs(camera.sun_direction.y);
    light.view_dir = light.is_moon ? -camera.sun_view_direction : camera.sun_view_direction;
    light.strength = smoothstep(0.0, SHAFT_HORIZON_FADE, light.elevation)
        * (light.is_moon ? SHAFT_MOON_STRENGTH : 1.0);
    return light;
}

// Below this forward component (the cosine of the angle off the view axis)
// the light counts as not on screen at all; the fade reaches full strength at
// `SHAFT_FORWARD_FULL`. The floor also keeps the projection below away from
// its `w -> 0` singularity at 90 degrees off axis.
static const float SHAFT_FORWARD_MIN = 0.05;
static const float SHAFT_FORWARD_FULL = 0.35;
// How far past the frame edge (in uv) the light may sit before its shafts are
// gone. A light just off screen still throws shafts into the frame.
static const float SHAFT_OFFSCREEN_FADE = 0.3;

// Projects a view-space *direction* (a point at infinity, `w = 0`) to this
// pass's uv. Same `mul(v, M)` order and same uv <-> NDC mapping as
// `view_position` and `reproject_to_previous_frame` above, for the same
// reasons. `perspective_reversed_z`'s w-row is `[0, 0, -1, 0]`, so
// `clip.w = -dir.z`; callers guarantee it is positive.
float2 project_direction_to_uv(float3 dir)
{
    float4 clip = mul(float4(dir, 0.0), camera.projection_matrix);
    float2 ndc = clip.xy / clip.w;
    return ndc * 0.5 + 0.5;
}

// How much of `light`'s shafts survive where it sits relative to the view:
// zero behind the camera or far off to the side (smoothly, by angle), fading
// as it leaves the frame, times the light's own `strength`. Writes the
// light's uv to `light_uv` (meaningless when the result is 0).
float shaft_visibility(ShaftLight light, out float2 light_uv)
{
    light_uv = float2(0.5, 0.5);
    float forward = -light.view_dir.z;
    if (!(forward > SHAFT_FORWARD_MIN) || !(light.strength > 0.0))
        return 0.0;
    light_uv = project_direction_to_uv(light.view_dir);
    float2 outside = max(max(-light_uv, light_uv - 1.0), 0.0);
    float on_screen = 1.0 - smoothstep(0.0, SHAFT_OFFSCREEN_FADE, length(outside));
    float facing = smoothstep(SHAFT_FORWARD_MIN, SHAFT_FORWARD_FULL, forward);
    return light.strength * on_screen * facing;
}

// The shafts' colour, linear light: warm near the horizon, near-white with
// height, and a cool blue for the moon.
float3 shaft_tint(ShaftLight light)
{
    if (light.is_moon)
        return float3(0.55, 0.65, 1.0);
    return lerp(float3(1.0, 0.55, 0.25), float3(1.0, 0.93, 0.82),
        smoothstep(0.0, 0.4, light.elevation));
}
