// Shared scaffolding for every reference-pack pass: the contract camera
// block and depth helpers. The fullscreen-triangle vertex stage lives in
// fullscreen.slang, included by graphics passes only — compute passes
// include this file alone so their module carries a single entry point.
//
// Included (not imported) so each pass module stays self-contained — packc
// compiles one module per pass.

// The contract camera block (ferridian_contract::CameraUniforms, std140):
// member names, order, and offsets are the contract, and the engine wires
// the binding by its variable name — `camera`, storage class Uniform. The
// slot sits above every pass's sampler range so the shared declaration can
// never collide with a per-pass binding. Until the shim publishes real
// per-frame values the engine uploads the placeholder (the same fixed sun
// and Minecraft-shaped clip planes these used to hard-code as constants).
struct Camera
{
    // World space, +Y up. Minecraft's sun orbits in the x-y plane, so z is
    // structurally 0. Use this for anything keyed on the sun's *elevation*.
    float3 sun_direction;
    float time_seconds;
    float near_plane;
    float far_plane;
    // The same sun rotated into view space by the camera's orientation:
    // +X right, +Y up, -Z forward. This is the one to use for a screen-space
    // march — `(x, -y)` is the screen direction toward the sun, and `z` says
    // whether the sun is in front of the camera (`z < 0`) or behind it.
    // std140 aligns a float3 to 16, so this starts at offset 32 and the
    // block is 48 bytes.
    float3 sun_view_direction;
};

[[vk::binding(7, 0)]]
ConstantBuffer<Camera> camera;

// Reversed-Z [0,1] hardware depth to view-space distance.
//
// Minecraft 26.2's Vulkan backend is reversed-Z: it clears depth to 0.0 and
// writes 1.0 at the near plane (proven live: a depth-visualizing generation
// renders sky — which never draws over the clear — as ~0.0, with near
// geometry bright). That is the opposite of the textbook convention (`d=0`
// at near, `d=1` at far) this function used to assume, which produced
// dark/wrong shadows and fog on real frames.
//
// Reversed-Z is the textbook convention with `d -> 1-d`. Substituting into
// the conventional `z = near*far / (far - d*(far-near))` and simplifying
// (`far - (1-d)*(far-near) = near + d*(far-near)`) gives the form below.
// Check: `d=1` (near plane) -> `near*far/(near+(far-near)) = near*far/far =
// near`. ✓. `d=0` (far plane / empty-sky clear) -> `near*far/near = far`. ✓.
//
// If a future frame source ever reports conventional (non-reversed) depth,
// this is the one place to swap back to the textbook formula.
float linearize_depth(float depth)
{
    return camera.near_plane * camera.far_plane
        / (camera.near_plane + depth * (camera.far_plane - camera.near_plane));
}

// View-space position under a unit-focal projection; the real projection
// arrives with the shim's matrices.
float3 view_position(float2 uv, float depth)
{
    float z = linearize_depth(depth);
    float2 ndc = uv * 2.0 - 1.0;
    return float3(ndc * z, z);
}

// Reversed-Z "nothing was drawn here" sentinel, reusable by any pass that
// marches or reasons about a finite camera-to-surface distance derived from
// `game_depth`.
//
// Minecraft (and this pack's own executor) clears depth to 0.0 before
// drawing. Under reversed-Z that's also the mathematical far-plane value
// (see `linearize_depth` above), but real geometry only *approaches* 0.0 in
// the limit as view-space z tends to the far plane — it lands there exactly
// only via the clear, never via a rasterised triangle. So testing the raw
// hardware depth against (near) zero, before linearizing, is the standard
// reversed-Z way to ask "did anything draw here at all", i.e. "is this
// pixel sky/void": cheaper than linearizing first and comparing against
// `far_plane`, and it stays correct if `far_plane` changes per frame.
// The epsilon absorbs float noise around the clear value, not geometry.
static const float SKY_DEPTH_EPSILON = 1e-6;

bool is_sky_depth(float rawDepth)
{
    return rawDepth <= SKY_DEPTH_EPSILON;
}

// Sky-ambient floor, in place of the old flat 0.25*albedo constant that
// left nighttime near-black once the sun term goes to zero (README
// follow-ups). No lightmap/material G-buffer tap exists yet — the layer
// only taps the world-final pass's color+depth — so this is deliberately
// the sky-ambient route, not the lightmap-aware one; it revisits when real
// material taps land.
//
// `albedo` here is not a true material albedo — it's the intercepted
// world-final frame, which is already Minecraft's own lit output. Its
// baked brightness *falls* at night (vanilla's own lightmap dims the
// world), so a naive "dimmer ambient at night" design would multiply two
// darkenings together and land back on near-black. The floor below instead
// *rises* at night relative to day, acting as a moonlight boost that
// restores legibility on top of vanilla's already-dim night frame, tinted
// cool so it still reads as night rather than a second daytime.
//
// Driven by sun elevation alone (`camera.sun_direction.y`, a unit vector
// with +Y up): high sun keeps the exact old neutral 0.25 grey so daylight
// is unaffected, and low/negative elevation crosses over to the brighter
// cool-blue night floor. A warm horizon boost appears only in the
// crossover band around elevation 0, where real skies actually go warm at
// dawn/dusk. Returns an RGB multiplier — ambient tints albedo, it doesn't
// add a grey wash — for the caller to add to the sun term exactly where
// the flat constant used to sit.
static const float3 SKY_AMBIENT_DAY = float3(0.25, 0.25, 0.25);
static const float3 SKY_AMBIENT_NIGHT = float3(0.5, 0.58, 0.8);
static const float3 SKY_AMBIENT_HORIZON = float3(0.35, 0.24, 0.18);

float3 sky_ambient(float sun_elevation)
{
    // 0 well below the horizon, 1 once the sun is comfortably up; the band
    // between the two edges is dawn/dusk.
    float day = smoothstep(-0.05, 0.3, sun_elevation);
    // Peaks exactly at the horizon and falls off within +-0.3 of it, so the
    // warm band never leaks into full day or full night.
    float horizon = 1.0 - smoothstep(0.0, 0.3, abs(sun_elevation));

    float3 ambient = lerp(SKY_AMBIENT_NIGHT, SKY_AMBIENT_DAY, day);
    ambient += SKY_AMBIENT_HORIZON * horizon * (1.0 - day);
    return ambient;
}

// Screen-space normal reconstruction with a depth-discontinuity guard.
//
// No material G-buffer exists yet — the layer only taps the world-final
// pass's color+depth (README follow-ups) — so a normal has to be *rebuilt*
// from the depth this pass already has, not read from a real one. The naive
// version of that, `normalize(cross(ddy(position), ddx(position)))`, trusts
// the hardware screen-space derivative of view-space position across the
// whole 2x2 shader quad. That assumption holds on a continuous surface, but
// breaks at an alpha-tested edge (leaves, grass): half the quad can be a
// leaf and half whatever's behind it, so the "derivative" is really the gap
// between two unrelated surfaces, and the resulting normal is directionless
// noise — the black stipple through foliage this function replaces. This is
// still a reconstruction, not a fix for the underlying missing-G-buffer
// problem; it only keeps that reconstruction from fabricating a normal
// across a discontinuity it has no way to interpret.
//
// The technique (standard for screen-space shading, not invented here):
// explicitly sample the neighbours on each axis instead of trusting the
// implicit derivative, and per axis take whichever *one-sided* difference
// stays on the near side of a depth jump — the neighbour whose depth is
// closer to the centre's. A real edge only ever breaks continuity on one
// side, so the near side's one-sided derivative is still a valid in-surface
// tangent.
//
// The discontinuity threshold scales with the centre's own linear depth
// rather than being a flat epsilon: perspective means the same real-world
// surface slope produces a larger absolute view-space depth delta between
// neighbouring pixels the further it is from the camera (screen-space
// pixels subtend more world space at a distance), so a fixed-distance
// threshold would misflag ordinary slopes as edges far away while missing
// real edges up close. That scaling was measured, not assumed: rendering the
// same cutout fixture with the whole scene pushed a hundredfold further from
// the camera leaves the guard's accept/reject decision on every single pixel
// unchanged, because `threshold / pixel-footprint` works out to
// `0.01 / texel` with the depth cancelling out.
//
// ---------------------------------------------------------------------------
// WHAT THE FIRST CUT OF THIS GUARD GOT WRONG
// ---------------------------------------------------------------------------
// The first version tested only the immediate +-1 neighbours, and abandoned
// the whole reconstruction — both axes — the moment *either* axis lost both
// of its two candidates, returning `normalize(-centerPos)`. Measured on the
// per-pixel cutout comb in `crates/testkit/tests/pack_exec.rs`, that fired on
// 41% of leaf pixels, and it was responsible for *all* of the residual
// speckle: the pixels that did reconstruct came out at a leaf-luma standard
// deviation of exactly 0.000, while the fallback pixels came out at 7.835.
// The guard was not failing to detect edges. It was bailing out far too
// often, and then shading the pixels it bailed on with a different function
// from the one it shaded their neighbours with — so the *boundary* between
// the two populations stippled even though each population was internally
// clean. Three things follow, and this function does all three.
//
// 1. SEARCH WIDER BEFORE GIVING UP. A leaf pixel whose two immediate
//    neighbours along one axis are both off-surface very often has an
//    on-surface neighbour two or three texels out along that same axis —
//    fine foliage breaks up the mask at pixel scale, it does not remove the
//    surface. Each candidate is still depth-tested against the centre, so
//    widening the search never *weakens* the guard: it only stops it
//    surrendering while usable information is still sitting one texel
//    further out. A tangent measured over a longer baseline points the same
//    way on a plane, and `normalize(cross(...))` is scale-free, so mixing a
//    one-texel tangent on one axis with a three-texel tangent on the other
//    is well defined.
//
// 2. FAIL PER AXIS, NOT WHOLESALE. Losing the horizontal axis does not
//    destroy the vertical one. A one-pixel-wide vertical sliver of leaf —
//    which widening cannot rescue, because the surface genuinely is one
//    pixel wide — still has perfectly good neighbours above and below. One
//    tangent constrains the normal to a one-parameter family (everything
//    perpendicular to it); picking the member of that family closest to the
//    view axis uses the information that survived instead of discarding it.
//
// 3. WHEN IT REALLY IS HOPELESS, FAIL TO A CONSTANT. `normalize(-centerPos)`
//    is the view *ray*, which is the surface normal of a sphere centred on
//    the eye — no real surface. Under this pack's unit-focal proxy it swings
//    through 90 degrees corner to corner, so it painted a shading gradient
//    across the frame that had nothing to do with geometry: that gradient,
//    not the edges, is where the fallback population's 7.835 came from. The
//    view *axis* says the same thing the ray was trying to say — "assume
//    this faces the camera" — without the spurious gradient, and being
//    constant it cannot stipple against itself.
static const float NORMAL_EDGE_THRESHOLD = 0.02;

// How far out to look for an on-surface neighbour before giving up on an
// axis. Three is where the returns stop on the cutout fixture (it takes the
// fallback population from 41% to well under 1%); it is not a tuned
// magic number so much as "a couple of texels", and every tap it adds is
// still depth-tested, so a larger value would be safe but wasteful.
static const int NORMAL_SEARCH_STEPS = 3;

// The neutral "this faces the camera" normal, in view space (-Z forward).
static const float3 VIEW_AXIS_NORMAL = float3(0.0, 0.0, -1.0);

// Search outward along `axis` for the nearest neighbour that is still on the
// centre's surface, and return the one-sided tangent to it. Both candidates
// are oriented the same way (+axis) at every step so the cross product's
// sign never depends on which side happened to win.
bool find_surface_tangent(
    Sampler2D depthTex,
    float2 uv,
    float2 axis,
    float3 centerPos,
    float centerZ,
    float threshold,
    out float3 tangent)
{
    for (int step = 1; step <= NORMAL_SEARCH_STEPS; ++step)
    {
        float2 offset = axis * float(step);

        float negRaw = depthTex.Sample(uv - offset).r;
        float posRaw = depthTex.Sample(uv + offset).r;
        float negDelta = abs(linearize_depth(negRaw) - centerZ);
        float posDelta = abs(linearize_depth(posRaw) - centerZ);

        bool useNeg = negDelta <= posDelta;
        float best = useNeg ? negDelta : posDelta;
        if (best < threshold)
        {
            tangent = useNeg
                ? (centerPos - view_position(uv - offset, negRaw))
                : (view_position(uv + offset, posRaw) - centerPos);
            return true;
        }
    }

    tangent = float3(0.0, 0.0, 0.0);
    return false;
}

float3 reconstruct_normal(Sampler2D depthTex, float2 uv, float2 texel)
{
    float centerRaw = depthTex.Sample(uv).r;
    float centerZ = linearize_depth(centerRaw);
    float3 centerPos = view_position(uv, centerRaw);
    float threshold = centerZ * NORMAL_EDGE_THRESHOLD;

    float3 dx;
    float3 dy;
    bool dxValid = find_surface_tangent(
        depthTex, uv, float2(texel.x, 0.0), centerPos, centerZ, threshold, dx);
    bool dyValid = find_surface_tangent(
        depthTex, uv, float2(0.0, texel.y), centerPos, centerZ, threshold, dy);

    if (dxValid && dyValid)
    {
        float3 normal = cross(dy, dx);
        float length2 = dot(normal, normal);
        // `!(x > eps)` is true for NaN as well as for a degenerate
        // zero-length cross product, so one test covers both. Without it a
        // pair of collinear tangents would reach `normalize(0,0,0)`, and an
        // f16 attachment carries the resulting NaN to the screen as black.
        if (!(length2 > 1e-24))
            return VIEW_AXIS_NORMAL;
        return normal * rsqrt(length2);
    }

    if (dxValid || dyValid)
    {
        // One axis survived. The normal is then only constrained to be
        // perpendicular to that tangent; of that family, take the member
        // closest to the view axis — the same neutral assumption the total
        // fallback makes, but with the one direction we do know removed from
        // it rather than thrown away.
        float3 tangent = dxValid ? dx : dy;
        float tangent2 = dot(tangent, tangent);
        if (tangent2 > 1e-24)
        {
            float3 normal =
                VIEW_AXIS_NORMAL - tangent * (dot(VIEW_AXIS_NORMAL, tangent) / tangent2);
            float length2 = dot(normal, normal);
            if (length2 > 1e-24)
                return normal * rsqrt(length2);
        }
    }

    // Both axes crossed a discontinuity at every step out: there is no
    // reconstructable tangent basis here at all. Under-light the pixel
    // against a constant rather than invent a direction for it.
    return VIEW_AXIS_NORMAL;
}
