#ifndef FERRIDIAN_PBR_GLSL
#define FERRIDIAN_PBR_GLSL

#include <ferridian:uniforms.glsl>
#include <ferridian:settings.glsl>
#include <ferridian:material.glsl>
#include <ferridian:lighting.glsl>
#include <ferridian:sky.glsl>

#ifdef FERRIDIAN
// Surface response beyond diffuse: sun and moon specular highlights and a
// (rough) reflection of the sky, driven by a small material description.
// Where the description comes from is the caller's business: the shim's
// labPBR atlases when the resource pack has them, else a per-material guess
// (`ferridian_surface_from_material`), which is BSL's "integrated" look for
// vanilla blocks: metal and ice shine, stone does not, rain wets everything.

struct FerridianSurface {
    float smoothness; // perceptual, 0 rough .. 1 mirror
    float metalness;  // 0 dielectric, 1 metal (reflects in its own colour)
    float f0;         // dielectric reflectance at normal incidence
    float emission;   // 0..1, as a share of albedo
    float porosity;   // how much a surface darkens and how little it shines when wet
};

FerridianSurface ferridian_surface_from_material(int material) {
    FerridianSurface s = FerridianSurface(0.0, 0.0, 0.04, 0.0, 0.5);
#if SPECULAR_VANILLA != 0
    if (material == MAT_METAL) { s.smoothness = 0.6; s.metalness = 0.6; s.porosity = 0.0; }
    else if (material == MAT_ICE) { s.smoothness = 0.90; s.f0 = 0.02; s.porosity = 0.0; }
    else if (material == MAT_GLASS) { s.smoothness = 0.95; s.f0 = 0.04; s.porosity = 0.0; }
    else if (material == MAT_POLISHED) { s.smoothness = 0.55; s.porosity = 0.1; }
    else if (material == MAT_SNOW) { s.smoothness = 0.35; s.f0 = 0.02; s.porosity = 0.0; }
    else if (material == MAT_LEAVES || material == MAT_PLANT || material == MAT_TALL_LOWER
        || material == MAT_TALL_UPPER || material == MAT_VINE || material == MAT_LILY) {
        s.smoothness = 0.30; s.porosity = 0.0;
    }
#endif
    return s;
}

#ifdef FERRIDIAN_PBR
// labPBR 1.3 resource packs. The shim lays a pack's `_n` and `_s` textures
// out like the block atlas (FerridianNormals, FerridianSpecular), so they
// share terrain's UV. A sprite without `_n` reads a flat normal; one without
// `_s` reads all zero, which no real labPBR texel is (the shim stores those
// as alpha 255), so those keep the per-material guess above.

bool ferridian_has_specular_map(vec4 specularTex) {
    return dot(specularTex, vec4(1.0)) > 0.5 / 255.0;
}

// The `_s` texel as a surface:
//   r  perceptual smoothness
//   g  0..229 linear F0; 230..255 metal (predefined metals, 230..237, are
//      treated as "albedo is F0", as for 255)
//   b  0..64 porosity, 65..255 subsurface scattering
//   a  0..254 emission, 255 none
// `subsurface` comes back separately: the struct has no field for it.
FerridianSurface ferridian_surface_from_labpbr(vec4 s, out float subsurface) {
    FerridianSurface surface = FerridianSurface(s.r, 0.0, s.g, 0.0, 0.0);
    if (s.g * 255.0 > 229.5) {
        surface.metalness = 1.0;
        surface.f0 = 1.0;
    }
    float b = s.b * 255.0;
    surface.porosity = b < 64.5 ? b / 64.0 : 0.0;
    subsurface = b > 64.5 ? (b - 65.0) / 190.0 : 0.0;
    float a = s.a * 255.0;
    surface.emission = a < 254.5 ? a / 254.0 : 0.0;
    return surface;
}

// Tangent frame of a face from screen-space derivatives (Schüler's
// cotangent frame): T along +u, B along +v of the atlas, N the face.
// Exact for blocks, whose UVs are affine across a face; it needs no vertex
// tangent, which terrain does not have.
mat3 ferridian_tbn(vec3 N, vec3 pos, vec2 uv) {
    vec3 dp1 = dFdx(pos);
    vec3 dp2 = dFdy(pos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float scale = max(dot(T, T), dot(B, B));
    if (scale < 1e-30) {
        return mat3(vec3(0.0), vec3(0.0), N);
    }
    scale = inversesqrt(scale);
    return mat3(T * scale, B * scale, N);
}

// The `_n` texel's normal in world space. labPBR stores x and y only, in
// DirectX order (green toward +v, i.e. down the texture, which is B here);
// z is rebuilt. PBR_NORMAL_STRENGTH scales the slope, 0 is flat. A bumped
// normal that would face away from the viewer is pulled back to the edge.
vec3 ferridian_labpbr_normal(vec4 normalTex, mat3 tbn, vec3 V) {
    vec2 xy = (normalTex.xy * 2.0 - 1.0) * PBR_NORMAL_STRENGTH;
    float len2 = dot(xy, xy);
    if (len2 > 1.0) {
        xy *= inversesqrt(len2);
        len2 = 1.0;
    }
    vec3 N = normalize(tbn * vec3(xy, sqrt(1.0 - len2)));
    float facing = dot(N, V);
    if (facing < 0.02) {
        N = normalize(N + V * (0.02 - facing));
    }
    return N;
}

// Parallax occlusion mapping from the `_n` height (alpha: 255 at the top,
// 0 a quarter of the texture deep), marched through the sprite.
//
// The march has to wrap inside the sprite, and nothing tells a fragment
// where its sprite is in the atlas (Iris has a mid-texcoord attribute for
// that; the game's vertex format has no room). Block models almost always
// take their UVs from the element's own position in the block, so the face
// maps one block onto one sprite: the UV's gradient across the face gives
// the sprite's size, and the fragment's position within its block gives
// where in the sprite it is, hence the sprite's corner. A face whose UV
// does not follow one world axis (crossed plants, rotated models) is left
// alone.
//   uv: the interpolated atlas UV; pos: camera-relative world position;
//   N, V: face normal and direction to the camera. Returns the displaced UV.
// Call it from uniform control flow: it takes derivatives before anything
// can return early.
vec2 ferridian_parallax(vec2 uv, vec3 pos, vec3 N, vec3 V) {
    vec3 dp1 = dFdx(pos);
    vec3 dp2 = dFdy(pos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    float dist = length(pos);
    if (dist > PBR_POM_DISTANCE) {
        return uv;
    }
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    float det = dot(dp1, dp2perp);
    if (abs(det) < 1e-12) {
        return uv;
    }
    // World-space gradients of u and v (atlas units per block).
    vec3 gradU = (dp2perp * duv1.x + dp1perp * duv2.x) / det;
    vec3 gradV = (dp2perp * duv1.y + dp1perp * duv2.y) / det;
    vec3 au = abs(gradU);
    vec3 av = abs(gradV);
    float lu = max(au.x, max(au.y, au.z));
    float lv = max(av.x, max(av.y, av.z));
    if (lu < 0.98 * length(gradU) || lv < 0.98 * length(gradV)) {
        return uv;
    }
    int axisU = au.x == lu ? 0 : (au.y == lu ? 1 : 2);
    int axisV = av.x == lv ? 0 : (av.y == lv ? 1 : 2);
    vec2 atlas = vec2(TextureSize);
    // Whole texels: the sprite's size and corner sit on the atlas grid.
    vec2 size = round(vec2(lu, lv) * atlas) / atlas;
    vec3 world = pos + CameraPositionWrapped.xyz;
    vec2 local = fract(vec2(world[axisU], world[axisV]));
    local = vec2(gradU[axisU] < 0.0 ? 1.0 - local.x : local.x, gradV[axisV] < 0.0 ? 1.0 - local.y : local.y);
    vec2 origin = round((uv - local * size) * atlas) / atlas;
    // Where in the sprite the UV really is (the corner rounding above can
    // put an edge texel a hair outside [0, 1)).
    vec2 tile = (uv - origin) / size;

    // The view ray in the sprite's own coordinates: +x along u, +y along v.
    vec3 Tn = gradU / max(length(gradU), 1e-8);
    vec3 Bn = gradV / max(length(gradV), 1e-8);
    vec3 rayT = vec3(dot(-V, Tn), dot(-V, Bn), dot(-V, N));
    if (rayT.z > -0.05) {
        return uv;
    }
    float fade = 1.0 - smoothstep(PBR_POM_DISTANCE * 0.7, PBR_POM_DISTANCE, dist);
    // Full depth: a quarter of the sprite, in sprite units (= blocks).
    vec2 march = rayT.xy / -rayT.z * (0.25 * PBR_POM_DEPTH * fade) / float(PBR_POM_STEPS);
    float layerStep = 1.0 / float(PBR_POM_STEPS);
    float layer = 1.0;
    vec2 t = tile;
    float height = textureGrad(FerridianNormals, origin + size * fract(t), duv1, duv2).a;
    for (int i = 0; i < PBR_POM_STEPS && layer > height; i++) {
        t += march;
        layer -= layerStep;
        height = textureGrad(FerridianNormals, origin + size * fract(t), duv1, duv2).a;
    }
    return origin + size * fract(t);
}
#endif

// Specular highlight of the sun or moon: the GGX distribution (Walter et
// al., 2007) with roughness floored at the light's angular size, so a
// mirror still shows a disc, not a point; the height-correlated Smith
// visibility term (Heitz, 2014); Schlick's Fresnel.
vec3 ferridian_ggx(vec3 N, vec3 V, vec3 L, float smoothness, vec3 f0) {
    float roughness = max(1.0 - smoothness, 0.08);
    float alpha = roughness * roughness;
    float a2 = alpha * alpha;
    vec3 H = normalize(L + V);
    float NoL = clamp(dot(N, L), 0.0, 1.0);
    float NoV = clamp(dot(N, V), 0.001, 1.0);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    float HoL = clamp(dot(H, L), 0.0, 1.0);
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d);
    float Vis = 0.5 / max(NoL * sqrt(NoV * NoV * (1.0 - a2) + a2) + NoV * sqrt(NoL * NoL * (1.0 - a2) + a2), 1e-5);
    float m = 1.0 - HoL;
    float m2 = m * m;
    vec3 F = f0 + (1.0 - f0) * (m2 * m2 * m);
    float spec = D * Vis;
    // Keep a near-mirror's highlight bright but finite (it is tonemapped,
    // and bloom spreads it), and let rough surfaces keep only a sheen.
    spec = spec / (1.0 + spec * 0.0078);
    return F * spec * NoL * (1.0 - alpha * alpha);
}

// The sky as seen in a reflection with the given roughness: rougher
// surfaces see a blurrier, more overhead sky, approximated by bending the
// reflected ray toward the normal (there is no prefiltered sky to look up).
// A ray that leaves the surface downward sees the ground, not the sky: it
// gets a dim share of the horizon instead, or the undersides of leaves and
// overhangs would glow sky blue at grazing angles.
vec3 ferridian_rough_sky(vec3 R, vec3 N, float smoothness) {
    float rough = 1.0 - smoothness;
    vec3 dir = normalize(mix(R, N, rough * rough * 0.85));
    float above = smoothstep(-0.25, 0.1, dir.y);
    dir.y = abs(dir.y) * 0.9 + 0.1 * max(dir.y, 0.0);
    return ferridian_sky(dir) * mix(0.1, 1.0, above);
}

// Adds specular and reflection to `diffuseLit` (linear, already lit), and
// darkens the diffuse share by what the surface reflects instead.
//   albedo:   linear surface colour (metals reflect in it)
//   lightmap: block, sky in [0, 1] (no sky to reflect without sky access)
//   shadowedLight: direct light reaching the surface, already shadowed
vec3 ferridian_apply_specular(vec3 diffuseLit, vec3 albedo, FerridianSurface s, vec3 N, vec3 V,
                              vec2 lightmap, vec3 shadowedLight) {
#if SPECULAR == 0
    return diffuseLit;
#endif
    if (s.smoothness < 0.01) {
        return diffuseLit;
    }
    vec3 f0 = mix(vec3(s.f0), albedo, s.metalness);
    float NoV = clamp(dot(N, V), 0.0, 1.0);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - NoV, 5.0);
    float gloss = s.smoothness * s.smoothness;
    // Metals have no diffuse to speak of; dielectrics lose what they reflect.
    vec3 diffuse = diffuseLit * (1.0 - s.metalness * s.smoothness) * (1.0 - fresnel * gloss * (1.0 - s.metalness));

    vec3 color = diffuse;
#if SPECULAR_REFLECTION != 0
    vec3 R = reflect(-V, N);
    float skyAccess = smoothstep(0.3, 0.95, lightmap.y);
    vec3 env = ferridian_rough_sky(R, N, s.smoothness) * skyAccess
        + ferridian_block_light(lightmap.x) * 0.15 + vec3(0.004) * MIN_LIGHT;
    color += env * fresnel * gloss * SPECULAR_REFLECTION_STRENGTH;
#endif
    // Rain and cloud cover hide the sun's highlight.
    float rain = SkyColorRain.a;
    color += ferridian_ggx(N, V, ShadowLightDirection.xyz, s.smoothness, f0) * shadowedLight
        * (1.0 - rain) * (1.0 - rain) * SPECULAR_STRENGTH;
    return color;
}
#endif
#endif
