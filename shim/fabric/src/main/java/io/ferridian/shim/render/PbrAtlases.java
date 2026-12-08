package io.ferridian.shim.render;

import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.pipeline.BindGroupLayout;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import net.minecraft.client.renderer.texture.SpriteLoader;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.server.packs.resources.ResourceManager;
import org.joml.Vector4f;
import org.lwjgl.system.MemoryUtil;

/**
 * labPBR companions for the block atlas: a resource pack's {@code _n}
 * (normal) and {@code _s} (specular) textures, laid out exactly like the
 * game's own block atlas so terrain samples all three with the same UV.
 *
 * <p>The game stitches the block atlas off the render thread
 * ({@code SpriteLoader.loadAndStitch}) and uploads it on the render thread
 * ({@code TextureAtlas.upload}). The shim follows the same split: once the
 * stitch is known, {@link #prepare} reads every sprite's companions on the
 * reload's worker thread, scales each to its sprite's size, pads it as the
 * stitcher pads the sprite (edge texels repeated) and builds its mip chain;
 * {@link #upload} then clears two atlas-sized textures to the "no map"
 * values and writes only the sprites that have one.
 *
 * <p>What a sprite without a companion reads:
 * <ul>
 *   <li>{@code FerridianNormals}: a flat normal, no occlusion, full height
 *       ({@code 128, 128, 255, 255}).
 *   <li>{@code FerridianSpecular}: all zero. A real labPBR texel never is:
 *       the shim stores a pack's all-zero texel as alpha 255 instead (labPBR
 *       reads alpha 0 and 255 alike, as no emission), so a pack shader can
 *       tell "no specular map here" from any real material and fall back to
 *       its own guess.
 * </ul>
 *
 * <p>Animated sprites get their companion's first frame. Pipelines that draw
 * terrain get the {@link #LAYOUT} and the {@link #DEFINE};
 * {@code FERRIDIAN_PBR=0} turns all of it off (no layout, no define, no
 * loading).
 */
public final class PbrAtlases {
    /** Read once: pipelines are built at class init, before any reload could change it. */
    public static final boolean ENABLED = !"0".equals(System.getenv("FERRIDIAN_PBR"));

    public static final String DEFINE = "FERRIDIAN_PBR";

    public static final BindGroupLayout LAYOUT = BindGroupLayout.builder()
            .withUniform("FerridianNormals", UniformType.COMBINED_IMAGE_SAMPLER)
            .withUniform("FerridianSpecular", UniformType.COMBINED_IMAGE_SAMPLER)
            .build();

    /** Vertex shaders whose pipelines draw with the block atlas and get the companions. */
    public static final java.util.Set<String> TERRAIN_SHADERS =
            java.util.Set.of("minecraft:core/terrain", "sodium:blocks/block_layer_opaque");

    /** labPBR's flat normal: x, y at the middle, no occlusion, no depth. */
    private static final int FLAT_NORMAL = 0xFFFF8080; // ABGR: a=255 b=255 g=128 r=128

    public static final PbrAtlases INSTANCE = new PbrAtlases();

    private GpuTexture normals;
    private GpuTextureView normalsView;
    private GpuTexture specular;
    private GpuTextureView specularView;
    private GpuTexture defaultNormal;
    private GpuTextureView defaultNormalView;
    private GpuTexture defaultSpecular;
    private GpuTextureView defaultSpecularView;
    private GpuSampler sampler;
    private volatile Prepared pending;

    private PbrAtlases() {}

    /** One sprite's companion, padded and mipped: {@code levels[l]} is RGBA8 at {@code size >> l}. */
    private record SpriteMaps(int x, int y, int width, int height, byte[][] levels) {}

    /** What the worker thread hands the render thread for one stitch. */
    private record Prepared(
            SpriteLoader.Preparations stitch, List<SpriteMaps> normals, List<SpriteMaps> specular) {}

    /**
     * Worker thread, after the block atlas is stitched: read every sprite's
     * {@code _n} and {@code _s}. Nothing to do (and nothing kept) while no
     * shader pack is mounted.
     */
    public void prepare(ResourceManager resources, SpriteLoader.Preparations stitch) {
        pending = null;
        if (!ENABLED || PackResources.locate().isEmpty()) {
            return;
        }
        long start = System.nanoTime();
        List<SpriteMaps> normalMaps = new ArrayList<>();
        List<SpriteMaps> specularMaps = new ArrayList<>();
        int levels = stitch.mipLevel() + 1;
        for (Map.Entry<Identifier, TextureAtlasSprite> entry : stitch.regions().entrySet()) {
            Identifier name = entry.getKey();
            TextureAtlasSprite sprite = entry.getValue();
            SpriteMaps n = load(resources, name, "_n", sprite, stitch, levels, false);
            if (n != null) {
                normalMaps.add(n);
            }
            SpriteMaps s = load(resources, name, "_s", sprite, stitch, levels, true);
            if (s != null) {
                specularMaps.add(s);
            }
        }
        pending = new Prepared(stitch, normalMaps, specularMaps);
        System.out.println("[ferridian] labPBR: " + normalMaps.size() + " normal and " + specularMaps.size()
                + " specular maps for " + stitch.regions().size() + " block sprites ("
                + (System.nanoTime() - start) / 1_000_000 + " ms)");
    }

    private static SpriteMaps load(
            ResourceManager resources,
            Identifier name,
            String suffix,
            TextureAtlasSprite sprite,
            SpriteLoader.Preparations stitch,
            int levels,
            boolean isSpecular) {
        Optional<Resource> resource = resources.getResource(name.withPath(path -> "textures/" + path + suffix + ".png"));
        if (resource.isEmpty()) {
            return null;
        }
        int w = sprite.contents().width();
        int h = sprite.contents().height();
        // The stitcher's padding is not exposed; the UVs give it back.
        int padding = Math.round(sprite.getU0() * stitch.width()) - sprite.getX();
        int pw = w + 2 * padding;
        int ph = h + 2 * padding;
        byte[] padded = new byte[pw * ph * 4];
        try (InputStream in = resource.get().open();
                NativeImage image = NativeImage.read(in)) {
            int[] abgr = image.getPixelsABGR();
            int iw = image.getWidth();
            // An animated companion is a strip of frames as wide as one:
            // take the first, at the same aspect as the sprite.
            int frameHeight = Math.max(1, Math.min(image.getHeight(), Math.round((float) h * iw / w)));
            for (int py = 0; py < ph; py++) {
                int sy = Math.clamp(py - padding, 0, h - 1);
                int iy = Math.min(frameHeight - 1, (int) ((sy + 0.5f) * frameHeight / h));
                for (int px = 0; px < pw; px++) {
                    int sx = Math.clamp(px - padding, 0, w - 1);
                    int ix = Math.min(iw - 1, (int) ((sx + 0.5f) * iw / w));
                    int pixel = abgr[iy * iw + ix];
                    if (isSpecular && pixel == 0) {
                        pixel = 0xFF000000; // reserved: all zero means "no map" (see class doc)
                    }
                    int at = (py * pw + px) * 4;
                    padded[at] = (byte) pixel;
                    padded[at + 1] = (byte) (pixel >>> 8);
                    padded[at + 2] = (byte) (pixel >>> 16);
                    padded[at + 3] = (byte) (pixel >>> 24);
                }
            }
        } catch (IOException | RuntimeException error) {
            System.err.println("[ferridian] labPBR: skipping " + name + suffix + ": " + error);
            return null;
        }
        byte[][] chain = new byte[levels][];
        chain[0] = padded;
        for (int level = 1; level < levels; level++) {
            int sw = pw >> (level - 1);
            int sh = ph >> (level - 1);
            if (sw < 2 || sh < 2) {
                // The stitcher sizes every slot to a multiple of 1 << mipLevel,
                // so this only guards against a malformed stitch.
                return null;
            }
            chain[level] = downsample(chain[level - 1], sw, sh, isSpecular);
        }
        return new SpriteMaps(sprite.getX(), sprite.getY(), pw, ph, chain);
    }

    /**
     * Halves an RGBA8 image. Normals (and the occlusion and height beside
     * them) average. Specular averages smoothness and porosity, but takes F0
     * and emission from one texel: an average of metal id 230 and a
     * dielectric is neither.
     */
    private static byte[] downsample(byte[] src, int sw, int sh, boolean isSpecular) {
        int dw = sw >> 1;
        int dh = sh >> 1;
        byte[] dst = new byte[dw * dh * 4];
        for (int y = 0; y < dh; y++) {
            for (int x = 0; x < dw; x++) {
                int a = ((2 * y) * sw + 2 * x) * 4;
                int b = a + 4;
                int c = a + sw * 4;
                int d = c + 4;
                int out = (y * dw + x) * 4;
                for (int ch = 0; ch < 4; ch++) {
                    if (isSpecular && (ch == 1 || ch == 3)) {
                        dst[out + ch] = src[a + ch];
                    } else {
                        int sum = (src[a + ch] & 0xFF) + (src[b + ch] & 0xFF) + (src[c + ch] & 0xFF)
                                + (src[d + ch] & 0xFF);
                        dst[out + ch] = (byte) ((sum + 2) >> 2);
                    }
                }
                if (isSpecular && dst[out] == 0 && dst[out + 1] == 0 && dst[out + 2] == 0 && dst[out + 3] == 0) {
                    dst[out + 3] = (byte) 0xFF;
                }
            }
        }
        return dst;
    }

    /** Called once the device exists: 1x1 "no map" textures, bound until an atlas is built. */
    public void ensureResources() {
        if (!ENABLED || defaultNormalView != null) {
            return;
        }
        GpuDevice device = RenderSystem.getDevice();
        int usage = GpuTexture.USAGE_COPY_DST | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_RENDER_ATTACHMENT;
        defaultNormal = device.createTexture("Ferridian flat normal", usage, GpuFormat.RGBA8_UNORM, 1, 1, 1, 1);
        defaultNormalView = device.createTextureView(defaultNormal);
        defaultSpecular = device.createTexture("Ferridian no specular", usage, GpuFormat.RGBA8_UNORM, 1, 1, 1, 1);
        defaultSpecularView = device.createTextureView(defaultSpecular);
        CommandEncoder encoder = device.createCommandEncoder();
        encoder.clearColorTexture(defaultNormal, flatNormal());
        encoder.clearColorTexture(defaultSpecular, new Vector4f(0.0f));
        sampler = RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST, true);
    }

    private static Vector4f flatNormal() {
        return new Vector4f(128.0f / 255.0f, 128.0f / 255.0f, 1.0f, 1.0f);
    }

    /**
     * Render thread, right after the block atlas uploaded the same stitch:
     * build the companion atlases, or drop them if this stitch has none.
     */
    public void upload(SpriteLoader.Preparations stitch) {
        Prepared prepared = pending;
        pending = null;
        release();
        if (!ENABLED || prepared == null || prepared.stitch() != stitch
                || (prepared.normals().isEmpty() && prepared.specular().isEmpty())) {
            return;
        }
        ensureResources();
        GpuDevice device = RenderSystem.getDevice();
        int usage = GpuTexture.USAGE_COPY_DST | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_RENDER_ATTACHMENT;
        int levels = stitch.mipLevel() + 1;
        normals = device.createTexture(
                "Ferridian labPBR normals", usage, GpuFormat.RGBA8_UNORM, stitch.width(), stitch.height(), 1, levels);
        normalsView = device.createTextureView(normals);
        specular = device.createTexture(
                "Ferridian labPBR specular", usage, GpuFormat.RGBA8_UNORM, stitch.width(), stitch.height(), 1, levels);
        specularView = device.createTextureView(specular);
        CommandEncoder encoder = device.createCommandEncoder();
        encoder.clearColorTexture(normals, flatNormal());
        encoder.clearColorTexture(specular, new Vector4f(0.0f));
        write(encoder, normals, prepared.normals());
        write(encoder, specular, prepared.specular());
        System.out.println("[ferridian] labPBR atlases: " + stitch.width() + "x" + stitch.height() + ", " + levels
                + " mip levels");
    }

    private static void write(CommandEncoder encoder, GpuTexture target, List<SpriteMaps> maps) {
        for (SpriteMaps map : maps) {
            for (int level = 0; level < map.levels().length; level++) {
                byte[] data = map.levels()[level];
                ByteBuffer buffer = MemoryUtil.memAlloc(data.length);
                try {
                    buffer.put(data).flip();
                    encoder.writeToTexture(
                            target, buffer, level, 0, map.x() >> level, map.y() >> level,
                            map.width() >> level, map.height() >> level);
                } finally {
                    MemoryUtil.memFree(buffer);
                }
            }
        }
    }

    private void release() {
        // Closing defers the actual destroy until the GPU is done with it.
        if (normalsView != null) {
            normalsView.close();
            normals.close();
            specularView.close();
            specular.close();
        }
        normals = null;
        normalsView = null;
        specular = null;
        specularView = null;
    }

    /** Whether a resource pack supplied any companion for the current block atlas. */
    public boolean loaded() {
        return normalsView != null;
    }

    /** Bound on every render pass; only the terrain pipelines declare these names. */
    public void bindTo(RenderPass pass) {
        if (defaultNormalView == null) {
            return;
        }
        pass.setUniform("FerridianNormals", normalsView != null ? normalsView : defaultNormalView, sampler);
        pass.setUniform("FerridianSpecular", specularView != null ? specularView : defaultSpecularView, sampler);
    }
}
