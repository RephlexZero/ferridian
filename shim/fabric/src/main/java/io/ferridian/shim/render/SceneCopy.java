package io.ferridian.shim.render;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.pipeline.BindGroupLayout;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import java.util.Set;
import java.util.function.Consumer;
import net.minecraft.client.Minecraft;
import org.joml.Vector4f;

/**
 * The opaque scene, as translucent terrain sees it: a copy of the main
 * target's colour and depth taken after the sky, opaque and cutout terrain
 * and solid entities are drawn, and before any translucent terrain. Water
 * reads it back as {@code FerridianSceneColor} / {@code FerridianSceneDepth}
 * to ray-march reflections and to refract the bed beneath it; the pipeline
 * gets the {@code FERRIDIAN_SCENE} define only when those samplers are part
 * of its layout.
 *
 * <p>Two GPU texture copies a frame (RGBA8 colour, D32 depth, same formats as
 * the main target, so a straight {@code vkCmdCopyImage}). Where it happens
 * depends on the game's transparency mode:
 *
 * <ul>
 *   <li>Classic: the game draws solid and translucent geometry in one "Main"
 *       render pass, and nothing can be copied inside a pass. The shim lets
 *       that pass end after the solid half, copies, then reopens "Main" on
 *       the same target (load, not clear) for the translucent half: see
 *       {@code LevelRendererMixin}.
 *   <li>Improved transparency (OIT): the solid pass already ends before the
 *       OIT stages start, so the copy goes at the head of
 *       {@code executeOit}.
 * </ul>
 *
 * <p>{@code FERRIDIAN_WATER_SSR=0} turns all of it off: no layout, no define,
 * no copy, and the "Main" pass is left whole.
 */
public final class SceneCopy {
    /** Read once: pipelines are built at class init, before any reload could change it. */
    public static final boolean ENABLED = !"0".equals(System.getenv("FERRIDIAN_WATER_SSR"));

    public static final String DEFINE = "FERRIDIAN_SCENE";

    public static final BindGroupLayout LAYOUT = BindGroupLayout.builder()
            .withUniform("FerridianSceneColor", UniformType.COMBINED_IMAGE_SAMPLER)
            .withUniform("FerridianSceneDepth", UniformType.COMBINED_IMAGE_SAMPLER)
            .build();

    /**
     * Every pipeline that draws the translucent terrain layer: classic and
     * multi-draw, and all three OIT stages of each (the alpha-only stages
     * need the define so water's coverage agrees with what the accumulate
     * stage composites).
     */
    public static final Set<String> PIPELINES = Set.of(
            "minecraft:pipeline/translucent_terrain",
            "minecraft:pipeline/translucent_terrain_multidraw",
            "minecraft:pipeline/oit_depth_bounds_terrain",
            "minecraft:pipeline/oit_depth_bounds_terrain_multidraw",
            "minecraft:pipeline/oit_transmittance_terrain",
            "minecraft:pipeline/oit_transmittance_terrain_multidraw",
            "minecraft:pipeline/oit_accumulate_terrain",
            "minecraft:pipeline/oit_accumulate_terrain_multidraw");

    public static final SceneCopy INSTANCE = new SceneCopy();

    private GpuTexture color;
    private GpuTextureView colorView;
    private GpuTexture depth;
    private GpuTextureView depthView;
    private GpuSampler linear;
    private GpuSampler nearest;
    private int width;
    private int height;
    private boolean logged;
    /** The translucent half of a classic "Main" pass, held back until the copy is done. */
    private Consumer<RenderPass> deferredTranslucent;

    private SceneCopy() {}

    /** Whether this frame copies at all: on, and the pack actually draws terrain itself. */
    public boolean active() {
        return ENABLED && PackResources.overrides("terrain");
    }

    /** Called once the device exists and outside any render pass. */
    public void ensureResources() {
        if (!ENABLED || colorView != null) {
            return;
        }
        RenderTarget main = Minecraft.getInstance().gameRenderer.mainRenderTarget();
        linear = RenderSystem.getSamplerCache().getClampToEdge(FilterMode.LINEAR);
        nearest = RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST);
        allocate(Math.max(main.width, 1), Math.max(main.height, 1));
    }

    private void allocate(int w, int h) {
        release();
        GpuDevice device = RenderSystem.getDevice();
        // Render-attachment only so the one-off clear below is allowed.
        int usage = GpuTexture.USAGE_COPY_DST | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_RENDER_ATTACHMENT;
        color = device.createTexture("Ferridian scene colour", usage, GpuFormat.RGBA8_UNORM, w, h, 1, 1);
        colorView = device.createTextureView(color);
        depth = device.createTexture("Ferridian scene depth", usage, GpuFormat.D32_FLOAT, w, h, 1, 1);
        depthView = device.createTextureView(depth);
        CommandEncoder encoder = device.createCommandEncoder();
        // Defined contents before the first copy: no sky, nothing hit.
        encoder.clearColorTexture(color, new Vector4f(0.0f, 0.0f, 0.0f, 1.0f));
        encoder.clearDepthTexture(depth, 0.0);
        width = w;
        height = h;
    }

    private void release() {
        // Closing defers the actual destroy until the GPU is done with it.
        if (colorView != null) {
            colorView.close();
            color.close();
            depthView.close();
            depth.close();
        }
        colorView = null;
        depthView = null;
        color = null;
        depth = null;
    }

    /** Bound on every render pass; only the translucent terrain pipelines declare these names. */
    public void bindTo(RenderPass pass) {
        if (colorView == null) {
            return;
        }
        pass.setUniform("FerridianSceneColor", colorView, linear);
        pass.setUniform("FerridianSceneDepth", depthView, nearest);
    }

    /** Copies the main target's colour and depth. Must run between render passes. */
    public void copy(RenderTarget main) {
        GpuTexture srcColor = main.getColorTexture();
        GpuTexture srcDepth = main.getDepthTexture();
        if (colorView == null || srcColor == null || srcDepth == null) {
            return;
        }
        int w = srcColor.getWidth(0);
        int h = srcColor.getHeight(0);
        if (w != width || h != height) {
            allocate(w, h);
        }
        CommandEncoder encoder = RenderSystem.getDevice().createCommandEncoder();
        encoder.copyTextureToTexture(srcColor, color, 0, 0, 0, 0, 0, w, h);
        encoder.copyTextureToTexture(srcDepth, depth, 0, 0, 0, 0, 0, w, h);
        if (!logged) {
            logged = true;
            System.out.println("[ferridian] water SSR: scene colour + depth copied before translucent terrain ("
                    + w + "x" + h + ")");
        }
    }

    /** Classic transparency: hold the translucent half of "Main" until the solid half's pass has ended. */
    public void deferTranslucent(Consumer<RenderPass> translucent) {
        deferredTranslucent = translucent;
    }

    /**
     * Classic transparency, right after the game's "Main" pass closed: copy
     * the solid scene, then draw the held-back translucent half in a second
     * pass on the same target. Labelled "Main" too, so the Vulkan layer's
     * pass classification sees the same terrain anchor it always has.
     */
    public void runDeferredTranslucent(RenderTarget main) {
        Consumer<RenderPass> translucent = deferredTranslucent;
        deferredTranslucent = null;
        if (translucent == null) {
            return;
        }
        copy(main);
        RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> "Main")
                .withColorAttachment(main.getColorTextureView())
                .withDepthAttachment(main.getDepthTextureView())
                .build();
        try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor)) {
            RenderSystem.bindDefaultUniforms(pass);
            translucent.accept(pass);
        }
    }
}
