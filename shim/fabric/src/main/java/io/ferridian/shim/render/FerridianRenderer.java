package io.ferridian.shim.render;

import com.mojang.blaze3d.buffers.Std140Builder;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.pipeline.BindGroupLayout;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.CompareOp;
import com.mojang.renderpearl.api.pipeline.CompiledRenderPipeline;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.PrimitiveTopology;
import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import io.ferridian.shim.contract.FerridianContract;
import io.ferridian.shim.contract.GamePassKind;
import io.ferridian.shim.mixin.ChunkSectionsToRenderAccessor;
import io.ferridian.shim.mixin.LevelRendererAccessor;
import io.ferridian.shim.mixin.ViewAreaAccessor;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import java.nio.ByteBuffer;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.Set;
import net.minecraft.client.Minecraft;
import net.minecraft.client.RotatingSectionStorage;
import net.minecraft.client.renderer.BindGroupLayouts;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.ViewArea;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.client.renderer.chunk.ChunkSectionLayerGroup;
import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import net.minecraft.client.renderer.chunk.SectionMesh;
import net.minecraft.client.renderer.chunk.SectionRenderDispatcher;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import net.minecraft.client.renderer.oit.OitStage;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.client.renderer.state.level.SkyRenderState;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.core.SectionPos;
import net.minecraft.resources.Identifier;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.joml.Vector3fc;
import org.joml.Vector4f;
import org.lwjgl.system.MemoryStack;

/**
 * The geometry half of the engine: everything Ferridian does inside the
 * game's own frame, before the Vulkan layer's post chain ever sees it.
 *
 * <p>Three jobs, all on the render thread, all once per level frame:
 *
 * <ol>
 *   <li>Work out the frame's camera, sun and shadow matrices exactly as the
 *       game will use them (the old publisher thread polled at 20&nbsp;Hz
 *       from off the render thread, which is fine for a sun and useless for
 *       anything that reprojects).
 *   <li>Write them into the {@code FerridianUniforms} block, which every
 *       pipeline this class extends can read, and publish them to the layer.
 *   <li>Render a sun shadow map by re-drawing the game's own chunk sections
 *       from the light's point of view, with the shadow pack shader.
 * </ol>
 *
 * <p>Pack shaders opt in with {@code #ifdef FERRIDIAN}: the define is only
 * present on pipelines that actually carry the uniform block and the shadow
 * sampler, so the same GLSL still compiles against an unextended pipeline.
 */
public final class FerridianRenderer {
    private static final String COMPOSITE_ANCHOR = FerridianContract.PASSES.stream()
            .filter(pass -> pass.kind() == GamePassKind.TRANSLUCENT)
            .findFirst()
            .orElseThrow()
            .gameAnchor();

    public static final FerridianRenderer INSTANCE = new FerridianRenderer();

    /** The uniform block and shadow sampler every extended pipeline gets. */
    public static final BindGroupLayout LAYOUT = BindGroupLayout.builder()
            .withUniform("FerridianUniforms", UniformType.UNIFORM_BUFFER)
            .withUniform("ShadowMap", UniformType.COMBINED_IMAGE_SAMPLER)
            .withUniform("ShadowMapTranslucent", UniformType.COMBINED_IMAGE_SAMPLER)
            .withUniform("ShadowColor", UniformType.COMBINED_IMAGE_SAMPLER)
            .withUniform("FerridianClouds", UniformType.COMBINED_IMAGE_SAMPLER)
            .build();

    /**
     * Vertex shaders whose pipelines get {@link #LAYOUT} and the
     * {@code FERRIDIAN} define. World geometry only: GUI shaders never need
     * the sun.
     */
    public static final Set<String> EXTENDED_SHADERS = Set.of(
            "minecraft:core/terrain",
            "minecraft:core/block",
            "minecraft:core/entity",
            "minecraft:core/item",
            "minecraft:core/particle",
            "minecraft:core/clouds",
            "minecraft:core/sky",
            "minecraft:core/stars",
            "minecraft:core/position_tex",
            "minecraft:core/position_tex_color",
            "minecraft:core/rendertype_lightning",
            "minecraft:core/rendertype_beacon_beam",
            "minecraft:core/ferridian_shadow",
            "minecraft:core/ferridian_entity_shadow",
            // Terrain and its shadow casters under Sodium (see SodiumBridge).
            "sodium:blocks/block_layer_opaque",
            "sodium:blocks/ferridian_shadow");

    /**
     * The End's sky box. Its shader, core/position_tex_color, is also the
     * GUI's textured-quad shader, so the pipeline gets {@link #END_SKY_DEFINE}
     * as well: a pack can paint its own End sky there and leave the GUI be.
     */
    public static final String END_SKY_PIPELINE = "minecraft:pipeline/end_sky";

    public static final String END_SKY_DEFINE = "FERRIDIAN_END_SKY";

    /**
     * Rain and snow: {@code minecraft:pipeline/weather} and its OIT set.
     * Their shader, core/particle, is also every particle's, so these
     * pipelines get {@link #WEATHER_DEFINE} as well.
     */
    public static boolean isWeatherPipeline(Identifier location) {
        return "minecraft".equals(location.getNamespace()) && location.getPath().contains("weather");
    }

    public static final String WEATHER_DEFINE = "FERRIDIAN_WEATHER";

    /** Shadow casters: every opaque and cutout chunk layer, from the sun. */
    public static final RenderPipeline SHADOW_PIPELINE = RenderPipeline.builder()
            .withLocation(Identifier.fromNamespaceAndPath("ferridian", "pipeline/shadow"))
            .withBindGroupLayout(BindGroupLayouts.GLOBALS)
            .withBindGroupLayout(BindGroupLayouts.SAMPLER0)
            .withBindGroupLayout(BindGroupLayouts.CHUNK_SECTION)
            .withBindGroupLayout(BindGroupLayouts.TERRAIN_INFO)
            .withVertexBinding(0, DefaultVertexFormat.BLOCK)
            .withPrimitiveTopology(PrimitiveTopology.QUADS)
            .withVertexShader("core/ferridian_shadow")
            .withFragmentShader("core/ferridian_shadow")
            .withDepthStencilState(new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true))
            .withCull(false)
            .build();

    /** The same, for frames that draw terrain with multi-draw-indirect. */
    public static final RenderPipeline SHADOW_PIPELINE_MULTIDRAW = RenderPipeline.builder()
            .withLocation(Identifier.fromNamespaceAndPath("ferridian", "pipeline/shadow_multidraw"))
            .withBindGroupLayout(BindGroupLayouts.GLOBALS)
            .withBindGroupLayout(BindGroupLayouts.SAMPLER0)
            .withBindGroupLayout(BindGroupLayouts.TERRAIN_INFO)
            .withVertexBinding(0, DefaultVertexFormat.BLOCK)
            .withVertexBinding(1, DefaultVertexFormat.CHUNK_DATA_INSTANCED)
            .withPrimitiveTopology(PrimitiveTopology.QUADS)
            .withVertexShader("core/ferridian_shadow")
            .withFragmentShader("core/ferridian_shadow")
            .withShaderDefine("MULTIDRAW_TERRAIN")
            .withDepthStencilState(new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true))
            .withCull(false)
            .build();

    /**
     * Coloured shadow casters: the translucent layer (stained glass, ice),
     * depth into its own map and the colour each lets through into a
     * second target. The shader drops water and, with the pack's
     * SHADOW_COLOR off, everything.
     */
    public static final RenderPipeline SHADOW_TRANSLUCENT_PIPELINE = RenderPipeline.builder()
            .withLocation(Identifier.fromNamespaceAndPath("ferridian", "pipeline/shadow_translucent"))
            .withBindGroupLayout(BindGroupLayouts.GLOBALS)
            .withBindGroupLayout(BindGroupLayouts.SAMPLER0)
            .withBindGroupLayout(BindGroupLayouts.CHUNK_SECTION)
            .withBindGroupLayout(BindGroupLayouts.TERRAIN_INFO)
            .withVertexBinding(0, DefaultVertexFormat.BLOCK)
            .withPrimitiveTopology(PrimitiveTopology.QUADS)
            .withVertexShader("core/ferridian_shadow")
            .withFragmentShader("core/ferridian_shadow")
            .withShaderDefine("TRANSLUCENT_SHADOW")
            .withColorTargetState(ColorTargetState.DEFAULT)
            .withDepthStencilState(new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true))
            .withCull(false)
            .build();

    /** The same, for frames that draw terrain with multi-draw-indirect. */
    public static final RenderPipeline SHADOW_TRANSLUCENT_PIPELINE_MULTIDRAW = RenderPipeline.builder()
            .withLocation(Identifier.fromNamespaceAndPath("ferridian", "pipeline/shadow_translucent_multidraw"))
            .withBindGroupLayout(BindGroupLayouts.GLOBALS)
            .withBindGroupLayout(BindGroupLayouts.SAMPLER0)
            .withBindGroupLayout(BindGroupLayouts.TERRAIN_INFO)
            .withVertexBinding(0, DefaultVertexFormat.BLOCK)
            .withVertexBinding(1, DefaultVertexFormat.CHUNK_DATA_INSTANCED)
            .withPrimitiveTopology(PrimitiveTopology.QUADS)
            .withVertexShader("core/ferridian_shadow")
            .withFragmentShader("core/ferridian_shadow")
            .withShaderDefine("MULTIDRAW_TERRAIN")
            .withShaderDefine("TRANSLUCENT_SHADOW")
            .withColorTargetState(ColorTargetState.DEFAULT)
            .withDepthStencilState(new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true))
            .withCull(false)
            .build();

    /** std140 size of {@code FerridianUniforms}; see {@link #writeUniforms}. */
    private static final int UBO_SIZE = 8 * 64 + 15 * 16;

    private final FrameState frame = new FrameState();
    private final ShadowSettings shadow = ShadowSettings.fromEnvironment();
    private final EntityShadows entityShadows = new EntityShadows();

    private GpuBuffer uniformBuffer;
    private GpuTexture shadowTexture;
    private GpuTextureView shadowView;
    private GpuSampler shadowSampler;
    private GpuTexture shadowTranslucentTexture;
    private GpuTextureView shadowTranslucentView;
    private GpuTexture shadowColorTexture;
    private GpuTextureView shadowColorView;
    private boolean shadowPipelineBroken;
    private boolean loggedShadowFailure;
    private boolean loggedTranslucentFailure;
    private boolean loggedCasters;
    /** The camera's visible-section list, set aside while the shadow pass borrows it. */
    private final ObjectArrayList<SectionRenderDispatcher.RenderSection> savedVisible = new ObjectArrayList<>();
    private final Vector3f casterScratch = new Vector3f();
    private final double[] spanScratch = new double[2];
    private final Matrix4f cullScratch = new Matrix4f();
    /**
     * The camera frustum's four side planes for this frame's caster cull, as
     * (nx, ny, nz, d) with a unit normal pointing inside, camera-relative;
     * and for each, whether the light's shadows travel toward its inside.
     */
    private final float[] cullPlanes = new float[16];
    private final boolean[] cullPlaneReachable = new boolean[4];
    private int castersCulled;
    private boolean loggedEntityCasters;
    /** This frame's entity casters are already in the map: the terrain pass loads instead of clearing. */
    private boolean entityCastersDrawn;
    private Matrix4f pendingProjection;
    private Matrix4f pendingJitteredProjection;
    private final TemporalJitter jitter = new TemporalJitter();
    private final CloudShadows clouds = new CloudShadows();

    private FerridianRenderer() {}

    public FrameState frame() {
        return frame;
    }

    public EntityShadows entityShadows() {
        return entityShadows;
    }

    /** Whether this frame draws a shadow map at all: shadows on, nothing broken, the light up. */
    public boolean shadowsActive() {
        return shadow.enabled() && PackResources.mounted() && !shadowPipelineBroken && frame.shadowLightUp();
    }

    /** Called once the device exists and outside any render pass. */
    public void ensureResources() {
        if (uniformBuffer != null) {
            return;
        }
        GpuDevice device = RenderSystem.getDevice();
        uniformBuffer = device.createBuffer(
                () -> "Ferridian uniforms", GpuBuffer.USAGE_UNIFORM | GpuBuffer.USAGE_COPY_DST, UBO_SIZE);
        int resolution = shadow.resolution();
        shadowTexture = device.createTexture(
                "Ferridian shadow map",
                GpuTexture.USAGE_RENDER_ATTACHMENT | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_COPY_DST,
                GpuFormat.D32_FLOAT,
                resolution,
                resolution,
                1,
                1);
        shadowView = device.createTextureView(shadowTexture);
        shadowSampler = RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST);
        shadowTranslucentTexture = device.createTexture(
                "Ferridian translucent shadow map",
                GpuTexture.USAGE_RENDER_ATTACHMENT | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_COPY_DST,
                GpuFormat.D32_FLOAT,
                resolution,
                resolution,
                1,
                1);
        shadowTranslucentView = device.createTextureView(shadowTranslucentTexture);
        shadowColorTexture = device.createTexture(
                "Ferridian shadow colour",
                GpuTexture.USAGE_RENDER_ATTACHMENT | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_COPY_DST,
                GpuFormat.RGBA8_UNORM,
                resolution,
                resolution,
                1,
                1);
        shadowColorView = device.createTextureView(shadowColorTexture);
        // Clear once so a pack sampling before the first shadow pass reads
        // "fully lit", not garbage.
        device.createCommandEncoder().clearDepthTexture(shadowTexture, 0.0);
        clearTranslucentShadow();
        writeUniforms();
        SceneCopy.INSTANCE.ensureResources();
        PbrAtlases.INSTANCE.ensureResources();
        System.out.println("[ferridian] geometry stage ready: shadow map " + resolution + "^2, "
                + shadow.halfExtent() + " block radius, water SSR " + (SceneCopy.ENABLED ? "on" : "off"));
    }

    /** The real native image behind the shadow map, or 0 when not on Vulkan. */
    public long shadowImageHandle() {
        if (shadowTexture == null) {
            return 0L;
        }
        return VulkanHandles.image(shadowTexture);
    }

    public int shadowResolution() {
        return shadow.resolution();
    }

    /** Bound on every render pass the game opens; unused names are ignored. */
    public void bindTo(RenderPass pass) {
        if (uniformBuffer == null) {
            return;
        }
        pass.setUniform("FerridianUniforms", uniformBuffer);
        pass.setUniform("ShadowMap", shadowView, shadowSampler);
        SceneCopy.INSTANCE.bindTo(pass);
        PbrAtlases.INSTANCE.bindTo(pass);
        BlockLights.INSTANCE.bindTo(pass);
        pass.setUniform("ShadowMapTranslucent", shadowTranslucentView, shadowSampler);
        pass.setUniform("ShadowColor", shadowColorView, shadowSampler);
        clouds.bindTo(pass, shadowColorView);
    }

    /** No coloured casters: nothing in the depth map, white in the colour map. */
    private void clearTranslucentShadow() {
        RenderSystem.getDevice()
                .createCommandEncoder()
                .clearColorAndDepthTextures(
                        shadowColorTexture, new Vector4f(1.0f, 1.0f, 1.0f, 1.0f), shadowTranslucentTexture, 0.0);
    }

    /**
     * The exact projection the level is about to be drawn with, view bob and
     * all; jittered in place for temporal AA (see {@link TemporalJitter}).
     */
    public void captureProjection(Matrix4f projection) {
        pendingProjection = new Matrix4f(projection);
        var window = Minecraft.getInstance().getWindow();
        jitter.apply(projection, window.getWidth(), window.getHeight());
        pendingJitteredProjection = new Matrix4f(projection);
    }

    /**
     * An empty render pass on the main target, labelled with the contract's
     * composite anchor: 26.3 draws the world in one pass, so this is the
     * only reliable "the world is done" point the Vulkan layer can see. It
     * runs the pack's post chain when that pass ends, before hand and GUI.
     */
    public void markComposite(RenderTarget main) {
        if (main.getColorTextureView() == null || main.getDepthTextureView() == null) {
            return;
        }
        // Distant Horizons' LODs into the depth the post chain reads.
        DhDepth.flush(main);
        RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> COMPOSITE_ANCHOR)
                .withColorAttachment(main.getColorTextureView())
                .withDepthAttachment(main.getDepthTextureView())
                .build();
        RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor).close();
    }

    /** First thing in {@code LevelRenderer.render}: this frame's state, everywhere. */
    public void beginLevel(LevelRenderState level, CameraRenderState camera) {
        ensureResources();
        Minecraft minecraft = Minecraft.getInstance();
        Matrix4f projection = pendingProjection != null ? pendingProjection : camera.projectionMatrix;
        Matrix4f jittered = pendingJitteredProjection != null ? pendingJitteredProjection : projection;
        frame.update(minecraft, level, camera, projection, jittered, jitter, shadow);
        clouds.update(minecraft, level, frame);
        BlockLights.INSTANCE.upload();
        writeUniforms();
        LayerBridge.publish(frame, this);
    }

    /**
     * Draws entities and block entities into the shadow map, clearing it
     * first. Runs as the level starts submitting its own features (which
     * consumes the render-state lists read here); the terrain pass then adds
     * to the same map. See {@link EntityShadows}.
     */
    public void renderEntityShadows(LevelRenderState level) {
        entityCastersDrawn = false;
        if (!entityShadows.enabled() || !shadowsActive() || shadowTexture == null) {
            return;
        }
        Minecraft minecraft = Minecraft.getInstance();
        boolean improvedTransparency = minecraft.gameRenderer.useImprovedTransparency();
        int submitted = entityShadows.submit(level, frame, shadow, improvedTransparency);
        if (submitted == 0) {
            return;
        }
        // Prepared and closed before the level prepares its own frame: the
        // dispatcher has one frame in flight at a time (the hand and GUI
        // passes use it the same way, one after another).
        FeatureRenderDispatcher.PreparedFrame prepared =
                minecraft.gameRenderer.featureRenderDispatcher().prepareFrame(entityShadows.storage());
        int draws = 0;
        try {
            RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> "Ferridian entity shadow")
                    .withDepthAttachment(shadowView, OptionalDouble.of(0.0))
                    .build();
            try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor)) {
                bindTo(pass);
                EntityShadows.beginCapture();
                try {
                    prepared.executeSolid(pass);
                    if (improvedTransparency) {
                        // The stage does not matter: every draw is redirected.
                        prepared.executeOit(OitStage.ACCUMULATE, pass);
                    } else {
                        prepared.executeTranslucent(pass);
                    }
                } finally {
                    draws = EntityShadows.endCapture();
                }
            }
            entityCastersDrawn = true;
        } finally {
            prepared.close();
        }
        if (!loggedEntityCasters) {
            loggedEntityCasters = true;
            System.out.println("[ferridian] first entity shadow pass: " + submitted + " casters, " + draws + " draws");
        }
    }

    /**
     * Draws the shadow map. Runs while the frame graph is being built, before
     * it executes, so the main pass can sample the result.
     */
    public void renderShadows(LevelRenderer levelRenderer) {
        boolean loadEntityCasters = entityCastersDrawn;
        entityCastersDrawn = false;
        if (!shadow.enabled() || !PackResources.mounted() || shadowPipelineBroken || !frame.shadowLightUp()) {
            if (shadowTexture != null) {
                RenderSystem.getDevice().createCommandEncoder().clearDepthTexture(shadowTexture, 0.0);
                clearTranslucentShadow();
            }
            return;
        }
        if (SodiumSupport.LOADED) {
            renderSodiumShadows(loadEntityCasters);
            return;
        }
        LevelRendererAccessor accessor = (LevelRendererAccessor) levelRenderer;
        boolean multidraw = accessor.ferridian$usingMultiDrawIndirectForTerrain();
        RenderPipeline pipeline = multidraw ? SHADOW_PIPELINE_MULTIDRAW : SHADOW_PIPELINE;
        CompiledRenderPipeline compiled;
        try {
            compiled = RenderSystem.getCompiledPipelineNullable(pipeline);
        } catch (RuntimeException error) {
            compiled = null;
        }
        if (compiled == null) {
            if (!loggedShadowFailure) {
                loggedShadowFailure = true;
                System.err.println("[ferridian] shadow shader (core/ferridian_shadow) missing or failed to"
                        + " compile; shadows disabled until the next resource reload");
            }
            RenderSystem.getDevice().createCommandEncoder().clearDepthTexture(shadowTexture, 0.0);
            clearTranslucentShadow();
            return;
        }
        loggedShadowFailure = false;

        ObjectArrayList<SectionRenderDispatcher.RenderSection> visible = accessor.ferridian$visibleSections();
        ObjectArrayList<SectionRenderDispatcher.RenderSection> saved = savedVisible;
        saved.clear();
        saved.addAll(visible);
        ChunkSectionsToRender casters;
        try {
            visible.clear();
            collectShadowCasters(accessor.ferridian$viewArea(), visible);
            if (!loggedCasters) {
                loggedCasters = true;
                System.out.println("[ferridian] first shadow pass: " + visible.size() + " caster sections, "
                        + castersCulled + " outside the view's shadow volume ("
                        + (multidraw ? "multi-draw-indirect" : "separate draws") + ")");
            }
            casters = multidraw
                    ? levelRenderer.prepareChunkRendersIndirect(frame.shadowView, false)
                    : levelRenderer.prepareChunkRenders(frame.shadowView, false);
        } finally {
            visible.clear();
            visible.addAll(saved);
            saved.clear();
        }

        GpuTextureView atlas = Minecraft.getInstance()
                .getTextureManager()
                .getTexture(TextureAtlas.LOCATION_BLOCKS)
                .getTextureView();
        GpuTextureView lightmap = Minecraft.getInstance().gameRenderer.lightmap();
        GpuSampler atlasSampler = RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST, true);
        RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> "Ferridian shadow")
                .withDepthAttachment(shadowView, loadEntityCasters ? OptionalDouble.empty() : OptionalDouble.of(0.0))
                .build();
        try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor)) {
            RenderSystem.bindDefaultUniforms(pass);
            bindTo(pass);
            ((ChunkSectionsToRenderAccessor) casters).ferridian$renderLayers(
                    ChunkSectionLayerGroup.OPAQUE.layers(),
                    atlasSampler,
                    pass,
                    atlas,
                    lightmap,
                    SHADOW_PIPELINE,
                    SHADOW_PIPELINE_MULTIDRAW);
        } catch (RuntimeException error) {
            shadowPipelineBroken = true;
            System.err.println("[ferridian] shadow pass failed; disabling shadows: " + error);
            error.printStackTrace();
            return;
        }
        renderTranslucentShadows(casters, atlasSampler, atlas, lightmap);
    }

    /**
     * The coloured-shadow casters, into their own depth and colour maps. A
     * failure here only costs the colour: the opaque map is already drawn.
     */
    private void renderTranslucentShadows(
            ChunkSectionsToRender casters, GpuSampler atlasSampler, GpuTextureView atlas, GpuTextureView lightmap) {
        RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> "Ferridian translucent shadow")
                .withColorAttachment(shadowColorView, Optional.of(new Vector4f(1.0f, 1.0f, 1.0f, 1.0f)))
                .withDepthAttachment(shadowTranslucentView, OptionalDouble.of(0.0))
                .build();
        try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor)) {
            RenderSystem.bindDefaultUniforms(pass);
            bindTo(pass);
            ((ChunkSectionsToRenderAccessor) casters).ferridian$renderLayers(
                    ChunkSectionLayerGroup.TRANSLUCENT.layers(),
                    atlasSampler,
                    pass,
                    atlas,
                    lightmap,
                    SHADOW_TRANSLUCENT_PIPELINE,
                    SHADOW_TRANSLUCENT_PIPELINE_MULTIDRAW);
        } catch (RuntimeException error) {
            if (!loggedTranslucentFailure) {
                loggedTranslucentFailure = true;
                System.err.println("[ferridian] translucent shadow pass failed: " + error);
            }
            clearTranslucentShadow();
        }
    }

    /**
     * The terrain casters under Sodium: Sodium draws its own chunks into the
     * shadow pass with the pack's {@code sodium:blocks/ferridian_shadow}
     * shader, from every section in reach of the shadow map (see
     * {@link SodiumBridge}).
     */
    private void renderSodiumShadows(boolean loadEntityCasters) {
        for (RenderPipeline pipeline : SodiumBridge.shadowPipelines()) {
            CompiledRenderPipeline compiled;
            try {
                compiled = RenderSystem.getCompiledPipelineNullable(pipeline);
            } catch (RuntimeException error) {
                compiled = null;
            }
            if (compiled == null) {
                if (!loggedShadowFailure) {
                    loggedShadowFailure = true;
                    System.err.println("[ferridian] Sodium shadow shader (sodium:blocks/ferridian_shadow) missing or"
                            + " failed to compile; shadows disabled until the next resource reload");
                }
                RenderSystem.getDevice().createCommandEncoder().clearDepthTexture(shadowTexture, 0.0);
                clearTranslucentShadow();
                return;
            }
        }
        loggedShadowFailure = false;
        GpuSampler atlasSampler = RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST, true);
        Vec3 camera = frame.cameraPosition;
        RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> "Ferridian shadow")
                .withDepthAttachment(shadowView, loadEntityCasters ? OptionalDouble.empty() : OptionalDouble.of(0.0))
                .build();
        float reach = shadow.halfExtent() + 14.0f;
        int drawn;
        try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor)) {
            RenderSystem.bindDefaultUniforms(pass);
            bindTo(pass);
            drawn = SodiumBridge.drawShadowCasters(pass, false, atlasSampler, camera.x, camera.y, camera.z, reach);
        } catch (RuntimeException error) {
            shadowPipelineBroken = true;
            System.err.println("[ferridian] Sodium shadow pass failed; disabling shadows: " + error);
            error.printStackTrace();
            return;
        }
        if (!loggedCasters) {
            loggedCasters = true;
            System.out.println("[ferridian] first shadow pass: "
                    + (drawn < 0 ? "Sodium has no level yet" : drawn + " caster sections from Sodium"));
        }
        RenderPassDescriptor translucent = RenderPassDescriptor.builder(() -> "Ferridian translucent shadow")
                .withColorAttachment(shadowColorView, Optional.of(new Vector4f(1.0f, 1.0f, 1.0f, 1.0f)))
                .withDepthAttachment(shadowTranslucentView, OptionalDouble.of(0.0))
                .build();
        try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(translucent)) {
            RenderSystem.bindDefaultUniforms(pass);
            bindTo(pass);
            SodiumBridge.drawShadowCasters(pass, true, atlasSampler, camera.x, camera.y, camera.z, reach);
        } catch (RuntimeException error) {
            if (!loggedTranslucentFailure) {
                loggedTranslucentFailure = true;
                System.err.println("[ferridian] Sodium translucent shadow pass failed: " + error);
            }
            clearTranslucentShadow();
        }
    }

    /** Resource reload: let a fixed shader try again. */
    public void onShadersReloaded() {
        if (SodiumSupport.LOADED) {
            SodiumBridge.onShadersReloaded();
        }
        PackResources.forgetOverrides();
        EntityShadows.onShadersReloaded();
        shadowPipelineBroken = false;
        loggedShadowFailure = false;
    }

    /**
     * Every compiled section whose bounds can land in the shadow map. Not the
     * camera's visible list: a tree behind you still shades the ground in
     * front of you.
     */
    private void collectShadowCasters(
            ViewArea viewArea, ObjectArrayList<SectionRenderDispatcher.RenderSection> out) {
        if (viewArea == null) {
            return;
        }
        RotatingSectionStorage<SectionRenderDispatcher.RenderSection> sections =
                ((ViewAreaAccessor) viewArea).ferridian$sections();
        Vec3 camera = frame.cameraPosition;
        SectionPos center = SectionPos.of(camera);
        float reach = shadow.halfExtent() + 14.0f;
        int radius = Math.min(sections.radius(), (int) Math.ceil(reach / 16.0f) + 1);
        Matrix4f light = frame.shadowView;
        Vector3f corner = casterScratch;
        // The light is always above the horizon when this runs, so a section
        // well below the camera can only shade things even further down: skip
        // it rather than rasterise the whole underground into the map.
        int lowest = Math.max(viewArea.minSectionY(), ((int) Math.floor(camera.y) - 48) >> 4);
        int highest = viewArea.maxSectionY() - 1;
        boolean cull = SHADOW_CASTER_CULL && prepareCasterCull();
        castersCulled = 0;
        // One section up, in light space (the transform is affine, so this is
        // the same step for every column).
        float stepX = light.m10() * 16.0f;
        float stepY = light.m11() * 16.0f;
        for (int sx = center.x() - radius; sx <= center.x() + radius; sx++) {
            for (int sz = center.z() - radius; sz <= center.z() + radius; sz++) {
                // The lowest section's centre, camera-relative, into light
                // space; the column's other sections lie along stepX/stepY
                // from it. Solve for the run of them within reach on both
                // axes, rather than look every section up and test it.
                corner.set(
                        (float) (sx * 16 + 8 - camera.x),
                        (float) (lowest * 16 + 8 - camera.y),
                        (float) (sz * 16 + 8 - camera.z));
                light.transformPosition(corner);
                double from = lowest;
                double to = highest;
                double[] span = reachSpan(corner.x, stepX, reach, lowest);
                from = Math.max(from, span[0]);
                to = Math.min(to, span[1]);
                span = reachSpan(corner.y, stepY, reach, lowest);
                from = Math.max(from, span[0]);
                to = Math.min(to, span[1]);
                for (int sy = (int) Math.ceil(from); sy <= to; sy++) {
                    SectionRenderDispatcher.RenderSection section = sections.getValue(sx, sy, sz);
                    // Only sections with something to cast: the game's draw
                    // preparation looks every layer of every section it is
                    // handed up in hash maps, and most of a column is air.
                    if (section == null || hasNoCasters(section.getSectionMesh())) {
                        continue;
                    }
                    if (cull && castsOutsideView(sx, sy, sz, camera)) {
                        castersCulled++;
                        if (!CULL_INVERT) {
                            continue;
                        }
                    } else if (CULL_INVERT) {
                        continue;
                    }
                    out.add(section);
                }
            }
        }
    }

    /**
     * Debug switches for the caster cull below, so its effect on the frame can
     * be measured and checked: {@code FERRIDIAN_SHADOW_CULL=0} turns it off;
     * {@code =invert} draws only the casters it would drop (the frame then
     * shows exactly the shadows the cull removes, which should be none).
     */
    private static final boolean SHADOW_CASTER_CULL = !"0".equals(System.getenv("FERRIDIAN_SHADOW_CULL"));
    private static final boolean CULL_INVERT = "invert".equals(System.getenv("FERRIDIAN_SHADOW_CULL"));

    /**
     * How far outside the view a receiver's shadow lookup can still land, in
     * blocks: the normal offset (about a block at the map's far edge, where a
     * distorted texel is coarsest) and the PCF disc, with room to spare.
     */
    private static final float CULL_MARGIN = 4.0f;

    /**
     * Sets up {@link #castsOutsideView}: the side planes of this frame's view
     * frustum, from the exact projection the level is drawn with. False when
     * the matrix is degenerate (no cull this frame).
     */
    private boolean prepareCasterCull() {
        Matrix4f m = cullScratch.set(frame.projection).mul(frame.view);
        Vector3fc toLight = frame.shadowLightDirection;
        float[] p = cullPlanes;
        // Rows of the clip transform: inside is w + x >= 0, w - x >= 0,
        // w + y >= 0 and w - y >= 0 (Vulkan's clip volume, like GL's, on x
        // and y). No near or far plane: shadows reach the camera from
        // behind it, and the four side planes already meet at the eye.
        for (int i = 0; i < 4; i++) {
            float sign = (i & 1) == 0 ? 1.0f : -1.0f;
            boolean y = i >= 2;
            float nx = m.m03() + sign * (y ? m.m01() : m.m00());
            float ny = m.m13() + sign * (y ? m.m11() : m.m10());
            float nz = m.m23() + sign * (y ? m.m21() : m.m20());
            float d = m.m33() + sign * (y ? m.m31() : m.m30());
            float length = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(length > 1.0e-6f)) {
                return false;
            }
            p[i * 4] = nx / length;
            p[i * 4 + 1] = ny / length;
            p[i * 4 + 2] = nz / length;
            p[i * 4 + 3] = d / length;
            // Shadows fall along -toLight. If that heads into this plane's
            // inside, a caster outside it can still shade something inside.
            cullPlaneReachable[i] = -(p[i * 4] * toLight.x() + p[i * 4 + 1] * toLight.y()
                    + p[i * 4 + 2] * toLight.z()) > 0.0f;
        }
        return true;
    }

    /**
     * Whether section ({@code sx}, {@code sy}, {@code sz}) can shade nothing
     * the camera sees: its box, swept away from the light without end, stays
     * outside one of the view's side planes. A box outside a plane whose
     * inside the light points toward is kept, as is anything within
     * {@link #CULL_MARGIN} of a plane. Only ever drops sections whose shadow
     * lands off screen, so the map reads the same everywhere a pixel looks.
     */
    private boolean castsOutsideView(int sx, int sy, int sz, Vec3 camera) {
        float cx = (float) (sx * 16 + 8 - camera.x);
        float cy = (float) (sy * 16 + 8 - camera.y);
        float cz = (float) (sz * 16 + 8 - camera.z);
        float[] p = cullPlanes;
        for (int i = 0; i < 4; i++) {
            if (cullPlaneReachable[i]) {
                continue;
            }
            float nx = p[i * 4];
            float ny = p[i * 4 + 1];
            float nz = p[i * 4 + 2];
            float reach = 8.0f * (Math.abs(nx) + Math.abs(ny) + Math.abs(nz)) + CULL_MARGIN;
            if (nx * cx + ny * cy + nz * cz + p[i * 4 + 3] + reach < 0.0f) {
                return true;
            }
        }
        return false;
    }

    /** Translucent counts too: stained glass and ice cast coloured shadows. */
    private static boolean hasNoCasters(SectionMesh mesh) {
        return mesh.isEmpty(ChunkSectionLayer.SOLID)
                && mesh.isEmpty(ChunkSectionLayer.CUTOUT)
                && mesh.isEmpty(ChunkSectionLayer.TRANSLUCENT);
    }

    /**
     * The section heights {@code sy} for which {@code |start + (sy - lowest) * step| <= reach},
     * as a (possibly empty) closed range, widened by a hair so float rounding
     * can only add a section at the very edge (still more than a section's
     * half-diagonal outside the map), never drop one.
     */
    private double[] reachSpan(float start, float step, float reach, int lowest) {
        double[] span = spanScratch;
        double slack = 1.0e-3;
        if (Math.abs(step) < 1.0e-6f) {
            boolean inside = Math.abs(start) <= reach + slack;
            span[0] = inside ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
            span[1] = inside ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
            return span;
        }
        double a = lowest + (-reach - slack - start) / step;
        double b = lowest + (reach + slack - start) / step;
        span[0] = Math.min(a, b) - slack;
        span[1] = Math.max(a, b) + slack;
        return span;
    }

    private void writeUniforms() {
        if (uniformBuffer == null) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer data = Std140Builder.onStack(stack, UBO_SIZE)
                    .putMat4f(frame.shadowView)
                    .putMat4f(frame.shadowProjection)
                    .putMat4f(frame.view)
                    .putMat4f(frame.jitteredProjection)
                    .putMat4f(frame.viewInverse)
                    .putMat4f(frame.jitteredProjectionInverse)
                    .putMat4f(frame.previousView)
                    .putMat4f(frame.previousProjection)
                    .putVec4(frame.sunDirection.x(), frame.sunDirection.y(), frame.sunDirection.z(), frame.sunDirection.y())
                    .putVec4(frame.moonDirection.x(), frame.moonDirection.y(), frame.moonDirection.z(), frame.moonDirection.y())
                    .putVec4(frame.shadowLightDirection.x(), frame.shadowLightDirection.y(),
                            frame.shadowLightDirection.z(), frame.shadowLightIsSun ? 1.0f : 0.0f)
                    .putVec4(frame.skyColor.x(), frame.skyColor.y(), frame.skyColor.z(), frame.rainStrength)
                    .putVec4(frame.fogColor.x(), frame.fogColor.y(), frame.fogColor.z(), frame.fogEnd)
                    .putVec4(frame.cameraPositionWrapped.x(), frame.cameraPositionWrapped.y(),
                            frame.cameraPositionWrapped.z(), frame.eyeInWater)
                    .putVec4(frame.cameraDelta.x(), frame.cameraDelta.y(), frame.cameraDelta.z(), frame.frameTime)
                    // A capture stills the geometry stage's animations (wind,
                    // water, rain); the post chain keeps real time, since its
                    // eye adaptation and AO noise run on elapsed time.
                    .putVec4(frame.dayTime,
                            CaptureDriver.frozen() ? CaptureDriver.FROZEN_SECONDS : frame.timeSeconds,
                            frame.moonPhase, frame.starBrightness)
                    .putVec4(shadow.halfExtent(), shadow.resolution(), shadow.distortion(),
                            shadow.enabled() && !shadowPipelineBroken ? 1.0f : 0.0f)
                    .putVec4(frame.viewWidth, frame.viewHeight, frame.near, frame.far)
                    .putVec4(frame.dimension, frame.thunderStrength, frame.nightVision, frame.darkness)
                    .putVec4(frame.sunriseColor.x(), frame.sunriseColor.y(), frame.sunriseColor.z(), frame.sunriseColor.w())
                    .putVec4(frame.heldLightMain, frame.heldLightOff, frame.eyeSkyLight, frame.heldLightColor)
                    .putVec4(clouds.params)
                    .putVec4(frame.lightningFlash, frame.wetness, frame.groundWetness, frame.coldBiome)
                    .get();
            RenderSystem.getDevice().createCommandEncoder().writeToBuffer(uniformBuffer.slice(), data);
        }
    }

    /** Thin indirection so nothing above imports the Vulkan backend directly. */
    static final class VulkanHandles {
        static long image(GpuTexture texture) {
            try {
                Object backend = texture;
                java.lang.reflect.Method backendGetter = findMethod(backend.getClass(), "backend");
                if (backendGetter != null) {
                    backend = backendGetter.invoke(texture);
                }
                java.lang.reflect.Method vkImage = findMethod(backend.getClass(), "vkImage");
                if (vkImage == null) {
                    return 0L;
                }
                return (long) vkImage.invoke(backend);
            } catch (ReflectiveOperationException | RuntimeException error) {
                return 0L;
            }
        }

        private static java.lang.reflect.Method findMethod(Class<?> type, String name) {
            for (Class<?> c = type; c != null; c = c.getSuperclass()) {
                for (java.lang.reflect.Method method : c.getDeclaredMethods()) {
                    if (method.getName().equals(name) && method.getParameterCount() == 0) {
                        method.setAccessible(true);
                        return method;
                    }
                }
            }
            return null;
        }
    }

    static Vector3fc vec(float x, float y, float z) {
        return new Vector3f(x, y, z);
    }

    static SkyRenderState sky(LevelRenderState level) {
        return level.skyRenderState;
    }
}
