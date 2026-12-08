package io.ferridian.shim.render;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.pipeline.BlendFunction;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.CompareOp;
import com.mojang.renderpearl.api.pipeline.CompiledRenderPipeline;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.PrimitiveTopology;
import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import com.mojang.renderpearl.api.vertex.VertexFormat;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import net.minecraft.client.Camera;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.client.renderer.BindGroupLayouts;
import net.minecraft.client.renderer.ShaderDefines;
import net.minecraft.client.renderer.StagedVertexBuffer;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderDispatcher;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.client.renderer.extract.LevelExtractor;
import net.minecraft.client.renderer.rendertype.PreparedRenderType;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.util.FormattedCharSequence;
import net.minecraft.resources.Identifier;
import net.minecraft.util.Util;
import net.minecraft.world.TickRateManager;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Quaternionf;
import org.joml.Vector3f;
import org.joml.Vector3fc;
import org.jspecify.annotations.Nullable;

/**
 * Sun shadow casters beyond the terrain: entities and block entities.
 *
 * <p>26.3 draws them through the feature system: renderers submit nodes into
 * a {@link SubmitNodeStorage}, {@code FeatureRenderDispatcher} tessellates
 * them into one shared vertex buffer, and each draw goes through
 * {@link PreparedRenderType}. So the cast is a second, smaller submission of
 * the same render states into a storage of our own, prepared by the game's
 * own dispatcher, executed into the shadow map with every draw redirected (by
 * {@code PreparedRenderTypeMixin}) to a depth-only {@code
 * core/ferridian_entity_shadow} pipeline built for that draw's vertex format.
 * Draws with nothing to cast (blob shadows, name tags, glint, emissive
 * overlays, outlines) are dropped there.
 *
 * <p>The game only extracts entities the camera can see, so extraction also
 * picks up, for the shadow alone, entities near the camera it left out whose
 * shadow could still fall into view (just behind the camera, behind a hill),
 * and the player's own body in first person (so it casts a shadow at its
 * feet, never drawn in the main view).
 * Block entities are only those the camera's sections see.
 *
 * <p>{@code FERRIDIAN_ENTITY_SHADOWS=0} turns all of this off.
 */
public final class EntityShadows {
    /** Casters further than this from the camera are skipped. */
    private static final float MAX_DISTANCE = 64.0f;
    /** Slack around an entity's origin for the light-space reach test. */
    private static final float SIZE_MARGIN = 4.0f;
    /**
     * How far along the light a shadow-only entity's shadow is followed when
     * deciding whether it can land in view: enough for a tall mob under a
     * low sun.
     */
    private static final double SHADOW_LENGTH = 32.0;
    /** Models reach past their collision boxes: held items, wings, tails. */
    private static final double MODEL_SLACK = 1.0;

    /** Vertex shaders whose draws are solid geometry that should cast. */
    private static final Set<String> CASTING_SHADERS = Set.of(
            "minecraft:core/entity", "minecraft:core/item", "minecraft:core/block");
    /** Overlays drawn over geometry that already casts, or not geometry at all. */
    private static final Set<String> NON_CASTING_DEFINES = Set.of(
            "GLINT", "EMISSIVE", "APPLY_TEXTURE_MATRIX", "DISSOLVE");

    private static boolean capturing;
    private static boolean pipelineBroken;
    private static boolean loggedPipelineFailure;
    private static int drawsThisPass;

    private final boolean enabled = !"0".equals(System.getenv("FERRIDIAN_ENTITY_SHADOWS"));
    private final SubmitNodeStorage storage = new CasterStorage();
    private final List<EntityRenderState> shadowOnly = new ArrayList<>();
    private final Map<RenderPipeline, Optional<RenderPipeline>> bySource = new IdentityHashMap<>();
    private final Map<CasterKey, RenderPipeline> byKey = new HashMap<>();
    private final PoseStack poseStack = new PoseStack();
    private final Vector3f scratch = new Vector3f();

    private static EntityShadows instance;

    private record CasterKey(VertexFormat format, PrimitiveTopology topology, float cutout) {}

    /**
     * A submission storage that drops, up front, what would never cast:
     * blob shadows, name tags and text, flames, leashes. Tessellating them is
     * most of what they'd cost.
     */
    private static final class CasterStorage extends SubmitNodeStorage {
        @Override
        public void submitShadow(PoseStack poseStack, float radius, List<EntityRenderState.ShadowPiece> pieces) {}

        @Override
        public void submitNameTag(
                PoseStack poseStack,
                @Nullable Vec3 nameTagAttachment,
                int offset,
                Component name,
                boolean seeThrough,
                int lightCoords,
                CameraRenderState camera) {}

        @Override
        public void submitText(
                PoseStack poseStack,
                float x,
                float y,
                FormattedCharSequence string,
                boolean dropShadow,
                Font.DisplayMode displayMode,
                int lightCoords,
                int color,
                int backgroundColor,
                int outlineColor) {}

        @Override
        public void submitTextBackground(
                PoseStack poseStack,
                float x0,
                float y0,
                float x1,
                float y1,
                int color,
                Font.DisplayMode displayMode,
                int lightCoords) {}

        @Override
        public void submitFlame(PoseStack poseStack, EntityRenderState renderState, Quaternionf rotation) {}

        @Override
        public void submitLeash(PoseStack poseStack, EntityRenderState.LeashState leashState) {}
    }

    EntityShadows() {
        instance = this;
    }

    public boolean enabled() {
        return enabled;
    }

    /** True while the shadow pass executes: {@link PreparedRenderType} draws come to {@link #draw}. */
    public static boolean capturing() {
        return capturing;
    }

    /**
     * Called as the game finishes extracting the entities it will draw:
     * extract the ones near the camera it skipped, for the shadow only.
     *
     * @param light the shadow-casting body's direction, towards it
     */
    public void extractShadowOnly(
            LevelExtractor extractor,
            ClientLevel level,
            Camera camera,
            Frustum frustum,
            DeltaTracker deltaTracker,
            boolean active,
            Vector3fc light) {
        shadowOnly.clear();
        if (!enabled || !active || level == null) {
            return;
        }
        Minecraft minecraft = Minecraft.getInstance();
        EntityRenderDispatcher dispatcher = minecraft.getEntityRenderDispatcher();
        Vec3 cam = camera.position();
        double reach = MAX_DISTANCE;
        TickRateManager tickRate = level.tickRateManager();
        long chunkFade = Util.toMillis(minecraft.options.chunkSectionFadeInTime().get());
        Entity cameraEntity = camera.entity();
        for (Entity entity : level.entitiesForRendering()) {
            if (entity.distanceToSqr(cam) > reach * reach) {
                continue;
            }
            if (entity instanceof LocalPlayer && entity != cameraEntity || entity.isSpectator()) {
                continue;
            }
            // Only if its shadow can land in view: the box swept away from
            // the light must reach the camera's frustum. (Your own body
            // always passes: it's one entity and right at the camera.)
            if (entity != cameraEntity) {
                AABB swept = entity.getBoundingBox()
                        .inflate(MODEL_SLACK)
                        .expandTowards(-light.x() * SHADOW_LENGTH, -light.y() * SHADOW_LENGTH, -light.z() * SHADOW_LENGTH);
                if (!frustum.isVisible(swept)) {
                    continue;
                }
            }
            float partial = deltaTracker.getGameTimeDeltaPartialTick(!tickRate.isEntityFrozen(entity));
            // The game's own rule (LevelExtractor.extractVisibleEntities):
            // anything it passes is already in the level's list.
            boolean ownView = entity != cameraEntity
                    || camera.isDetached()
                    || cameraEntity instanceof LivingEntity living && living.isSleeping();
            if (ownView && extractor.isEntityVisible(entity, frustum, cam.x, cam.y, cam.z, partial, chunkFade)) {
                continue;
            }
            if (entity.tickCount == 0) {
                entity.xOld = entity.getX();
                entity.yOld = entity.getY();
                entity.zOld = entity.getZ();
            }
            shadowOnly.add(dispatcher.extractEntity(entity, partial));
        }
    }

    /**
     * Submits every caster within reach of the shadow map into this class's
     * own storage. Must run before the level's own submission, which
     * consumes the render-state lists.
     *
     * @return how many entities and block entities were submitted
     */
    int submit(LevelRenderState level, FrameState frame, ShadowSettings shadow, boolean improvedTransparency) {
        storage.setUseImprovedTransparency(improvedTransparency);
        Minecraft minecraft = Minecraft.getInstance();
        EntityRenderDispatcher entities = minecraft.getEntityRenderDispatcher();
        BlockEntityRenderDispatcher blockEntities = minecraft.levelRenderer.blockEntityRenderDispatcher();
        Vec3 cam = level.cameraRenderState.pos;
        float distance = Math.min(MAX_DISTANCE, shadow.halfExtent());
        float lightReach = shadow.halfExtent() + SIZE_MARGIN;
        int submitted = 0;
        for (int list = 0; list < 2; list++) {
            for (EntityRenderState state : list == 0 ? level.entityRenderStates : shadowOnly) {
                double x = state.x - cam.x;
                double y = state.y - cam.y;
                double z = state.z - cam.z;
                if (!inReach(frame, x, y, z, distance, lightReach)) {
                    continue;
                }
                entities.submit(state, level.cameraRenderState, x, y, z, poseStack, storage);
                submitted++;
            }
        }
        shadowOnly.clear();
        for (BlockEntityRenderState state : level.blockEntityRenderStates) {
            BlockPos pos = state.blockPos;
            double x = pos.getX() - cam.x;
            double y = pos.getY() - cam.y;
            double z = pos.getZ() - cam.z;
            if (!inReach(frame, x + 0.5, y + 0.5, z + 0.5, distance, lightReach)) {
                continue;
            }
            poseStack.pushPose();
            poseStack.translate(x, y, z);
            blockEntities.submit(state, poseStack, storage, level.cameraRenderState);
            poseStack.popPose();
            submitted++;
        }
        return submitted;
    }

    SubmitNodeStorage storage() {
        return storage;
    }

    private boolean inReach(FrameState frame, double x, double y, double z, float distance, float lightReach) {
        if (x * x + y * y + z * z > (double) distance * distance) {
            return false;
        }
        Matrix4f light = frame.shadowView;
        light.transformPosition(scratch.set((float) x, (float) y, (float) z));
        return Math.abs(scratch.x) <= lightReach && Math.abs(scratch.y) <= lightReach;
    }

    static void beginCapture() {
        capturing = true;
        drawsThisPass = 0;
    }

    static int endCapture() {
        capturing = false;
        return drawsThisPass;
    }

    static void onShadersReloaded() {
        pipelineBroken = false;
        loggedPipelineFailure = false;
    }

    /**
     * One feature draw, redirected into the shadow map: same vertex and
     * index buffers, same transforms and texture, the caster pipeline for
     * its vertex format. Draws that cast nothing are dropped.
     */
    public static void draw(PreparedRenderType type, StagedVertexBuffer.ExecuteInfo info, RenderPass pass) {
        if (instance == null || pipelineBroken) {
            return;
        }
        RenderPipeline caster = instance.casterFor(type.pipeline());
        if (caster == null) {
            return;
        }
        PreparedRenderType.Texture texture = null;
        for (PreparedRenderType.Texture candidate : type.textures()) {
            if ("Sampler0".equals(candidate.name())) {
                texture = candidate;
                break;
            }
        }
        if (texture == null) {
            return;
        }
        CompiledRenderPipeline compiled;
        try {
            compiled = RenderSystem.getCompiledPipelineNullable(caster);
        } catch (RuntimeException error) {
            compiled = null;
        }
        if (compiled == null) {
            pipelineBroken = true;
            if (!loggedPipelineFailure) {
                loggedPipelineFailure = true;
                System.err.println("[ferridian] entity shadow shader (core/ferridian_entity_shadow) missing or"
                        + " failed to compile; entities cast no shadows until the next resource reload");
            }
            return;
        }
        pass.setPipeline(compiled);
        RenderSystem.bindDefaultUniforms(pass);
        pass.setUniform("DynamicTransforms", type.dynamicTransforms());
        pass.setUniform("Sampler0", texture.textureView(), texture.sampler());
        pass.setVertexBuffer(0, info.vertexBuffer().slice());
        pass.setIndexBuffer(info.indexBuffer(), info.indexType());
        pass.drawIndexed(info.indexCount(), 1, info.firstIndex(), info.baseVertex(), 0);
        drawsThisPass++;
    }

    /** The caster pipeline for a feature pipeline, or null when it should not cast. */
    private RenderPipeline casterFor(RenderPipeline source) {
        return bySource.computeIfAbsent(source, this::derive).orElse(null);
    }

    private Optional<RenderPipeline> derive(RenderPipeline source) {
        Identifier vertexShader = source.getShaders().get(ShaderType.VERTEX);
        if (vertexShader == null || !CASTING_SHADERS.contains(vertexShader.toString())) {
            return Optional.empty();
        }
        ShaderDefines defines = source.getShaderDefines();
        for (String define : NON_CASTING_DEFINES) {
            if (defines.flags().contains(define) || defines.values().containsKey(define)) {
                return Optional.empty();
            }
        }
        // One vertex buffer only (the list has a slot per binding, mostly null).
        List<VertexFormat> bindings = source.getVertexFormatBindings();
        for (int i = 1; i < bindings.size(); i++) {
            if (bindings.get(i) != null) {
                return Optional.empty();
            }
        }
        VertexFormat format = source.getVertexFormatBinding(0);
        if (format == null || !format.contains("Position") || !format.contains("UV0")) {
            return Optional.empty();
        }
        PrimitiveTopology topology = source.getPrimitiveTopology();
        if (topology != PrimitiveTopology.QUADS && topology != PrimitiveTopology.TRIANGLES) {
            return Optional.empty();
        }
        boolean blended = false;
        for (ColorTargetState target : source.getColorTargetStates()) {
            if (target == null) {
                continue;
            }
            Optional<BlendFunction> blend = target.blendFunction();
            if (blend.isPresent()) {
                if (blend.get().equals(BlendFunction.ADDITIVE)) {
                    // Glows and energy swirls: light, not matter.
                    return Optional.empty();
                }
                blended = true;
            }
        }
        float cutout = blended ? 0.5f : 0.1f;
        return Optional.of(byKey.computeIfAbsent(new CasterKey(format, topology, cutout), key -> RenderPipeline.builder()
                .withLocation(Identifier.fromNamespaceAndPath(
                        "ferridian", "pipeline/entity_shadow_" + byKey.size()))
                .withBindGroupLayout(BindGroupLayouts.DYNAMIC_TRANSFORMS)
                .withBindGroupLayout(BindGroupLayouts.SAMPLER0)
                .withVertexBinding(0, key.format())
                .withPrimitiveTopology(key.topology())
                .withVertexShader("core/ferridian_entity_shadow")
                .withFragmentShader("core/ferridian_entity_shadow")
                .withShaderDefine("ALPHA_CUTOUT", key.cutout())
                .withDepthStencilState(new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true))
                .withCull(false)
                .build()));
    }
}
