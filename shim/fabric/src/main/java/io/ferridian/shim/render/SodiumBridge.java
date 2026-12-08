package io.ferridian.shim.render;

import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.CompareOp;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.PrimitiveTopology;
import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import com.mojang.renderpearl.api.textures.GpuSampler;
import io.ferridian.shim.mixin.sodium.SodiumWorldRendererAccessor;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.Map;
import net.caffeinemc.mods.sodium.client.render.SodiumWorldRenderer;
import net.caffeinemc.mods.sodium.client.render.chunk.ChunkRenderMatrices;
import net.caffeinemc.mods.sodium.client.render.chunk.ChunkRenderer;
import net.caffeinemc.mods.sodium.client.render.chunk.LocalSectionIndex;
import net.caffeinemc.mods.sodium.client.render.chunk.RenderSectionFlags;
import net.caffeinemc.mods.sodium.client.render.chunk.RenderSectionManager;
import net.caffeinemc.mods.sodium.client.render.chunk.UniformBufferManager;
import net.caffeinemc.mods.sodium.client.render.chunk.lists.ChunkRenderList;
import net.caffeinemc.mods.sodium.client.render.chunk.lists.ChunkRenderListIterable;
import net.caffeinemc.mods.sodium.client.render.chunk.lists.SortItemsProvider;
import net.caffeinemc.mods.sodium.client.render.chunk.region.RenderRegion;
import net.caffeinemc.mods.sodium.client.render.chunk.terrain.DefaultTerrainRenderPasses;
import net.caffeinemc.mods.sodium.client.render.viewport.CameraTransform;
import net.caffeinemc.mods.sodium.client.util.FogParameters;
import net.caffeinemc.mods.sodium.client.render.chunk.DefaultChunkRenderer;
import net.caffeinemc.mods.sodium.client.render.chunk.ShaderChunkRenderer;
import net.caffeinemc.mods.sodium.client.render.chunk.terrain.TerrainRenderPass;
import net.caffeinemc.mods.sodium.client.render.chunk.vertex.format.impl.CompactChunkVertex;
import net.caffeinemc.mods.sodium.client.world.LevelRendererExtension;
import net.minecraft.client.Minecraft;
import net.minecraft.core.SectionPos;
import net.minecraft.resources.Identifier;

/**
 * Everything that touches Sodium's classes. Only loaded when Sodium is
 * installed ({@link SodiumSupport#LOADED}); the rest of the shim calls in
 * through {@link SodiumSupport}.
 *
 * <p>Under Sodium, terrain is drawn by Sodium's chunk renderer with its own
 * shader, {@code sodium:blocks/block_layer_opaque}, which a pack overrides
 * like any core shader. The shadow map's terrain casters are Sodium's chunks
 * too: Ferridian builds its own list of Sodium's sections around the camera
 * and has Sodium's renderer draw them into the shadow pass, with Sodium's
 * program swapped for the pack's {@code sodium:blocks/ferridian_shadow}
 * caster shader while it does.
 */
public final class SodiumBridge {
    /** Sodium's chunk shader; a pack's override of it gets the Ferridian bind group. */
    public static final String TERRAIN_SHADER = "sodium:blocks/block_layer_opaque";

    /** The pack's shadow caster shader for Sodium's vertex format. */
    public static final String SHADOW_SHADER = "sodium:blocks/ferridian_shadow";

    private static final Map<String, RenderPipeline> SHADOW_PIPELINES = new HashMap<>();

    /** Set while Sodium draws into Ferridian's shadow pass (render thread only). */
    private static boolean drawingShadows;

    private SodiumBridge() {}

    /** The caster pipeline for {@code pass} while drawing shadows, otherwise null (Sodium's own). */
    public static RenderPipeline shadowPipelineFor(TerrainRenderPass pass) {
        if (!drawingShadows) {
            return null;
        }
        boolean translucent = pass.isTranslucent();
        boolean cutout = !translucent && pass.supportsFragmentDiscard();
        String kind = translucent ? "translucent" : cutout ? "cutout" : "solid";
        return SHADOW_PIPELINES.computeIfAbsent(kind, k -> buildShadowPipeline(k, translucent, cutout));
    }

    private static RenderPipeline buildShadowPipeline(String kind, boolean translucent, boolean cutout) {
        RenderPipeline.Builder builder = RenderPipeline.builder()
                .withLocation(Identifier.fromNamespaceAndPath("ferridian", "pipeline/sodium_shadow_" + kind))
                .withBindGroupLayout(ShaderChunkRenderer.BIND_GROUP)
                .withPushConstantSize(DefaultChunkRenderer.PUSH_CONSTANT_RANGE)
                .withVertexBinding(0, CompactChunkVertex.VERTEX_FORMAT)
                .withPrimitiveTopology(PrimitiveTopology.QUADS)
                .withVertexShader(Identifier.parse(SHADOW_SHADER))
                .withFragmentShader(Identifier.parse(SHADOW_SHADER))
                .withShaderDefine("USE_VERTEX_COMPRESSION")
                .withDepthStencilState(new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true))
                .withCull(false);
        if (translucent) {
            builder.withShaderDefine("TRANSLUCENT_SHADOW");
            builder.withColorTargetState(ColorTargetState.DEFAULT);
        } else if (cutout) {
            builder.withShaderDefine("ALPHA_CUTOUT", 0.5f);
        }
        return builder.build();
    }

    /** The pipelines that must compile before the shadow pass can use Sodium's chunks. */
    public static Iterable<RenderPipeline> shadowPipelines() {
        return java.util.List.of(
                SHADOW_PIPELINES.computeIfAbsent("solid", k -> buildShadowPipeline(k, false, false)),
                SHADOW_PIPELINES.computeIfAbsent("cutout", k -> buildShadowPipeline(k, false, true)));
    }

    /**
     * Draws Sodium's opaque and cutout chunks ({@code translucent} false) or
     * its translucent ones into {@code pass}, which already has the shadow
     * attachments and the Ferridian bind group. The sections are every built
     * one with geometry within {@code reach} blocks of the camera
     * horizontally, not Sodium's camera render list: a tree behind you still
     * shades the ground in front of you. Returns the number of sections, or
     * -1 when Sodium has nothing to draw yet (no level, or no frame rendered).
     */
    public static int drawShadowCasters(
            RenderPass pass,
            boolean translucent,
            GpuSampler sampler,
            double cameraX,
            double cameraY,
            double cameraZ,
            float reach) {
        SodiumWorldRenderer renderer = SodiumWorldRenderer.instanceNullable();
        Minecraft minecraft = Minecraft.getInstance();
        if (renderer == null || minecraft.levelRenderer == null) {
            return -1;
        }
        ChunkRenderMatrices matrices = ((LevelRendererExtension) minecraft.levelRenderer).sodium$getMatrices();
        SodiumWorldRendererAccessor accessor = (SodiumWorldRendererAccessor) renderer;
        RenderSectionManager sections = accessor.ferridian$renderSectionManager();
        UniformBufferManager uniforms = accessor.ferridian$uniformBufferManager();
        FogParameters fog = accessor.ferridian$lastFogParameters();
        if (matrices == null || sections == null || uniforms == null || fog == null) {
            return -1;
        }
        CameraTransform camera = new CameraTransform(cameraX, cameraY, cameraZ);
        if (!translucent) {
            collectShadowLists(sections, camera, reach);
        }
        ChunkRenderer chunks = sections.getChunkRenderer();
        // As Sodium's own layer draw does; the main pass updates them again.
        uniforms.update(matrices, fog);
        drawingShadows = true;
        try {
            // Sodium caches each region's draw batch and refills it only when
            // that region's own list changes, so the shadow and main lists
            // would each draw the other's batch: the main view only the
            // sections within shadow reach (far terrain vanished), the shadow
            // pass only what the camera saw. Clear the regions' batches on
            // both sides of the shadow draw.
            clearBatches();
            chunks.prepare(SHADOW_LISTS, camera, false);
            if (translucent) {
                chunks.render(matrices, SHADOW_LISTS, DefaultTerrainRenderPasses.TRANSLUCENT, camera, fog, false,
                        pass, sampler, uniforms.getUniformBuffer(), uniforms.getSectionTimeInfo(), null);
            } else {
                chunks.render(matrices, SHADOW_LISTS, DefaultTerrainRenderPasses.SOLID, camera, fog, false,
                        pass, sampler, uniforms.getUniformBuffer(), uniforms.getSectionTimeInfo(), null);
                chunks.render(matrices, SHADOW_LISTS, DefaultTerrainRenderPasses.CUTOUT, camera, fog, false,
                        pass, sampler, uniforms.getUniformBuffer(), uniforms.getSectionTimeInfo(), null);
            }
        } finally {
            drawingShadows = false;
            clearBatches();
        }
        return shadowSectionCount;
    }

    private static void clearBatches() {
        for (ChunkRenderList list : SHADOW_LISTS.lists) {
            list.getRegion().clearAllCachedBatches();
        }
    }

    /** This frame's shadow casters, one list per region with any in reach. */
    private static final ShadowLists SHADOW_LISTS = new ShadowLists();

    private static final Map<RenderRegion, ChunkRenderList> REGION_LISTS = new IdentityHashMap<>();
    private static final SortItems SORT_ITEMS = new SortItems();
    private static int shadowFrame;
    private static int shadowSectionCount;

    private static void collectShadowLists(RenderSectionManager sections, CameraTransform camera, float reach) {
        SHADOW_LISTS.lists.clear();
        shadowSectionCount = 0;
        shadowFrame++;
        SectionPos cameraSection = SectionPos.of(camera.intX, camera.intY, camera.intZ);
        Collection<RenderRegion> regions = sections.regions.getLoadedRegions();
        REGION_LISTS.keySet().retainAll(regions);
        double reach2 = (reach + 12.0) * (reach + 12.0);
        for (RenderRegion region : regions) {
            ChunkRenderList list = null;
            for (int index = 0; index < RenderRegion.REGION_SIZE; index++) {
                int flags = region.getSectionFlags(index);
                if ((flags & RenderSectionFlags.MASK_HAS_BLOCK_GEOMETRY) == 0) {
                    continue;
                }
                int sx = region.getChunkX() + LocalSectionIndex.unpackX(index);
                int sy = region.getChunkY() + LocalSectionIndex.unpackY(index);
                int sz = region.getChunkZ() + LocalSectionIndex.unpackZ(index);
                double dx = sx * 16 + 8 - camera.x;
                double dz = sz * 16 + 8 - camera.z;
                // Casters can sit far above the camera, but not far below
                // what it can see (the same bound as the vanilla path).
                if (dx * dx + dz * dz > reach2 || sy * 16 + 16 < camera.y - 48) {
                    continue;
                }
                if (list == null) {
                    list = REGION_LISTS.computeIfAbsent(region, ChunkRenderList::new);
                    list.reset(shadowFrame);
                }
                list.add(index);
                shadowSectionCount++;
            }
            if (list != null) {
                list.prepareForRender(cameraSection, SORT_ITEMS);
                SHADOW_LISTS.lists.add(list);
            }
        }
    }

    private static final class ShadowLists implements ChunkRenderListIterable {
        final ArrayList<ChunkRenderList> lists = new ArrayList<>();

        @Override
        public Iterator<ChunkRenderList> iterator(boolean reverse) {
            if (!reverse) {
                return lists.iterator();
            }
            ArrayList<ChunkRenderList> reversed = new ArrayList<>(lists);
            Collections.reverse(reversed);
            return reversed.iterator();
        }
    }

    private static final class SortItems implements SortItemsProvider {
        private int[] items = new int[0];

        @Override
        public int[] getCachedSortItems() {
            return items;
        }

        @Override
        public void setCachedSortItems(int[] items) {
            this.items = items;
        }
    }

    /** A resource reload recompiles pipelines from scratch. */
    public static void onShadersReloaded() {
        SHADOW_PIPELINES.clear();
    }
}
