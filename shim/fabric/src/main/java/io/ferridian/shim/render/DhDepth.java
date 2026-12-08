package io.ferridian.shim.render;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.api.pipeline.BindGroupLayout;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.CompareOp;
import com.mojang.renderpearl.api.pipeline.CompiledRenderPipeline;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.PrimitiveTopology;
import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Optional;
import net.minecraft.resources.Identifier;

/**
 * Distant Horizons' LODs, in the game's depth buffer.
 *
 * <p>Distant Horizons draws its LODs into its own colour and depth textures
 * and copies only the colour into the game's target. To everything that
 * reads the game's depth afterwards, the Vulkan layer's post chain included,
 * the LODs are sky. Temporal AA then reprojects them as infinitely far:
 * right for a turning camera, wrong for a walking one, so their history is
 * clipped away while you walk and builds up again when you stop, which shows
 * as a shimmer. Fog, ambient occlusion and light shafts treat them as sky
 * too.
 *
 * <p>So once the world is drawn, a full-screen pass writes Distant Horizons'
 * depth into the game's, re-expressed in the game's own depth range (both
 * are reversed-Z perspective depths: affine in 1/distance, one multiply-add
 * apart). The depth test keeps whatever the game drew nearer (where the two
 * overlap, at the edge of the render distance, a LOD nearer than the game's
 * terrain leaves its depth, but not its colour). LODs past the
 * game's own far plane, which its depth cannot tell from sky, stay sky.
 *
 * <p>{@code FERRIDIAN_DH_DEPTH=0} turns it off.
 */
public final class DhDepth {
    public static final boolean ENABLED = !"0".equals(System.getenv("FERRIDIAN_DH_DEPTH"));

    /**
     * The smallest game depth written. The ferrous pack's sky test is
     * {@code depth <= 2e-5}; a LOD this close to it would read as sky in one
     * pass and surface in another.
     */
    private static final float FLOOR = 4.0e-5f;

    private static final RenderPipeline PIPELINE = RenderPipeline.builder()
            .withLocation(Identifier.fromNamespaceAndPath("ferridian", "pipeline/dh_depth"))
            .withVertexShader(Identifier.fromNamespaceAndPath("ferridian", "core/dh_depth"))
            .withFragmentShader(Identifier.fromNamespaceAndPath("ferridian", "core/dh_depth"))
            .withBindGroupLayout(BindGroupLayout.builder()
                    .withUniform("FerridianDhDepth", UniformType.UNIFORM_BUFFER)
                    .withUniform("DhDepth", UniformType.COMBINED_IMAGE_SAMPLER)
                    .build())
            .withColorTargetState(new ColorTargetState(Optional.empty(), GpuFormat.RGBA8_UNORM, 0))
            .withDepthStencilState(new DepthStencilState(CompareOp.GREATER_THAN, true))
            .withPrimitiveTopology(PrimitiveTopology.TRIANGLES)
            .withCull(false)
            .build();

    private static GpuBuffer uniforms;
    private static boolean broken;
    private static boolean loggedFailure;
    private static boolean loggedFirst;
    private static GpuTextureView pending;
    private static float pendingDh22;
    private static float pendingDh23;
    private static float pendingMc22;
    private static float pendingMc23;

    private DhDepth() {}

    /**
     * When Distant Horizons copies its LODs into the game's colour target:
     * what {@link #flush} will need. {@code dhM22}/{@code dhM23} and {@code mcM22}/{@code mcM23} are the
     * depth row of each projection (row-major: z' = m22 z + m23).
     */
    public static void record(GpuTextureView dhDepth, float dhM22, float dhM23, float mcM22, float mcM23) {
        if (!ENABLED || broken || dhDepth == null) {
            return;
        }
        pending = dhDepth;
        pendingDh22 = dhM22;
        pendingDh23 = dhM23;
        pendingMc22 = mcM22;
        pendingMc23 = mcM23;
    }

    /**
     * Once the world is drawn, just before the post chain runs. Not sooner:
     * Distant Horizons copies its colour in before the game's terrain (LOD
     * depth there would z-fight the terrain drawn over it), and its own
     * fade between the game's terrain and the LODs, later in the frame,
     * finds the LODs where the game's depth is still sky.
     */
    public static void flush(RenderTarget main) {
        GpuTextureView dhDepth = pending;
        pending = null;
        if (dhDepth == null || broken) {
            return;
        }
        float dhM22 = pendingDh22;
        float dhM23 = pendingDh23;
        float mcM22 = pendingMc22;
        float mcM23 = pendingMc23;
        // Reversed-Z, zero-to-one depth has m22, m23 > 0; anything else is a
        // convention this conversion does not cover.
        if (!(dhM22 > 0.0f && dhM23 > 0.0f && mcM22 > 0.0f && mcM23 > 0.0f)) {
            return;
        }
        if (main.getDepthTextureView() == null
                || dhDepth.getWidth(0) != main.getDepthTextureView().getWidth(0)
                || dhDepth.getHeight(0) != main.getDepthTextureView().getHeight(0)) {
            return;
        }
        CompiledRenderPipeline compiled;
        try {
            compiled = RenderSystem.getCompiledPipelineNullable(PIPELINE);
        } catch (RuntimeException error) {
            compiled = null;
        }
        if (compiled == null) {
            broken = true;
            if (!loggedFailure) {
                loggedFailure = true;
                System.err.println("[ferridian] Distant Horizons depth shader (ferridian:core/dh_depth) missing or"
                        + " failed to compile; LODs stay sky to the post chain");
            }
            return;
        }
        // A reversed-Z depth is d = m23 / dist - m22, so the distance from
        // DH's is dist = m23_dh / (d_dh + m22_dh), and the game's depth for
        // it is m23_mc / dist - m22_mc: scale * d_dh + offset.
        float scale = mcM23 / dhM23;
        float offset = scale * dhM22 - mcM22;
        if (uniforms == null) {
            uniforms = RenderSystem.getDevice().createBuffer(
                    () -> "Ferridian DH depth", GpuBuffer.USAGE_UNIFORM | GpuBuffer.USAGE_COPY_DST, 16);
        }
        ByteBuffer data = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder());
        data.putFloat(scale).putFloat(offset).putFloat(FLOOR).putFloat(0.0f).flip();
        RenderSystem.getDevice().createCommandEncoder().writeToBuffer(uniforms.slice(), data);

        RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> "Ferridian DH depth")
                .withColorAttachment(main.getColorTextureView())
                .withDepthAttachment(main.getDepthTextureView())
                .build();
        try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor)) {
            pass.setPipeline(compiled);
            pass.setUniform("FerridianDhDepth", uniforms);
            pass.setUniform("DhDepth", dhDepth, RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST, false));
            pass.draw(3, 1, 0, 0);
        }
        if (!loggedFirst) {
            loggedFirst = true;
            System.out.println("[ferridian] writing Distant Horizons' LOD depth into the game's (scale " + scale
                    + ", offset " + offset + ")");
        }
    }

    /** A resource reload may have fixed the shader. */
    public static void forgetFailure() {
        broken = false;
    }
}
