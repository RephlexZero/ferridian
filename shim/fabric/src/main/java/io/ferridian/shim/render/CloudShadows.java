package io.ferridian.shim.render;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import net.minecraft.client.CloudStatus;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.resources.Identifier;
import net.minecraft.util.ARGB;
import net.minecraft.world.phys.Vec3;
import org.joml.Vector4f;

/**
 * Where the vanilla cloud layer is, for packs that cast its shadow: the
 * cloud texture as {@code FerridianClouds} and {@code CloudParams} to place
 * it, with the same arithmetic {@code CloudRenderer.prepare} draws the
 * clouds with, so a shadow sits under the cloud that casts it.
 *
 * <p>Each texel of {@code clouds.png} is one 12-block cell; the layer
 * drifts +X at 0.03 blocks a tick and is offset 3.96 blocks in Z. {@code
 * params.xy} is the camera's position on the texture in blocks, wrapped to
 * it in doubles (so a float keeps its precision anywhere in the world);
 * {@code z} the layer's bottom relative to the camera; {@code w} its
 * opacity, 0 whenever the game draws no clouds (option off, a dimension
 * without them, or no texture).
 */
final class CloudShadows {
    private static final Identifier TEXTURE = Identifier.withDefaultNamespace("textures/environment/clouds.png");
    private static final double CELL_BLOCKS = 12.0;
    private static final long TICKS_PER_CELL = 400L;

    final Vector4f params = new Vector4f();
    private GpuTextureView view;
    private boolean loggedFailure;

    void update(Minecraft minecraft, LevelRenderState level, FrameState frame) {
        params.set(0.0f);
        view = null;
        int alpha = ARGB.alpha(level.cloudColor);
        if (frame.dimension != 0.0f || alpha == 0 || minecraft.options.getCloudStatus() == CloudStatus.OFF) {
            return;
        }
        try {
            view = minecraft.getTextureManager().getTexture(TEXTURE).getTextureView();
        } catch (RuntimeException error) {
            if (!loggedFailure) {
                loggedFailure = true;
                System.err.println("[ferridian] no cloud texture for cloud shadows: " + error.getMessage());
            }
            return;
        }
        GpuTexture texture = view.texture();
        int width = texture.getWidth(0);
        int height = texture.getHeight(0);
        // As CloudRenderer.prepare: the float offset first, then doubles.
        float offset = (float) (level.gameTime % (width * TICKS_PER_CELL)) + level.worldPartialTicks;
        Vec3 camera = frame.cameraPosition;
        double x = camera.x + offset * 0.030000001f;
        double z = camera.z + 3.96f;
        double widthBlocks = width * CELL_BLOCKS;
        double heightBlocks = height * CELL_BLOCKS;
        x -= Math.floor(x / widthBlocks) * widthBlocks;
        z -= Math.floor(z / heightBlocks) * heightBlocks;
        params.set((float) x, (float) z, (float) (level.cloudHeight - camera.y), alpha / 255.0f);
    }

    /** Binds the cloud texture, or {@code fallback} (with opacity 0 in the params) when there is none. */
    void bindTo(RenderPass pass, GpuTextureView fallback) {
        GpuTextureView bound = view != null && !view.isClosed() ? view : fallback;
        pass.setUniform("FerridianClouds", bound, RenderSystem.getSamplerCache().getRepeat(FilterMode.LINEAR));
    }
}
