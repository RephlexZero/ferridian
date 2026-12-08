package io.ferridian.shim.mixin;

import com.llamalad7.mixinextras.sugar.Local;
import io.ferridian.shim.render.CaptureDriver;
import io.ferridian.shim.render.FerridianRenderer;
import io.ferridian.shim.render.FrameTimes;
import io.ferridian.shim.render.PackResources;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.world.level.dimension.DimensionType;
import org.joml.Matrix4f;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.ModifyArg;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(GameRenderer.class)
public abstract class GameRendererMixin {
    @Inject(method = "render", at = @At("HEAD"))
    private void ferridian$ensureResources(CallbackInfo ci) {
        FrameTimes.frame();
        CaptureDriver.frame(Minecraft.getInstance());
        FerridianRenderer.INSTANCE.ensureResources();
    }

    /**
     * The projection the level is drawn with: the camera's, plus view bob and
     * nausea. Caught just before it is uploaded (not at {@code
     * setProjectionMatrix}, whose argument is the buffer already written), so
     * the temporal-AA jitter applied to it in place reaches the world. The
     * hand's projection is a different matrix and is never touched.
     */
    @Inject(
            method = "renderLevel",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/ProjectionMatrixBuffer;getBuffer(Lorg/joml/Matrix4f;)"
                            + "Lcom/mojang/renderpearl/api/buffers/GpuBufferSlice;"))
    private void ferridian$captureProjection(CallbackInfo ci, @Local Matrix4f projectionMatrix) {
        FerridianRenderer.INSTANCE.captureProjection(projectionMatrix);
    }

    /** Captures: a {@code bob=} shot holds the camera mid-stride, as walking does. */
    @Inject(method = "bobView", at = @At("HEAD"))
    private void ferridian$captureBob(CameraRenderState camera, com.mojang.blaze3d.vertex.PoseStack pose, CallbackInfo ci) {
        float phase = CaptureDriver.bobPhase;
        if (phase >= 0.0f && camera.entityRenderState != null) {
            camera.entityRenderState.isPlayer = true;
            camera.entityRenderState.backwardsInterpolatedWalkDistance = phase;
            camera.entityRenderState.bob = 0.1f;
        }
    }

    /**
     * While a boss bar asks for world fog (the Ender Dragon's does) the game
     * skips the sky pass, so the fog it pulls in to 96 blocks meets the
     * clear colour. A pack that paints its own End sky (an override of
     * core/position_tex_color, see FerridianRenderer.END_SKY_PIPELINE)
     * fades its fog into that sky instead, so in the End it still gets one.
     */
    @ModifyArg(
            method = "renderLevel",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/LevelRenderer;render(Lcom/mojang/blaze3d/resource/GraphicsResourceAllocator;ZLnet/minecraft/client/renderer/state/level/CameraRenderState;Lcom/mojang/renderpearl/api/buffers/GpuBufferSlice;Lorg/joml/Vector4f;ZZ)V"),
            index = 5)
    private boolean ferridian$endSkyInBossFog(boolean shouldRenderSky) {
        if (shouldRenderSky) {
            return true;
        }
        Minecraft minecraft = Minecraft.getInstance();
        return minecraft.level != null
                && minecraft.level.dimensionType().skybox() == DimensionType.Skybox.END
                && PackResources.overrides("position_tex_color");
    }

    /** The world is fully drawn into the main target; hand, screen effects and GUI come next. */
    @Inject(
            method = "renderLevel",
            at = @At(value = "INVOKE", target = "Lnet/minecraft/client/renderer/GameRenderer;render3dHud"))
    private void ferridian$markComposite(CallbackInfo ci) {
        FerridianRenderer.INSTANCE.markComposite(((GameRenderer) (Object) this).mainRenderTarget());
    }
}
