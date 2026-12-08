package io.ferridian.shim.mixin;

import io.ferridian.shim.render.CaptureDriver;
import io.ferridian.shim.render.FerridianRenderer;
import net.minecraft.client.Camera;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.client.renderer.extract.LevelExtractor;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Entities the camera skipped that can still cast a shadow into view; and a
 * capture's frozen game time.
 */
@Mixin(LevelExtractor.class)
public abstract class LevelExtractorMixin {
    @Shadow
    private ClientLevel level;

    @Shadow
    @Final
    private LevelRenderState levelRenderState;

    /**
     * A capture draws the clouds (and the cloud shadows, and the game's own
     * GameTime uniform) at one fixed time, not wherever the world's tick
     * count has got to after a load of varying length.
     */
    @Inject(method = "extract", at = @At("TAIL"))
    private void ferridian$freezeForCapture(DeltaTracker deltaTracker, Camera camera, float worldPartialTicks, CallbackInfo ci) {
        if (CaptureDriver.frozen()) {
            levelRenderState.gameTime = CaptureDriver.FROZEN_GAME_TIME;
        }
    }

    @Inject(method = "extractVisibleEntities", at = @At("TAIL"))
    private void ferridian$extractShadowCasters(
            Camera camera, Frustum frustum, DeltaTracker deltaTracker, LevelRenderState output, CallbackInfo ci) {
        FerridianRenderer renderer = FerridianRenderer.INSTANCE;
        renderer.entityShadows().extractShadowOnly(
                (LevelExtractor) (Object) this, level, camera, frustum, deltaTracker, renderer.shadowsActive(),
                renderer.frame().shadowLightDirection);
    }
}
