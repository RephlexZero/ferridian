package io.ferridian.shim.mixin;

import io.ferridian.shim.render.CaptureDriver;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.WeatherEffectRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * A capture's rain and snow at one fixed time. Each column's streaks are
 * seeded by its position, so with the clock held they fall the same way
 * every run instead of wherever the world's tick count has got to.
 */
@Mixin(WeatherEffectRenderer.class)
public abstract class WeatherEffectRendererMixin {
    @Redirect(
            method = "extractRenderState",
            at = @At(value = "INVOKE", target = "Lnet/minecraft/client/multiplayer/ClientLevel;getGameTime()J"))
    private long ferridian$frozenWeatherTime(ClientLevel level) {
        return CaptureDriver.frozen() ? CaptureDriver.FROZEN_GAME_TIME : level.getGameTime();
    }

    @ModifyVariable(method = "extractRenderState", at = @At("HEAD"), argsOnly = true, ordinal = 0)
    private float ferridian$frozenWeatherPartialTick(float partialTick) {
        return CaptureDriver.frozen() ? 0.0f : partialTick;
    }
}
