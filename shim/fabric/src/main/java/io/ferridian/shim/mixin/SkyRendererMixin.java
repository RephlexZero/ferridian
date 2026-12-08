package io.ferridian.shim.mixin;

import io.ferridian.shim.render.PackResources;
import net.minecraft.client.renderer.SkyRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * A pack that replaces the sky shader paints its own sunrise and sunset; the
 * game's translucent sunset fan drawn over it would double the glow.
 */
@Mixin(SkyRenderer.class)
public abstract class SkyRendererMixin {
    @Inject(method = "renderSunriseAndSunset", at = @At("HEAD"), cancellable = true)
    private void ferridian$skipSunsetFan(CallbackInfo ci) {
        if (PackResources.overrides("sky")) {
            ci.cancel();
        }
    }
}
