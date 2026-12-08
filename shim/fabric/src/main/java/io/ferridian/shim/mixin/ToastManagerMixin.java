package io.ferridian.shim.mixin;

import io.ferridian.shim.render.dev.DevOverlay;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.toasts.ToastManager;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Draws the dev overlay last, over the HUD and any open screen. */
@Mixin(ToastManager.class)
public abstract class ToastManagerMixin {
    @Inject(method = "extractRenderState", at = @At("TAIL"))
    private void ferridian$devOverlay(GuiGraphicsExtractor graphics, CallbackInfo ci) {
        DevOverlay.render(graphics);
    }
}
