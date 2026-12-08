package io.ferridian.shim.mixin;

import io.ferridian.shim.render.FerridianRenderer;
import net.minecraft.client.renderer.ShaderManager;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ShaderManager.class)
public abstract class ShaderManagerMixin {
    @Inject(method = "apply", at = @At("TAIL"))
    private void ferridian$reloaded(CallbackInfo ci) {
        FerridianRenderer.INSTANCE.onShadersReloaded();
    }
}
