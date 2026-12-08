package io.ferridian.shim.mixin;

import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.frontend.FrontendCommandEncoder;
import io.ferridian.shim.render.FerridianRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Every render pass the game opens gets the Ferridian uniform block and
 * shadow map bound by name. Passes whose pipelines do not declare them ignore
 * the names, so this is safe for GUI and post passes too.
 */
@Mixin(FrontendCommandEncoder.class)
public abstract class FrontendCommandEncoderMixin {
    @Inject(
            method = "createRenderPass(Lcom/mojang/renderpearl/api/commands/RenderPassDescriptor;)Lcom/mojang/renderpearl/api/commands/RenderPass;",
            at = @At("RETURN"))
    private void ferridian$bindUniforms(RenderPassDescriptor descriptor, CallbackInfoReturnable<RenderPass> cir) {
        FerridianRenderer.INSTANCE.bindTo(cir.getReturnValue());
    }
}
