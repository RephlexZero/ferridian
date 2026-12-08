package io.ferridian.shim.mixin;

import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import io.ferridian.shim.render.dev.DevDefines;
import net.minecraft.client.renderer.ShaderDefines;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Adds the dev channel's define overrides ({@code DEBUG_VIEW} from
 * {@code ferridian debug view} or F7) to Ferridian-extended pipelines. With
 * no overrides (always, outside {@code ferridian dev}) it returns the
 * pipeline's own defines untouched.
 */
@Mixin(RenderPipeline.class)
public abstract class RenderPipelineMixin {
    @Inject(method = "getShaderDefines", at = @At("RETURN"), cancellable = true)
    private void ferridian$devDefines(CallbackInfoReturnable<ShaderDefines> cir) {
        ShaderDefines base = cir.getReturnValue();
        ShaderDefines applied = DevDefines.apply(base);
        if (applied != base) {
            cir.setReturnValue(applied);
        }
    }
}
