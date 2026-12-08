package io.ferridian.shim.mixin;

import com.mojang.renderpearl.frontend.shaders.PipelineBuilder;
import io.ferridian.shim.render.dev.ShaderErrors;
import org.slf4j.Logger;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * Captures the game's own shader compile errors where it logs them (it
 * catches the exception and only logs), for the dev overlay and the
 * {@code ferridian} CLI. The log line itself is unchanged.
 */
@Mixin(PipelineBuilder.class)
public abstract class PipelineBuilderMixin {
    @Redirect(
            method = "generateBackendCreateInfo",
            at = @At(
                    value = "INVOKE",
                    target = "Lorg/slf4j/Logger;error(Ljava/lang/String;Ljava/lang/Object;Ljava/lang/Object;)V",
                    remap = false))
    private void ferridian$captureCompileError(Logger logger, String format, Object first, Object second) {
        logger.error(format, first, second);
        ShaderErrors.record(first, second);
    }
}
