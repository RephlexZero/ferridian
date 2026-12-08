package io.ferridian.shim.mixin;

import com.mojang.renderpearl.api.pipeline.ShaderSource;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import com.mojang.renderpearl.backend.api.SpvModule;
import com.mojang.renderpearl.frontend.shaders.GlslCompiler;
import io.ferridian.shim.render.dev.ShaderErrors;
import net.minecraft.client.renderer.ShaderDefines;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Notes which stage is compiling on this thread, so a compile error can be
 * pinned to {@code terrain.fsh} rather than just {@code core/terrain}
 * (shaderc names the shader by id, without its stage). Dev tooling only.
 */
@Mixin(GlslCompiler.class)
public abstract class GlslCompilerMixin {
    @Inject(method = "compileToSpv", at = @At("HEAD"))
    private void ferridian$stage(
            String name,
            String source,
            ShaderType type,
            ShaderDefines defines,
            ShaderSource shaderSource,
            CallbackInfoReturnable<SpvModule> cir) {
        ShaderErrors.compiling(type);
    }
}
