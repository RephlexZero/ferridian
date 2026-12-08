package io.ferridian.shim.mixin.sodium;

import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import io.ferridian.shim.render.SodiumBridge;
import net.caffeinemc.mods.sodium.client.render.chunk.ShaderChunkRenderer;
import net.caffeinemc.mods.sodium.client.render.chunk.terrain.TerrainRenderPass;
import net.minecraft.client.renderer.oit.OitStage;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * While Ferridian draws Sodium's chunks into the shadow map, Sodium's
 * renderer draws them with the shadow caster pipeline instead of its own.
 */
@Mixin(value = ShaderChunkRenderer.class, remap = false)
public abstract class ShaderChunkRendererMixin {
    @Inject(method = "compileProgram", at = @At("HEAD"), cancellable = true)
    private void ferridian$shadowProgram(TerrainRenderPass pass, OitStage stage, CallbackInfoReturnable<RenderPipeline> cir) {
        RenderPipeline shadow = SodiumBridge.shadowPipelineFor(pass);
        if (shadow != null) {
            cir.setReturnValue(shadow);
        }
    }
}
