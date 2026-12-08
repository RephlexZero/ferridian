package io.ferridian.shim.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import com.mojang.renderpearl.api.commands.RenderPass;
import io.ferridian.shim.render.FerridianRenderer;
import io.ferridian.shim.render.SceneCopy;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import org.spongepowered.asm.mixin.Final;
import org.objectweb.asm.Opcodes;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(LevelRenderer.class)
public abstract class LevelRendererMixin {
    @Shadow
    @Final
    private LevelRenderState levelRenderState;

    @Inject(method = "render", at = @At("HEAD"))
    private void ferridian$beginLevel(CallbackInfo ci) {
        FerridianRenderer.INSTANCE.beginLevel(levelRenderState, levelRenderState.cameraRenderState);
    }

    /**
     * Entity and block entity shadow casters: before the level submits its
     * own features, which empties the render-state lists.
     */
    @Inject(method = "submitFeatures", at = @At("HEAD"))
    private void ferridian$renderEntityShadows(CallbackInfo ci) {
        FerridianRenderer.INSTANCE.renderEntityShadows(levelRenderState);
    }

    /**
     * Once the frame has decided between multi-draw-indirect and separate
     * draws, but before it prepares its own chunk draws: the shadow pass must
     * use the same path (the two share one per-frame section buffer, which
     * switching paths closes), and must record before the main pass's data
     * goes into it.
     */
    @Inject(
            method = "render",
            at = @At(
                    value = "FIELD",
                    target = "Lnet/minecraft/client/renderer/LevelRenderer;usingMultiDrawIndirectForTerrain:Z",
                    opcode = Opcodes.PUTFIELD,
                    shift = At.Shift.AFTER))
    private void ferridian$renderShadows(CallbackInfo ci) {
        FerridianRenderer.INSTANCE.renderShadows((LevelRenderer) (Object) this);
    }

    /**
     * Classic transparency draws solid and translucent geometry in one
     * "Main" pass, and the opaque scene cannot be copied from inside it.
     * Hold the translucent half back; it runs in its own pass once the copy
     * is done (below). See {@link SceneCopy}.
     */
    @WrapOperation(
            method = "lambda$addMainPass$0",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/LevelRenderer;executeClassicTransparency(Lnet/minecraft/client/renderer/chunk/ChunkSectionsToRender;Lnet/minecraft/client/renderer/feature/FeatureRenderDispatcher$PreparedFrame;Lcom/mojang/renderpearl/api/commands/RenderPass;)V"))
    private void ferridian$deferClassicTransparency(
            LevelRenderer self,
            ChunkSectionsToRender sections,
            FeatureRenderDispatcher.PreparedFrame featureFrame,
            RenderPass renderPass,
            Operation<Void> original) {
        if (SceneCopy.INSTANCE.active()) {
            SceneCopy.INSTANCE.deferTranslucent(pass -> original.call(self, sections, featureFrame, pass));
        } else {
            original.call(self, sections, featureFrame, renderPass);
        }
    }

    /** "Main" (or "Solid") has closed: copy the opaque scene and run the held-back translucent half. */
    @Inject(
            method = "lambda$addMainPass$0",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/LevelRenderer;executeOutline(Lnet/minecraft/client/renderer/feature/FeatureRenderDispatcher$PreparedFrame;)V"))
    private void ferridian$translucentAfterCopy(CallbackInfo ci) {
        SceneCopy.INSTANCE.runDeferredTranslucent(Minecraft.getInstance().gameRenderer.mainRenderTarget());
    }

    /** Improved transparency: the solid pass is already closed when the OIT stages begin. */
    @Inject(method = "executeOit", at = @At("HEAD"))
    private void ferridian$copyBeforeOit(CallbackInfo ci) {
        if (SceneCopy.INSTANCE.active()) {
            SceneCopy.INSTANCE.copy(Minecraft.getInstance().gameRenderer.mainRenderTarget());
        }
    }
}
