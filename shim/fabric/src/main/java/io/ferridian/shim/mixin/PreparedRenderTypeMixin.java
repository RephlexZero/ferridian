package io.ferridian.shim.mixin;

import com.mojang.renderpearl.api.commands.RenderPass;
import io.ferridian.shim.render.EntityShadows;
import net.minecraft.client.renderer.StagedVertexBuffer;
import net.minecraft.client.renderer.oit.OitStage;
import net.minecraft.client.renderer.rendertype.PreparedRenderType;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Every feature draw (entity models, items, block models) ends here. While
 * the entity shadow pass executes, it goes to the shadow caster instead of
 * its own pipeline; the rest of the time this does nothing.
 */
@Mixin(PreparedRenderType.class)
public abstract class PreparedRenderTypeMixin {
    @Inject(method = "drawFromBuffer", at = @At("HEAD"), cancellable = true)
    private void ferridian$castShadow(StagedVertexBuffer.ExecuteInfo info, RenderPass renderPass, CallbackInfo ci) {
        if (EntityShadows.capturing()) {
            EntityShadows.draw((PreparedRenderType) (Object) this, info, renderPass);
            ci.cancel();
        }
    }

    @Inject(method = "drawFromBufferOit", at = @At("HEAD"), cancellable = true)
    private void ferridian$castShadowOit(
            StagedVertexBuffer.ExecuteInfo info, OitStage stage, RenderPass renderPass, CallbackInfo ci) {
        if (EntityShadows.capturing()) {
            EntityShadows.draw((PreparedRenderType) (Object) this, info, renderPass);
            ci.cancel();
        }
    }
}
