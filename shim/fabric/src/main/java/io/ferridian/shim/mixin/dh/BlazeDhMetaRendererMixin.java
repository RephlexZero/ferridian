package io.ferridian.shim.mixin.dh;

import com.seibel.distanthorizons.common.render.blaze.BlazeDhMetaRenderer;
import com.seibel.distanthorizons.core.render.RenderParams;
import io.ferridian.shim.render.DhDepth;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Distant Horizons' LOD depth, into the game's depth buffer: see {@link DhDepth}. */
@Mixin(value = BlazeDhMetaRenderer.class, remap = false)
public abstract class BlazeDhMetaRendererMixin {
    @Shadow
    @Final
    public com.seibel.distanthorizons.common.render.blaze.wrappers.texture.BlazeTextureWrapper dhDepthTextureWrapper;

    @Inject(method = "copyToMcTexture", at = @At("TAIL"))
    private void ferridian$writeDepth(RenderParams params, CallbackInfo ci) {
        DhDepth.record(
                dhDepthTextureWrapper.getTextureView(),
                params.dhProjectionMatrix.m22,
                params.dhProjectionMatrix.m23,
                params.mcProjectionMatrix.m22,
                params.mcProjectionMatrix.m23);
    }
}
