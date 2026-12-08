package io.ferridian.shim.mixin.sodium;

import io.ferridian.shim.render.Materials;
import java.nio.ByteBuffer;
import net.caffeinemc.mods.sodium.client.model.quad.properties.ModelQuadFacing;
import net.caffeinemc.mods.sodium.client.render.chunk.translucent_sorting.quad.FullTQuad;
import net.caffeinemc.mods.sodium.client.render.chunk.vertex.builder.ChunkMeshBufferBuilder;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * A translucent quad Sodium keeps for re-sorting remembers its block's
 * material id, so the re-written vertices carry it too.
 */
@Mixin(value = FullTQuad.class, remap = false)
public abstract class FullTQuadMixin {
    @Unique
    private int ferridian$material;

    @Inject(method = "<init>", at = @At("RETURN"))
    private void ferridian$remember(ModelQuadFacing facing, int packedNormal, CallbackInfo ci) {
        ferridian$material = Materials.sodiumBits();
    }

    @Inject(method = "splittingCopy", at = @At("RETURN"))
    private static void ferridian$copy(FullTQuad quad, CallbackInfoReturnable<FullTQuad> cir) {
        ((FullTQuadMixin) (Object) cir.getReturnValue()).ferridian$material = ((FullTQuadMixin) (Object) quad).ferridian$material;
    }

    @Inject(method = "writeToBuffer", at = @At("HEAD"))
    private void ferridian$beginWrite(ChunkMeshBufferBuilder builder, ByteBuffer buffer, CallbackInfo ci) {
        Materials.setSodiumExternalBits(ferridian$material);
    }

    @Inject(method = "writeToBuffer", at = @At("RETURN"))
    private void ferridian$endWrite(ChunkMeshBufferBuilder builder, ByteBuffer buffer, CallbackInfo ci) {
        Materials.setSodiumExternalBits(0);
    }
}
