package io.ferridian.shim.mixin.sodium;

import com.llamalad7.mixinextras.injector.ModifyExpressionValue;
import io.ferridian.shim.render.Materials;
import net.caffeinemc.mods.sodium.client.render.chunk.vertex.builder.ChunkMeshBufferBuilder;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;

/**
 * Carries the block's material id in the spare high bits (3..7) of the
 * material byte Sodium writes with every chunk vertex. Sodium's own bits
 * (mipmapping, alpha cutoff) are 0..2 and stay as they were.
 */
@Mixin(value = ChunkMeshBufferBuilder.class, remap = false)
public abstract class ChunkMeshBufferBuilderMixin {
    @ModifyVariable(
            method = "push([Lnet/caffeinemc/mods/sodium/client/render/chunk/vertex/format/ChunkVertexEncoder$Vertex;I)V",
            at = @At("HEAD"),
            argsOnly = true)
    private int ferridian$tagMaterial(int material) {
        return material | Materials.sodiumBits();
    }

    /** Translucent quads re-written by the sorter keep the id they were meshed with. */
    @ModifyExpressionValue(
            method = "writeExternal",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/caffeinemc/mods/sodium/client/render/chunk/terrain/material/Material;bits()I"))
    private int ferridian$tagExternal(int material) {
        return material | Materials.sodiumExternalBits();
    }
}
