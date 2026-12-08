package io.ferridian.shim.mixin;

import com.llamalad7.mixinextras.sugar.Local;
import com.mojang.blaze3d.vertex.BufferBuilder;
import io.ferridian.shim.render.Materials;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;

/** Stamps the current block's material into chunk vertices' light (see {@link Materials}). */
@Mixin(BufferBuilder.class)
public abstract class BufferBuilderMixin {
    @ModifyVariable(method = "addVertex(FFFIFFIIFFF)V", at = @At("HEAD"), argsOnly = true, ordinal = 2)
    private int ferridian$tagLight(int lightCoords, @Local(argsOnly = true, ordinal = 1) float y) {
        return Materials.tag(lightCoords, y);
    }
}
