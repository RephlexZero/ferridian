package io.ferridian.shim.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import io.ferridian.shim.render.Materials;
import net.minecraft.client.renderer.block.BlockAndTintGetter;
import net.minecraft.client.renderer.block.BlockQuadOutput;
import net.minecraft.client.renderer.block.FluidRenderer;
import net.minecraft.client.renderer.block.ModelBlockRenderer;
import net.minecraft.client.renderer.block.dispatch.BlockStateModel;
import net.minecraft.client.renderer.chunk.SectionCompiler;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;

/** Tells {@link Materials} which block each chunk vertex belongs to. */
@Mixin(SectionCompiler.class)
public abstract class SectionCompilerMixin {
    @WrapOperation(
            method = "compile",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/block/ModelBlockRenderer;tesselateBlock"))
    private void ferridian$tagBlock(
            ModelBlockRenderer renderer,
            BlockQuadOutput output,
            float x,
            float y,
            float z,
            BlockAndTintGetter level,
            BlockPos pos,
            BlockState state,
            BlockStateModel model,
            long seed,
            Operation<Void> original) {
        if (!Materials.enabled()) {
            original.call(renderer, output, x, y, z, level, pos, state, model, seed);
            return;
        }
        Materials.begin(state, y);
        try {
            original.call(renderer, output, x, y, z, level, pos, state, model, seed);
        } finally {
            Materials.end();
        }
    }

    @WrapOperation(
            method = "compile",
            at = @At(value = "INVOKE", target = "Lnet/minecraft/client/renderer/block/FluidRenderer;tesselate"))
    private void ferridian$tagFluid(
            FluidRenderer renderer,
            BlockAndTintGetter level,
            BlockPos pos,
            FluidRenderer.Output output,
            BlockState state,
            FluidState fluid,
            Operation<Void> original) {
        if (!Materials.enabled()) {
            original.call(renderer, level, pos, output, state, fluid);
            return;
        }
        Materials.beginFluid(fluid, SectionPos.sectionRelative(pos.getY()));
        try {
            original.call(renderer, level, pos, output, state, fluid);
        } finally {
            Materials.end();
        }
    }
}
