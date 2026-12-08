package io.ferridian.shim.mixin.sodium;

import io.ferridian.shim.render.Materials;
import net.caffeinemc.mods.sodium.client.model.color.ColorProvider;
import net.caffeinemc.mods.sodium.client.render.chunk.compile.buffers.ChunkModelBuilder;
import net.caffeinemc.mods.sodium.client.render.chunk.compile.pipeline.DefaultFluidRenderer;
import net.caffeinemc.mods.sodium.client.render.chunk.terrain.material.Material;
import net.caffeinemc.mods.sodium.client.render.chunk.translucent_sorting.TranslucentGeometryCollector;
import net.caffeinemc.mods.sodium.client.world.LevelSlice;
import net.minecraft.client.renderer.block.FluidModel;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Water and lava quads from Sodium's fluid renderer get their material ids. */
@Mixin(value = DefaultFluidRenderer.class, remap = false)
public abstract class DefaultFluidRendererMixin {
    @Inject(method = "render", at = @At("HEAD"))
    private void ferridian$begin(
            LevelSlice level,
            BlockState state,
            FluidState fluid,
            BlockPos pos,
            BlockPos offset,
            TranslucentGeometryCollector collector,
            ChunkModelBuilder builder,
            Material material,
            ColorProvider<FluidState> colors,
            FluidModel model,
            CallbackInfo ci) {
        if (Materials.enabled()) {
            Materials.beginFluid(fluid, pos.getY() & 15);
        }
    }

    @Inject(method = "render", at = @At("RETURN"))
    private void ferridian$end(
            LevelSlice level,
            BlockState state,
            FluidState fluid,
            BlockPos pos,
            BlockPos offset,
            TranslucentGeometryCollector collector,
            ChunkModelBuilder builder,
            Material material,
            ColorProvider<FluidState> colors,
            FluidModel model,
            CallbackInfo ci) {
        Materials.end();
    }
}
