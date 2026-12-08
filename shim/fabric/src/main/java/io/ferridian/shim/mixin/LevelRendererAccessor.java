package io.ferridian.shim.mixin;

import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.ViewArea;
import net.minecraft.client.renderer.chunk.SectionRenderDispatcher;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(LevelRenderer.class)
public interface LevelRendererAccessor {
    @Accessor("visibleSections")
    ObjectArrayList<SectionRenderDispatcher.RenderSection> ferridian$visibleSections();

    @Accessor("usingMultiDrawIndirectForTerrain")
    boolean ferridian$usingMultiDrawIndirectForTerrain();

    @Accessor("viewArea")
    ViewArea ferridian$viewArea();
}
