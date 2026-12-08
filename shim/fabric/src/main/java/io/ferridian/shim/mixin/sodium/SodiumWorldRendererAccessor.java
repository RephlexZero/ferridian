package io.ferridian.shim.mixin.sodium;

import net.caffeinemc.mods.sodium.client.render.SodiumWorldRenderer;
import net.caffeinemc.mods.sodium.client.render.chunk.RenderSectionManager;
import net.caffeinemc.mods.sodium.client.render.chunk.UniformBufferManager;
import net.caffeinemc.mods.sodium.client.util.FogParameters;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** What the shadow pass needs to draw Sodium's chunks from its own section list. */
@Mixin(value = SodiumWorldRenderer.class, remap = false)
public interface SodiumWorldRendererAccessor {
    @Accessor("renderSectionManager")
    RenderSectionManager ferridian$renderSectionManager();

    @Accessor("uniformBufferManager")
    UniformBufferManager ferridian$uniformBufferManager();

    @Accessor("lastFogParameters")
    FogParameters ferridian$lastFogParameters();
}
