package io.ferridian.shim.mixin;

import net.minecraft.client.multiplayer.ClientLevel;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

@Mixin(ClientLevel.class)
public interface ClientLevelAccessor {
    /** Ticks left of a lightning flash; 0 with the Hide Lightning Flashes option on. */
    @Invoker("getSkyFlashTime")
    int ferridian$skyFlashTime();
}
