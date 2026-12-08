package io.ferridian.shim.mixin.sodium;

import net.caffeinemc.mods.sodium.client.checks.ResourcePackScanner;
import net.minecraft.server.packs.PackResources;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Sodium warns about resource packs that replace terrain shaders, because
 * its renderer ignores vanilla's. Ferridian's mounted shader pack replaces
 * them on purpose and overrides Sodium's chunk shader too, so it is not
 * reported (a red error at every reload for a working setup).
 */
@Mixin(value = ResourcePackScanner.class, remap = false)
public abstract class ResourcePackScannerMixin {
    @Inject(method = "isExternalResourcePack", at = @At("HEAD"), cancellable = true)
    private static void ferridian$skipShaderPack(PackResources pack, CallbackInfoReturnable<Boolean> cir) {
        if (pack.packId().startsWith("ferridian:")) {
            cir.setReturnValue(false);
        }
    }
}
