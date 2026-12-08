package io.ferridian.shim.mixin;

import io.ferridian.shim.client.FerridianKeys;
import java.util.Arrays;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Options;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Adds the shader keys to the controls screen (and options.txt) the way
 * Fabric API's key registry would, without depending on Fabric API.
 */
@Mixin(Options.class)
public abstract class OptionsMixin {
    @Mutable
    @Final
    @Shadow
    public KeyMapping[] keyMappings;

    @Inject(method = "load", at = @At("HEAD"))
    private void ferridian$addKeys(CallbackInfo ci) {
        if (Arrays.asList(keyMappings).contains(FerridianKeys.TOGGLE)) {
            return;
        }
        KeyMapping[] extended = Arrays.copyOf(keyMappings, keyMappings.length + FerridianKeys.ALL.length);
        System.arraycopy(FerridianKeys.ALL, 0, extended, keyMappings.length, FerridianKeys.ALL.length);
        keyMappings = extended;
    }
}
