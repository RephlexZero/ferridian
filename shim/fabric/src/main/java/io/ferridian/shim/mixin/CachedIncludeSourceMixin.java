package io.ferridian.shim.mixin;

import com.llamalad7.mixinextras.sugar.Local;
import com.mojang.renderpearl.api.pipeline.ShaderSource;
import io.ferridian.shim.client.ShaderPackManager;
import net.minecraft.resources.Identifier;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;

/**
 * Writes the player's shader options into the pack's {@code settings.glsl}
 * as the game loads it: every shader that includes it compiles with the
 * chosen {@code #define}s, and the pack's file on disk is never touched.
 */
@Mixin(ShaderSource.CachedIncludeSource.class)
public abstract class CachedIncludeSourceMixin {
    @ModifyVariable(method = "create", at = @At("HEAD"), argsOnly = true, ordinal = 0)
    private static String ferridian$applyOptions(String source, @Local(argsOnly = true) Identifier id) {
        return ShaderPackManager.INSTANCE.rewriteInclude(id.toString(), source);
    }
}
