package io.ferridian.shim.mixin;

import io.ferridian.shim.client.FerridianKeys;
import io.ferridian.shim.client.ShaderPackManager;
import io.ferridian.shim.render.CaptureDriver;
import io.ferridian.shim.render.dev.DevChannel;
import java.util.concurrent.CompletableFuture;
import net.minecraft.client.GameLoadCookie;
import net.minecraft.client.Minecraft;
import org.jspecify.annotations.Nullable;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(Minecraft.class)
public abstract class MinecraftMixin {
    @Shadow
    protected abstract CompletableFuture<Void> reloadResourcePacks(
            boolean isRecovery, @Nullable GameLoadCookie loadCookie);

    @Inject(method = "tick", at = @At("TAIL"))
    private void ferridian$tick(CallbackInfo ci) {
        Minecraft minecraft = (Minecraft) (Object) this;
        FerridianKeys.tick(minecraft);
        ShaderPackManager.INSTANCE.tick();
        CaptureDriver.tick(minecraft);
        DevChannel.tick(minecraft);
        io.ferridian.shim.render.BlockLights.INSTANCE.tick(minecraft);
    }

    @Inject(
            method = "reloadResourcePacks(ZLnet/minecraft/client/GameLoadCookie;)Ljava/util/concurrent/CompletableFuture;",
            at = @At("HEAD"))
    private void ferridian$reloadStarting(
            boolean isRecovery,
            @Nullable GameLoadCookie loadCookie,
            CallbackInfoReturnable<CompletableFuture<Void>> cir) {
        ShaderPackManager.INSTANCE.onResourceReloadStarting(isRecovery);
    }

    /**
     * A resource reload failed. Vanilla would drop every resource pack (or,
     * with none to drop, quit to the title screen); when the shader pack's
     * geometry stage was mounted it is the likely culprit, so unmount just
     * that and reload once more, the player's own packs untouched. It runs
     * as a recovery reload, as vanilla's rollback does: a non-recovery
     * reload requested under the failed reload's loading overlay is only
     * queued, and the queued one would clear the failure and retry the pack
     * forever; a recovery that fails too ends in vanilla's own abort.
     */
    @Inject(method = "rollbackResourcePacks", at = @At("HEAD"), cancellable = true)
    private void ferridian$fallBackToVanillaShaders(
            Throwable t, @Nullable GameLoadCookie loadCookie, CallbackInfo ci) {
        if (ShaderPackManager.INSTANCE.onResourceReloadFailed(t)) {
            ci.cancel();
            reloadResourcePacks(true, loadCookie);
        }
    }
}
