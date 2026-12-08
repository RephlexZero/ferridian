package io.ferridian.shim.mixin;

import io.ferridian.shim.render.PbrAtlases;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import net.minecraft.client.renderer.texture.SpriteLoader;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.metadata.MetadataSectionType;
import net.minecraft.server.packs.resources.ResourceManager;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Once the block atlas is stitched, read its labPBR companions on the same
 * worker pool, before the reload waits to upload: see {@link PbrAtlases}.
 */
@Mixin(SpriteLoader.class)
public abstract class SpriteLoaderMixin {
    @Shadow
    @Final
    private Identifier location;

    @Inject(method = "loadAndStitch", at = @At("RETURN"), cancellable = true)
    private void ferridian$loadPbr(
            ResourceManager manager,
            Identifier atlasInfoLocation,
            int maxMipmapLevels,
            Executor taskExecutor,
            Set<MetadataSectionType<?>> additionalMetadata,
            CallbackInfoReturnable<CompletableFuture<SpriteLoader.Preparations>> cir) {
        if (!PbrAtlases.ENABLED || !TextureAtlas.LOCATION_BLOCKS.equals(location)) {
            return;
        }
        cir.setReturnValue(cir.getReturnValue().thenApplyAsync(stitch -> {
            PbrAtlases.INSTANCE.prepare(manager, stitch);
            return stitch;
        }, taskExecutor));
    }
}
