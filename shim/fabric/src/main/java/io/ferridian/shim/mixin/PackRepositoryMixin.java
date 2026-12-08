package io.ferridian.shim.mixin;

import io.ferridian.shim.render.PackResources;
import java.util.Arrays;
import net.minecraft.client.resources.ClientPackSource;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.server.packs.repository.RepositorySource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;

/** Adds the active pack's geometry shaders to the client resource-pack repository. */
@Mixin(PackRepository.class)
public abstract class PackRepositoryMixin {
    @ModifyVariable(method = "<init>", at = @At("HEAD"), argsOnly = true)
    private static RepositorySource[] ferridian$addPackSource(RepositorySource[] sources) {
        boolean client = Arrays.stream(sources).anyMatch(source -> source instanceof ClientPackSource);
        if (!client) {
            return sources;
        }
        RepositorySource[] extended = Arrays.copyOf(sources, sources.length + 1);
        extended[sources.length] = PackResources.create();
        return extended;
    }
}
