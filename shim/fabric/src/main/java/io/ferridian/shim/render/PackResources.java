package io.ferridian.shim.render;

import io.ferridian.shim.client.ShaderPackManager;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;
import java.util.function.Consumer;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.network.chat.Component;
import net.minecraft.server.packs.PackLocationInfo;
import net.minecraft.server.packs.PackSelectionConfig;
import net.minecraft.server.packs.PackType;
import net.minecraft.server.packs.PathPackResources;
import net.minecraft.server.packs.repository.Pack;
import net.minecraft.server.packs.repository.PackSource;
import net.minecraft.server.packs.repository.RepositorySource;

/**
 * Mounts the selected pack's {@code resourcepack/} directory (its geometry
 * shaders: GLSL core-shader overrides compiled by the game itself) as a
 * required, top-priority resource pack. Which pack, if any, is
 * {@link ShaderPackManager}'s call: the shader pack screen switches it and
 * reloads resources, and a pack whose shaders fail to compile is unmounted.
 *
 * <p>It is mounted straight from the pack's source tree, so the edit loop for
 * a geometry shader is: save the file, press F3+T (or R) in game. A dev
 * launch's pack is {@code FERRIDIAN_RESOURCEPACK} if set, else
 * {@code resourcepack/} beside the built pack directory {@code FERRIDIAN_PACK}
 * points at (see {@code PackRegistry.developmentPack}).
 */
public final class PackResources implements RepositorySource {
    public static final String PACK_ID = "ferridian:pack";
    public static final String SHIM_PACK_ID = "ferridian:shim";

    private PackResources() {}

    /** The selected shader pack's {@code resourcepack/}, if shaders are on and it loaded. */
    public static Optional<Path> locate() {
        return ShaderPackManager.INSTANCE.mountedResourcePack();
    }

    /** Whether the mounted pack replaces the given core shader (e.g. {@code "sky"}). */
    public static boolean overrides(String coreShader) {
        return OVERRIDES.computeIfAbsent(coreShader, name -> locate()
                .map(root -> Files.isRegularFile(root.resolve("assets/minecraft/shaders/core/" + name + ".fsh")))
                .orElse(false));
    }

    /** Cleared on resource reload, so adding an override takes effect on F3+T. */
    public static void forgetOverrides() {
        OVERRIDES.clear();
        mounted = locate().isPresent();
        Materials.refresh();
    }

    /**
     * Whether a pack's geometry stage is loaded, as of the last resource
     * reload. With shaders off nothing samples the shadow map, so it is not
     * drawn.
     */
    public static boolean mounted() {
        return mounted;
    }

    private static volatile boolean mounted = locate().isPresent();

    private static final java.util.Map<String, Boolean> OVERRIDES = new java.util.concurrent.ConcurrentHashMap<>();

    public static RepositorySource create() {
        return new PackResources();
    }

    @Override
    public void loadPacks(Consumer<Pack> output) {
        shimAssets().ifPresent(output);
        Optional<Path> root = locate();
        if (root.isEmpty()) {
            return;
        }
        PackLocationInfo location = new PackLocationInfo(
                PACK_ID,
                Component.literal("Ferridian pack shaders"),
                PackSource.BUILT_IN,
                Optional.empty());
        Pack pack = Pack.readMetaAndCreate(
                location,
                new PathPackResources.PathResourcesSupplier(root.get()),
                PackType.CLIENT_RESOURCES,
                new PackSelectionConfig(true, Pack.Position.TOP, false));
        if (pack != null) {
            output.accept(pack);
        } else {
            System.err.println("[ferridian] " + root.get() + " is not a loadable resource pack (check pack.mcmeta)");
        }
    }

    /**
     * The shim's own assets (the shader keys' names). Fabric Loader alone does
     * not mount mod assets (Fabric API would), so mount them here as a
     * required, bottom-priority pack.
     */
    private static Optional<Pack> shimAssets() {
        return FabricLoader.getInstance().getModContainer("ferridian-shim").stream()
                .flatMap(container -> container.getRootPaths().stream())
                .filter(root -> Files.isRegularFile(root.resolve("pack.mcmeta"))
                        && Files.isDirectory(root.resolve("assets/ferridian/lang")))
                .findFirst()
                .map(root -> Pack.readMetaAndCreate(
                        new PackLocationInfo(SHIM_PACK_ID, Component.literal("Ferridian"), PackSource.BUILT_IN,
                                Optional.empty()),
                        new PathPackResources.PathResourcesSupplier(root),
                        PackType.CLIENT_RESOURCES,
                        new PackSelectionConfig(true, Pack.Position.BOTTOM, false)));
    }
}
