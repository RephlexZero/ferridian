package io.ferridian.shim.render;

import net.fabricmc.loader.api.FabricLoader;

/**
 * Whether Sodium draws the world. Kept free of Sodium's classes so callers
 * can check it without loading them; {@link SodiumBridge} does the work.
 */
public final class SodiumSupport {
    public static final boolean LOADED = FabricLoader.getInstance().isModLoaded("sodium");

    private SodiumSupport() {}
}
