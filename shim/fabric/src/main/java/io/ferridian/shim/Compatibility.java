package io.ferridian.shim;

import io.ferridian.shim.client.ShaderPackManager;
import net.fabricmc.loader.api.FabricLoader;

/**
 * Mods that change what Ferridian can do, detected at startup. Each one is
 * logged, and the ones a player would notice get a line on the shader pack
 * screen; none of them stops the game from starting.
 *
 * <p>The compatibility table in {@code docs/src/players/compatibility.md}
 * is the player-facing version of this list, and records what was tested.
 */
final class Compatibility {
    private Compatibility() {}

    static void check() {
        FabricLoader loader = FabricLoader.getInstance();
        if (loader.isModLoaded("sodium")) {
            // Sodium draws terrain with its own chunk renderer and its own
            // shader (sodium:blocks/block_layer_opaque). The shim extends
            // that pipeline like vanilla's terrain, tags Sodium's meshes with
            // material ids, and has Sodium draw its chunks into the shadow
            // map (render/SodiumBridge). A pack supports Sodium by overriding
            // Sodium's shader; one that doesn't gets Sodium's vanilla-looking
            // terrain under its lit sky, entities and post chain.
            System.out.println("[ferridian] Sodium is installed: terrain through Sodium's chunk renderer");
        }
        if (loader.isModLoaded("iris")) {
            String notice = "Iris is installed: use one shader mod at a time.";
            ShaderPackManager.INSTANCE.setCompatibilityNotice(notice);
            System.out.println("[ferridian] " + notice);
        }
    }
}
