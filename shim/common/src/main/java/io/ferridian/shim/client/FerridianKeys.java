package io.ferridian.shim.client;

import com.mojang.blaze3d.platform.InputConstants;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.resources.Identifier;

/**
 * The shader keys, in their own "Ferridian Shaders" category of the
 * controls screen (rebindable like any vanilla key):
 *
 * <ul>
 *   <li>K toggles shaders on and off;
 *   <li>R reloads the selected pack from disk;
 *   <li>J opens the shader pack screen (Iris's O is vanilla's friends key
 *       in 26.3).
 * </ul>
 *
 * Each loader adds {@link #ALL} to its key registry; {@link #tick} runs once
 * per client tick.
 */
public final class FerridianKeys {
    // SDL scancodes: K = 14, R = 21, J = 13 (none bound by vanilla 26.3).
    private static final int KEY_K = 14;
    private static final int KEY_R = 21;
    private static final int KEY_J = 13;

    public static final KeyMapping.Category CATEGORY =
            KeyMapping.Category.register(Identifier.fromNamespaceAndPath("ferridian", "shaders"));

    public static final KeyMapping TOGGLE =
            new KeyMapping("key.ferridian.toggle", InputConstants.Type.KEYBOARD, KEY_K, CATEGORY, 0);
    public static final KeyMapping RELOAD =
            new KeyMapping("key.ferridian.reload", InputConstants.Type.KEYBOARD, KEY_R, CATEGORY, 1);
    public static final KeyMapping OPEN =
            new KeyMapping("key.ferridian.packs", InputConstants.Type.KEYBOARD, KEY_J, CATEGORY, 2);

    public static final KeyMapping[] ALL = {TOGGLE, RELOAD, OPEN};

    private FerridianKeys() {}

    /** Consume this tick's presses. Keys only act in game, not over a screen. */
    public static void tick(Minecraft minecraft) {
        ShaderPackManager manager = ShaderPackManager.INSTANCE;
        while (TOGGLE.consumeClick()) {
            manager.toggle();
        }
        while (RELOAD.consumeClick()) {
            manager.reload();
        }
        while (OPEN.consumeClick()) {
            if (minecraft.gui.screen() == null) {
                minecraft.gui.setScreen(new ShaderPackScreen(null));
            }
        }
    }
}
