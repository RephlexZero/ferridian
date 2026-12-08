package io.ferridian.shim.packs;

import io.ferridian.shim.contract.NativeBridge;

/**
 * The menus' side of the layer's control channel: which built pack's post
 * chain runs, and live constant overrides. Every call is a no-op when the
 * layer cdylib is not bound (geometry-only and vanilla launches), and a
 * layer too old to export a native just turns the channel off, so nothing
 * here can take the game down.
 */
public final class LayerControl {
    private static volatile boolean bound;

    private LayerControl() {}

    /**
     * {@code System.load} the layer cdylib from here, in core, and mark it
     * bound. A JNI library links only into the class loader of the class
     * that loaded it, and {@code NativeBridge} lives in core: under NeoForge's
     * dev run core is a library outside the mod's own loader, so loading it
     * from the mod entrypoint leaves every native unlinked.
     *
     * @throws UnsatisfiedLinkError if the library cannot be loaded
     */
    public static void load(String library) {
        System.load(library);
        markBound();
    }

    /** Called once the loader entrypoint has {@code System.load}ed the layer. */
    public static void markBound() {
        bound = true;
    }

    public static boolean isBound() {
        return bound;
    }

    /** Run {@code builtDirectory}'s post chain from the next frame on; null for none. */
    public static void selectPack(String builtDirectory) {
        call(() -> NativeBridge.selectPack(builtDirectory == null ? "" : builtDirectory));
    }

    /** The layer's {@code NativeBridge.PACK_*} state, or -1 when unbound. */
    public static int state() {
        if (!bound) {
            return -1;
        }
        try {
            return NativeBridge.packState();
        } catch (UnsatisfiedLinkError error) {
            unbind(error);
            return -1;
        }
    }

    public static String message() {
        if (!bound) {
            return "";
        }
        try {
            String message = NativeBridge.packMessage();
            return message == null ? "" : message;
        } catch (UnsatisfiedLinkError error) {
            unbind(error);
            return "";
        }
    }

    /** Replace every live constant override with {@code values} (name to number). */
    public static void setConstants(java.util.Map<String, String> values) {
        call(() -> {
            NativeBridge.clearConstants();
            values.forEach((name, value) -> {
                float x;
                try {
                    x = Float.parseFloat(value);
                } catch (NumberFormatException e) {
                    return;
                }
                NativeBridge.setConstant(name, x, 0f, 0f, 0f);
            });
        });
    }

    private static void call(Runnable action) {
        if (!bound) {
            return;
        }
        try {
            action.run();
        } catch (UnsatisfiedLinkError error) {
            unbind(error);
        }
    }

    private static void unbind(UnsatisfiedLinkError error) {
        bound = false;
        System.err.println("[ferridian] layer control unavailable (layer too old?): " + error.getMessage());
    }
}
