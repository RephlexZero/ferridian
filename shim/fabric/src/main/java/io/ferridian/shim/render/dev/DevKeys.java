package io.ferridian.shim.render.dev;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.blaze3d.platform.InputConstants;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import net.minecraft.client.Minecraft;

/**
 * Dev keys, while {@code ferridian dev} runs: F7 steps to the next
 * {@code DEBUG_VIEW} the pack names in {@code settings.glsl}, Shift+F7 to the
 * previous one, Ctrl+F7 hides or shows the error overlay. Polled from the
 * client tick (no key-mapping registry: these exist only in dev).
 */
public final class DevKeys {
    /** A debug view, as {@code views.json} lists it. */
    record View(int value, String name, String label) {}

    private static boolean wasDown;
    private static List<View> views = List.of();
    private static long viewsStamp = -1;

    private DevKeys() {}

    static void tick(Minecraft minecraft) {
        boolean down = InputConstants.isKeyDown(InputConstants.KEY_F7);
        boolean pressed = down && !wasDown;
        wasDown = down;
        if (!pressed || minecraft.gui.screen() != null) {
            return;
        }
        boolean ctrl = InputConstants.isKeyDown(InputConstants.KEY_LCONTROL)
                || InputConstants.isKeyDown(InputConstants.KEY_RCONTROL);
        boolean shift = InputConstants.isKeyDown(InputConstants.KEY_LSHIFT)
                || InputConstants.isKeyDown(InputConstants.KEY_RSHIFT);
        if (ctrl) {
            DevOverlay.toggleHidden();
        } else {
            step(minecraft, shift ? -1 : 1);
        }
    }

    static List<View> views() {
        try {
            long stamp = Files.getLastModifiedTime(DevChannel.dir().resolve("views.json")).toMillis();
            if (stamp != viewsStamp) {
                viewsStamp = stamp;
                List<View> next = new ArrayList<>();
                for (JsonElement element : JsonParser.parseString(
                                Files.readString(DevChannel.dir().resolve("views.json")))
                        .getAsJsonArray()) {
                    JsonObject view = element.getAsJsonObject();
                    next.add(new View(
                            view.get("value").getAsInt(),
                            view.get("name").getAsString(),
                            view.get("label").getAsString()));
                }
                views = next;
            }
        } catch (IOException | RuntimeException e) {
            // Keep what we had.
        }
        return views;
    }

    /** {@code ": normals"} for a known view, else empty. */
    static String viewLabel(int value) {
        for (View view : views) {
            if (view.value() == value) {
                return ": " + view.label();
            }
        }
        return "";
    }

    private static void step(Minecraft minecraft, int direction) {
        if (DevChannel.isReloading()) {
            return;
        }
        List<View> known = views();
        if (known.isEmpty()) {
            DevOverlay.status("no debug views: name them in the comment above #define DEBUG_VIEW", 0xFFFFAA00);
            return;
        }
        int current = DevDefines.debugView();
        int index = 0;
        for (int i = 0; i < known.size(); i++) {
            if (known.get(i).value() == current) {
                index = i;
            }
        }
        View next = known.get(Math.floorMod(index + direction, known.size()));
        DevDefines.set("DEBUG_VIEW", next.value() == 0 ? null : Integer.toString(next.value()));
        DevChannel.reload(minecraft, -1, "DEBUG_VIEW " + next.value() + " " + next.name());
    }
}
