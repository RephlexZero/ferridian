package io.ferridian.shim.client;

import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.toasts.SystemToast;
import net.minecraft.network.chat.Component;

/**
 * Short, player-facing notices about shaders: a pack switched, shaders
 * toggled, a pack failed and the game fell back to vanilla. One toast slot
 * each for info and errors, so a burst of changes updates a toast rather
 * than stacking them.
 *
 * <p>This is deliberately the player's view only: one line saying what
 * happened and what to do. Detailed diagnostics for pack authors (compiler
 * output, file and line) belong to the developer error reporting, which is
 * kept separate from these classes.
 */
public final class PlayerNotices {
    private static final SystemToast.SystemToastId INFO = new SystemToast.SystemToastId(3000L);
    private static final SystemToast.SystemToastId ERROR = new SystemToast.SystemToastId(10000L);

    private PlayerNotices() {}

    public static void info(String title, String detail) {
        show(INFO, Component.literal(title), detail);
    }

    public static void error(String title, String detail) {
        show(ERROR, Component.literal(title).withStyle(ChatFormatting.RED), detail);
    }

    private static void show(SystemToast.SystemToastId id, Component title, String detail) {
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft == null) {
            return;
        }
        Component message = detail == null || detail.isEmpty() ? null : Component.literal(detail);
        minecraft.execute(() -> {
            try {
                SystemToast.addOrUpdate(minecraft.gui.toastManager(), id, title, message);
            } catch (RuntimeException ignored) {
                // A notice is never worth a crash (e.g. no GUI yet at startup).
            }
        });
    }
}
