package io.ferridian.shim.client;

import java.util.List;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.Screen;

/**
 * The scripted-capture side of the shader menus: a shot can change shader
 * settings and open a menu exactly as a player would, through the screens'
 * own widgets and buttons (so a capture proves the menu path, not a
 * shortcut around it). Shot flags:
 *
 * <ul>
 *   <li>{@code pack=<name or id>}: pick that pack on the pack screen, Done;
 *   <li>{@code shaders=off} / {@code shaders=on}: the pack screen's toggle, Done;
 *   <li>{@code set=<OPTION>=<value>}: open the options, go to the option's
 *       page, move its widget, Done (which applies);
 *   <li>{@code profile=<name>}: the options' profile button, Done;
 *   <li>{@code packs}: leave the pack screen open for the shot;
 *   <li>{@code options} or {@code options=<page>}: leave the options open.
 * </ul>
 */
public final class MenuDriver {
    private MenuDriver() {}

    /** Run a shot's setting changes, then open the screen it asks for (if any). */
    public static void prepare(Minecraft minecraft, List<String> flags) {
        for (String flag : flags) {
            int eq = flag.indexOf('=');
            String key = eq < 0 ? flag : flag.substring(0, eq);
            String value = eq < 0 ? "" : flag.substring(eq + 1);
            switch (key) {
                case "pack" -> withPackScreen(minecraft, screen -> {
                    if (!screen.highlight(value)) {
                        log("no pack called " + value);
                    }
                });
                case "shaders" -> withPackScreen(minecraft, screen -> screen.setShadersEnabled(!value.equals("off")));
                case "set" -> {
                    int split = value.indexOf('=');
                    if (split < 0) {
                        log("set needs OPTION=value: " + value);
                    } else {
                        setOption(minecraft, value.substring(0, split), value.substring(split + 1));
                    }
                }
                case "profile" -> setOption(minecraft, ShaderOptionsScreen.PROFILE, value);
                default -> {
                    // Not a menu flag.
                }
            }
        }
        for (String flag : flags) {
            if (flag.equals("packs")) {
                minecraft.gui.setScreen(new ShaderPackScreen(null));
            } else if (flag.equals("options") || flag.startsWith("options=")) {
                ShaderOptionsScreen root = new ShaderOptionsScreen(null);
                minecraft.gui.setScreen(root);
                if (flag.startsWith("options=")) {
                    root.openPage(flag.substring("options=".length()));
                }
            }
        }
    }

    /** Close whatever menu the last shot left open. */
    public static void close(Minecraft minecraft) {
        Screen screen = minecraft.gui.screen();
        if (screen instanceof ShaderPackScreen || screen instanceof ShaderOptionsScreen
                || screen instanceof net.minecraft.client.gui.screens.PauseScreen) {
            minecraft.gui.setScreen(null);
        }
    }

    private static void withPackScreen(Minecraft minecraft, java.util.function.Consumer<ShaderPackScreen> action) {
        ShaderPackScreen screen = new ShaderPackScreen(null);
        minecraft.gui.setScreen(screen);
        action.accept(screen);
        screen.onClose();
        log("pack screen: now " + describe());
    }

    private static void setOption(Minecraft minecraft, String option, String value) {
        ShaderOptionsScreen root = new ShaderOptionsScreen(null);
        minecraft.gui.setScreen(root);
        String page = option.equals(ShaderOptionsScreen.PROFILE) ? "" : root.pageOf(option);
        if (page == null) {
            log("the selected pack has no option " + option);
            minecraft.gui.setScreen(null);
            return;
        }
        if (!page.isEmpty()) {
            root.openPage(page);
        }
        ShaderOptionsScreen current = (ShaderOptionsScreen) minecraft.gui.screen();
        if (!current.drive(option, value)) {
            log("no widget for " + option + " on page '" + page + "'");
        }
        // Done on a page goes back to the main page; Done there applies.
        current = (ShaderOptionsScreen) minecraft.gui.screen();
        if (current != null && !page.isEmpty()) {
            current.onClose();
            current = (ShaderOptionsScreen) minecraft.gui.screen();
        }
        if (current != null) {
            current.onClose();
        }
        log("options: " + option + " -> " + value + "; saved " + ShaderPackManager.INSTANCE.values().changedSummary());
    }

    private static String describe() {
        ShaderPackManager manager = ShaderPackManager.INSTANCE;
        return manager.enabled() && manager.selected() != null ? manager.selected().name() : "shaders off";
    }

    private static void log(String message) {
        System.out.println("[ferridian-capture] " + message);
    }
}
