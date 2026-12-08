package io.ferridian.shim.render.dev;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;

/**
 * The developer's error overlay: compile errors from either half, with file,
 * line, the offending source line and a caret under the problem, drawn over
 * everything (screens included) while {@code ferridian dev} runs. Plus a
 * transient status line (reloads) and a badge naming the active debug view.
 *
 * <p>A pack author's tool, not a player's: inactive unless the dev channel
 * is (see {@link DevChannel#active()}). Player-facing notices belong to the
 * shim's toasts.
 */
public final class DevOverlay {
    /** One problem, as the CLI's diagnostics.json or the game's compiler reported it. */
    public record Problem(
            String stage, String file, int line, int col, int len, String message, String source, List<String> notes) {
        static Problem fromJson(JsonObject json, Path packRoot) {
            String file = string(json, "file");
            if (packRoot != null && !file.isEmpty()) {
                Path path = Path.of(file);
                if (path.startsWith(packRoot)) {
                    file = packRoot.relativize(path).toString();
                }
            }
            List<String> notes = new ArrayList<>();
            if (json.has("notes")) {
                for (JsonElement note : json.getAsJsonArray("notes")) {
                    notes.add(note.getAsString());
                }
            }
            return new Problem(
                    string(json, "stage"),
                    file,
                    integer(json, "line"),
                    integer(json, "col"),
                    Math.max(1, integer(json, "len")),
                    string(json, "message"),
                    string(json, "source_line"),
                    notes);
        }

        private static String string(JsonObject json, String key) {
            return json.has(key) && !json.get(key).isJsonNull() ? json.get(key).getAsString() : "";
        }

        private static int integer(JsonObject json, String key) {
            return json.has(key) && !json.get(key).isJsonNull() ? json.get(key).getAsInt() : 0;
        }
    }

    private static final int MAX_SHOWN = 5;

    private static volatile List<Problem> problems = List.of();
    private static volatile List<Problem> gameProblems = List.of();
    private static volatile String postView;
    private static volatile boolean hidden;
    private static volatile String status;
    private static volatile int statusColor;
    private static volatile long statusUntil;

    private DevOverlay() {}

    static void setProblems(List<Problem> next, String view) {
        problems = List.copyOf(next);
        postView = view;
        if (!next.isEmpty()) {
            hidden = false;
        }
    }

    /**
     * A resource id from the game's compiler as the pack file it names:
     * {@code ferridian:shadow.glsl} is an include
     * ({@code resourcepack/assets/ferridian/shaders/include/shadow.glsl}),
     * {@code minecraft:core/terrain.fsh} a core shader. Left as the id when
     * the pack has no such file (the error is in a vanilla file).
     */
    static String packPath(String id) {
        Path root = DevChannel.packRoot();
        int colon = id.indexOf(':');
        if (root == null || colon < 0) {
            return id;
        }
        String namespace = id.substring(0, colon);
        String rest = id.substring(colon + 1);
        String relative = "resourcepack/assets/" + namespace + "/shaders/"
                + (rest.contains("/") ? rest : "include/" + rest);
        return java.nio.file.Files.isRegularFile(root.resolve(relative)) ? relative : id;
    }

    static void setGameErrors(List<ShaderErrors.Entry> errors) {
        List<Problem> next = new ArrayList<>();
        for (ShaderErrors.Entry entry : errors) {
            String file = entry.file().isEmpty() ? entry.pipeline() : packPath(entry.file());
            next.add(new Problem(
                    "game",
                    file,
                    entry.line(),
                    0,
                    1,
                    entry.message(),
                    "",
                    List.of("from the game's compiler, pipeline " + entry.pipeline())));
        }
        gameProblems = List.copyOf(next);
        if (!next.isEmpty()) {
            hidden = false;
        }
    }

    static void status(String text, int color) {
        status = text;
        statusColor = color;
        // Progress and failures stay up; a success line fades.
        statusUntil = System.currentTimeMillis() + (color == 0xFFFFFF55 || color == 0xFFFF5555 ? 30_000 : 4_000);
    }

    static void toggleHidden() {
        hidden = !hidden;
        status(hidden ? "dev overlay hidden (Ctrl+F7 shows it)" : "dev overlay shown", 0xFFAAAAAA);
    }

    public static void render(GuiGraphicsExtractor graphics) {
        // A capture's shots are of the pack, not of the overlay.
        if (!DevChannel.active() || io.ferridian.shim.render.CaptureDriver.running()) {
            return;
        }
        Minecraft minecraft = Minecraft.getInstance();
        Font font = minecraft.font;
        int x = 4;
        int y = 4;
        int width = Math.min(graphics.guiWidth() - 8, 460);

        // Badges: what the debug views are showing.
        int view = DevDefines.debugView();
        String badge = view != 0 ? "DEBUG_VIEW " + view + DevKeys.viewLabel(view) : null;
        if (postView != null) {
            badge = (badge == null ? "" : badge + "   ") + "post: showing " + postView;
        }
        if (badge != null) {
            int w = font.width(badge) + 6;
            graphics.fill(graphics.guiWidth() - w - 4, 4, graphics.guiWidth() - 4, 6 + font.lineHeight + 2, 0xB0000000);
            graphics.text(font, badge, graphics.guiWidth() - w - 1, 6, 0xFF55FFFF, false);
        }

        String line = status;
        if (line != null && System.currentTimeMillis() < statusUntil) {
            String shown = font.plainSubstrByWidth(line, width - 6);
            graphics.fill(x, y, x + font.width(shown) + 6, y + font.lineHeight + 4, 0xB0000000);
            graphics.text(font, shown, x + 3, y + 2, statusColor, false);
            y += font.lineHeight + 6;
        }

        List<Problem> cli = problems;
        List<Problem> all = new ArrayList<>(cli);
        for (Problem game : gameProblems) {
            // The CLI's offline check usually found it first, with a column
            // and the source line: don't show it twice.
            if (cli.stream().noneMatch(p -> p.file().equals(game.file()) && p.line() == game.line()
                    && p.message().equals(game.message()))) {
                all.add(game);
            }
        }
        if (all.isEmpty() || hidden) {
            return;
        }
        List<String[]> rows = new ArrayList<>(); // {text, color}
        StringBuilder counts = new StringBuilder();
        for (String stage : new String[] {"geometry", "post", "game"}) {
            long n = all.stream().filter(p -> p.stage().equals(stage)).count();
            if (n > 0) {
                counts.append(counts.isEmpty() ? "" : ", ").append(stage).append(' ').append(n);
            }
        }
        rows.add(new String[] {
            "Ferridian: " + all.size() + " error(s) (" + counts + ") - the game keeps the last good shaders",
            "FFFF5555"
        });
        for (int i = 0; i < Math.min(all.size(), MAX_SHOWN); i++) {
            Problem p = all.get(i);
            String where = p.file() + (p.line() > 0 ? ":" + p.line() + (p.col() > 0 ? ":" + p.col() : "") : "");
            rows.add(new String[] {"[" + p.stage() + "] " + where, "FFFFFF55"});
            rows.add(new String[] {"  " + p.message(), "FFFFFFFF"});
            if (!p.source().isEmpty()) {
                String source = p.source().replace("\t", "    ");
                rows.add(new String[] {"  | " + source.strip(), "FFAAAAAA"});
                int indent = source.length() - source.stripLeading().length();
                int col = Math.max(0, p.col() - 1 - indent);
                rows.add(new String[] {"\u0000caret", Integer.toString(col), Integer.toString(p.len()), source.strip()});
            }
            if (!p.notes().isEmpty()) {
                rows.add(new String[] {"  = " + p.notes().get(0), "FF888888"});
            }
        }
        if (all.size() > MAX_SHOWN) {
            rows.add(new String[] {"  ... and " + (all.size() - MAX_SHOWN) + " more (see the terminal)", "FF888888"});
        }
        rows.add(new String[] {"Fix and save: it reloads by itself.   Ctrl+F7 hides this.", "FF888888"});

        int height = rows.size() * (font.lineHeight + 1) + 6;
        graphics.fill(x, y, x + width, y + height, 0xD0100808);
        graphics.fill(x, y, x + 2, y + height, 0xFFFF5555);
        int ty = y + 4;
        for (String[] row : rows) {
            if (row[0].equals("\u0000caret")) {
                // Under the source line: `  | ` then the column's offset.
                int col = Integer.parseInt(row[1]);
                int len = Integer.parseInt(row[2]);
                String source = row[3];
                String before = source.substring(0, Math.min(col, source.length()));
                String token = source.substring(Math.min(col, source.length()), Math.min(col + len, source.length()));
                int cx = x + 8 + font.width("  | ") + font.width(before);
                int cw = Math.max(4, font.width(token));
                graphics.fill(cx, ty - 1, cx + cw, ty, 0xFFFF5555);
                graphics.text(font, "^", cx, ty + 1, 0xFFFF5555, false);
            } else {
                String shown = font.plainSubstrByWidth(row[0], width - 12);
                graphics.text(font, shown, x + 8, ty, (int) Long.parseLong(row[1], 16), false);
            }
            ty += font.lineHeight + 1;
        }
    }
}
