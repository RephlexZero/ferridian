package io.ferridian.shim.render.dev;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.blaze3d.platform.NativeImage;
import io.ferridian.shim.render.CaptureDriver;
import io.ferridian.shim.render.PackResources;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.server.packs.resources.ReloadInstance;
import net.minecraft.server.packs.resources.SimpleReloadInstance;
import net.minecraft.util.Unit;
import net.minecraft.util.Util;

/**
 * The game's end of the {@code ferridian} CLI's dev channel: a directory of
 * plain files (see {@code tools/ferridian/src/devchan.rs} for the other end
 * and the protocol, {@code docs/src/pack-authors/cli.md} for the docs).
 *
 * <p>Polled from the client tick. When the CLI bumps {@code reload} (it only
 * does once its offline check of every variant passed) this reloads the
 * shaders alone, not textures, models or sounds; a reload the game's own
 * compiler still rejects leaves the last good shaders in place. The result
 * goes back in {@code game.json}; errors from either half go to
 * {@link DevOverlay}.
 *
 * <p>Inactive unless the game was started by {@code ferridian dev}
 * ({@code FERRIDIAN_DEV_DIR}) or a {@code ferridian dev} session is live for
 * the mounted pack: a player never sees any of this.
 */
public final class DevChannel {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final Path DIR = locate();
    private static final boolean LAUNCHED_BY_CLI = System.getenv("FERRIDIAN_DEV_DIR") != null;

    private static long lastReloadSeq = readSeq();
    private static long diagnosticsStamp = -1;
    private static int ticks;
    private static int reloads;
    private static volatile boolean reloading;
    private static boolean live = LAUNCHED_BY_CLI;

    private DevChannel() {}

    private static Path locate() {
        String explicit = System.getenv("FERRIDIAN_DEV_DIR");
        if (explicit != null && !explicit.isEmpty()) {
            return Path.of(explicit);
        }
        return PackResources.locate()
                .map(rp -> rp.toAbsolutePath().normalize().getParent())
                .map(root -> root == null ? null : root.resolve(".ferridian/dev"))
                .filter(Files::isDirectory)
                .orElse(null);
    }

    /** The channel directory, or null when there is none. */
    public static Path dir() {
        return DIR;
    }

    /** Whether dev tooling is on: launched by the CLI, or a CLI session is watching. */
    public static boolean active() {
        return DIR != null && live;
    }

    /** The pack root (the channel lives at {@code <pack>/.ferridian/dev}). */
    static Path packRoot() {
        return DIR == null || DIR.getParent() == null ? null : DIR.getParent().getParent();
    }

    public static void tick(Minecraft minecraft) {
        if (DIR == null) {
            return;
        }
        // Files four times a second; keys every tick.
        if (++ticks % 5 == 0) {
            if (!LAUNCHED_BY_CLI) {
                live = sessionLive();
            }
            if (live) {
                pollDiagnostics();
                DevKeys.views();
                pollScreenshot(minecraft);
                pollCapture(minecraft);
                long seq = readSeq();
                if (seq != lastReloadSeq && !reloading && minecraft.gui.overlay() == null) {
                    lastReloadSeq = seq;
                    reload(minecraft, seq, "reload #" + seq);
                }
            }
        }
        if (live) {
            DevKeys.tick(minecraft);
        }
    }

    /**
     * Reload just the shaders: the shader manager as its own reload
     * listener, over the current resource manager (which reads the pack's
     * files from disk, so it sees the saved edit).
     */
    public static void reload(Minecraft minecraft, long seq, String why) {
        DevDefines.reload();
        ShaderErrors.clear();
        reloading = true;
        long started = System.nanoTime();
        DevOverlay.status("reloading shaders (" + why + ")...", 0xFFFFFF55);
        ReloadInstance instance = SimpleReloadInstance.of(
                minecraft.getResourceManager(),
                List.of(minecraft.getShaderManager()),
                Util.backgroundExecutor(),
                minecraft,
                CompletableFuture.completedFuture(Unit.INSTANCE));
        instance.done().whenCompleteAsync((ignored, error) -> {
            reloading = false;
            reloads++;
            long millis = (System.nanoTime() - started) / 1_000_000;
            List<ShaderErrors.Entry> errors = ShaderErrors.snapshot();
            DevOverlay.setGameErrors(errors);
            boolean ok = error == null;
            String message;
            if (ok && errors.isEmpty()) {
                message = "shaders reloaded (" + why + ")";
                DevOverlay.status(message + " in " + millis + " ms", 0xFF55FF55);
            } else if (ok) {
                message = "shaders reloaded with " + errors.size() + " optional pipeline(s) failing (" + why + ")";
                DevOverlay.status(message, 0xFFFFAA00);
            } else {
                Throwable cause = error.getCause() != null ? error.getCause() : error;
                message = "the game rejected the shaders; keeping the last good ones: " + firstLine(cause.getMessage());
                DevOverlay.status(message, 0xFFFF5555);
            }
            writeGame(seq, ok && errors.isEmpty(), millis, message, errors);
            System.out.println("[ferridian] dev: " + message + " (" + millis + " ms)");
        }, minecraft);
    }

    /**
     * {@code ferridian debug screenshot} writes a target path to
     * {@code screenshot}; the frame (GUI and overlay included) goes there and
     * {@code screenshot.done} names it.
     */
    private static void pollScreenshot(Minecraft minecraft) {
        Path request = DIR.resolve("screenshot");
        if (!Files.isRegularFile(request)) {
            return;
        }
        try {
            Path target = Path.of(Files.readString(request).strip());
            Files.delete(request);
            Screenshot.takeScreenshot(minecraft.gameRenderer.mainRenderTarget(), (NativeImage image) -> {
                try (image) {
                    Files.createDirectories(target.toAbsolutePath().getParent());
                    image.writeToFile(target);
                    writeAtomic("screenshot.done", target.toString() + "\n");
                } catch (IOException | RuntimeException error) {
                    writeAtomic("screenshot.done", "error: " + error + "\n");
                }
            });
        } catch (IOException | RuntimeException error) {
            writeAtomic("screenshot.done", "error: " + error + "\n");
        }
    }

    /**
     * {@code ferridian capture} with a live session writes {@code capture.json}
     * ({@code id}, {@code out}, {@code shots}); taking it away is the answer
     * that the game has it. The shots run here ({@link CaptureDriver#startLive})
     * and {@code capture.done} reports the end: {@code id}, {@code ok},
     * {@code message}.
     */
    private static void pollCapture(Minecraft minecraft) {
        Path request = DIR.resolve("capture.json");
        if (!Files.isRegularFile(request)) {
            return;
        }
        String id = "";
        try {
            JsonObject json = JsonParser.parseString(Files.readString(request)).getAsJsonObject();
            Files.delete(request);
            id = json.get("id").getAsString();
            String requestId = id;
            String error = CaptureDriver.startLive(
                    minecraft,
                    Path.of(json.get("out").getAsString()),
                    json.get("shots").getAsString(),
                    failure -> captureDone(requestId, failure));
            if (error != null) {
                captureDone(id, error);
            }
        } catch (IOException | RuntimeException error) {
            captureDone(id, "bad capture request: " + error);
        }
    }

    private static void captureDone(String id, String failure) {
        JsonObject done = new JsonObject();
        done.addProperty("id", id);
        done.addProperty("ok", failure == null);
        done.addProperty("message", failure == null ? "captured" : failure);
        writeAtomic("capture.done", GSON.toJson(done));
    }

    private static String firstLine(String text) {
        if (text == null) {
            return "";
        }
        String[] lines = text.strip().split("\n");
        return lines.length > 1 ? lines[0] + " " + lines[1].strip() : lines[0];
    }

    private static long readSeq() {
        if (DIR == null) {
            return 0;
        }
        try {
            return Long.parseLong(Files.readString(DIR.resolve("reload")).strip());
        } catch (IOException | NumberFormatException e) {
            return 0;
        }
    }

    private static boolean sessionLive() {
        try {
            JsonObject session = JsonParser.parseString(Files.readString(DIR.resolve("session.json"))).getAsJsonObject();
            return ProcessHandle.of(session.get("pid").getAsLong()).map(ProcessHandle::isAlive).orElse(false);
        } catch (IOException | RuntimeException e) {
            return false;
        }
    }

    private static void pollDiagnostics() {
        Path path = DIR.resolve("diagnostics.json");
        long stamp;
        try {
            stamp = Files.getLastModifiedTime(path).toMillis() ^ Files.size(path);
        } catch (IOException e) {
            stamp = 0;
        }
        if (stamp == diagnosticsStamp) {
            return;
        }
        diagnosticsStamp = stamp;
        try {
            JsonObject state = JsonParser.parseString(Files.readString(path)).getAsJsonObject();
            List<DevOverlay.Problem> problems = new ArrayList<>();
            for (String half : new String[] {"geometry", "post"}) {
                JsonArray list = state.has(half) ? state.getAsJsonArray(half) : new JsonArray();
                for (JsonElement element : list) {
                    problems.add(DevOverlay.Problem.fromJson(element.getAsJsonObject(), packRoot()));
                }
            }
            String postView = state.has("post_view") && !state.get("post_view").isJsonNull()
                    ? state.get("post_view").getAsString()
                    : null;
            DevOverlay.setProblems(problems, postView);
            if (state.has("status")) {
                JsonObject status = state.getAsJsonObject("status");
                if (status.has("post") && problems.stream().noneMatch(p -> p.stage().equals("post"))) {
                    String post = status.get("post").getAsString();
                    if (post.startsWith("generation")) {
                        DevOverlay.status("post chain " + post + " swapped in", 0xFF55FF55);
                    }
                }
            }
        } catch (IOException | RuntimeException e) {
            // Mid-write or absent: the next poll gets it.
        }
    }

    /** Report to the CLI ({@code game.json}). */
    static void writeGame(long seq, boolean ok, long millis, String message, List<ShaderErrors.Entry> errors) {
        if (DIR == null) {
            return;
        }
        JsonObject game = new JsonObject();
        game.addProperty("reloads", reloads);
        game.addProperty("reload_seq", seq);
        game.addProperty("ok", ok);
        game.addProperty("millis", millis);
        game.addProperty("message", message);
        JsonArray list = new JsonArray();
        for (ShaderErrors.Entry entry : errors) {
            JsonObject item = new JsonObject();
            item.addProperty("file", entry.file());
            item.addProperty("line", entry.line());
            item.addProperty("message", entry.message());
            list.add(item);
        }
        game.add("errors", list);
        game.addProperty("debug_view", DevDefines.debugView());
        writeAtomic("game.json", GSON.toJson(game));
    }

    static void writeAtomic(String name, String contents) {
        try {
            Path temp = DIR.resolve("." + name + ".tmp-game");
            Files.writeString(temp, contents, StandardCharsets.UTF_8);
            Files.move(temp, DIR.resolve(name), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            System.err.println("[ferridian] dev: couldn't write " + name + ": " + e);
        }
    }

    /** Called when an error arrives outside a reload (a lazily compiled pipeline). */
    static void reportLateErrors() {
        if (active() && !reloading) {
            List<ShaderErrors.Entry> errors = ShaderErrors.snapshot();
            DevOverlay.setGameErrors(errors);
            writeGame(lastReloadSeq, errors.isEmpty(), 0, errors.size() + " shader error(s) from the game", errors);
        }
    }

    static boolean isReloading() {
        return reloading;
    }
}
