package io.ferridian.shim.render;

import com.mojang.blaze3d.platform.NativeImage;
import io.ferridian.shim.client.MenuDriver;
import java.io.File;
import java.math.BigDecimal;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import net.minecraft.client.CameraType;
import net.minecraft.client.InactivityFpsLimit;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.gui.screens.PauseScreen;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.gamerules.GameRules;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.Vec3;

/**
 * Scripted screenshots, for looking at a pack without sitting at the game.
 *
 * <p>Set {@code FERRIDIAN_CAPTURE=<dir>} and join a world with cheats on: the
 * driver waits for the terrain to finish loading, then for each shot sets the
 * time, faces the camera, lets a couple of seconds pass (so temporal effects
 * settle), and writes {@code <dir>/<name>.png}. When the list is done it
 * quits the game, logging the frame rate at each shot
 * ({@code FERRIDIAN_CAPTURE_UNCAPPED=1} turns off vsync and the frame cap so
 * that number means something). {@code FERRIDIAN_CAPTURE_SHOTS} overrides the list as
 * comma-separated {@code name:time:yaw:pitch[:rain][:hand][@[dim:]x,z|@[dim:]x,y,z]} entries;
 * {@code @x,z} moves the camera to the surface there first (waiting for it
 * to load), {@code @x,y,z} to exactly that point; {@code dim} is
 * {@code nether} or {@code end} for another dimension, or {@code water} to
 * dive into the nearest water at least three blocks deep around x,z.
 *
 * <p>{@code end} also ends the dragon fight, unless the shot has the
 * {@code fight} flag: while the dragon's boss bar is up the game itself
 * skips the sky pass and pulls the fog in to 96 blocks
 * ({@code GameRenderer.renderLevel}'s {@code shouldCreateBossFog}), so a
 * save that never killed the dragon has no End sky to look at. The flag
 * {@code eye=lava} or {@code eye=powder_snow} puts that block where the
 * camera's eye is, for the in-lava and in-snow views.
 * Further flags drive the shader menus ({@link MenuDriver}): change a
 * setting or pack through the screens, or leave one open for the shot.
 *
 * <p>{@code pan=dyaw/dpitch} turns the camera that many degrees every
 * frame for the last {@value #PAN_FRAMES} frames before the grab, the last
 * of them drawn at the shot's own yaw and pitch, and grabs that frame. So
 * the grabbed frame is pixel-aligned with a still shot of the same angles,
 * but every frame of its history came from a moving camera: the pair
 * measures temporal reprojection in the real game.
 *
 * <p>{@code move=dx/dz[/still]} slides the camera that many blocks every
 * frame along world x and z over the same last frames, arriving at the
 * shot's spot {@code still} frames (default 0) before the grab and holding
 * there: walking, and how the frame settles once you stop.
 *
 * <p>{@code burst=N} grabs the last N frames of the run-up rather than only
 * the last: {@code name-1} to {@code name-(N-1)} counting back from it.
 * Consecutive frames of a still camera show what flickers.
 *
 * <p>Every shot ends with the same {@value #FINAL_FRAMES}-frame run-up,
 * counted in frames rather than ticks, and restarts {@link TemporalJitter}'s
 * cycle at its first frame: the grabbed frame, and nearly all of the
 * temporal history behind it, then saw the same sub-pixel offsets in every
 * run. A {@code pan=} shot turns during the last {@value #PAN_FRAMES} of them.
 *
 * <p>{@code FERRIDIAN_CAPTURE_BENCH=<seconds>} holds each shot that much
 * longer once it has settled and logs the frame times over that window
 * ({@link FrameTimes}) as {@code [ferridian-bench] name: ...}. Pair it with
 * {@code FERRIDIAN_CAPTURE_UNCAPPED=1}; {@code tools/bench.sh} does both.
 *
 * <p>{@link #startLive} runs the same shots in a game that is already
 * playing (a {@code ferridian dev} session, through its dev channel):
 * instead of quitting at the end it puts back what the shots changed (the
 * player's place, view and game mode, the time, the weather, the time and
 * weather game rules, the HUD and camera) and reports. Only shots whose
 * flags change nothing else in the world run this way ({@link #LIVE_FLAGS}).
 */
public final class CaptureDriver {
    private static final String DEFAULT_SHOTS =
            "noon:6000:30:8,morning:1000:-80:4,sunset:12600:80:4,night:18000:30:8,"
                    + "noon_north:6000:180:12,overcast:6000:30:8:rain";
    private static final int SETTLE_TICKS = 50;
    private static final int PAN_FRAMES = 30;
    /**
     * Eight jitter cycles: the frames before the run-up keep about 0.5% of
     * the temporal resolve's history (0.92 a frame, `aa_temporal.slang`).
     */
    private static final int FINAL_FRAMES = 64;
    private static final int LOAD_TIMEOUT_TICKS = 20 * 60;

    /**
     * While a capture runs, the geometry stage's clock ({@code TimeParams.y}:
     * wind, water, rain) and the clouds' game time stand still at these
     * values, so two runs of the same shots draw the same frames
     * ({@code FERRIDIAN_CAPTURE_LIVE=1} lets them run). The post chain's
     * {@code time_seconds} stays real: its eye adaptation eases by elapsed
     * time and its AO noise changes with it, and both would stall.
     */
    public static final float FROZEN_SECONDS = 600.0f;

    public static final long FROZEN_GAME_TIME = 0L;
    private static final boolean LIVE = "1".equals(System.getenv("FERRIDIAN_CAPTURE_LIVE"));

    /**
     * Flags a live capture accepts: they only move and point the camera, or
     * set the weather. The others change the world or the player for good
     * (summoned casters, placed blocks, items in hand, a dead dragon, shader
     * settings), which only a capture in a throwaway client may do.
     */
    public static final Set<String> LIVE_FLAGS = Set.of("rain", "third", "ground");

    private static CaptureDriver instance;

    private final Path directory;
    private final List<Shot> shots;
    private int shotIndex = -1;
    private int waitTicks;
    private int loadTicks;
    private boolean started;
    private boolean finished;
    private int moveTicks;
    private int[] pendingWater;
    /** An @x,z shot's drop to the surface, sent once its chunks are in; null when none. */
    private String pendingSurface;
    private BlockPos pendingSurfaceAt;
    /** A shot whose spot flags wait for the drop to the surface or into water. */
    private Shot pendingSpot;
    /** Ticks into an End shot's wait for the dragon's boss bar to go; -1 when not waiting. */
    private int dragonTicks = -1;
    private final int benchTicks = benchSeconds() * 20;
    /** Ticks left in this shot's benchmark window; -1 before it starts. */
    private int benchLeft = -1;
    /** Frames left in the shot's run-up to the grab; -1 before it starts. */
    private int finalLeft = -1;
    /** For a live capture: called once at the end, with null or what went wrong. */
    private final Consumer<String> onDone;
    /** For a live capture: what to put back afterwards (taken once the world is in). */
    private Saved saved;
    /** Screenshots still being written; a live capture reports once they are. */
    private final AtomicInteger pendingWrites = new AtomicInteger();

    private record Saved(
            String dimension,
            double x,
            double y,
            double z,
            float yaw,
            float pitch,
            GameType mode,
            long clock,
            boolean raining,
            boolean thundering,
            boolean advanceTime,
            boolean advanceWeather,
            boolean hudHidden,
            CameraType camera,
            boolean pauseOnLostFocus) {}

    private record Shot(
            String name,
            long time,
            float yaw,
            float pitch,
            boolean rain,
            boolean hand,
            boolean mobs,
            boolean third,
            boolean ground,
            boolean blocks,
            String at,
            List<String> flags) {}

    private CaptureDriver(Path directory, List<Shot> shots, Consumer<String> onDone) {
        this.directory = directory;
        this.shots = shots;
        this.onDone = onDone;
    }

    /**
     * Start capturing {@code spec} into {@code directory} in the running game,
     * then put the session back as it was and call {@code onDone} (with null,
     * or what went wrong). Returns why it can't start, or null when it did.
     */
    public static String startLive(Minecraft minecraft, Path directory, String spec, Consumer<String> onDone) {
        if (instance != null) {
            return "a capture is already running";
        }
        if (minecraft.getSingleplayerServer() == null) {
            return "the game isn't in a singleplayer world";
        }
        List<Shot> list = parse(spec);
        if (list.isEmpty()) {
            return "no shots in \"" + spec + "\"";
        }
        for (Shot shot : list) {
            for (String flag : shot.flags()) {
                if (!LIVE_FLAGS.contains(flag) && !flag.startsWith("pan=") && !flag.startsWith("move=")
                        && !flag.startsWith("burst=") && !flag.startsWith("bob=")) {
                    return shot.name() + ": flag \"" + flag + "\" changes the world; capture it in a fresh client";
                }
            }
            if (shot.at() != null && shot.at().startsWith("end:")) {
                return shot.name() + ": an End shot ends the dragon fight; capture it in a fresh client";
            }
        }
        System.out.println("[ferridian-capture] live: " + list.size() + " shot(s) to " + directory);
        instance = new CaptureDriver(directory, list, onDone);
        return null;
    }

    /** Whether a capture is running (the dev overlay stays out of its shots). */
    public static boolean running() {
        return instance != null;
    }

    public static void tick(Minecraft minecraft) {
        if (instance == null) {
            String dir = System.getenv("FERRIDIAN_CAPTURE");
            if (dir == null || dir.isEmpty()) {
                return;
            }
            String spec = System.getenv("FERRIDIAN_CAPTURE_SHOTS");
            instance = new CaptureDriver(
                    Path.of(dir), parse(spec == null || spec.isEmpty() ? DEFAULT_SHOTS : spec), null);
        }
        instance.step(minecraft);
    }

    /** Whether a capture is running with time frozen (see {@link #FROZEN_SECONDS}). */
    public static boolean frozen() {
        return instance != null && !LIVE;
    }

    /** Called at the start of every frame, before anything is drawn. */
    public static void frame(Minecraft minecraft) {
        if (instance != null && instance.finalLeft >= 0 && minecraft.player != null) {
            instance.finalFrame(minecraft, minecraft.player);
        }
    }

    /**
     * One frame of the run-up to the grab (a {@code pan=} shot turns in its
     * last {@value #PAN_FRAMES}). The game has already taken the camera for
     * the frame about to be drawn by the time this runs, so a pose set here
     * is drawn by the frame after: once the pose landing on the shot's
     * angles has been drawn, the main target still holds it, so grab it then.
     */
    private void finalFrame(Minecraft minecraft, LocalPlayer player) {
        Shot shot = shots.get(shotIndex);
        if (finalLeft == 0) {
            finalLeft = -1;
            grab(minecraft, shot.name());
            next(minecraft, player);
            return;
        }
        if (finalLeft < burst(shot)) {
            // burst=N: the frames before the last, as name-1 (the one before
            // it) up to name-(N-1); with the last, N consecutive frames.
            grab(minecraft, shot.name() + "-" + finalLeft);
        }
        finalLeft--;
        face(player, shot, Math.min(PAN_FRAMES, Math.max(finalLeft - 1, 0)));
    }

    private static int benchSeconds() {
        try {
            String value = System.getenv("FERRIDIAN_CAPTURE_BENCH");
            return value == null || value.isEmpty() ? 0 : Math.max(0, Integer.parseInt(value.trim()));
        } catch (NumberFormatException error) {
            return 0;
        }
    }

    private static List<Shot> parse(String spec) {
        List<Shot> out = new ArrayList<>();
        // Shots are separated by ';' or by a ',' that does not start a
        // coordinate (12, -400, .5, ~, ~3, ^): a shot's name never starts so.
        for (String entry : spec.split(";|,(?![-+0-9.~^])")) {
            String at = null;
            int marker = entry.indexOf('@');
            if (marker >= 0) {
                at = entry.substring(marker + 1).trim();
                entry = entry.substring(0, marker);
            }
            String[] parts = entry.trim().split(":");
            if (parts.length < 4) {
                continue;
            }
            List<String> flags = java.util.Arrays.asList(parts).subList(4, parts.length);
            out.add(new Shot(
                    parts[0],
                    Long.parseLong(parts[1]),
                    Float.parseFloat(parts[2]),
                    Float.parseFloat(parts[3]),
                    flags.contains("rain"),
                    flags.contains("hand"),
                    flags.contains("mobs"),
                    flags.contains("third"),
                    flags.contains("ground"),
                    flags.contains("blocks"),
                    at,
                    List.copyOf(flags)));
        }
        return out;
    }

    private boolean live() {
        return onDone != null;
    }

    private void step(Minecraft minecraft) {
        if (finished) {
            if (live() && pendingWrites.get() == 0) {
                instance = null;
                onDone.accept(null);
            }
            return;
        }
        LocalPlayer player = minecraft.player;
        if (player == null || minecraft.level == null) {
            return;
        }
        if (player.isDeadOrDying()) {
            // A dev save left with a dead player shows nothing but the death
            // screen; come back so there is a world to look at.
            player.respawn();
            return;
        }
        if (finalLeft >= 0) {
            // The run-up: finalFrame() counts frames (turning a pan= shot), grabs and moves on.
            return;
        }
        if (!started) {
            loadTicks++;
            boolean loaded = minecraft.levelRenderer.hasRenderedAllSections() && (live() || loadTicks > 100);
            if (!loaded && loadTicks < LOAD_TIMEOUT_TICKS) {
                return;
            }
            started = true;
            if (live()) {
                saved = save(minecraft, player);
            }
            // A capture runs unattended, often unfocused: the pause menu
            // must not pop up over a shot (it would after a menu shot).
            minecraft.options.pauseOnLostFocus = false;
            if (!minecraft.gui.hud.isHidden()) {
                minecraft.gui.hud.toggle();
            }
            // The window losing focus mid-capture (someone working in another
            // window) would otherwise open the pause menu over every shot.
            minecraft.options.pauseOnLostFocus = false;
            if (minecraft.gui.screen() instanceof PauseScreen) {
                minecraft.gui.setScreen(null);
            }
            if ("1".equals(System.getenv("FERRIDIAN_CAPTURE_UNCAPPED"))) {
                // For the fps each shot reports: no vsync, no frame cap.
                minecraft.options.enableVsync().set(false);
                minecraft.options.framerateLimit().set(260);
                // Nobody touches the keyboard during a capture: the default
                // "reduce fps when AFK" drops to 30 fps a minute in.
                minecraft.options.inactivityFpsLimit().set(InactivityFpsLimit.MINIMIZED);
            }
            // (A live capture's chat stays free of "already set" complaints.)
            if (!live() || saved.advanceTime()) {
                player.connection.sendCommand("gamerule advance_time false");
            }
            if (!live() || saved.advanceWeather()) {
                player.connection.sendCommand("gamerule advance_weather false");
            }
            if (!live()) {
                // Clearing away "mobs" test casters must not litter the save with drops.
                player.connection.sendCommand("gamerule mob_drops false");
            }
            // Spectator: no gravity, no hand in shot, no damage. Then lift the
            // camera a few blocks above whatever surface it is standing on
            // (or FERRIDIAN_CAPTURE_AT=x,y,z for a fixed viewpoint).
            player.connection.sendCommand("gamemode spectator");
            String at = System.getenv("FERRIDIAN_CAPTURE_AT");
            if (live()) {
                // Shots without a place are taken from where the player is.
            } else if (at != null && !at.isEmpty()) {
                player.connection.sendCommand("execute in minecraft:overworld run tp @s " + at.replace(',', ' '));
            } else {
                int x = player.getBlockX();
                int z = player.getBlockZ();
                if (minecraft.level.dimension() != Level.OVERWORLD) {
                    // A previous capture left the save in another dimension.
                    player.connection.sendCommand("execute in minecraft:overworld run spreadplayers " + x + " " + z + " 0 1 false @s");
                } else {
                    int surface = minecraft.level.getHeight(Heightmap.Types.MOTION_BLOCKING, x, z);
                    player.connection.sendCommand("tp @s " + x + " " + (surface + 4) + " " + z);
                }
            }
            System.out.println("[ferridian-capture] world loaded after " + loadTicks + " ticks; capturing "
                    + shots.size() + " shot(s) to " + directory);
            next(minecraft, player);
            return;
        }
        // The drops come before the hold below, which could otherwise wait
        // out its 400 ticks above a spot that never got them.
        if (pendingWater != null && waitTicks < SETTLE_TICKS * 2) {
            BlockPos water = findWater(minecraft, pendingWater[0], pendingWater[1]);
            if (water != null) {
                player.connection.sendCommand("tp @s " + (water.getX() + 0.5) + " " + water.getY() + " " + (water.getZ() + 0.5));
            } else {
                System.err.println("[ferridian-capture] no water near " + pendingWater[0] + "," + pendingWater[1]);
            }
            pendingWater = null;
            prepareSpot(player);
            settleAfterDrop();
        }
        if (pendingSurface != null && waitTicks < SETTLE_TICKS * 2 && minecraft.level.isLoaded(pendingSurfaceAt)) {
            player.connection.sendCommand(pendingSurface);
            pendingSurface = null;
            prepareSpot(player);
            settleAfterDrop();
        }
        if (pendingSurface != null && waitTicks <= 1) {
            // The chunk never arrived: shoot from where the player is.
            System.err.println("[ferridian-capture] " + shots.get(shotIndex).name()
                    + ": the surface never loaded; shooting from y=200");
            pendingSurface = null;
            prepareSpot(player);
            settleAfterDrop();
        }
        if (waitTicks == 1 && (!minecraft.levelRenderer.hasRenderedAllSections() || !weatherSettled(minecraft))
                && moveTicks++ < 400) {
            return;
        }
        if (minecraft.gui.overlay() != null) {
            // A shader setting or pack switch is reloading resources.
            return;
        }
        if (dragonTicks >= 0 && endDragonFight(minecraft, player)) {
            return;
        }
        if (--waitTicks > 0) {
            face(player, shots.get(shotIndex), PAN_FRAMES);
            return;
        }
        Shot shot = shots.get(shotIndex);
        if (benchTicks > 0) {
            // Settled: time the next benchTicks of frames, then grab.
            if (benchLeft < 0) {
                benchLeft = benchTicks;
                FrameTimes.start();
            }
            if (benchLeft-- > 0) {
                waitTicks = 1;
                face(player, shot, PAN_FRAMES);
                return;
            }
            benchLeft = -1;
            System.out.println("[ferridian-bench] " + shot.name() + ": " + FrameTimes.stop());
        }
        finalLeft = FINAL_FRAMES + 1;
        moveBase = player.position(); // the spot, settled: the run-up slides into it
        TemporalJitter.restartCycle();
    }

    private void next(Minecraft minecraft, LocalPlayer player) {
        MenuDriver.close(minecraft);
        moveBase = null;
        shotIndex++;
        if (shotIndex >= shots.size()) {
            finished = true;
            bobPhase = -1.0f;
            if (!live()) {
                clearCasters(player);
            }
            if (live()) {
                restore(minecraft, player, saved);
                System.out.println("[ferridian-capture] live: done; the session is back as it was");
            } else {
                System.out.println("[ferridian-capture] done; quitting");
                minecraft.stop();
            }
            return;
        }
        Shot shot = shots.get(shotIndex);
        pendingWater = null;
        pendingSurface = null;
        pendingSurfaceAt = null;
        pendingSpot = shot;
        // Time is per dimension and the command runs in the player's current
        // one, which may still be the last shot's nether: the sun is the
        // overworld's.
        player.connection.sendCommand("execute in minecraft:overworld run time set " + shot.time());
        boolean thunder = shot.flags().contains("thunder");
        player.connection.sendCommand(thunder ? "weather thunder" : shot.rain() ? "weather rain" : "weather clear");
        FrameState.forceFlash = shot.flags().contains("flash");
        FrameState.forceWet = shot.flags().contains("wet");
        bobPhase = -1.0f;
        for (String flag : shot.flags()) {
            if (flag.startsWith("bob=")) {
                try {
                    bobPhase = Math.max(0.0f, Float.parseFloat(flag.substring(4)));
                } catch (NumberFormatException error) {
                    System.err.println("[ferridian-capture] bad " + flag + ": want bob=walk-distance");
                }
            }
        }
        String held = shot.flags().stream().filter(f -> f.startsWith("held=")).map(f -> f.substring(5))
                .findFirst().orElse("torch");
        if (shot.hand() || shot.flags().stream().anyMatch(f -> f.startsWith("held="))) {
            // A torch (or held=<item>) in hand, with the HUD (F1 hides the hand too).
            player.connection.sendCommand("gamemode creative");
            player.connection.sendCommand("item replace entity @s weapon.mainhand with minecraft:" + held);
            player.connection.sendCommand("item replace entity @s weapon.offhand with minecraft:oak_log");
            if (minecraft.gui.hud.isHidden()) {
                minecraft.gui.hud.toggle();
            }
        } else {
            player.connection.sendCommand("gamemode spectator");
            if (!minecraft.gui.hud.isHidden()) {
                minecraft.gui.hud.toggle();
            }
        }
        moveTicks = 0;
        if (shot.at() != null) {
            // "nether:x,z" / "end:x,y,z": the same, in another dimension.
            String where = shot.at();
            String dimension = "overworld";
            int colon = where.indexOf(':');
            if (colon >= 0) {
                dimension = where.substring(0, colon);
                where = where.substring(colon + 1);
            }
            String inDimension = "execute in minecraft:"
                    + (dimension.equals("nether") || dimension.equals("end") ? "the_" + dimension : "overworld");
            String in = inDimension + " run ";
            String[] at = where.split(",");
            if (at.length < 2) {
                throw new IllegalArgumentException("shot " + shot.name() + ": @" + shot.at()
                        + " needs x,z or x,y,z");
            }
            if (dimension.equals("water")) {
                // Underwater: go there first, then (once the chunks are in)
                // dive into the nearest water at least three deep.
                player.connection.sendCommand("execute in minecraft:overworld run tp @s " + at[0] + " 100 " + at[1]);
                pendingWater = new int[] {Integer.parseInt(at[0].trim()), Integer.parseInt(at[1].trim())};
            } else if (at.length == 3) {
                player.connection.sendCommand(in + "tp @s " + String.join(" ", at));
            } else if (dimension.equals("nether")) {
                // spreadplayers finds a floor under the roof; then lift off it.
                player.connection.sendCommand(in + "spreadplayers " + at[0] + " " + at[1] + " 0 48 under 100 false @s");
                player.connection.sendCommand("execute as @s at @s run tp @s ~ ~2 ~");
            } else {
                // The surface at the centre of that block, two blocks up: the
                // same spot every run (spreadplayers picks one at random
                // within a block, so two runs of a shot would not match).
                // Go above it first; the drop waits for the chunks, since
                // "positioned over" refuses an unloaded one.
                String x = blockCentre(at[0]);
                String z = blockCentre(at[1]);
                if (x != null && z != null) {
                    player.connection.sendCommand(in + "tp @s " + x + " 200 " + z);
                    pendingSurface = inDimension + " positioned " + x + " 0 " + z
                            + " positioned over motion_blocking run tp @s ~ ~2 ~";
                    pendingSurfaceAt = BlockPos.containing(Double.parseDouble(x), 0, Double.parseDouble(z));
                } else {
                    // Not plain numbers (~, ^): spreadplayers takes them as they are.
                    player.connection.sendCommand(in + "spreadplayers " + at[0] + " " + at[1] + " 0 1 false @s");
                    player.connection.sendCommand("execute as @s at @s run tp @s ~ ~2 ~");
                }
            }
        }
        dragonTicks = shot.at() != null && shot.at().startsWith("end:") && !shot.flags().contains("fight") ? 0 : -1;
        // "third": the camera behind the player, which then has a body.
        minecraft.options.setCameraType(shot.third() ? CameraType.THIRD_PERSON_BACK : CameraType.FIRST_PERSON);
        if (shot.third() && !shot.hand()) {
            player.connection.sendCommand("gamemode creative");
        }
        // Last shot's test casters go either way (they are found by tag). A
        // live capture never has any, and its chat stays free of the misses.
        if (!live()) {
            clearCasters(player);
        }
        if (pendingSurface == null && pendingWater == null) {
            prepareSpot(player);
        }
        waitTicks = shot.at() != null ? SETTLE_TICKS * 3 : SETTLE_TICKS;
        face(player, shot, PAN_FRAMES);
        // Shader menu flags (pack=, shaders=, set=, profile=, packs, options).
        MenuDriver.prepare(minecraft, shot.flags());
    }

    /**
     * Kills the dragon until its boss bar (and with it the game's boss fog,
     * which hides the End sky) is gone, then lets the shot settle again.
     * The bar shows up a second or so after arrival, once the fight notices
     * the player, and the dragon may only spawn then, so keep trying for a
     * while. Returns whether the shot should keep waiting.
     */
    private boolean endDragonFight(Minecraft minecraft, LocalPlayer player) {
        boolean fog = minecraft.gui.hud.getBossOverlay().shouldCreateWorldFog();
        if (fog && dragonTicks < 20 * 30) {
            if (dragonTicks % 20 == 0) {
                player.connection.sendCommand("execute in minecraft:the_end run kill @e[type=minecraft:ender_dragon]");
            }
            dragonTicks++;
            waitTicks = Math.max(waitTicks, SETTLE_TICKS);
            return true;
        }
        if (fog) {
            System.err.println("[ferridian-capture] the dragon fight is still on: no End sky in this shot");
        }
        dragonTicks++;
        return false;
    }

    /**
     * A row of shadow casters seven blocks ahead on the surface, frozen in
     * place: a cow, a pig, an armor stand in armor holding a sapling, a
     * floating dropped sword, a sheep and a chest.
     */
    private static void summonCasters(LocalPlayer player, float yaw) {
        String at = "execute as @s at @s rotated " + yaw + " 0 positioned ^%d ^ ^7 positioned over motion_blocking run ";
        String tag = "Tags:[\"ferridian_capture\"],Rotation:[" + (yaw + 90.0f) + "f,0f]";
        player.connection.sendCommand(String.format(at, 4) + "summon cow ~ ~ ~ {NoAI:1b,Silent:1b," + tag + "}");
        player.connection.sendCommand(String.format(at, 1) + "summon pig ~ ~ ~ {NoAI:1b,Silent:1b," + tag + "}");
        player.connection.sendCommand(String.format(at, -1) + "summon armor_stand ~ ~ ~ {ShowArms:1b," + tag
                + ",equipment:{head:{id:\"minecraft:iron_helmet\"},chest:{id:\"minecraft:iron_chestplate\"},"
                + "mainhand:{id:\"minecraft:oak_sapling\"}}}");
        player.connection.sendCommand(String.format(at, -3) + "summon item ~ ~ ~ {NoGravity:1b,PickupDelay:32767,"
                + "Age:-32768," + tag + ",Item:{id:\"minecraft:diamond_sword\",count:1}}");
        player.connection.sendCommand(String.format(at, -5) + "summon sheep ~ ~ ~ {NoAI:1b,Silent:1b," + tag + "}");
        // A chest (a block entity), where a marker can find it again.
        player.connection.sendCommand(String.format(at, -7) + "summon marker ~ ~ ~ {Tags:[\"ferridian_capture\","
                + "\"ferridian_capture_block\"]}");
        player.connection.sendCommand("execute at @e[tag=ferridian_capture_block] run setblock ~ ~ ~ chest");
    }

    /**
     * A flat material test bed eight blocks ahead: a row of blocks (metals,
     * ice, polished stone, light sources, ores, glass) with a stained-glass
     * canopy behind it, red on one side and blue on the other, for
     * shininess, emission and coloured shadows. Built on a levelled patch of
     * grass and left in place for the rest of the run (captures start from a
     * fresh copy of the save).
     */
    private static void placeMaterials(LocalPlayer player, float yaw) {
        player.connection.sendCommand("kill @e[tag=ferridian_capture_bed]");
        player.connection.sendCommand("execute as @s at @s rotated " + yaw + " 0 positioned ^ ^ ^8 positioned over"
                + " motion_blocking run summon marker ~ ~ ~ {Tags:[\"ferridian_capture_bed\"],Rotation:[" + yaw
                + "f,0f]}");
        String bed = "execute as @e[tag=ferridian_capture_bed] at @s rotated as @s run ";
        player.connection.sendCommand(bed + "fill ^-6 ^ ^-2 ^6 ^7 ^6 air");
        player.connection.sendCommand(bed + "fill ^-6 ^-1 ^-2 ^6 ^-1 ^6 grass_block");
        player.connection.sendCommand(bed + "fill ^-6 ^-3 ^-2 ^6 ^-2 ^6 dirt");
        String[] blocks = {
            "glass", "nether_gold_ore", "redstone_lamp[lit=true]", "glowstone", "polished_diorite",
            "diamond_ore", "ice", "copper_block", "gold_block", "iron_block"
        };
        for (int i = 0; i < blocks.length; i++) {
            player.connection.sendCommand(bed + "setblock ^" + (5 - i) + " ^ ^ " + blocks[i]);
        }
        player.connection.sendCommand(bed + "fill ^-5 ^4 ^2 ^-1 ^4 ^5 red_stained_glass");
        player.connection.sendCommand(bed + "fill ^1 ^4 ^2 ^5 ^4 ^5 blue_stained_glass");
    }

    /**
     * "pbrwall": a two-high wall five blocks ahead, facing the camera, of
     * the blocks {@code tools/labpbr-testpack.py} gives labPBR maps (stone,
     * cobblestone, planks, the metals, polished diorite, dirt, diamond ore),
     * on a strip of grass. For looking at a PBR resource pack up close.
     */
    private static void placePbrWall(LocalPlayer player, float yaw) {
        // The last shot's wall goes first, or the new one would stand on it.
        player.connection.sendCommand("execute as @e[tag=ferridian_capture_wall] at @s rotated as @s run fill"
                + " ^-5 ^ ^-4 ^5 ^4 ^1 air");
        player.connection.sendCommand("kill @e[tag=ferridian_capture_wall]");
        player.connection.sendCommand("execute as @s at @s rotated " + yaw + " 0 positioned ^ ^ ^5 positioned over"
                + " motion_blocking run summon marker ~ ~ ~ {Tags:[\"ferridian_capture_wall\"],Rotation:[" + yaw
                + "f,0f]}");
        String wall = "execute as @e[tag=ferridian_capture_wall] at @s rotated as @s run ";
        player.connection.sendCommand(wall + "fill ^-5 ^ ^-4 ^5 ^4 ^1 air");
        player.connection.sendCommand(wall + "fill ^-5 ^-1 ^-4 ^5 ^-1 ^1 grass_block");
        String[] blocks = {
            "stone", "cobblestone", "oak_planks", "iron_block", "gold_block", "copper_block", "polished_diorite",
            "dirt", "diamond_ore"
        };
        for (int i = 0; i < blocks.length; i++) {
            player.connection.sendCommand(wall + "fill ^" + (4 - i) + " ^ ^ ^" + (4 - i) + " ^1 ^ " + blocks[i]);
        }
    }

    /**
     * "lights": a grey wall ten blocks ahead on a stone floor, with a row of
     * different light sources in front of it
     * (torch, soul torch, redstone torch, sea lantern, amethyst, soul
     * lantern, glowstone), for coloured block light.
     */
    private static void placeLights(LocalPlayer player, float yaw) {
        // Every command finds the same spot: eight blocks ahead, on the surface.
        String bed = "execute as @s at @s rotated " + yaw + " 0 positioned ^ ^ ^8 positioned over motion_blocking"
                + " run ";
        player.connection.sendCommand(bed + "fill ^-8 ^ ^-2 ^8 ^4 ^2 air");
        player.connection.sendCommand(bed + "fill ^-8 ^-1 ^-2 ^8 ^-1 ^2 smooth_stone");
        player.connection.sendCommand(bed + "fill ^-8 ^ ^2 ^8 ^3 ^2 light_gray_concrete");
        // Far enough apart that each one's own colour shows around it.
        String[] lights = {"soul_lantern", "redstone_torch", "torch", "amethyst_cluster"};
        for (int i = 0; i < lights.length; i++) {
            player.connection.sendCommand(bed + "setblock ^" + (7 - i * 5) + " ^ ^1 " + lights[i]);
        }
    }

    /** Takes away the last "mobs" row, chest included. */
    private static void clearCasters(LocalPlayer player) {
        player.connection.sendCommand("execute at @e[tag=ferridian_capture_block] run setblock ~ ~ ~ air");
        player.connection.sendCommand("kill @e[tag=ferridian_capture]");
    }

    private static BlockPos findWater(Minecraft minecraft, int x0, int z0) {
        for (int r = 0; r <= 64; r++) {
            for (int dx = -r; dx <= r; dx++) {
                for (int dz = -r; dz <= r; dz++) {
                    if (Math.max(Math.abs(dx), Math.abs(dz)) != r) {
                        continue;
                    }
                    int x = x0 + dx;
                    int z = z0 + dz;
                    int top = minecraft.level.getHeight(Heightmap.Types.WORLD_SURFACE, x, z) - 1;
                    boolean deep = true;
                    for (int y = top; y > top - 3; y--) {
                        deep &= minecraft.level.getFluidState(new BlockPos(x, y, z)).is(FluidTags.WATER);
                    }
                    if (deep) {
                        return new BlockPos(x, top - 1, z);
                    }
                }
            }
        }
        return null;
    }

    /**
     * Faces the shot's angles, or with {@code pan=} the pose {@code steps}
     * frames before them. The previous-tick angles are set too, so a frame
     * draws exactly that pose rather than one interpolated toward it.
     */
    private static void face(LocalPlayer player, Shot shot, int steps) {
        slide(player, shot, steps);
        float[] pan = pan(shot);
        if (pan == null) {
            player.setYRot(shot.yaw());
            player.setXRot(shot.pitch());
            return;
        }
        float yaw = shot.yaw() - pan[0] * steps;
        float pitch = shot.pitch() - pan[1] * steps;
        player.setYRot(yaw);
        player.setXRot(pitch);
        player.yRotO = yaw;
        player.xRotO = pitch;
    }

    /**
     * What a shot does where it ends up, so after any drop to the surface
     * or into water: the block at the eye, standing on the ground, and the
     * test beds in front of the camera. Commands run in the order sent, so
     * these see the player where the drop put them.
     */
    private void prepareSpot(LocalPlayer player) {
        Shot shot = pendingSpot;
        pendingSpot = null;
        if (shot == null) {
            return;
        }
        for (String flag : shot.flags()) {
            if (flag.startsWith("eye=")) {
                // In lava or powder snow: the block at the camera's eye.
                player.connection.sendCommand("execute as @s at @s anchored eyes positioned ^ ^ ^ run setblock ~ ~ ~ " + flag.substring(4));
            }
        }
        if (shot.ground()) {
            // "ground": stood on the surface below, so a body's shadow is
            // at its feet. Under water that is the bed (motion_blocking
            // counts the water, and would lift the camera out of it).
            String surface = shot.at() != null && shot.at().startsWith("water:") ? "ocean_floor" : "motion_blocking";
            player.connection.sendCommand("execute as @s at @s positioned over " + surface + " run tp @s ~ ~ ~");
        }
        // "mobs" puts a fresh row on the ground in front of the camera,
        // "blocks" a row of materials.
        if (shot.mobs()) {
            player.connection.sendCommand("kill @e[type=item,distance=..32]");
            summonCasters(player, shot.yaw());
        }
        if (shot.blocks()) {
            placeMaterials(player, shot.yaw());
        }
        if (shot.flags().contains("pbrwall")) {
            placePbrWall(player, shot.yaw());
        }
        if (shot.flags().contains("lights")) {
            placeLights(player, shot.yaw());
        }
        if (shot.flags().contains("cave")) {
            carveCave(player, shot.yaw());
        }
    }

    /**
     * "cave": a tunnel 13 wide, 8 high and 180 long carved ahead of the
     * camera, with torches down its floor every 20 blocks: shot from deep
     * underground, a long view down a cave out of the sky's light, for
     * cave fog. (The fill stays under the game's 32768-block limit.)
     */
    private static void carveCave(LocalPlayer player, float yaw) {
        String here = "execute as @s at @s rotated " + yaw + " 0 run ";
        player.connection.sendCommand(here + "fill ^-6 ^-3 ^1 ^6 ^4 ^180 air");
        for (int z = 10; z <= 170; z += 20) {
            player.connection.sendCommand(here + "setblock ^-5 ^-3 ^" + z + " torch");
        }
    }

    /**
     * Rain eases in and out over a hundred ticks after "weather rain" or
     * "weather clear", so a shot grabbed before it gets there catches it at
     * whatever level the timing gave: wait until it is all the way on or off,
     * and any thunder gone.
     */
    private boolean weatherSettled(Minecraft minecraft) {
        // Only the overworld's rain eases: the Nether and End never rain, and
        // their clients hear only the overworld's start and stop (its level
        // crossing 0.2), so a shot there could wait forever on 0 or 1.
        if (minecraft.level.dimension() != Level.OVERWORLD) {
            return true;
        }
        float rain = minecraft.level.getRainLevel(1.0f);
        // Both "weather rain" and "weather clear" stop thunder, which eases
        // out too (a save left thundering), darkening the sky as it goes.
        float thunder = minecraft.level.getThunderLevel(1.0f);
        if (shots.get(shotIndex).flags().contains("thunder")) {
            return rain >= 1.0f && thunder >= 1.0f;
        }
        return thunder <= 0.0f && (shots.get(shotIndex).rain() ? rain >= 1.0f : rain <= 0.0f);
    }

    /**
     * A drop that lands late in the settle (its chunk was slow) gets a full
     * settle of its own, so the hold for rendered sections and the run-up
     * see the player where it put them, mobs and beds included.
     */
    private void settleAfterDrop() {
        if (waitTicks < SETTLE_TICKS) {
            waitTicks = SETTLE_TICKS;
            moveTicks = 0;
        }
    }

    /** Block 12 to "12.5", block -400 to "-399.5" (its centre), 12.25 as is; null if not a number. */
    static String blockCentre(String coordinate) {
        try {
            BigDecimal value = new BigDecimal(coordinate.trim());
            if (value.stripTrailingZeros().scale() <= 0) {
                value = value.add(new BigDecimal("0.5"));
            }
            return value.toPlainString();
        } catch (NumberFormatException notNumber) {
            return null;
        }
    }

    /**
     * A {@code bob=} shot's walk distance: the camera is held at that point
     * of a full-strength view bob (a stride is 2 blocks); negative is off.
     */
    public static volatile float bobPhase = -1.0f;

    /** Where a {@code move=} shot's run-up arrives (the spot it was set up at); null outside a run-up. */
    private static Vec3 moveBase;

    /**
     * A {@code move=} shot's position {@code steps} frames before the grab,
     * the previous-tick position set too so the frame draws exactly there.
     */
    private static void slide(LocalPlayer player, Shot shot, int steps) {
        float[] move = move(shot);
        if (move == null || moveBase == null) {
            return; // only in the run-up: before it the spot is still being reached
        }
        int moving = Math.max(steps - (int) move[2], 0);
        Vec3 pos = moveBase.subtract(move[0] * moving, 0.0, move[1] * moving);
        player.setPos(pos.x, pos.y, pos.z);
        player.setDeltaMovement(Vec3.ZERO);
        player.xo = player.xOld = pos.x;
        player.yo = player.yOld = pos.y;
        player.zo = player.zOld = pos.z;
    }

    /** A shot's {@code move=dx/dz[/still]}: blocks per frame, and frames held still at the end; or null. */
    private static float[] move(Shot shot) {
        for (String flag : shot.flags()) {
            if (flag.startsWith("move=")) {
                String[] parts = flag.substring(5).split("/");
                try {
                    return new float[] {
                        Float.parseFloat(parts[0]),
                        parts.length > 1 ? Float.parseFloat(parts[1]) : 0.0f,
                        parts.length > 2 ? Float.parseFloat(parts[2]) : 0.0f};
                } catch (NumberFormatException error) {
                    System.err.println("[ferridian-capture] bad " + flag + ": want move=dx/dz[/still]");
                }
            }
        }
        return null;
    }

    /** A shot's {@code burst=N}: how many consecutive frames to grab (1 without it). */
    private static int burst(Shot shot) {
        for (String flag : shot.flags()) {
            if (flag.startsWith("burst=")) {
                try {
                    return Math.max(1, Math.min(Integer.parseInt(flag.substring(6)), PAN_FRAMES));
                } catch (NumberFormatException error) {
                    System.err.println("[ferridian-capture] bad " + flag + ": want burst=N");
                }
            }
        }
        return 1;
    }

    /** A shot's {@code pan=dyaw/dpitch}, in degrees per frame, or null. */
    private static float[] pan(Shot shot) {
        for (String flag : shot.flags()) {
            if (flag.startsWith("pan=")) {
                String[] parts = flag.substring(4).split("/");
                try {
                    return new float[] {Float.parseFloat(parts[0]), parts.length > 1 ? Float.parseFloat(parts[1]) : 0.0f};
                } catch (NumberFormatException error) {
                    System.err.println("[ferridian-capture] bad " + flag + ": want pan=dyaw/dpitch");
                }
            }
        }
        return null;
    }

    private static Saved save(Minecraft minecraft, LocalPlayer player) {
        MinecraftServer server = minecraft.getSingleplayerServer();
        GameRules rules = server.getGlobalGameRules();
        return new Saved(
                minecraft.level.dimension().identifier().toString(),
                player.getX(),
                player.getY(),
                player.getZ(),
                player.getYRot(),
                player.getXRot(),
                minecraft.gameMode.getPlayerMode(),
                minecraft.level.getOverworldClockTime(),
                server.overworld().isRaining(),
                server.overworld().isThundering(),
                rules.get(GameRules.ADVANCE_TIME),
                rules.get(GameRules.ADVANCE_WEATHER),
                minecraft.gui.hud.isHidden(),
                minecraft.options.getCameraType(),
                minecraft.options.pauseOnLostFocus);
    }

    private static void restore(Minecraft minecraft, LocalPlayer player, Saved saved) {
        if (saved == null) {
            return;
        }
        // The capture turned both off.
        if (saved.advanceTime()) {
            player.connection.sendCommand("gamerule advance_time true");
        }
        if (saved.advanceWeather()) {
            player.connection.sendCommand("gamerule advance_weather true");
        }
        player.connection.sendCommand("execute in minecraft:overworld run time set " + saved.clock());
        player.connection.sendCommand(
                "weather " + (saved.thundering() ? "thunder" : saved.raining() ? "rain" : "clear"));
        player.connection.sendCommand("gamemode " + saved.mode().getName());
        player.connection.sendCommand("execute in " + saved.dimension() + " run tp @s " + saved.x() + " "
                + saved.y() + " " + saved.z() + " " + saved.yaw() + " " + saved.pitch());
        minecraft.options.setCameraType(saved.camera());
        if (minecraft.gui.hud.isHidden() != saved.hudHidden()) {
            minecraft.gui.hud.toggle();
        }
        minecraft.options.pauseOnLostFocus = saved.pauseOnLostFocus();
    }

    private void grab(Minecraft minecraft, String name) {
        try {
            Files.createDirectories(directory);
        } catch (Exception error) {
            System.err.println("[ferridian-capture] cannot create " + directory + ": " + error);
            return;
        }
        File target = directory.resolve(name + ".png").toFile();
        System.out.println("[ferridian-capture] " + name + ": " + minecraft.getFps() + " fps");
        pendingWrites.incrementAndGet();
        Screenshot.takeScreenshot(minecraft.gameRenderer.mainRenderTarget(), (NativeImage image) -> {
            try (image) {
                image.writeToFile(target);
                System.out.println("[ferridian-capture] wrote " + target);
            } catch (Exception error) {
                System.err.println("[ferridian-capture] failed writing " + target + ": " + error);
            } finally {
                pendingWrites.decrementAndGet();
            }
        });
    }
}
