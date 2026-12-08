package io.ferridian.shim.client;

import io.ferridian.shim.contract.NativeBridge;
import io.ferridian.shim.packs.LayerControl;
import io.ferridian.shim.packs.OptionValues;
import io.ferridian.shim.packs.PackOption;
import io.ferridian.shim.packs.PackRegistry;
import io.ferridian.shim.packs.SettingsGlsl;
import io.ferridian.shim.packs.ShaderPack;
import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Properties;
import net.minecraft.client.Minecraft;

/**
 * The player-facing state behind the shader menus: which pack is selected,
 * whether shaders are on, and that pack's options — and how each change
 * reaches the game:
 *
 * <ul>
 *   <li>the geometry stage by remounting the pack's {@code resourcepack/}
 *       and reloading resources ({@link #mountedResourcePack()} is what the
 *       loader's pack source mounts; {@link #rewriteInclude} injects the
 *       player's {@code #define}s as {@code settings.glsl} loads);
 *   <li>the post chain through the Vulkan layer's control channel
 *       ({@link LayerControl}): a pack switch is one {@code selectPack}, a
 *       constant is one live {@code setConstant}, no reload, no rebuild.
 * </ul>
 *
 * Nothing here may crash the game. A pack whose geometry shaders fail to
 * compile is unmounted and the game falls back to vanilla
 * ({@link #onResourceReloadFailed}); a post chain the layer cannot load
 * leaves the frame vanilla. Either way the player gets a toast
 * ({@link PlayerNotices}), and the pack list shows what went wrong.
 */
public final class ShaderPackManager {
    public static final ShaderPackManager INSTANCE = new ShaderPackManager();

    private PackRegistry registry;
    private List<ShaderPack> packs = List.of();
    private ShaderPack selected;
    private boolean enabled = true;
    private OptionValues values = new OptionValues();
    /** The selected pack's geometry failed to load: keep it unmounted. */
    private String geometryFailure;
    private String postFailure;
    private int lastLayerState = Integer.MIN_VALUE;
    private boolean initialized;
    /** A loader-detected incompatibility (another renderer), shown on the pack screen. */
    private volatile String compatibilityNotice;
    private volatile boolean geometrySupported = true;

    private ShaderPackManager() {}

    /** Discover packs and restore the saved selection. Idempotent. */
    public synchronized void init(Path gameDirectory) {
        if (initialized) {
            return;
        }
        initialized = true;
        Map<String, String> env = System.getenv();
        Path root = gameDirectory.resolve("ferridian");
        // A scripted capture keeps its own state, so it neither reads a
        // player's (or another run's) options nor leaves its own behind.
        String capture = env.get("FERRIDIAN_CAPTURE");
        Path state = capture != null && !capture.isEmpty() ? Path.of(capture).resolve("ferridian-state") : root;
        registry = new PackRegistry(root.resolve("packs"), state, env);
        packs = registry.scan();
        Properties config = registry.loadConfig();
        enabled = !"false".equals(config.getProperty("enabled"));
        String wanted = config.getProperty("pack");
        Optional<ShaderPack> dev = packs.stream().filter(ShaderPack::development).findFirst();
        if (dev.isPresent()) {
            // A dev launch runs the pack it was launched with.
            selected = dev.get();
            enabled = true;
        } else {
            selected = packs.stream().filter(p -> p.id().equals(wanted)).findFirst()
                    .orElse(packs.stream().filter(ShaderPack::usable).findFirst().orElse(null));
        }
        loadValues();
        System.out.println("[ferridian] " + packs.size() + " shader pack(s) in " + registry.packsDirectory()
                + "; selected: " + (selected == null ? "none" : selected.id()) + (enabled ? "" : " (off)"));
        applyPostChain(true);
    }

    // ---------------------------------------------------------------- state

    public synchronized List<ShaderPack> packs() {
        return packs;
    }

    public synchronized ShaderPack selected() {
        return selected;
    }

    public synchronized boolean enabled() {
        return enabled;
    }

    public synchronized OptionValues values() {
        return values.copy();
    }

    /** The selected pack's current value for option {@code id}, if it declares one. */
    public synchronized Optional<String> optionValue(String id) {
        return selected == null ? Optional.empty() : selected.option(id).map(values::get);
    }

    public synchronized Optional<String> geometryFailure() {
        return Optional.ofNullable(geometryFailure);
    }

    public synchronized Optional<String> postFailure() {
        return Optional.ofNullable(postFailure);
    }

    /**
     * Whether this loader runs the pack's geometry stage (its
     * {@code resourcepack/}: the Fabric shim does, the NeoForge shim does not
     * yet). Without it nothing is mounted and {@code #define}s are hidden.
     */
    public void setGeometrySupported(boolean supported) {
        geometrySupported = supported;
    }

    /** Whether changing {@code option} can show in this game. */
    public boolean canApply(PackOption option) {
        return option.source() == PackOption.Source.GEOMETRY_DEFINE ? geometrySupported : LayerControl.isBound();
    }

    public Optional<String> compatibilityNotice() {
        return Optional.ofNullable(compatibilityNotice);
    }

    /**
     * Record that another mod replaces the renderer the geometry stage hooks
     * (Sodium, today), so the pack screen can say why the world looks vanilla.
     */
    public void setCompatibilityNotice(String notice) {
        compatibilityNotice = notice;
    }

    public synchronized Path packsDirectory() {
        return registry == null ? Path.of("ferridian", "packs") : registry.packsDirectory();
    }

    /** What the geometry stage mounts right now, if anything. */
    public synchronized Optional<Path> mountedResourcePack() {
        if (!geometrySupported || !enabled || selected == null || geometryFailure != null) {
            return Optional.empty();
        }
        return selected.resourcePack();
    }

    /**
     * The player's {@code #define} values written into the selected pack's
     * {@code settings.glsl} as the game loads it. Any other include, or no
     * changes, passes through untouched.
     */
    public String rewriteInclude(String includeId, String source) {
        Map<String, String> defines;
        synchronized (this) {
            if (!SettingsGlsl.INCLUDE_ID.equals(includeId) || mountedResourcePack().isEmpty()) {
                return source;
            }
            defines = values.changed(selected, PackOption.Source.GEOMETRY_DEFINE);
        }
        if (defines.isEmpty()) {
            return source;
        }
        return SettingsGlsl.rewrite(source, defines);
    }

    // -------------------------------------------------------------- changes

    /** Rescan the packs folder (the pack screen's refresh). */
    public synchronized void rescan() {
        if (registry == null) {
            return;
        }
        String id = selected == null ? null : selected.id();
        packs = registry.scan();
        selected = packs.stream().filter(p -> p.id().equals(id)).findFirst().orElse(selected);
    }

    /** Switch to {@code pack} (and turn shaders on); a no-op if it is already running. */
    public void select(ShaderPack pack) {
        synchronized (this) {
            if (pack == null || (pack == selected && enabled && geometryFailure == null)) {
                return;
            }
            selected = pack;
            enabled = true;
            geometryFailure = null;
            loadValues();
            saveConfig();
        }
        applyPostChain(false);
        reloadResources();
        PlayerNotices.info("Shaders: " + pack.name(), pack.problems().isEmpty() ? null : pack.problems().get(0));
    }

    public void setEnabled(boolean on) {
        synchronized (this) {
            if (on == enabled) {
                return;
            }
            enabled = on;
            geometryFailure = null;
            saveConfig();
        }
        applyPostChain(false);
        reloadResources();
        PlayerNotices.info(on ? "Shaders on" + (selected == null ? "" : ": " + selected.name()) : "Shaders off",
                null);
    }

    public void toggle() {
        setEnabled(!enabled());
    }

    /**
     * Apply the options menu's values: constants live through the layer,
     * {@code #define}s by reloading resources (only if one a shader reads
     * changed).
     */
    public void applyValues(OptionValues newValues) {
        boolean geometryChanged;
        synchronized (this) {
            if (selected == null) {
                return;
            }
            geometryChanged = !compiledDefines(newValues).equals(compiledDefines(values));
            values = newValues.copy();
            try {
                values.save(registry.optionsFile(selected), selected);
            } catch (IOException error) {
                System.err.println("[ferridian] cannot save options: " + error);
            }
        }
        pushConstants();
        if (geometryChanged && mountedResourcePack().isPresent()) {
            reloadResources();
        }
    }

    /**
     * The changed {@code #define}s some geometry shader reads: one only the
     * shim reads (the ferrous pack's {@code TAA_JITTER}) takes effect without
     * a reload, so flipping it does not recompile anything.
     */
    private Map<String, String> compiledDefines(OptionValues from) {
        Map<String, String> defines = new HashMap<>(from.changed(selected, PackOption.Source.GEOMETRY_DEFINE));
        defines.keySet().removeIf(id -> !selected.geometryReads(id));
        return defines;
    }

    /** The reload key: re-read the pack from disk and reload everything. */
    public void reload() {
        synchronized (this) {
            geometryFailure = null;
            rescan();
            loadValues();
        }
        applyPostChain(false);
        reloadResources();
        PlayerNotices.info("Reloaded " + (selected == null ? "shaders" : selected.name()), null);
    }

    // ------------------------------------------------------ failure handling

    /**
     * A resource reload failed. If our geometry stage was mounted it is the
     * likely cause: unmount it, tell the player, and ask for a fallback
     * reload (the caller runs it in place of vanilla's rollback, which would
     * otherwise drop every resource pack or quit to the title screen).
     *
     * @return whether the caller should retry the reload without the pack
     */
    public boolean onResourceReloadFailed(Throwable error) {
        String packName;
        synchronized (this) {
            if (mountedResourcePack().isEmpty()) {
                return false;
            }
            packName = selected.name();
            geometryFailure = summarize(error);
        }
        System.err.println("[ferridian] " + packName + "'s geometry shaders failed to load; "
                + "falling back to vanilla: " + error);
        PlayerNotices.error(packName + " failed to load", "Running vanilla shaders. Fix it and press reload.");
        return true;
    }

    /**
     * Called at the start of every resource reload. A recovery reload (our
     * own fallback, run with {@code isRecovery}) keeps the failure; any other
     * (F3+T, the reload key, a pack change) gives a fixed pack another chance.
     */
    public synchronized void onResourceReloadStarting(boolean isRecovery) {
        if (!isRecovery) {
            geometryFailure = null;
        }
    }

    /** Once per client tick: surface the layer's post-chain outcome. */
    public void tick() {
        int state = LayerControl.state();
        if (state == lastLayerState) {
            return;
        }
        lastLayerState = state;
        if (state == NativeBridge.PACK_FAILED) {
            String message = LayerControl.message();
            String name;
            synchronized (this) {
                postFailure = message;
                name = selected == null ? "The pack" : selected.name();
            }
            System.err.println("[ferridian] post chain failed: " + message);
            PlayerNotices.error(name + ": post-processing failed", "Running without it. " + message);
        } else if (state == NativeBridge.PACK_ACTIVE || state == NativeBridge.PACK_OFF) {
            synchronized (this) {
                postFailure = null;
            }
        }
    }

    // ------------------------------------------------------------- plumbing

    private synchronized void loadValues() {
        values = selected == null ? new OptionValues() : OptionValues.load(registry.optionsFile(selected), selected);
    }

    private synchronized void saveConfig() {
        if (registry != null) {
            registry.saveConfig(enabled, selected == null ? null : selected.id());
        }
    }

    /**
     * Tell the layer which post chain to run. At startup a dev pack the
     * layer already loaded from FERRIDIAN_PACK is left alone (it is running,
     * and `packc serve` hot-reloads it).
     */
    private void applyPostChain(boolean startup) {
        String built;
        boolean alreadyRunning;
        synchronized (this) {
            built = enabled && selected != null ? selected.builtPostChain().map(Path::toString).orElse(null) : null;
            String env = System.getenv("FERRIDIAN_PACK");
            alreadyRunning = startup && built != null && env != null && !env.isEmpty()
                    && Objects.equals(Path.of(env).toAbsolutePath().normalize(), Path.of(built).normalize());
        }
        if (!alreadyRunning) {
            LayerControl.selectPack(built);
        }
        pushConstants();
    }

    private void pushConstants() {
        Map<String, String> constants;
        synchronized (this) {
            constants = selected == null ? Map.of() : values.changed(selected, PackOption.Source.POST_CONSTANT);
        }
        LayerControl.setConstants(constants);
    }

    private static void reloadResources() {
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft != null) {
            minecraft.execute(minecraft::reloadResourcePacks);
        }
    }

    private static String summarize(Throwable error) {
        Throwable root = error;
        while (root.getCause() != null && root.getCause() != root) {
            root = root.getCause();
        }
        String message = root.getMessage();
        if (message == null) {
            return root.getClass().getSimpleName();
        }
        // "Failed to load required shader programs:" then one "- id" line
        // each: one line for the toast and the pack screen.
        List<String> lines = message.lines().map(String::strip).filter(line -> !line.isEmpty())
                .map(line -> line.startsWith("- ") ? line.substring(2) : line)
                .map(line -> line.replace("minecraft:pipeline/", ""))
                .toList();
        if (lines.size() <= 1) {
            return lines.isEmpty() ? message : lines.get(0);
        }
        return lines.get(0) + " " + String.join(", ", lines.subList(1, lines.size()));
    }
}
