package io.ferridian.shim.render.dev;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import net.minecraft.client.renderer.ShaderDefines;

/**
 * Define overrides from the dev channel's {@code defines.properties}
 * ({@code ferridian debug view normals} writes {@code DEBUG_VIEW=3}),
 * applied to every pipeline the shim extends (those carrying
 * {@code FERRIDIAN}) when it compiles. This is how a debug view changes
 * without anyone editing the pack: the pack's {@code settings.glsl} declares
 * {@code #ifndef DEBUG_VIEW / #define DEBUG_VIEW 0 / #endif}, and the
 * override wins.
 */
public final class DevDefines {
    private static volatile Map<String, String> overrides = read();
    private static final Map<ShaderDefines, ShaderDefines> MERGED = new ConcurrentHashMap<>();

    private DevDefines() {}

    private static Map<String, String> read() {
        Path dir = DevChannel.dir();
        Map<String, String> out = new LinkedHashMap<>();
        if (dir == null) {
            return out;
        }
        try {
            for (String line : Files.readAllLines(dir.resolve("defines.properties"))) {
                String trimmed = line.strip();
                int eq = trimmed.indexOf('=');
                if (trimmed.isEmpty() || trimmed.startsWith("#") || eq <= 0) {
                    continue;
                }
                out.put(trimmed.substring(0, eq).strip(), trimmed.substring(eq + 1).strip());
            }
        } catch (IOException e) {
            // No overrides yet.
        }
        return out;
    }

    /** Re-read the file (before a reload compiles anything). */
    public static void reload() {
        overrides = read();
        MERGED.clear();
    }

    public static Map<String, String> get() {
        return overrides;
    }

    /** The current {@code DEBUG_VIEW} override, 0 when none. */
    public static int debugView() {
        try {
            return Integer.parseInt(overrides.getOrDefault("DEBUG_VIEW", "0"));
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    /** {@code base} plus the overrides, for a Ferridian-extended pipeline. */
    public static ShaderDefines apply(ShaderDefines base) {
        Map<String, String> current = overrides;
        if (current.isEmpty() || !(base.flags().contains("FERRIDIAN") || base.values().containsKey("FERRIDIAN"))) {
            return base;
        }
        return MERGED.computeIfAbsent(base, b -> {
            Map<String, String> values = new LinkedHashMap<>(b.values());
            values.putAll(current);
            return new ShaderDefines(Map.copyOf(values), b.flags());
        });
    }

    /** Write {@code defines.properties} (the F7 key does, as well as the CLI). */
    static void set(String name, String value) {
        Map<String, String> next = new LinkedHashMap<>(overrides);
        if (value == null) {
            next.remove(name);
        } else {
            next.put(name, value);
        }
        StringBuilder text = new StringBuilder("# Define overrides `ferridian debug` injects into the pack's shaders.\n");
        next.forEach((k, v) -> text.append(k).append('=').append(v).append('\n'));
        DevChannel.writeAtomic("defines.properties", text.toString());
        overrides = next;
        MERGED.clear();
    }
}
