package io.ferridian.shim.packs;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * A player's choices for one pack: only the options they changed, saved as
 * a {@code NAME=value} text file beside the pack (Iris keeps
 * {@code shaderpacks/<pack>.txt} the same way). Every value is checked
 * against the pack's own option on the way in, so a hand-edited or stale
 * file can never push a knob outside what the pack declared.
 */
public final class OptionValues {
    private final Map<String, String> changed = new TreeMap<>();

    /** The values in {@code file} that {@code pack} still declares (missing file: none). */
    public static OptionValues load(Path file, ShaderPack pack) {
        OptionValues values = new OptionValues();
        if (file == null || !Files.isRegularFile(file)) {
            return values;
        }
        try {
            for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
                String trimmed = line.trim();
                int eq = trimmed.indexOf('=');
                if (trimmed.isEmpty() || trimmed.startsWith("#") || eq <= 0) {
                    continue;
                }
                String name = trimmed.substring(0, eq).trim();
                pack.option(name).ifPresent(option -> values.set(option, trimmed.substring(eq + 1)));
            }
        } catch (IOException | RuntimeException error) {
            System.err.println("[ferridian] ignoring unreadable options file " + file + ": " + error);
        }
        return values;
    }

    /** Write the changed values (an empty file when everything is default). */
    public void save(Path file, ShaderPack pack) throws IOException {
        List<String> lines = new ArrayList<>();
        lines.add("# Ferridian options for " + pack.name() + ". Delete a line to restore that default.");
        changed.forEach((name, value) -> lines.add(name + "=" + value));
        Files.createDirectories(file.toAbsolutePath().getParent());
        Path temp = file.resolveSibling(file.getFileName() + ".tmp");
        Files.write(temp, lines, StandardCharsets.UTF_8);
        Files.move(temp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    }

    public String get(PackOption option) {
        return changed.getOrDefault(option.id(), option.defaultValue());
    }

    public void set(PackOption option, String value) {
        String sanitized = option.sanitize(value);
        if (sanitized.equals(option.defaultValue())) {
            changed.remove(option.id());
        } else {
            changed.put(option.id(), sanitized);
        }
    }

    public boolean isChanged(PackOption option) {
        return changed.containsKey(option.id());
    }

    public void reset() {
        changed.clear();
    }

    public OptionValues copy() {
        OptionValues copy = new OptionValues();
        copy.changed.putAll(changed);
        return copy;
    }

    /** Everything back to default, then the profile's values. */
    public void applyProfile(ShaderPack pack, String profile) {
        Map<String, String> values = pack.profiles().get(profile);
        if (values == null) {
            return;
        }
        reset();
        values.forEach((name, value) -> pack.option(name).ifPresent(option -> set(option, value)));
    }

    /** The profile these values are exactly, or null ("Custom"). */
    public String matchingProfile(ShaderPack pack) {
        for (Map.Entry<String, Map<String, String>> profile : pack.profiles().entrySet()) {
            OptionValues candidate = new OptionValues();
            candidate.applyProfile(pack, profile.getKey());
            if (candidate.changed.equals(changed)) {
                return profile.getKey();
            }
        }
        return null;
    }

    /** The changed values that come from {@code source}. */
    public Map<String, String> changed(ShaderPack pack, PackOption.Source source) {
        Map<String, String> out = new LinkedHashMap<>();
        for (PackOption option : pack.options()) {
            if (option.source() == source && changed.containsKey(option.id())) {
                out.put(option.id(), changed.get(option.id()));
            }
        }
        return out;
    }

    /** The changed values as {@code {NAME=value, ...}}, for logs. */
    public String changedSummary() {
        return changed.toString();
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof OptionValues values && values.changed.equals(changed);
    }

    @Override
    public int hashCode() {
        return changed.hashCode();
    }
}
