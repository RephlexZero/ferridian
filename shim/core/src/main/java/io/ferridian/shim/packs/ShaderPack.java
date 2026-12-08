package io.ferridian.shim.packs;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileVisitOption;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * One installed shader pack, as the menus see it. A pack is a folder:
 *
 * <pre>
 * my_pack/
 *   pack.toml        name, authors, description, [[constant]]s, [[profile]]s
 *   resourcepack/    the geometry stage (GLSL core-shader overrides)
 *   build/           the post chain, as `packc build` writes it
 * </pre>
 *
 * Either stage may be missing: a pack with only {@code resourcepack/} is
 * geometry-only, one with only {@code build/} is post-only. Loading never
 * throws — what is wrong lands in {@link #problems()} for the pack list to
 * show, and the pack is simply not selectable when nothing at all is usable.
 */
public final class ShaderPack {
    private final String id;
    private final Path directory;
    private final String name;
    private final String version;
    private final List<String> authors;
    private final String description;
    private final Path resourcePack;
    private final Path builtPostChain;
    private final List<PackOption> options;
    private final List<String> screens;
    private final Map<String, Map<String, String>> profiles;
    private final List<String> problems;
    private final boolean development;
    /** Identifiers the geometry stage's sources mention; null when unknown (read failed). */
    private final Set<String> geometryIdentifiers;

    private ShaderPack(Builder b) {
        this.id = b.id;
        this.directory = b.directory;
        this.name = b.name;
        this.version = b.version;
        this.authors = List.copyOf(b.authors);
        this.description = b.description;
        this.resourcePack = b.resourcePack;
        this.builtPostChain = b.builtPostChain;
        this.options = List.copyOf(b.options);
        this.screens = List.copyOf(b.screens);
        this.profiles = b.profiles;
        this.problems = List.copyOf(b.problems);
        this.development = b.development;
        this.geometryIdentifiers = b.geometryIdentifiers == null ? null : Set.copyOf(b.geometryIdentifiers);
    }

    /** Stable id: the folder name ("dev:name" for the environment's dev pack). */
    public String id() {
        return id;
    }

    public Path directory() {
        return directory;
    }

    public String name() {
        return name;
    }

    public String version() {
        return version;
    }

    public List<String> authors() {
        return authors;
    }

    public String description() {
        return description;
    }

    /** The geometry stage to mount, if the pack has one. */
    public Optional<Path> resourcePack() {
        return Optional.ofNullable(resourcePack);
    }

    /** The built post chain for the Vulkan layer, if the pack has one. */
    public Optional<Path> builtPostChain() {
        return Optional.ofNullable(builtPostChain);
    }

    public List<PackOption> options() {
        return options;
    }

    /** Sub-screen names in the order the pack declared them ("" is not listed). */
    public List<String> screens() {
        return screens;
    }

    /** Profile name to the values it sets, in declaration order. */
    public Map<String, Map<String, String>> profiles() {
        return profiles;
    }

    /** Human-readable reasons parts of this pack will not work. */
    public List<String> problems() {
        return problems;
    }

    /** The pack named by FERRIDIAN_PACK / FERRIDIAN_RESOURCEPACK (dev runs). */
    public boolean development() {
        return development;
    }

    public boolean usable() {
        return resourcePack != null || builtPostChain != null;
    }

    public Optional<PackOption> option(String optionId) {
        return options.stream().filter(o -> o.id().equals(optionId)).findFirst();
    }

    /**
     * Whether any geometry-stage source reads the {@code #define} {@code optionId},
     * so changing it needs the shaders recompiled. A define nothing mentions
     * past its own declaration in {@code settings.glsl} (the ferrous pack's
     * {@code TAA_JITTER}, which only the shim reads) can change without a
     * resource reload. Errs towards true: a mention inside a string, a
     * redefinition elsewhere, or a source that could not be read all count.
     */
    public boolean geometryReads(String optionId) {
        return geometryIdentifiers == null || geometryIdentifiers.contains(optionId);
    }

    /**
     * Read the pack folder {@code directory}. {@code resourcePackOverride} and
     * {@code builtOverride} replace the default {@code resourcepack/} and
     * {@code build/} locations (the dev pack's env vars point at them).
     */
    public static ShaderPack load(
            String id, Path directory, Path resourcePackOverride, Path builtOverride, boolean development) {
        Builder b = new Builder();
        b.id = id;
        b.directory = directory;
        b.development = development;
        b.name = directory.getFileName() == null ? id : directory.getFileName().toString();
        Path toml = directory.resolve("pack.toml");
        Map<String, Object> manifest = Map.of();
        if (Files.isRegularFile(toml)) {
            try {
                manifest = MiniToml.parse(Files.readString(toml, StandardCharsets.UTF_8));
            } catch (IOException | RuntimeException error) {
                b.problems.add("pack.toml could not be read: " + error.getMessage());
            }
        }
        if (manifest.get("pack") instanceof Map<?, ?> info) {
            if (info.get("name") instanceof String n && !n.isBlank()) {
                b.name = n;
            }
            if (info.get("version") instanceof String v) {
                b.version = v;
            }
            if (info.get("description") instanceof String d) {
                b.description = d;
            }
            if (info.get("authors") instanceof List<?> list) {
                list.forEach(a -> b.authors.add(String.valueOf(a)));
            }
        }

        Path rp = resourcePackOverride != null ? resourcePackOverride : directory.resolve("resourcepack");
        if (Files.isRegularFile(rp.resolve("pack.mcmeta"))) {
            b.resourcePack = rp;
            Path settings = rp.resolve(SettingsGlsl.PATH);
            if (Files.isRegularFile(settings)) {
                try {
                    b.options.addAll(SettingsGlsl.parse(Files.readString(settings, StandardCharsets.UTF_8)));
                } catch (IOException | RuntimeException error) {
                    b.problems.add("settings.glsl could not be read: " + error.getMessage());
                }
            }
            b.geometryIdentifiers = geometryIdentifiers(rp, settings);
        } else if (Files.isDirectory(rp)) {
            b.problems.add("resourcepack/ has no pack.mcmeta: geometry shaders off");
        }

        Path built = builtOverride != null ? builtOverride : directory.resolve("build");
        if (Files.isRegularFile(built.resolve("manifest.toml"))) {
            b.builtPostChain = built;
        } else if (Files.isRegularFile(directory.resolve("pack.toml")) && manifest.containsKey("pass")) {
            b.problems.add("no built post chain (run `packc build` and ship build/): post-processing off");
        }

        if (manifest.get("constant") instanceof List<?> constants) {
            for (Object entry : constants) {
                if (entry instanceof Map<?, ?> c) {
                    PackOption option = constant(c);
                    if (option != null) {
                        b.options.add(option);
                    }
                }
            }
        }
        Set<String> screens = new LinkedHashSet<>();
        for (PackOption option : b.options) {
            if (!option.screen().isEmpty()) {
                screens.add(option.screen());
            }
        }
        b.screens.addAll(screens);

        if (manifest.get("profile") instanceof List<?> profiles) {
            for (Object entry : profiles) {
                if (entry instanceof Map<?, ?> p && p.get("name") instanceof String profileName) {
                    Map<String, String> values = new LinkedHashMap<>();
                    if (p.get("values") instanceof Map<?, ?> v) {
                        v.forEach((k, value) -> values.put(String.valueOf(k), profileValue(value)));
                    }
                    b.profiles.put(profileName, values);
                }
            }
        }
        if (!b.usable()) {
            b.problems.add("neither resourcepack/ nor a built post chain: nothing to run");
        }
        return new ShaderPack(b);
    }

    private static final Pattern IDENTIFIER = Pattern.compile("[A-Za-z_][A-Za-z0-9_]*");
    private static final Pattern COMMENT = Pattern.compile("//[^\\n]*|/\\*.*?\\*/", Pattern.DOTALL);
    private static final Pattern DECLARATION = Pattern.compile("(?m)^[ \\t]*#[ \\t]*define[ \\t]+[A-Za-z_][A-Za-z0-9_]*");

    /**
     * Every identifier in the geometry stage's shader sources, comments
     * stripped and {@code settings.glsl}'s own {@code #define NAME}s left
     * out (their values still count: one define may be built from another).
     * Null if a file could not be read.
     */
    static Set<String> geometryIdentifiers(Path resourcePack, Path settings) {
        Set<String> found = new HashSet<>();
        int sources = 0;
        // A pack can link its shaders in from elsewhere (a dev checkout).
        try (Stream<Path> files = Files.walk(resourcePack, FileVisitOption.FOLLOW_LINKS)) {
            for (Path file : (Iterable<Path>) files.filter(Files::isRegularFile)::iterator) {
                String name = file.getFileName().toString();
                if (!(name.endsWith(".glsl") || name.endsWith(".vsh") || name.endsWith(".fsh")
                        || name.endsWith(".json"))) {
                    continue;
                }
                String source = COMMENT.matcher(Files.readString(file, StandardCharsets.UTF_8)).replaceAll(" ");
                if (file.equals(settings)) {
                    source = DECLARATION.matcher(source).replaceAll(" ");
                } else {
                    sources++;
                }
                Matcher m = IDENTIFIER.matcher(source);
                while (m.find()) {
                    found.add(m.group());
                }
            }
        } catch (IOException | RuntimeException error) {
            return null;
        }
        // No shader besides settings.glsl means they were not found, not
        // that nothing reads the defines: unknown, so every change reloads.
        return sources > 0 ? found : null;
    }

    private static String profileValue(Object value) {
        if (value instanceof Double d) {
            return d == Math.rint(d) && !Double.isInfinite(d) ? Long.toString(d.longValue()) : d.toString();
        }
        if (value instanceof Boolean on) {
            return on ? "1" : "0";
        }
        return String.valueOf(value);
    }

    /** A {@code [[constant]]} as a slider or toggle (vectors are not shown). */
    private static PackOption constant(Map<?, ?> c) {
        if (!(c.get("name") instanceof String constantName) || !(c.get("type") instanceof String type)) {
            return null;
        }
        String label = c.get("label") instanceof String l ? l : PackOption.titleCase(constantName);
        String description = c.get("description") instanceof String d ? d : "";
        String screen = c.get("screen") instanceof String s ? s : "Post-processing";
        Object def = c.get("default");
        switch (type) {
            case "bool" -> {
                boolean on = Boolean.TRUE.equals(def);
                return new PackOption(constantName, PackOption.Source.POST_CONSTANT, PackOption.Kind.TOGGLE, label,
                        description, screen, on ? "1" : "0", 0, 1, 1, true, List.of(), List.of(), true);
            }
            case "f32", "i32", "u32" -> {
                if (!(def instanceof Double d)) {
                    return null;
                }
                boolean integer = !type.equals("f32");
                double min = c.get("min") instanceof Double m ? m : Math.min(0, d);
                double max = c.get("max") instanceof Double m ? m : (d == 0 ? 1 : Math.abs(d) * 2);
                // Named values (a preset picker): a cycle button over
                // min..max, one name each. packc refuses a mismatched list;
                // here one just falls back to the slider.
                if (integer && c.get("choices") instanceof List<?> names && names.size() == max - min + 1) {
                    List<String> values = new ArrayList<>();
                    List<String> labels = new ArrayList<>();
                    for (int i = 0; i < names.size(); i++) {
                        values.add(Long.toString(Math.round(min) + i));
                        labels.add(String.valueOf(names.get(i)));
                    }
                    String chosen = Long.toString(Math.round(d));
                    return new PackOption(constantName, PackOption.Source.POST_CONSTANT, PackOption.Kind.CHOICE,
                            label, description, screen, values.contains(chosen) ? chosen : values.get(0), min, max,
                            1, true, List.copyOf(values), List.copyOf(labels), true);
                }
                double step = integer ? 1 : PackOption.niceStep(min, max);
                PackOption shape = new PackOption(constantName, PackOption.Source.POST_CONSTANT,
                        PackOption.Kind.SLIDER, label, description, screen, "0", min, max, step, integer, List.of(),
                        List.of(), true);
                String formatted = shape.format(d, false);
                return new PackOption(constantName, PackOption.Source.POST_CONSTANT, PackOption.Kind.SLIDER, label,
                        description, screen, formatted, min, max, step, integer, List.of(), List.of(), true);
            }
            default -> {
                return null;
            }
        }
    }

    private static final class Builder {
        String id;
        Path directory;
        String name;
        String version = "";
        final List<String> authors = new ArrayList<>();
        String description = "";
        Path resourcePack;
        Path builtPostChain;
        final List<PackOption> options = new ArrayList<>();
        final List<String> screens = new ArrayList<>();
        final Map<String, Map<String, String>> profiles = new LinkedHashMap<>();
        final List<String> problems = new ArrayList<>();
        boolean development;
        Set<String> geometryIdentifiers;

        boolean usable() {
            return resourcePack != null || builtPostChain != null;
        }
    }
}
