package io.ferridian.shim.packs;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reads a resource pack's {@code settings.glsl} into menu options, and writes
 * the player's choices back into its text as the game loads it.
 *
 * <p>The annotation convention (documented for pack authors in
 * {@code docs/src/pack-authors/options-menu.md}) rides on the trailing
 * comment of each {@code #define}:
 *
 * <pre>
 * // @screen Lighting                                 following options go on the "Lighting" screen
 * #define SUN_BRIGHTNESS 1.5  // [0.0 4.0] Sunlight    slider over [0, 4]
 * #define BLUR 2.0            // [0.0 4.0 step=0.5]    slider with an explicit step
 * #define SAMPLES 8           // [4 8 16 32] Quality   one of these values
 * #define HELD_LIGHT 1        // [OFF ON] Held light   toggle, written as 0 / 1
 * #define TONEMAP 0           // [0=Off 1=Filmic]      labelled choices ("_" reads as a space)
 * #define FANCY                                        value-less: on when defined,
 * // #define FANCY                                     off when commented out
 *
 * // 0 normal, 1 shadow visibility, 2 normals.         a view list in the comment block
 * #define DEBUG_VIEW 0                                 right above: labelled choices
 * </pre>
 *
 * The view list is the form the developer tools ({@code ferridian debug view},
 * F7) already read for {@code DEBUG_VIEW}, so one comment serves both.
 *
 * Unannotated lines degrade gracefully: a number becomes a slider over a range
 * guessed from its default, with any trailing comment as its tooltip; a
 * vector or other expression is not shown at all. Nothing here can fail on a
 * malformed line — it is skipped.
 */
public final class SettingsGlsl {
    private SettingsGlsl() {}

    /** The resource-pack path of the knobs file, and its include id. */
    public static final String PATH = "assets/ferridian/shaders/include/settings.glsl";
    public static final String INCLUDE_ID = "ferridian:settings.glsl";

    private static final Pattern SCREEN = Pattern.compile("^\\s*//\\s*@screen\\s+(.+?)\\s*$");
    private static final Pattern IFNDEF = Pattern.compile("^\\s*#ifndef\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*(//.*)?$");
    /** indent, optional "//" (a commented-out flag), name, value, trailing comment. */
    private static final Pattern DEFINE = Pattern.compile(
            "^(\\s*)(//\\s*)?#define\\s+([A-Za-z_][A-Za-z0-9_]*)(?:[ \\t]+((?:(?!//).)*?))?\\s*(//.*)?$");
    /** A view-list entry: a whole number, a space and a letter, at the start or after "," or ";". */
    private static final Pattern VIEW_ENTRY = Pattern.compile("(?:^|[,;]\\s+)(\\d+) (?=\\p{Alpha})");
    private static final Pattern NUMBER = Pattern.compile("^[-+]?(\\d+\\.?\\d*|\\.\\d+)([eE][-+]?\\d+)?[fF]?$");

    /** One parsed define line. */
    private record Line(String indent, boolean commented, String name, String value, String comment) {}

    private static Line match(String text) {
        Matcher m = DEFINE.matcher(text);
        if (!m.matches()) {
            return null;
        }
        String value = m.group(4) == null ? "" : m.group(4).trim();
        boolean commented = m.group(2) != null;
        // A commented-out define only means "flag off" when it has no value:
        // "// #define FOO 2" is just a comment.
        if (commented && !value.isEmpty()) {
            return null;
        }
        return new Line(m.group(1), commented, m.group(3), value, m.group(5) == null ? "" : m.group(5));
    }

    /** The menu options {@code source} declares, in file order. */
    public static List<PackOption> parse(String source) {
        List<PackOption> options = new ArrayList<>();
        Set<String> seen = new LinkedHashSet<>();
        Set<String> guards = new LinkedHashSet<>();
        String screen = "";
        // The comment lines directly above the current line (an #ifndef in
        // between is allowed), for view lists.
        StringBuilder above = new StringBuilder();
        for (String text : source.split("\r?\n")) {
            Matcher screenMarker = SCREEN.matcher(text);
            if (screenMarker.matches()) {
                screen = screenMarker.group(1);
                above.setLength(0);
                continue;
            }
            Matcher ifndef = IFNDEF.matcher(text);
            if (ifndef.matches()) {
                guards.add(ifndef.group(1));
                continue;
            }
            Line line = match(text);
            if (line == null) {
                String trimmed = text.trim();
                if (trimmed.startsWith("//")) {
                    above.append(trimmed.substring(2)).append(' ');
                } else {
                    above.setLength(0);
                }
                continue;
            }
            String block = above.toString();
            above.setLength(0);
            if (isIncludeGuard(line, guards) || !seen.add(line.name())) {
                continue;
            }
            PackOption option = option(line, screen, block);
            if (option != null) {
                options.add(option);
            }
        }
        return options;
    }

    /**
     * {@code #ifndef X} then a bare {@code #define X} is an include guard, not
     * an option. {@code #ifndef X} then {@code #define X 0} is an overridable
     * default (a tool may define X first), and stays an option: when something
     * else defined X first, that value wins, as it would without the menu.
     */
    private static boolean isIncludeGuard(Line line, Set<String> guards) {
        return guards.contains(line.name()) && line.value().isEmpty();
    }

    private static PackOption option(Line line, String screen, String above) {
        String comment = line.comment().replaceFirst("^//\\s*", "").trim();
        String annotation = null;
        if (comment.startsWith("[")) {
            int close = comment.indexOf(']');
            if (close > 0) {
                annotation = comment.substring(1, close).trim();
                comment = comment.substring(close + 1).trim();
            }
        }
        String label = PackOption.titleCase(line.name());
        String value = line.value();
        if (value.isEmpty()) {
            // A value-less flag: on when defined, off when commented out.
            String state = line.commented() ? PackOption.FLAG_OFF : PackOption.FLAG_ON;
            return new PackOption(line.name(), PackOption.Source.GEOMETRY_DEFINE, PackOption.Kind.TOGGLE, label,
                    comment, screen, state, 0, 1, 1, true, List.of(), List.of(), annotation != null);
        }
        if (annotation != null) {
            PackOption annotated = annotated(line.name(), label, comment, screen, value, annotation);
            if (annotated != null) {
                return annotated;
            }
        }
        if (annotation == null && isInteger(value)) {
            PackOption views = viewList(line.name(), label, comment, screen, value, above);
            if (views != null) {
                return views;
            }
        }
        if (!NUMBER.matcher(value).matches()) {
            // vec3(...), an expression: not something a widget can edit.
            return null;
        }
        double v = Double.parseDouble(value.replaceAll("[fF]$", ""));
        boolean integer = isInteger(value);
        double max = v == 0 ? 1 : Math.abs(v) * 2;
        double min = Math.min(0, v);
        return new PackOption(line.name(), PackOption.Source.GEOMETRY_DEFINE, PackOption.Kind.SLIDER, label, comment,
                screen, value, min, max, integer ? 1 : PackOption.niceStep(min, max), integer, List.of(), List.of(),
                false);
    }

    private static PackOption annotated(
            String name, String label, String comment, String screen, String value, String annotation) {
        List<String> tokens = new ArrayList<>();
        double step = 0;
        for (String token : annotation.split("\\s+")) {
            if (token.startsWith("step=")) {
                try {
                    step = Double.parseDouble(token.substring(5));
                } catch (NumberFormatException ignored) {
                    // a typo'd step falls back to the automatic one
                }
            } else if (!token.isEmpty()) {
                tokens.add(token);
            }
        }
        if (tokens.size() == 2 && tokens.get(0).equalsIgnoreCase("OFF") && tokens.get(1).equalsIgnoreCase("ON")) {
            return new PackOption(name, PackOption.Source.GEOMETRY_DEFINE, PackOption.Kind.TOGGLE, label, comment,
                    screen, value, 0, 1, 1, true, List.of(), List.of(), true);
        }
        boolean labelled = tokens.stream().anyMatch(t -> t.contains("="));
        boolean numeric = tokens.stream().allMatch(t -> NUMBER.matcher(t).matches());
        if (numeric && tokens.size() == 2) {
            double min = Double.parseDouble(tokens.get(0));
            double max = Double.parseDouble(tokens.get(1));
            if (max < min) {
                return null;
            }
            boolean integer = isInteger(tokens.get(0)) && isInteger(tokens.get(1)) && isInteger(value);
            if (step <= 0) {
                step = integer ? 1 : PackOption.niceStep(min, max);
            }
            return new PackOption(name, PackOption.Source.GEOMETRY_DEFINE, PackOption.Kind.SLIDER, label, comment,
                    screen, value, min, max, step, integer, List.of(), List.of(), true);
        }
        if (tokens.isEmpty()) {
            return null;
        }
        List<String> choices = new ArrayList<>();
        List<String> labels = new ArrayList<>();
        for (String token : tokens) {
            int eq = labelled ? token.indexOf('=') : -1;
            choices.add(eq > 0 ? token.substring(0, eq) : token);
            labels.add(eq > 0 ? token.substring(eq + 1).replace('_', ' ') : token);
        }
        if (!choices.contains(value)) {
            // Keep the pack's own default selectable even if the list forgot it.
            choices.add(0, value);
            labels.add(0, value);
        }
        return new PackOption(name, PackOption.Source.GEOMETRY_DEFINE, PackOption.Kind.CHOICE, label, comment, screen,
                value, 0, 0, 0, false, List.copyOf(choices), List.copyOf(labels), true);
    }

    /**
     * Labelled choices from a comment such as {@code 0 normal, 1 shadow
     * visibility, 2 shadow map depth (top-left inset).}: each entry is a whole
     * number then a label running to the next {@code ", <number>"}. A stricter
     * form of {@code parse_view_list} in {@code tools/ferridian/src/debug.rs}:
     * only a comment that starts with an entry, separates entries with commas,
     * has at least two and includes the default counts, so an ordinary
     * description ("2 cascades cover 64 blocks") is never mistaken for one.
     */
    private static PackOption viewList(String name, String label, String comment, String screen, String value, String text) {
        String trimmed = text.trim();
        if (trimmed.isEmpty() || !Character.isDigit(trimmed.charAt(0))) {
            return null;
        }
        Matcher entry = VIEW_ENTRY.matcher(trimmed);
        List<int[]> starts = new ArrayList<>();
        while (entry.find()) {
            starts.add(new int[] {entry.start(1), entry.end(1)});
        }
        if (starts.isEmpty() || starts.get(0)[0] != 0) {
            return null;
        }
        List<String> choices = new ArrayList<>();
        List<String> labels = new ArrayList<>();
        for (int i = 0; i < starts.size(); i++) {
            int end = i + 1 < starts.size() ? starts.get(i + 1)[0] : trimmed.length();
            String number = trimmed.substring(starts.get(i)[0], starts.get(i)[1]);
            String entryLabel = trimmed.substring(starts.get(i)[1], end).trim().replaceAll("[,.;]+$", "").trim();
            if (entryLabel.isEmpty() || choices.contains(number)) {
                continue;
            }
            choices.add(number);
            labels.add(Character.toUpperCase(entryLabel.charAt(0)) + entryLabel.substring(1));
        }
        if (choices.size() < 2 || !choices.contains(value)) {
            return null;
        }
        return new PackOption(name, PackOption.Source.GEOMETRY_DEFINE, PackOption.Kind.CHOICE, label, comment, screen,
                value, 0, 0, 0, false, List.copyOf(choices), List.copyOf(labels), true);
    }

    private static boolean isInteger(String text) {
        return text.matches("[-+]?\\d+");
    }

    /**
     * {@code source} with each define in {@code values} (name to GLSL value,
     * or {@link PackOption#FLAG_ON}/{@link PackOption#FLAG_OFF}) rewritten
     * in place, keeping its indentation and comment. Everything else —
     * guards, unknown names, other lines — is untouched.
     */
    public static String rewrite(String source, Map<String, String> values) {
        if (values.isEmpty()) {
            return source;
        }
        Set<String> guards = new LinkedHashSet<>();
        StringBuilder out = new StringBuilder(source.length() + 64);
        String[] lines = source.split("\n", -1);
        for (int i = 0; i < lines.length; i++) {
            String text = lines[i];
            Matcher ifndef = IFNDEF.matcher(text);
            if (ifndef.matches()) {
                guards.add(ifndef.group(1));
            }
            Line line = match(text.endsWith("\r") ? text.substring(0, text.length() - 1) : text);
            String value = line == null || isIncludeGuard(line, guards) ? null : values.get(line.name());
            if (value != null) {
                boolean flag = PackOption.FLAG_ON.equals(value) || PackOption.FLAG_OFF.equals(value);
                StringBuilder replaced = new StringBuilder(line.indent());
                if (PackOption.FLAG_OFF.equals(value)) {
                    replaced.append("// ");
                }
                replaced.append("#define ").append(line.name());
                if (!flag) {
                    replaced.append(' ').append(value);
                }
                if (!line.comment().isEmpty()) {
                    replaced.append("  ").append(line.comment());
                }
                if (text.endsWith("\r")) {
                    replaced.append('\r');
                }
                text = replaced.toString();
            }
            out.append(text);
            if (i + 1 < lines.length) {
                out.append('\n');
            }
        }
        return out.toString();
    }
}
