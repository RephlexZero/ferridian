package io.ferridian.shim.packs;

import java.math.BigDecimal;
import java.util.List;
import java.util.Locale;

/**
 * One knob in a pack's options menu: a geometry {@code #define} from the
 * resource pack's {@code settings.glsl}, or a post-chain {@code [[constant]]}
 * from {@code pack.toml}. Values are carried as the exact text that ends up
 * in GLSL (or, for constants, a decimal number), so a value round-trips
 * through the menu, the {@code .txt} file and the shader unchanged.
 *
 * @param id the define or constant name, as the shader reads it
 * @param source where the value is applied
 * @param kind which widget edits it
 * @param label what the menu shows
 * @param description the tooltip ("" for none)
 * @param screen the options screen it sits on ("" for the pack's main one)
 * @param defaultValue the pack's own value
 * @param min slider bounds (sliders only)
 * @param max slider bounds (sliders only)
 * @param step slider resolution (sliders only; 1 for integers)
 * @param integer whether a slider's values are whole numbers
 * @param choices the values a {@link Kind#CHOICE} cycles through, in order
 * @param choiceLabels how each choice reads in the menu (same order)
 * @param annotated whether the pack annotated it (an unannotated define's
 *     range is a guess from its default)
 */
public record PackOption(
        String id,
        Source source,
        Kind kind,
        String label,
        String description,
        String screen,
        String defaultValue,
        double min,
        double max,
        double step,
        boolean integer,
        List<String> choices,
        List<String> choiceLabels,
        boolean annotated) {

    public enum Source {
        /** A {@code #define} in {@code settings.glsl}: needs a resource reload. */
        GEOMETRY_DEFINE,
        /** A {@code [[constant]]}: reaches the post chain live. */
        POST_CONSTANT
    }

    public enum Kind {
        /** A number in [min, max]. */
        SLIDER,
        /** Two states: "0"/"1", or a value-less define on/off ({@link #FLAG_ON}). */
        TOGGLE,
        /** One of {@link #choices()}. */
        CHOICE
    }

    /** A value-less {@code #define NAME} that is on. */
    public static final String FLAG_ON = "<defined>";
    /** A value-less {@code #define NAME} that is commented out. */
    public static final String FLAG_OFF = "<undefined>";

    /** Whether {@code value} means "on" for a {@link Kind#TOGGLE}. */
    public static boolean isOn(String value) {
        if (FLAG_ON.equals(value)) {
            return true;
        }
        if (FLAG_OFF.equals(value)) {
            return false;
        }
        try {
            return Double.parseDouble(value) != 0.0;
        } catch (NumberFormatException e) {
            return "true".equalsIgnoreCase(value);
        }
    }

    /** The on/off value of this toggle in its own spelling. */
    public String toggleValue(boolean on) {
        if (FLAG_ON.equals(defaultValue) || FLAG_OFF.equals(defaultValue)) {
            return on ? FLAG_ON : FLAG_OFF;
        }
        if (!choices.isEmpty()) {
            return on ? choices.get(choices.size() - 1) : choices.get(0);
        }
        return on ? "1" : "0";
    }

    /**
     * {@code value} snapped onto this option's range and step and spelled the
     * way GLSL (and the pack's own default) spells it: "1.25", "3", never
     * "1.2500000001". Choices and toggles pass through.
     */
    public String format(double value) {
        return format(value, true);
    }

    /**
     * As {@link #format(double)}; without {@code snap} the value is only
     * clamped (a pack's default, or a hand-edited file, may sit between
     * slider steps and must survive unchanged).
     */
    public String format(double value, boolean snap) {
        if (kind != Kind.SLIDER) {
            return defaultValue;
        }
        double clamped = Math.max(min, Math.min(max, value));
        double snapped = snap && step > 0 ? min + Math.round((clamped - min) / step) * step : clamped;
        snapped = Math.max(min, Math.min(max, snapped));
        if (integer) {
            return Long.toString(Math.round(snapped));
        }
        int decimals = snap ? Math.max(1, decimals(step)) : 6;
        String text = BigDecimal.valueOf(snapped)
                .setScale(decimals, java.math.RoundingMode.HALF_UP)
                .stripTrailingZeros()
                .toPlainString();
        return text.contains(".") ? text : text + ".0";
    }

    /** A value read back from a file or the menu, made valid for this option (else the default). */
    public String sanitize(String value) {
        if (value == null) {
            return defaultValue;
        }
        String trimmed = value.trim();
        switch (kind) {
            case SLIDER -> {
                if (trimmed.equals(defaultValue)) {
                    return defaultValue;
                }
                try {
                    return format(Double.parseDouble(trimmed.replaceAll("[fF]$", "")), false);
                } catch (NumberFormatException e) {
                    return defaultValue;
                }
            }
            case TOGGLE -> {
                return toggleValue(isOn(trimmed));
            }
            default -> {
                return choices.contains(trimmed) ? trimmed : defaultValue;
            }
        }
    }

    /** How the menu shows {@code value}. */
    public String display(String value) {
        return switch (kind) {
            case TOGGLE -> isOn(value) ? "ON" : "OFF";
            case CHOICE -> {
                int index = choices.indexOf(value);
                yield index >= 0 && index < choiceLabels.size() ? choiceLabels.get(index) : value;
            }
            case SLIDER -> value;
        };
    }

    /** A slider's position, 0..1, for {@code value}. */
    public double fraction(String value) {
        try {
            double v = Double.parseDouble(value);
            return max > min ? Math.max(0, Math.min(1, (v - min) / (max - min))) : 0;
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    private static int decimals(double step) {
        if (step <= 0) {
            return 3;
        }
        BigDecimal exact = BigDecimal.valueOf(step).stripTrailingZeros();
        return Math.max(0, Math.min(6, exact.scale()));
    }

    /** "ao_radius" / "SKY_EXPOSURE" to "Ao Radius" / "Sky Exposure". */
    public static String titleCase(String id) {
        StringBuilder out = new StringBuilder();
        for (String word : id.toLowerCase(Locale.ROOT).split("_")) {
            if (word.isEmpty()) {
                continue;
            }
            if (!out.isEmpty()) {
                out.append(' ');
            }
            out.append(Character.toUpperCase(word.charAt(0))).append(word.substring(1));
        }
        return out.toString();
    }

    /** A 1-2-5 step giving about a hundred slider positions across [min, max]. */
    public static double niceStep(double min, double max) {
        double raw = (max - min) / 100.0;
        if (!(raw > 0)) {
            return 0.01;
        }
        double magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
        double normalized = raw / magnitude;
        double nice = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
        return nice * magnitude;
    }
}
