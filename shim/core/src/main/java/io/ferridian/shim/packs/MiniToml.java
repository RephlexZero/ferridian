package io.ferridian.shim.packs;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Just enough TOML to read a pack's {@code pack.toml} for the in-game menus:
 * {@code [table]} and {@code [[array]]} headers, {@code key = value} with
 * strings, numbers, booleans, arrays (which may span lines) and inline
 * tables, and {@code #} comments. Values come back as {@link String},
 * {@link Double}, {@link Boolean}, {@link List} and {@link Map}.
 *
 * <p>{@code packc} validates the real manifest with a real TOML parser; the
 * shim only reads the few fields its menus show, so anything this does not
 * understand is skipped, never fatal.
 */
public final class MiniToml {
    private MiniToml() {}

    /** The document's root table. */
    public static Map<String, Object> parse(String text) {
        Map<String, Object> root = new LinkedHashMap<>();
        Map<String, Object> current = root;
        String[] lines = text.split("\r?\n", -1);
        for (int i = 0; i < lines.length; i++) {
            String line = stripComment(lines[i]).trim();
            if (line.isEmpty()) {
                continue;
            }
            if (line.startsWith("[[") && line.endsWith("]]")) {
                String name = line.substring(2, line.length() - 2).trim();
                Map<String, Object> table = new LinkedHashMap<>();
                arrayOfTables(root, name).add(table);
                current = table;
                continue;
            }
            if (line.startsWith("[") && line.endsWith("]")) {
                current = table(root, line.substring(1, line.length() - 1).trim());
                continue;
            }
            int eq = line.indexOf('=');
            if (eq <= 0) {
                continue;
            }
            String key = unquote(line.substring(0, eq).trim());
            StringBuilder value = new StringBuilder(line.substring(eq + 1).trim());
            // A multi-line array or inline table: keep reading until the
            // brackets balance.
            while (!balanced(value) && i + 1 < lines.length) {
                value.append(' ').append(stripComment(lines[++i]).trim());
            }
            Cursor cursor = new Cursor(value.toString());
            try {
                current.put(key, cursor.value());
            } catch (RuntimeException skipped) {
                // Not something the menus read; packc reports real errors.
            }
        }
        return root;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> table(Map<String, Object> root, String dotted) {
        Map<String, Object> table = root;
        for (String part : dotted.split("\\.")) {
            Object next = table.computeIfAbsent(unquote(part.trim()), k -> new LinkedHashMap<String, Object>());
            if (next instanceof List<?> list && !list.isEmpty() && list.get(list.size() - 1) instanceof Map<?, ?>) {
                next = list.get(list.size() - 1);
            }
            if (!(next instanceof Map<?, ?>)) {
                return new LinkedHashMap<>();
            }
            table = (Map<String, Object>) next;
        }
        return table;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> arrayOfTables(Map<String, Object> root, String name) {
        Object existing = root.get(name);
        if (existing instanceof List<?> list) {
            return (List<Object>) list;
        }
        List<Object> list = new ArrayList<>();
        root.put(name, list);
        return list;
    }

    /** Drops a {@code #} comment, minding quoted strings. */
    static String stripComment(String line) {
        boolean inString = false;
        char quote = 0;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (inString) {
                if (c == '\\' && quote == '"') {
                    i++;
                } else if (c == quote) {
                    inString = false;
                }
            } else if (c == '"' || c == '\'') {
                inString = true;
                quote = c;
            } else if (c == '#') {
                return line.substring(0, i);
            }
        }
        return line;
    }

    private static boolean balanced(CharSequence text) {
        int depth = 0;
        boolean inString = false;
        char quote = 0;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (inString) {
                if (c == '\\' && quote == '"') {
                    i++;
                } else if (c == quote) {
                    inString = false;
                }
            } else if (c == '"' || c == '\'') {
                inString = true;
                quote = c;
            } else if (c == '[' || c == '{') {
                depth++;
            } else if (c == ']' || c == '}') {
                depth--;
            }
        }
        return depth <= 0;
    }

    private static String unquote(String key) {
        if (key.length() >= 2 && (key.startsWith("\"") || key.startsWith("'")) && key.endsWith(key.substring(0, 1))) {
            return key.substring(1, key.length() - 1);
        }
        return key;
    }

    private static final class Cursor {
        private final String text;
        private int at;

        Cursor(String text) {
            this.text = text;
        }

        Object value() {
            skipSpace();
            char c = text.charAt(at);
            if (c == '"' || c == '\'') {
                return string();
            }
            if (c == '[') {
                at++;
                List<Object> list = new ArrayList<>();
                while (true) {
                    skipSpace();
                    if (text.charAt(at) == ']') {
                        at++;
                        return list;
                    }
                    list.add(value());
                    skipSpace();
                    if (text.charAt(at) == ',') {
                        at++;
                    }
                }
            }
            if (c == '{') {
                at++;
                Map<String, Object> table = new LinkedHashMap<>();
                while (true) {
                    skipSpace();
                    if (text.charAt(at) == '}') {
                        at++;
                        return table;
                    }
                    int eq = text.indexOf('=', at);
                    String key = unquote(text.substring(at, eq).trim());
                    at = eq + 1;
                    table.put(key, value());
                    skipSpace();
                    if (text.charAt(at) == ',') {
                        at++;
                    }
                }
            }
            int start = at;
            while (at < text.length() && ",]}".indexOf(text.charAt(at)) < 0) {
                at++;
            }
            String bare = text.substring(start, at).trim();
            if (bare.equals("true") || bare.equals("false")) {
                return Boolean.valueOf(bare);
            }
            return Double.valueOf(bare.replace("_", ""));
        }

        private String string() {
            char quote = text.charAt(at++);
            StringBuilder out = new StringBuilder();
            while (text.charAt(at) != quote) {
                char c = text.charAt(at++);
                if (c == '\\' && quote == '"') {
                    char escaped = text.charAt(at++);
                    out.append(switch (escaped) {
                        case 'n' -> '\n';
                        case 't' -> '\t';
                        default -> escaped;
                    });
                } else {
                    out.append(c);
                }
            }
            at++;
            return out.toString();
        }

        private void skipSpace() {
            while (at < text.length() && Character.isWhitespace(text.charAt(at))) {
                at++;
            }
        }
    }
}
