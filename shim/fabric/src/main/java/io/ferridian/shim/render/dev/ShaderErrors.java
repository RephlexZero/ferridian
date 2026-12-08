package io.ferridian.shim.render.dev;

import com.mojang.renderpearl.api.pipeline.ShaderType;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Shader compile errors from the game's own compiler (shaderc), captured
 * where {@code PipelineBuilder} logs them. The CLI's offline check should
 * have caught them first; these are what it couldn't (or a reload nobody
 * checked, like F3+T), shown in the overlay and reported in
 * {@code game.json}.
 */
public final class ShaderErrors {
    /** One problem: {@code file} is a resource id ({@code minecraft:core/terrain.fsh}). */
    public record Entry(String pipeline, String file, int line, String message) {}

    /** shaderc: {@code <name>:<line>: error: <message>}; the name can contain ':'. */
    private static final Pattern LINE = Pattern.compile("^(.*):(\\d+): (?:error|fatal error): (.*)$");

    private static final List<Entry> ENTRIES = new ArrayList<>();

    /** The stage being compiled on this thread ({@code GlslCompilerMixin}). */
    private static final ThreadLocal<ShaderType> STAGE = new ThreadLocal<>();

    private ShaderErrors() {}

    public static void compiling(ShaderType type) {
        STAGE.set(type);
    }

    public static synchronized void clear() {
        ENTRIES.clear();
    }

    /**
     * The distinct problems: one entry per file, line and message however
     * many pipelines hit it (an include breaks dozens at once; the pipeline
     * then reads "first, and N more"), without glslang's follow-on errors
     * on a line that already has an undeclared identifier.
     */
    public static synchronized List<Entry> snapshot() {
        Map<String, Entry> first = new LinkedHashMap<>();
        Map<String, Integer> pipelines = new HashMap<>();
        Set<String> undeclaredLines = new HashSet<>();
        for (Entry entry : ENTRIES) {
            if (entry.message().contains("undeclared identifier")) {
                undeclaredLines.add(entry.file() + ":" + entry.line());
            }
        }
        for (Entry entry : ENTRIES) {
            boolean cascade = undeclaredLines.contains(entry.file() + ":" + entry.line())
                    && (entry.message().contains("no matching overloaded function")
                            || entry.message().contains("cannot convert")
                            || entry.message().contains("wrong operand types"));
            if (cascade) {
                continue;
            }
            String key = entry.file() + ":" + entry.line() + ":" + entry.message();
            first.putIfAbsent(key, entry);
            pipelines.merge(key, 1, Integer::sum);
        }
        List<Entry> out = new ArrayList<>();
        for (Map.Entry<String, Entry> e : first.entrySet()) {
            Entry entry = e.getValue();
            int count = pipelines.get(e.getKey());
            String pipeline = count > 1 ? entry.pipeline() + ", and " + (count - 1) + " more" : entry.pipeline();
            out.add(new Entry(pipeline, entry.file(), entry.line(), entry.message()));
        }
        return out;
    }

    /** From {@code PipelineBuilder}'s error log: {@code (location, throwable or detail)}. */
    public static void record(Object pipeline, Object detail) {
        if (DevChannel.dir() == null) {
            return;
        }
        String name = String.valueOf(pipeline);
        List<Entry> found = new ArrayList<>();
        if (detail instanceof Throwable error) {
            String text = error.getMessage() == null ? error.toString() : error.getMessage();
            text = text.replaceFirst("^Couldn't parse GLSL: ", "");
            ShaderType stage = STAGE.get();
            String extension = stage == ShaderType.FRAGMENT ? ".fsh" : ".vsh";
            for (String raw : text.split("\n")) {
                Matcher m = LINE.matcher(raw.strip());
                if (m.matches()) {
                    String file = m.group(1);
                    // The shader itself is named by id without extension;
                    // includes keep theirs.
                    if (!file.endsWith(".glsl") && !file.endsWith(".vsh") && !file.endsWith(".fsh")) {
                        file = file + extension;
                    }
                    found.add(new Entry(name, file, Integer.parseInt(m.group(2)), m.group(3).strip()));
                }
            }
            if (found.isEmpty()) {
                found.add(new Entry(name, "", 0, text.strip()));
            }
        } else {
            found.add(new Entry(name, "", 0, "no shader source for " + detail));
        }
        synchronized (ShaderErrors.class) {
            for (Entry entry : found) {
                if (!ENTRIES.contains(entry)) {
                    ENTRIES.add(entry);
                }
            }
        }
        DevOverlay.setGameErrors(snapshot());
        if (!DevChannel.isReloading()) {
            DevChannel.reportLateErrors();
        }
    }
}
