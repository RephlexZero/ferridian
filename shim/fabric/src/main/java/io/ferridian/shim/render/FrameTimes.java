package io.ferridian.shim.render;

import java.util.Arrays;
import java.util.Locale;

/**
 * Frame-to-frame times over a window, for benchmarks. Off unless something
 * calls {@link #start}: {@link #frame} is then one {@code System.nanoTime}
 * and an array store per frame, with nothing allocated, so recording does
 * not disturb what it measures.
 *
 * <p>The capture driver records the last {@code FERRIDIAN_CAPTURE_BENCH}
 * seconds of each shot with it (see {@code docs/src/internals/performance.md}).
 */
public final class FrameTimes {
    private static final int CAPACITY = 1 << 16;
    private static final long[] DELTAS = new long[CAPACITY];
    private static boolean recording;
    private static int count;
    private static long last;

    private FrameTimes() {}

    /** Called once per rendered frame, first thing. */
    public static void frame() {
        if (!recording) {
            return;
        }
        long now = System.nanoTime();
        if (last != 0 && count < CAPACITY) {
            DELTAS[count++] = now - last;
        }
        last = now;
    }

    public static void start() {
        count = 0;
        last = 0;
        recording = true;
    }

    /**
     * Stops recording and summarises the window as one log-friendly line:
     * frame count, mean fps (frames over wall time), median, p95 and p99
     * frame times and the worst frame, in milliseconds.
     */
    public static String stop() {
        recording = false;
        if (count == 0) {
            return "no frames";
        }
        long[] sorted = Arrays.copyOf(DELTAS, count);
        Arrays.sort(sorted);
        long total = 0;
        for (long delta : sorted) {
            total += delta;
        }
        return String.format(Locale.ROOT,
                "%d frames, %.1f fps mean, median %.2f ms, p95 %.2f ms, p99 %.2f ms, max %.2f ms",
                count,
                count / (total / 1.0e9),
                percentile(sorted, 0.50),
                percentile(sorted, 0.95),
                percentile(sorted, 0.99),
                sorted[count - 1] / 1.0e6);
    }

    private static double percentile(long[] sorted, double p) {
        int index = Math.min(sorted.length - 1, (int) Math.floor(p * (sorted.length - 1) + 0.5));
        return sorted[index] / 1.0e6;
    }
}
