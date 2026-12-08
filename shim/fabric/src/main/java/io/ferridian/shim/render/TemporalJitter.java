package io.ferridian.shim.render;

import io.ferridian.shim.client.ShaderPackManager;
import io.ferridian.shim.packs.ShaderPack;
import org.joml.Matrix4f;

/**
 * Sub-pixel jitter for the post chain's temporal anti-aliasing. Each frame
 * the world is rasterised with its projection nudged by a fraction of a
 * pixel, cycling the first eight points of the Halton (2, 3) sequence, so a
 * still camera samples eight different points inside every pixel; the
 * pack's temporal resolve un-jitters and accumulates them into a
 * supersampled frame.
 *
 * <p>Only the level's projection is nudged (the hand and GUI use their own),
 * and only when something will resolve it: the Vulkan layer is bound, the
 * selected pack has a working post chain, and the pack declares a
 * {@code TAA_JITTER} option that is on. Without a resolve, jitter is a
 * visible shimmer. The post chain is told the offset ({@code
 * camera.jitter}) and keeps the unjittered matrices, so a still camera has
 * no motion.
 */
final class TemporalJitter {
    static final String OPTION = "TAA_JITTER";
    /** The resolve's strength, a post-chain constant: no jitter without it. */
    static final String RESOLVE_OPTION = "aa_strength";
    private static final int SAMPLES = 8;
    private static final float[] X = new float[SAMPLES];
    private static final float[] Y = new float[SAMPLES];

    static {
        for (int i = 0; i < SAMPLES; i++) {
            X[i] = halton(i + 1, 2) - 0.5f;
            Y[i] = halton(i + 1, 3) - 0.5f;
        }
    }

    private int index = SAMPLES - 1;
    /** Set by {@link #restartCycle}; the next jittered frame takes the first offset. */
    private static boolean restart;
    /** This frame's offset in pixels, +x, +y toward increasing post-chain uv.x, uv.y; zero when off. */
    float x;

    float y;

    /**
     * Picks this frame's offset and nudges {@code projection} by it, in place:
     * the scene lands {@code (x, y)} pixels from where the unjittered
     * projection puts it, so the sample at pixel centre {@code c} sees
     * {@code c - (x, y)}.
     */
    void apply(Matrix4f projection, int width, int height) {
        if (width <= 0 || height <= 0 || !wanted()) {
            x = 0.0f;
            y = 0.0f;
            return;
        }
        if (restart) {
            restart = false;
            index = SAMPLES - 1;
        }
        index = (index + 1) % SAMPLES;
        x = X[index];
        y = Y[index];
        // Clip-space translation, pre-multiplied: clip.xy += offset * clip.w.
        // The game's framebuffer rows run with NDC y (row 0 is NDC y = -1:
        // positive-height viewport, OpenGL-handed projection), so a pixel
        // offset of +y rows is +2y/height in NDC, with no sign flip.
        projection.translateLocal(2.0f * x / width, 2.0f * y / height, 0.0f);
    }

    /**
     * Start the cycle again from its first offset on the next jittered
     * frame (render thread). Captures use it so every run grabs a frame
     * whose history saw the same offsets.
     */
    static void restartCycle() {
        restart = true;
    }

    private static boolean wanted() {
        if (!LayerBridge.isBound()) {
            return false;
        }
        ShaderPackManager manager = ShaderPackManager.INSTANCE;
        ShaderPack pack = manager.selected();
        if (!manager.enabled() || pack == null || pack.builtPostChain().isEmpty()
                || manager.postFailure().isPresent()) {
            return false;
        }
        // Jitter is only anti-aliasing once the temporal resolve averages it
        // out; with the resolve off (`aa_strength` 0, which also turns FXAA
        // off on a jittered frame) it would shake the raw image by up to half
        // a pixel every frame.
        return "1".equals(manager.optionValue(OPTION).orElse("0"))
                && positive(manager.optionValue(RESOLVE_OPTION).orElse("1"));
    }

    private static boolean positive(String value) {
        try {
            return Float.parseFloat(value) > 0.0f;
        } catch (NumberFormatException e) {
            return false;
        }
    }

    private static float halton(int index, int base) {
        float f = 1.0f;
        float r = 0.0f;
        for (int i = index; i > 0; i /= base) {
            f /= base;
            r += f * (i % base);
        }
        return r;
    }
}
