package io.ferridian.shim.render;

import io.ferridian.shim.contract.NativeBridge;
import org.joml.Matrix4f;
import org.joml.Vector3f;

/**
 * Hands each frame's state to the Vulkan layer's post chain, from the render
 * thread, once per level frame. Replaces the old 20&nbsp;Hz polling thread:
 * same contract, but the matrices are the ones the frame was actually drawn
 * with instead of whatever the camera held up to 50&nbsp;ms earlier.
 */
public final class LayerBridge {
    private static volatile boolean bound;
    private static boolean loggedFirst;

    private LayerBridge() {}

    public static void markBound() {
        bound = true;
    }

    public static boolean isBound() {
        return bound;
    }

    static void publish(FrameState frame, FerridianRenderer renderer) {
        if (!bound) {
            return;
        }
        try {
            publishCamera(frame);
        } catch (UnsatisfiedLinkError error) {
            bound = false;
            System.err.println("[ferridian] layer bridge unavailable: " + error.getMessage());
        }
    }

    private static void publishCamera(FrameState frame) {
        Vector3f sun = frame.shadowLightDirection;
        Vector3f sunView = frame.view.transformDirection(new Vector3f(sun));
        float[] v = rowMajor(frame.view);
        float[] p = rowMajor(frame.projection);
        float[] pi = rowMajor(frame.projectionInverse);
        float[] pvp = rowMajor(new Matrix4f(frame.previousProjection).mul(frame.previousView));
        NativeBridge.publishCamera(
                sun.x, sun.y, sun.z,
                frame.timeSeconds,
                frame.near,
                frame.far,
                sunView.x, sunView.y, sunView.z,
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15],
                p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
                p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
                pi[0], pi[1], pi[2], pi[3], pi[4], pi[5], pi[6], pi[7],
                pi[8], pi[9], pi[10], pi[11], pi[12], pi[13], pi[14], pi[15],
                pvp[0], pvp[1], pvp[2], pvp[3], pvp[4], pvp[5], pvp[6], pvp[7],
                pvp[8], pvp[9], pvp[10], pvp[11], pvp[12], pvp[13], pvp[14], pvp[15],
                (float) frame.cameraPosition.x,
                (float) frame.cameraPosition.y,
                (float) frame.cameraPosition.z,
                (float) frame.previousCameraPosition.x,
                (float) frame.previousCameraPosition.y,
                (float) frame.previousCameraPosition.z,
                frame.eyeInWater,
                frame.jitterX,
                frame.jitterY);
        if (!loggedFirst) {
            loggedFirst = true;
            System.out.println("[ferridian] publishing per-frame camera to the layer from the render thread"
                    + " (sun=" + sun + ", far=" + frame.far + ")");
        }
    }

    /** JOML stores column-major; the contract's matrices are row-major. */
    private static float[] rowMajor(Matrix4f m) {
        float[] columnMajor = new float[16];
        m.get(columnMajor);
        float[] rowMajor = new float[16];
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                rowMajor[r * 4 + c] = columnMajor[c * 4 + r];
            }
        }
        return rowMajor;
    }
}
