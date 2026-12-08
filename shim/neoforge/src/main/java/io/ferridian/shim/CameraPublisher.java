package io.ferridian.shim;

import io.ferridian.shim.contract.NativeBridge;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.world.attribute.EnvironmentAttributes;
import net.minecraft.world.level.material.FogType;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Vector3fc;

/**
 * Publishes real per-frame camera state (sun direction, world time, clip
 * planes, view/projection matrices, camera position) to the Vulkan layer
 * through the generated {@link NativeBridge}.
 *
 * <p>NeoForge has no geometry stage, so none of the Fabric shim's
 * {@code FrameState}: this reads the same values straight off the client.
 * {@link CompositeMarker} calls {@link #publishFrame()} on the render thread
 * once per frame, just before it marks where the post chain runs, so the
 * chain sees this frame's camera and "previous" means the previous frame.
 * (It used to be a thread polling every 50 ms, so temporal passes
 * reprojected with a pair 50 ms apart and smeared while the camera turned.)
 */
final class CameraPublisher {
    /**
     * Vanilla's classic far plane: effective render distance in blocks,
     * times the same 4x margin the OpenGL pipeline's getDepthFar() used.
     */
    private static final float FAR_PLANE_MARGIN = 4.0f;

    private boolean publishedOnce;

    /**
     * {@code projection_matrix * view_matrix} from the previous frame, in the
     * same row-major layout {@link #toRowMajor} produces. {@code null} until
     * the first published frame, at which point that frame's own
     * product seeds it — see the call site in {@link #publishCurrentState}.
     *
     * <p>Previous render frame: {@link #publishFrame()} runs once per frame.
     */
    private float[] previousViewProjectionMatrix;

    /**
     * The camera's world position from the previous frame. {@code null} until the first published frame, which seeds it with its
     * own position.
     *
     * <p>Kept as a separate remembered value rather than derived from the
     * remembered matrix, because that matrix has no translation in it to
     * derive one from: Minecraft renders camera-relative, so the
     * view-projection product is rotation-only by construction. Together
     * the two of them are the whole of last frame's camera pose, which is
     * what a pack needs to reproject a translating camera exactly rather
     * than approximately.
     */
    private double[] previousCameraPosition;

    private static final CameraPublisher INSTANCE = new CameraPublisher();

    private final long startNanos = System.nanoTime();

    private CameraPublisher() {}

    /** Set when the bound layer has no camera entry point: stop asking. */
    private static boolean unavailable;

    /** This frame's camera to the layer; on the render thread, once a frame. */
    static void publishFrame() {
        if (unavailable) {
            return;
        }
        try {
            INSTANCE.publishCurrentState();
        } catch (UnsatisfiedLinkError error) {
            // A layer too old for this shim: say so once, never take the
            // game down every frame.
            unavailable = true;
            System.err.println("[ferridian-shim] camera transport unavailable (layer too old?): " + error.getMessage());
        } catch (RuntimeException error) {
            // A frame without a camera (a world loading): skip it.
        }
    }

    private void publishCurrentState() {
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft == null || minecraft.gameRenderer == null) {
            return;
        }
        ClientLevel level = minecraft.level;
        Camera camera = minecraft.gameRenderer.mainCamera();
        if (level == null || camera == null || !camera.isInitialized()) {
            return;
        }

        // 26.2's renderer reads the sun's sky angle (radians; 0 = noon, the
        // convention the sky rotation has kept since the OpenGL pipeline)
        // through the camera's environment-attribute probe — the same source
        // SkyRenderer.extractRenderState uses.
        float sunAngle = camera.attributeProbe().getValue(EnvironmentAttributes.SUN_ANGLE, 1.0f);
        // The sky rotates around the horizon axis: noon straight up (+y),
        // sunrise/sunset on the east-west (x) axis.
        float sunX = -(float) Math.sin(sunAngle);
        float sunY = (float) Math.cos(sunAngle);
        // The orbit lies wholly in the x-y plane, so world z is exactly zero
        // rather than merely small. Named, because the view-space transform
        // below is written as full dot products and this is the term that
        // drops out of them.
        float sunZ = 0.0f;

        // Rotate the world-space sun into view space. The camera's three
        // basis accessors are the world-space images of the view-space axes:
        // 26.2's Camera rotates the constants FORWARDS = (0,0,-1),
        // UP = (0,1,0) and LEFT = (-1,0,0) by its orientation quaternion in
        // setRotation, and forwardVector()/upVector()/leftVector() hand those
        // back (read off the 26.2 class itself, not assumed from an older
        // version). They are an orthonormal frame, so projecting onto them is
        // the world->view rotation: view x is along -left, view y along up,
        // and view z along -forward because view space looks down -Z.
        //
        // Verified rather than assumed: across eight camera poses and five
        // sun angles these three dot products reproduce
        // Camera.getViewRotationMatrix's own transform of the same vector to
        // within 1.2e-7 per component. Projecting onto the published basis
        // also survives a camera that gains roll (NeoForge patches a roll
        // argument into setRotation; vanilla 26.2 has none), which
        // reconstructing the frame from yaw and pitch here would not.
        Vector3fc left = camera.leftVector();
        Vector3fc up = camera.upVector();
        Vector3fc forward = camera.forwardVector();
        float sunViewX = -(sunX * left.x() + sunY * left.y() + sunZ * left.z());
        float sunViewY = sunX * up.x() + sunY * up.y() + sunZ * up.z();
        float sunViewZ = -(sunX * forward.x() + sunY * forward.y() + sunZ * forward.z());

        // Real seconds, wrapped hourly as the Fabric shim's FrameState does,
        // not the day clock: that stands still under advance_time false (and
        // its f32 seconds coarsen as the days add up), which would stop
        // exposure easing, which steps by the change in this value.
        float timeSeconds = (float) (((System.nanoTime() - startNanos) / 1.0e9) % 3600.0);
        float nearPlane = Camera.PROJECTION_Z_NEAR;
        float farPlane =
                minecraft.options.getEffectiveRenderDistance() * 16 * FAR_PLANE_MARGIN;

        // World -> view, rotation only (Minecraft renders camera-relative,
        // so there is no translation for this matrix to carry — see
        // CameraUniforms.view_matrix's doc in crates/contract/src/lib.rs).
        // getViewRotationMatrix is the exact same accessor already trusted
        // above for sun_view_direction, so publishing the matrix itself
        // carries the same verification with it: any pack that recovers
        // sun_view_direction by transforming sun_direction through this
        // matrix must reproduce the value already published alongside it.
        float[] viewMatrix = toRowMajor(camera.getViewRotationMatrix(new Matrix4f()));

        // View -> clip, reversed-Z, built from real scalar inputs rather
        // than forwarding Projection.getMatrix(). See
        // crates/contract/src/lib.rs's perspective_reversed_z doc for the
        // full derivation and why: javap-reading Projection.getMatrix shows
        // it calls Matrix4f.setPerspective(fovy, aspect, zNear, zFar, true)
        // in plain (near, far) order — the textbook non-reversed mapping —
        // which would be inconsistent with the reversed-Z game_depth this
        // codebase already publishes and has verified live on real
        // hardware. camera.getFov() returns exactly the fovy (degrees) that
        // feeds that same setupPerspective call internally (read off
        // Camera.java's own tickFov()/render() path), so the inputs here are
        // real, live values — only the matrix construction differs from
        // Minecraft's own, and deliberately so.
        float fovyRadians = (float) Math.toRadians(camera.getFov());
        float aspect = (float) minecraft.getWindow().getWidth() / minecraft.getWindow().getHeight();
        float[] projectionMatrix = perspectiveReversedZ(fovyRadians, aspect, nearPlane, farPlane);
        float[] inverseProjectionMatrix =
                perspectiveReversedZInverse(fovyRadians, aspect, nearPlane, farPlane);

        float[] currentViewProjectionMatrix = mat4Mul(projectionMatrix, viewMatrix);
        if (previousViewProjectionMatrix == null) {
            // No history yet: reproject this frame onto itself rather than
            // publish garbage for the one frame before any "previous" frame
            // exists.
            previousViewProjectionMatrix = currentViewProjectionMatrix;
        }

        Vec3 cameraPosition = camera.position();
        float cameraWorldPositionX = (float) cameraPosition.x;
        float cameraWorldPositionY = (float) cameraPosition.y;
        float cameraWorldPositionZ = (float) cameraPosition.z;

        if (previousCameraPosition == null) {
            // Same seeding rule as previousViewProjectionMatrix above: with
            // no history yet, say the camera has not moved rather than
            // publish a translation from wherever zero happens to be.
            previousCameraPosition =
                    new double[] {cameraPosition.x, cameraPosition.y, cameraPosition.z};
        }
        // Narrowed from the double Camera.position() hands back, matching
        // cameraWorldPosition* above: the contract's block is float32
        // throughout, and a pack forms the difference of these two, which is
        // one frame of camera motion and so keeps its precision even where
        // the absolutes have lost theirs.
        float previousCameraWorldPositionX = (float) previousCameraPosition[0];
        float previousCameraWorldPositionY = (float) previousCameraPosition[1];
        float previousCameraWorldPositionZ = (float) previousCameraPosition[2];

        // What the eye is in, by the same test the game's fog uses
        // (CameraUniforms.eye_in_water: 1 water, 2 lava, 3 powder snow).
        FogType fluid = camera.getFluidInCamera();
        float eyeInWater = fluid == FogType.WATER ? 1.0f : fluid == FogType.LAVA ? 2.0f
                : fluid == FogType.POWDER_SNOW ? 3.0f : 0.0f;

        NativeBridge.publishCamera(
                sunX,
                sunY,
                sunZ,
                timeSeconds,
                nearPlane,
                farPlane,
                sunViewX,
                sunViewY,
                sunViewZ,
                viewMatrix[0],
                viewMatrix[1],
                viewMatrix[2],
                viewMatrix[3],
                viewMatrix[4],
                viewMatrix[5],
                viewMatrix[6],
                viewMatrix[7],
                viewMatrix[8],
                viewMatrix[9],
                viewMatrix[10],
                viewMatrix[11],
                viewMatrix[12],
                viewMatrix[13],
                viewMatrix[14],
                viewMatrix[15],
                projectionMatrix[0],
                projectionMatrix[1],
                projectionMatrix[2],
                projectionMatrix[3],
                projectionMatrix[4],
                projectionMatrix[5],
                projectionMatrix[6],
                projectionMatrix[7],
                projectionMatrix[8],
                projectionMatrix[9],
                projectionMatrix[10],
                projectionMatrix[11],
                projectionMatrix[12],
                projectionMatrix[13],
                projectionMatrix[14],
                projectionMatrix[15],
                inverseProjectionMatrix[0],
                inverseProjectionMatrix[1],
                inverseProjectionMatrix[2],
                inverseProjectionMatrix[3],
                inverseProjectionMatrix[4],
                inverseProjectionMatrix[5],
                inverseProjectionMatrix[6],
                inverseProjectionMatrix[7],
                inverseProjectionMatrix[8],
                inverseProjectionMatrix[9],
                inverseProjectionMatrix[10],
                inverseProjectionMatrix[11],
                inverseProjectionMatrix[12],
                inverseProjectionMatrix[13],
                inverseProjectionMatrix[14],
                inverseProjectionMatrix[15],
                previousViewProjectionMatrix[0],
                previousViewProjectionMatrix[1],
                previousViewProjectionMatrix[2],
                previousViewProjectionMatrix[3],
                previousViewProjectionMatrix[4],
                previousViewProjectionMatrix[5],
                previousViewProjectionMatrix[6],
                previousViewProjectionMatrix[7],
                previousViewProjectionMatrix[8],
                previousViewProjectionMatrix[9],
                previousViewProjectionMatrix[10],
                previousViewProjectionMatrix[11],
                previousViewProjectionMatrix[12],
                previousViewProjectionMatrix[13],
                previousViewProjectionMatrix[14],
                previousViewProjectionMatrix[15],
                cameraWorldPositionX,
                cameraWorldPositionY,
                cameraWorldPositionZ,
                previousCameraWorldPositionX,
                previousCameraWorldPositionY,
                previousCameraWorldPositionZ,
                eyeInWater,
                // No geometry stage here, so nothing jitters the projection.
                0.0f,
                0.0f);

        previousViewProjectionMatrix = currentViewProjectionMatrix;
        previousCameraPosition =
                new double[] {cameraPosition.x, cameraPosition.y, cameraPosition.z};

        if (!publishedOnce) {
            publishedOnce = true;
            System.out.println(
                    "[ferridian-shim] first real camera published: sun=(" + sunX + ", " + sunY
                            + ", " + sunZ + ") sunView=(" + sunViewX + ", " + sunViewY + ", "
                            + sunViewZ + ") time=" + timeSeconds + "s near=" + nearPlane
                            + " far=" + farPlane + " fovDeg=" + camera.getFov() + " aspect="
                            + aspect + " cameraPos=(" + cameraWorldPositionX + ", "
                            + cameraWorldPositionY + ", " + cameraWorldPositionZ + ")");
        }
    }

    /**
     * Flattens a JOML {@link Matrix4f} into this contract's row-major
     * layout: {@code out[r*4+c]} is row {@code r}, column {@code c}.
     *
     * <p>{@link Matrix4f#get(float[])} hands back JOML's own column-major
     * flattening ({@code out[c*4+r]}); this transposes it. Verified against
     * the real {@code org.joml:joml:1.10.8} jar (the version 26.2 ships)
     * with a matrix populated with sixteen distinct values, one probe
     * program's own output away from being an assumption.
     */
    private static float[] toRowMajor(Matrix4f m) {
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

    /**
     * Row-major 4x4 product {@code a * b} — {@code (a*b)*v == a*(b*v)} for a
     * column vector {@code v}. Mirrors {@code crates/contract::mat4_mul}
     * element for element; keep the two in sync.
     */
    private static float[] mat4Mul(float[] a, float[] b) {
        float[] out = new float[16];
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                float sum = 0.0f;
                for (int k = 0; k < 4; k++) {
                    sum += a[r * 4 + k] * b[k * 4 + c];
                }
                out[r * 4 + c] = sum;
            }
        }
        return out;
    }

    /**
     * Reversed-Z, zero-to-one perspective projection: hardware depth
     * {@code 1.0} at {@code near}, {@code 0.0} at {@code far}. Row-major.
     *
     * <p>This is a line-for-line port of {@code
     * crates/contract::perspective_reversed_z} — see that function's doc for
     * the full derivation and cross-checks (it is unit-tested there against
     * {@code packs/reference/shaders/common.slang}'s {@code
     * linearize_depth}). Keep the two in sync; this exists in Java only
     * because the shim cannot depend on the Rust contract crate.
     */
    private static float[] perspectiveReversedZ(float fovyRadians, float aspect, float near, float far) {
        float f = 1.0f / (float) Math.tan(fovyRadians * 0.5f);
        float a = near / (far - near);
        float b = near * far / (far - near);
        return new float[] {
            f / aspect, 0.0f, 0.0f, 0.0f,
            0.0f, f, 0.0f, 0.0f,
            0.0f, 0.0f, a, b,
            0.0f, 0.0f, -1.0f, 0.0f,
        };
    }

    /**
     * The analytic inverse of {@link #perspectiveReversedZ}. A line-for-line
     * port of {@code crates/contract::perspective_reversed_z_inverse}; keep
     * the two in sync.
     */
    private static float[] perspectiveReversedZInverse(
            float fovyRadians, float aspect, float near, float far) {
        float f = 1.0f / (float) Math.tan(fovyRadians * 0.5f);
        float sx = f / aspect;
        float sy = f;
        float a = near / (far - near);
        float b = near * far / (far - near);
        return new float[] {
            1.0f / sx, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f / sy, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, -1.0f,
            0.0f, 0.0f, 1.0f / b, a / b,
        };
    }
}
