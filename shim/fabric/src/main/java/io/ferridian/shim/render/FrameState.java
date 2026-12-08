package io.ferridian.shim.render;

import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.client.renderer.state.level.SkyRenderState;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.material.FogType;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.joml.Vector4f;

/**
 * One level frame's worth of camera, sky and shadow state, computed on the
 * render thread from the same render-state objects the game draws with.
 *
 * <p>Conventions, because every consumer depends on them:
 *
 * <ul>
 *   <li>"camera-relative world" is world space translated so the camera is at
 *       the origin, unrotated. It is what terrain vertices are in after the
 *       game adds the chunk offset, so it is the space every pack shader
 *       naturally has a position in.
 *   <li>{@link #view} rotates camera-relative world into view space;
 *       {@link #projection} is the game's own (reversed-Z) projection,
 *       including view bob, before any {@link TemporalJitter} (what the
 *       post chain gets); {@link #jitteredProjection} is what the level is
 *       actually rasterised with (what the geometry stage gets).
 *   <li>{@link #shadowView} maps camera-relative world into light space in
 *       blocks: +Z points at the light, and X/Y are snapped to whole shadow
 *       texels so the map does not shimmer while walking.
 * </ul>
 */
public final class FrameState {
    public final Matrix4f view = new Matrix4f();
    public final Matrix4f projection = new Matrix4f();
    public final Matrix4f viewInverse = new Matrix4f();
    public final Matrix4f projectionInverse = new Matrix4f();
    public final Matrix4f previousView = new Matrix4f();
    public final Matrix4f previousProjection = new Matrix4f();
    public final Matrix4f shadowView = new Matrix4f();
    public final Matrix4f shadowProjection = new Matrix4f();
    /** {@link #projection} with this frame's {@link TemporalJitter} offset: what the level is rasterised with. */
    public final Matrix4f jitteredProjection = new Matrix4f();
    public final Matrix4f jitteredProjectionInverse = new Matrix4f();

    public final Vector3f sunDirection = new Vector3f(0, 1, 0);
    public final Vector3f moonDirection = new Vector3f(0, -1, 0);
    public final Vector3f shadowLightDirection = new Vector3f(0, 1, 0);
    public boolean shadowLightIsSun = true;
    public final Vector3f skyColor = new Vector3f(0.47f, 0.65f, 1.0f);
    public final Vector3f fogColor = new Vector3f(0.7f, 0.8f, 1.0f);
    public final Vector4f sunriseColor = new Vector4f();
    public final Vector3f cameraPositionWrapped = new Vector3f();
    public final Vector3f cameraDelta = new Vector3f();

    public Vec3 cameraPosition = Vec3.ZERO;
    public Vec3 previousCameraPosition = Vec3.ZERO;
    public float rainStrength;
    public float thunderStrength;
    public float fogEnd = 256.0f;
    public float eyeInWater;
    public float frameTime = 1.0f / 60.0f;
    public float dayTime;
    public float timeSeconds;
    public float moonPhase;
    public float starBrightness;
    public float viewWidth = 1;
    public float viewHeight = 1;
    public float near = 0.05f;
    public float far = 512.0f;
    public float dimension;
    public float nightVision;
    public float darkness;
    /** Light emitted by what the player holds, 0..1 per hand (main, off). */
    public float heldLightMain;
    public float heldLightOff;
    /**
     * Sky light where the camera is, 0..1, eased over a second or so as the
     * eye's adaptation would be (snapping on a teleport): how far
     * underground the player is, for cave fog.
     */
    public float eyeSkyLight = 1.0f;
    /** The brighter hand's light colour, packed by {@link BlockLights#heldColor}; 0 the default. */
    public float heldLightColor;
    /** Lightning: 1 while the sky flashes, fading over about a tenth of a second. */
    public float lightningFlash;
    /** Captures: hold the flash on, so a still shot can show it. */
    public static volatile boolean forceFlash;
    /** Rain on the ground and in the air: follows the rain up in seconds, dries over about a minute. */
    public float wetness;
    /** Captures: hold the air wet (with clear weather, a rainbow). */
    public static volatile boolean forceWet;
    /** How wet open ground is here: the rain falling on it, then drying. */
    public float groundWetness;
    /** 1 where the camera's biome is cold enough to snow, eased over a few seconds. */
    public float coldBiome;
    /** The sub-pixel jitter this frame was rasterised with, in pixels (+x, +y toward increasing post-chain uv.x, uv.y). */
    public float jitterX;
    public float jitterY;

    private boolean hasPrevious;
    private long lastNanos;
    private final long startNanos = System.nanoTime();

    private static final Vector3f END_LIGHT = new Vector3f(0.35f, 0.82f, 0.45f).normalize();

    public boolean shadowLightUp() {
        return shadowLightDirection.y > 0.02f && dimension != -1.0f;
    }

    void update(
            Minecraft minecraft,
            LevelRenderState level,
            CameraRenderState camera,
            Matrix4f gameProjection,
            Matrix4f jitteredGameProjection,
            TemporalJitter jitter,
            ShadowSettings shadow) {
        if (hasPrevious) {
            previousView.set(view);
            previousProjection.set(projection);
            previousCameraPosition = cameraPosition;
        }

        view.set(camera.viewRotationMatrix);
        projection.set(gameProjection);
        view.invert(viewInverse);
        projection.invert(projectionInverse);
        jitteredProjection.set(jitteredGameProjection);
        jitteredProjection.invert(jitteredProjectionInverse);
        jitterX = jitter.x;
        jitterY = jitter.y;
        cameraPosition = camera.pos;
        if (!hasPrevious) {
            previousView.set(view);
            previousProjection.set(projection);
            previousCameraPosition = cameraPosition;
            hasPrevious = true;
        }
        cameraDelta.set(
                (float) (cameraPosition.x - previousCameraPosition.x),
                (float) (cameraPosition.y - previousCameraPosition.y),
                (float) (cameraPosition.z - previousCameraPosition.z));
        // Wrapped so float precision survives far from spawn; 4096 keeps every
        // block-periodic animation (waves, wind) continuous across the wrap.
        cameraPositionWrapped.set(
                (float) wrap(cameraPosition.x, 4096.0),
                (float) wrap(cameraPosition.y, 4096.0),
                (float) wrap(cameraPosition.z, 4096.0));

        long now = System.nanoTime();
        frameTime = lastNanos == 0 ? 1.0f / 60.0f : Math.min(0.25f, (now - lastNanos) / 1.0e9f);
        lastNanos = now;
        timeSeconds = (float) (((now - startNanos) / 1.0e9) % 3600.0);

        SkyRenderState sky = level.skyRenderState;
        DimensionType.Skybox skybox = sky.skybox;
        dimension = skybox == DimensionType.Skybox.OVERWORLD ? 0.0f : skybox == DimensionType.Skybox.END ? 1.0f : -1.0f;
        // Same rotation the vanilla sky renderer applies to the sun quad:
        // Y by -90 degrees, then X by the sun angle, applied to +Y.
        sunDirection.set(-(float) Math.sin(sky.sunAngle), (float) Math.cos(sky.sunAngle), 0.0f);
        moonDirection.set(-(float) Math.sin(sky.moonAngle), (float) Math.cos(sky.moonAngle), 0.0f);
        if (dimension != 0.0f) {
            sunDirection.set(0.0f, 1.0f, 0.0f);
            moonDirection.set(0.0f, -1.0f, 0.0f);
        }
        shadowLightIsSun = sunDirection.y >= -0.05f;
        shadowLightDirection.set(shadowLightIsSun ? sunDirection : moonDirection);
        if (dimension == 1.0f) {
            // The End has no sun; shadows come from a fixed light high in
            // its sky, tilted so walls and pillars cast them.
            shadowLightDirection.set(END_LIGHT);
        }
        rainStrength = dimension == 0.0f ? 1.0f - sky.rainBrightness : 0.0f;
        starBrightness = sky.starBrightness;
        moonPhase = sky.moonPhase != null ? sky.moonPhase.index() : 0.0f;
        if (sky.skyColor != null) {
            skyColor.set(sky.skyColor);
        }
        if (sky.sunriseAndSunsetColor != null) {
            sunriseColor.set(sky.sunriseAndSunsetColor);
        }
        // The dimension's day clock (what `/time set` sets and the sun follows),
        // not `level.gameTime`, which counts every tick since the world began.
        dayTime = minecraft.level == null ? 0.0f : (float) Math.floorMod(minecraft.level.getDefaultClockTime(), 24000L);

        if (camera.fogData != null && camera.fogData.color != null) {
            fogColor.set(camera.fogData.color.x, camera.fogData.color.y, camera.fogData.color.z);
            fogEnd = camera.fogData.renderDistanceEnd;
        }
        FogType fogType = camera.fogType;
        eyeInWater = fogType == FogType.WATER ? 1.0f : fogType == FogType.LAVA ? 2.0f
                : fogType == FogType.POWDER_SNOW ? 3.0f : 0.0f;

        ClientLevel clientLevel = minecraft.level;
        float partial = level.worldPartialTicks;
        thunderStrength = clientLevel != null ? clientLevel.getThunderLevel(partial) : 0.0f;
        float flashing = forceFlash || clientLevel != null
                && ((io.ferridian.shim.mixin.ClientLevelAccessor) clientLevel).ferridian$skyFlashTime() > 0 ? 1.0f : 0.0f;
        // Rain is global, but deserts and snowy biomes get none: what falls
        // where the camera is decides how wet the ground gets.
        float rainHere = 0.0f;
        float cold = 0.0f;
        if (clientLevel != null && dimension == 0.0f) {
            BlockPos here = BlockPos.containing(cameraPosition);
            Biome biome = clientLevel.getBiome(here).value();
            if (rainStrength > 0.0f) {
                rainHere = biome.getPrecipitationAt(here, clientLevel.getSeaLevel())
                        == Biome.Precipitation.RAIN ? rainStrength : 0.0f;
            }
            cold = biome.coldEnoughToSnow(here, clientLevel.getSeaLevel()) ? 1.0f : 0.0f;
        }
        coldBiome = cameraDelta.lengthSquared() > 16.0f * 16.0f ? cold
                : coldBiome + (cold - coldBiome) * (1.0f - (float) Math.exp(-frameTime / 3.0f));
        float wetTau = rainHere > wetness ? 4.0f : 45.0f;
        wetness = forceWet ? 1.0f : dimension != 0.0f ? 0.0f
                : wetness + (rainHere - wetness) * (1.0f - (float) Math.exp(-frameTime / wetTau));
        // The ground drains as soon as the rain stops: half the air's wetness.
        groundWetness = Math.max(rainHere, wetness * 0.55f);
        lightningFlash = Math.max(flashing, lightningFlash * (float) Math.exp(-frameTime / 0.1f));
        nightVision = 0.0f;
        darkness = 0.0f;
        if (minecraft.player != null) {
            if (minecraft.player.hasEffect(MobEffects.NIGHT_VISION)) {
                nightVision = 1.0f;
            }
            if (minecraft.player.hasEffect(MobEffects.BLINDNESS) || minecraft.player.hasEffect(MobEffects.DARKNESS)) {
                darkness = 1.0f;
            }
        }
        heldLightMain = minecraft.player != null ? heldLight(minecraft.player.getMainHandItem()) : 0.0f;
        heldLightOff = minecraft.player != null ? heldLight(minecraft.player.getOffhandItem()) : 0.0f;
        heldLightColor = minecraft.player == null ? 0.0f : BlockLights.heldColor(heldLightMain >= heldLightOff
                ? minecraft.player.getMainHandItem() : minecraft.player.getOffhandItem());
        if (clientLevel != null) {
            float target = clientLevel.getBrightness(LightLayer.SKY, BlockPos.containing(cameraPosition)) / 15.0f;
            boolean jumped = cameraDelta.lengthSquared() > 16.0f * 16.0f;
            eyeSkyLight = jumped ? target
                    : eyeSkyLight + (target - eyeSkyLight) * (1.0f - (float) Math.exp(-frameTime / 1.2f));
        }

        viewWidth = minecraft.getWindow().getWidth();
        viewHeight = minecraft.getWindow().getHeight();
        near = 0.05f;
        far = camera.depthFar > 0 ? camera.depthFar : minecraft.options.getEffectiveRenderDistance() * 64.0f;

        updateShadowMatrices(shadow);
    }

    private static float heldLight(ItemStack stack) {
        if (stack.isEmpty()) {
            return 0.0f;
        }
        if (stack.getItem() instanceof BlockItem block) {
            return block.getBlock().defaultBlockState().getLightEmission() / 15.0f;
        }
        return stack.is(Items.LAVA_BUCKET) ? 1.0f : 0.0f;
    }

    private void updateShadowMatrices(ShadowSettings shadow) {
        // Light basis: +Z toward the light. Pick an up vector that is never
        // parallel to it (the sun only moves in the X/Y plane, so world Z is
        // always perpendicular to it).
        Vector3f z = new Vector3f(shadowLightDirection).normalize();
        Vector3f up = Math.abs(z.z) > 0.99f ? new Vector3f(0, 1, 0) : new Vector3f(0, 0, 1);
        Vector3f x = new Vector3f(up).cross(z).normalize();
        Vector3f y = new Vector3f(z).cross(x).normalize();

        Matrix4f rotation = new Matrix4f(
                x.x, y.x, z.x, 0,
                x.y, y.y, z.y, 0,
                x.z, y.z, z.z, 0,
                0, 0, 0, 1);

        // Snap: where the camera sits in light space, modulo one texel. In
        // doubles, since an absolute world position goes in.
        double texel = 2.0 * shadow.halfExtent() / shadow.resolution();
        double cx = cameraPosition.x * x.x + cameraPosition.y * x.y + cameraPosition.z * x.z;
        double cy = cameraPosition.x * y.x + cameraPosition.y * y.y + cameraPosition.z * y.z;
        float fx = (float) (cx - Math.floor(cx / texel) * texel);
        float fy = (float) (cy - Math.floor(cy / texel) * texel);
        shadowView.identity().translate(fx, fy, 0.0f).mul(rotation);

        // Light space -> clip. Vulkan clip depth is [0, 1]; nearer the light
        // writes a larger depth so the game's own GREATER depth test applies.
        float s = 1.0f / shadow.halfExtent();
        float range = shadow.depthRange();
        shadowProjection.set(
                s, 0, 0, 0,
                0, s, 0, 0,
                0, 0, 0.5f / range, 0,
                0, 0, 0.5f, 1);
    }

    private static double wrap(double value, double period) {
        double r = value % period;
        return r < 0 ? r + period : r;
    }
}
