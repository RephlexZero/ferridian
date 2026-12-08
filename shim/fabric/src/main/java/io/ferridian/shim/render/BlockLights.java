package io.ferridian.shim.render;

import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.pipeline.BindGroupLayout;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.material.MapColor;
import net.minecraft.world.phys.Vec3;

/**
 * The light-emitting blocks around the camera, for packs that colour block
 * light by its source ({@code FerridianLights}, with the
 * {@code FERRIDIAN_LIGHTS} define, on the terrain pipelines).
 *
 * <p>Every few ticks the loaded sections within {@link #RADIUS} blocks are
 * searched (a section whose palette holds no emitter costs one check) and the
 * {@link #MAX_LIGHTS} nearest emitters are written to a
 * {@code MAX_LIGHTS x 3} RGBA8 texture, one column per light:
 * <ul>
 * <li>row 0: x and z, each 16 bits (low byte first) of the block centre
 *     wrapped to 4096 blocks, in 1/16 block: the same wrap as
 *     {@code CameraPositionWrapped};</li>
 * <li>row 1: y the same way in rg, b the light level (0..15) * 17, a 255;</li>
 * <li>row 2: the light's colour (linear), a 255. A column with a
 *     zero alpha here ends the list.</li>
 * </ul>
 * The colour comes from a table of the game's light sources; anything else
 * glows in its map colour.
 */
public final class BlockLights {
    public static final boolean ENABLED = !"0".equals(System.getenv("FERRIDIAN_LIGHTS"));
    public static final String DEFINE = "FERRIDIAN_LIGHTS";

    /** The pipelines that see the lights: terrain, and the models lit like it. */
    public static final java.util.Set<String> SHADERS = java.util.Set.of(
            "minecraft:core/terrain",
            "sodium:blocks/block_layer_opaque",
            "minecraft:core/entity",
            "minecraft:core/item",
            "minecraft:core/block");
    public static final BindGroupLayout LAYOUT = BindGroupLayout.builder()
            .withUniform("FerridianLights", UniformType.COMBINED_IMAGE_SAMPLER)
            .build();

    public static final BlockLights INSTANCE = new BlockLights();

    static final int MAX_LIGHTS = 64;
    private static final int RADIUS = 24;
    private static final int TICKS_BETWEEN_SCANS = 5;

    private static final int WARM = 0xFF994D; // ferrous's BLOCKLIGHT_COLOR
    private static final int SOUL = 0x40C8FF;
    private static final int RED = 0xFF2A18;
    private static final int VIOLET = 0xB060FF;
    private static final int AQUA = 0x90E0FF;
    private static final Map<String, Integer> COLORS = Map.ofEntries(
            Map.entry("torch", WARM), Map.entry("wall_torch", WARM), Map.entry("lantern", WARM),
            Map.entry("campfire", WARM), Map.entry("fire", WARM), Map.entry("lava", WARM),
            Map.entry("jack_o_lantern", WARM), Map.entry("furnace", WARM), Map.entry("blast_furnace", WARM),
            Map.entry("smoker", WARM), Map.entry("candle", WARM), Map.entry("candle_cake", WARM),
            Map.entry("magma_block", 0xFF6020),
            Map.entry("soul_torch", SOUL), Map.entry("soul_wall_torch", SOUL), Map.entry("soul_lantern", SOUL),
            Map.entry("soul_campfire", SOUL), Map.entry("soul_fire", SOUL),
            Map.entry("copper_torch", 0x80FF60), Map.entry("copper_wall_torch", 0x80FF60),
            Map.entry("copper_lantern", 0x80FF60),
            Map.entry("redstone_torch", RED), Map.entry("redstone_wall_torch", RED), Map.entry("redstone_ore", RED),
            Map.entry("deepslate_redstone_ore", RED),
            Map.entry("redstone_lamp", 0xFFB060), Map.entry("glowstone", 0xFFC878), Map.entry("shroomlight", 0xFF9040),
            Map.entry("sea_lantern", AQUA), Map.entry("beacon", AQUA), Map.entry("conduit", AQUA),
            Map.entry("end_rod", 0xFFE8FF), Map.entry("end_gateway", VIOLET), Map.entry("end_portal", VIOLET),
            Map.entry("nether_portal", VIOLET), Map.entry("crying_obsidian", VIOLET), Map.entry("respawn_anchor", VIOLET),
            Map.entry("amethyst_cluster", VIOLET), Map.entry("large_amethyst_bud", VIOLET),
            Map.entry("medium_amethyst_bud", VIOLET), Map.entry("small_amethyst_bud", VIOLET),
            Map.entry("enchanting_table", VIOLET), Map.entry("ender_chest", VIOLET),
            Map.entry("glow_lichen", 0x9CE8B0), Map.entry("cave_vines", 0xFFB050), Map.entry("cave_vines_plant", 0xFFB050),
            Map.entry("sculk_sensor", 0x30C8E0), Map.entry("calibrated_sculk_sensor", 0x30C8E0),
            Map.entry("sculk_catalyst", 0x30C8E0), Map.entry("sculk_shrieker", 0x30C8E0),
            Map.entry("ochre_froglight", 0xFFD890), Map.entry("verdant_froglight", 0xB0FF90),
            Map.entry("pearlescent_froglight", 0xFFB8F0),
            Map.entry("brewing_stand", 0xFFD870), Map.entry("light", 0xFFFFFF));

    private record Light(int x, int y, int z, int level, int color, double distance) {}

    private GpuTexture texture;
    private GpuTextureView view;
    private GpuSampler sampler;
    private int ticks;
    private boolean dirty = true;
    private boolean loggedFailure;
    private boolean loggedFirst;
    private List<Light> lights = List.of();

    private BlockLights() {}

    /** Called once a client tick. */
    public void tick(Minecraft minecraft) {
        if (!ENABLED || minecraft.level == null || minecraft.getCameraEntity() == null) {
            return;
        }
        if (++ticks < TICKS_BETWEEN_SCANS) {
            return;
        }
        ticks = 0;
        try {
            Vec3 camera = minecraft.getCameraEntity().getEyePosition();
            List<Light> found = scan(minecraft.level, camera);
            if (!found.equals(lights)) {
                if (lights.isEmpty() && !found.isEmpty() && !loggedFirst) {
                    loggedFirst = true;
                    System.out.println("[ferridian] block lights: " + found.size() + " emitters near the camera");
                }
                lights = found;
                dirty = true;
            }
        } catch (RuntimeException error) {
            if (!loggedFailure) {
                loggedFailure = true;
                System.err.println("[ferridian] block light scan failed: " + error);
            }
        }
    }

    private static List<Light> scan(ClientLevel level, Vec3 camera) {
        int cx = (int) Math.floor(camera.x);
        int cy = (int) Math.floor(camera.y);
        int cz = (int) Math.floor(camera.z);
        List<Light> found = new ArrayList<>();
        int minSection = level.getMinSectionY();
        int maxSection = level.getMaxSectionY();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int chunkX = (cx - RADIUS) >> 4; chunkX <= (cx + RADIUS) >> 4; chunkX++) {
            for (int chunkZ = (cz - RADIUS) >> 4; chunkZ <= (cz + RADIUS) >> 4; chunkZ++) {
                LevelChunk chunk = level.getChunkSource().getChunk(chunkX, chunkZ, ChunkStatus.FULL, false);
                if (chunk == null) {
                    continue;
                }
                for (int sectionY = Math.max((cy - RADIUS) >> 4, minSection);
                        sectionY <= Math.min((cy + RADIUS) >> 4, maxSection); sectionY++) {
                    LevelChunkSection section = chunk.getSection(level.getSectionIndexFromSectionY(sectionY));
                    if (section.hasOnlyAir() || !section.maybeHas(state -> state.getLightEmission() > 0)) {
                        continue;
                    }
                    for (int y = 0; y < 16; y++) {
                        for (int z = 0; z < 16; z++) {
                            for (int x = 0; x < 16; x++) {
                                BlockState state = section.getBlockState(x, y, z);
                                int emission = state.getLightEmission();
                                if (emission <= 0) {
                                    continue;
                                }
                                int wx = (chunkX << 4) + x;
                                int wy = (sectionY << 4) + y;
                                int wz = (chunkZ << 4) + z;
                                double dx = wx + 0.5 - camera.x;
                                double dy = wy + 0.5 - camera.y;
                                double dz = wz + 0.5 - camera.z;
                                double distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
                                if (distance > RADIUS + emission) {
                                    continue;
                                }
                                pos.set(wx, wy, wz);
                                found.add(new Light(wx, wy, wz, emission, colorOf(level, pos, state), distance));
                            }
                        }
                    }
                }
            }
        }
        found.sort(Comparator.comparingDouble(Light::distance));
        if (found.size() > MAX_LIGHTS) {
            found = new ArrayList<>(found.subList(0, MAX_LIGHTS));
        }
        // Equal lists (same lights, same order) skip the upload; distances
        // change as the camera moves, so compare without them.
        List<Light> keyed = new ArrayList<>(found.size());
        for (Light light : found) {
            keyed.add(new Light(light.x, light.y, light.z, light.level, light.color, 0.0));
        }
        return keyed;
    }

    /**
     * The colour of a held light, as {@link FrameState#heldLightColor}
     * carries it: 5-6-5 bits of red, green and blue packed into an integer
     * (exact in a float), 0 for the warm default (not a block, or one the
     * table does not know).
     */
    public static float heldColor(net.minecraft.world.item.ItemStack stack) {
        if (!(stack.getItem() instanceof net.minecraft.world.item.BlockItem block)) {
            return 0.0f;
        }
        Integer known = COLORS.get(BuiltInRegistries.BLOCK.getKey(block.getBlock()).getPath());
        if (known == null || known == WARM) {
            return 0.0f;
        }
        int r = ((known >> 16) & 255) * 31 / 255;
        int g = ((known >> 8) & 255) * 63 / 255;
        int b = (known & 255) * 31 / 255;
        return Math.max(1, (r << 11) | (g << 5) | b);
    }

    private static int colorOf(ClientLevel level, BlockPos pos, BlockState state) {
        String name = BuiltInRegistries.BLOCK.getKey(state.getBlock()).getPath();
        Integer known = COLORS.get(name);
        if (known != null) {
            return known;
        }
        if (name.endsWith("_candle") || name.endsWith("_candle_cake")) {
            return WARM;
        }
        MapColor map = state.getMapColor(level, pos);
        return map == null || map.col == 0 ? WARM : map.col;
    }

    /** Uploads the list if it changed; on the render thread, before the level is drawn. */
    public void upload() {
        if (!ENABLED) {
            return;
        }
        GpuDevice device = RenderSystem.getDevice();
        if (texture == null) {
            texture = device.createTexture("Ferridian block lights",
                    GpuTexture.USAGE_COPY_DST | GpuTexture.USAGE_TEXTURE_BINDING, GpuFormat.RGBA8_UNORM,
                    MAX_LIGHTS, 3, 1, 1);
            view = device.createTextureView(texture);
            sampler = RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST, false);
            dirty = true;
        }
        if (!dirty) {
            return;
        }
        dirty = false;
        try (NativeImage image = new NativeImage(MAX_LIGHTS, 3, true)) {
            for (int i = 0; i < MAX_LIGHTS; i++) {
                if (i >= lights.size()) {
                    image.setPixelABGR(i, 0, 0);
                    image.setPixelABGR(i, 1, 0);
                    image.setPixelABGR(i, 2, 0);
                    continue;
                }
                Light light = lights.get(i);
                int x = wrapped(light.x);
                int y = wrapped(light.y);
                int z = wrapped(light.z);
                image.setPixelABGR(i, 0, abgr(x & 255, x >> 8, z & 255, z >> 8));
                image.setPixelABGR(i, 1, abgr(y & 255, y >> 8, light.level * 17, 255));
                image.setPixelABGR(i, 2, abgr((light.color >> 16) & 255, (light.color >> 8) & 255, light.color & 255, 255));
            }
            device.createCommandEncoder().writeToTexture(texture, image);
        }
    }

    /** The block centre wrapped to [0, 4096) blocks, in sixteenths. */
    private static int wrapped(int block) {
        int w = Math.floorMod(block, 4096);
        return (w * 16 + 8) & 0xFFFF;
    }

    private static int abgr(int r, int g, int b, int a) {
        return (a << 24) | (b << 16) | (g << 8) | r;
    }

    /** Bound on every pass; only the terrain pipelines declare it. */
    public void bindTo(RenderPass pass) {
        if (view != null) {
            pass.setUniform("FerridianLights", view, sampler);
        }
    }
}
