package io.ferridian.shim.render;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.level.block.BaseFireBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.DoublePlantBlock;
import net.minecraft.world.level.block.HalfTransparentBlock;
import net.minecraft.world.level.block.LanternBlock;
import net.minecraft.world.level.block.LeavesBlock;
import net.minecraft.world.level.block.LilyPadBlock;
import net.minecraft.world.level.block.NetherPortalBlock;
import net.minecraft.world.level.block.SugarCaneBlock;
import net.minecraft.world.level.block.TorchBlock;
import net.minecraft.world.level.block.TransparentBlock;
import net.minecraft.world.level.block.VegetationBlock;
import net.minecraft.world.level.block.VineBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BlockStateProperties;
import net.minecraft.world.level.block.state.properties.DoubleBlockHalf;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.level.material.Fluids;

/**
 * Per-block material ids for pack shaders, stamped into the high bits of
 * terrain's UV2 while a section is tesselated (see {@code material.glsl} in
 * a pack for the decoding side, and the ids, which must match):
 *
 * <pre>
 *   UV2.x = block light | material &lt;&lt; 8
 *   UV2.y = sky light   | flags &lt;&lt; 8      bit 0: vertex is at the top of its plant
 * </pre>
 *
 * Vanilla's light values use only 0..240 of each 16-bit channel, so a shader
 * that masks with {@code & 255} reads the same lightmap coordinates either
 * way. Only active while the mounted pack replaces the terrain shader:
 * vanilla's own does not mask.
 */
public final class Materials {
    public static final int DEFAULT = 0;
    public static final int LEAVES = 1;
    public static final int PLANT = 2;
    public static final int TALL_LOWER = 3;
    public static final int TALL_UPPER = 4;
    public static final int WATER = 5;
    public static final int GLASS = 6;
    public static final int LAVA = 7;
    public static final int EMISSIVE = 8;
    public static final int TORCH = 9;
    public static final int VINE = 10;
    public static final int LILY = 11;
    public static final int ICE = 12;
    public static final int METAL = 13;
    public static final int FIRE = 14;
    public static final int PORTAL = 15;
    /** Polished, smooth and glazed stone: a dull sheen. */
    public static final int POLISHED = 16;
    /** Overworld ores (for packs with glowing ores). */
    public static final int ORE = 17;
    /** Nether ores: the ore is the bright part, the netherrack is not. */
    public static final int NETHER_ORE = 18;
    public static final int SNOW = 19;

    /** Whether the mounted pack draws terrain; re-read on every resource reload. */
    private static volatile boolean enabled = PackResources.overrides("terrain");
    private static final Map<BlockState, Integer> CACHE = new ConcurrentHashMap<>();

    /** The block being tesselated on this thread: material, and its section-relative Y. */
    private static final ThreadLocal<int[]> CURRENT = ThreadLocal.withInitial(() -> new int[] {-1, 0});

    /**
     * Threads currently between {@link #begin} and {@link #end}. Every vertex
     * the game writes goes through {@link #tag}, entities included; while no
     * section is being tesselated this lets them skip the thread-local lookup.
     */
    private static final AtomicInteger ACTIVE = new AtomicInteger();

    private Materials() {}

    public static boolean enabled() {
        return enabled;
    }

    /** A pack was switched or reloaded: tag terrain only if the new one draws it. */
    static void refresh() {
        enabled = PackResources.overrides("terrain");
    }

    public static void begin(BlockState state, float blockY) {
        int[] current = CURRENT.get();
        enter(current);
        current[0] = classify(state);
        current[1] = Math.round(blockY);
    }

    public static void beginFluid(FluidState fluid, float blockY) {
        int[] current = CURRENT.get();
        enter(current);
        current[0] = fluid.is(Fluids.LAVA) || fluid.is(Fluids.FLOWING_LAVA) ? LAVA : WATER;
        current[1] = Math.round(blockY);
    }

    public static void end() {
        int[] current = CURRENT.get();
        if (current[0] != -1) {
            current[0] = -1;
            ACTIVE.decrementAndGet();
        }
    }

    private static void enter(int[] current) {
        if (current[0] == -1) {
            ACTIVE.incrementAndGet();
        }
    }

    /** The light value to write for a vertex at section-relative {@code y}. */
    public static int tag(int lightCoords, float y) {
        if (ACTIVE.get() == 0) {
            return lightCoords;
        }
        int[] current = CURRENT.get();
        int material = current[0];
        if (material <= 0) {
            return lightCoords;
        }
        int top = y - current[1] > 0.3f ? 1 : 0;
        int block = (lightCoords & 0xFFFF) | (material << 8);
        int sky = ((lightCoords >>> 16) & 0xFFFF) | (top << 8);
        return block | (sky << 16);
    }

    /**
     * The block being meshed by Sodium, as bits 3..7 of Sodium's per-quad
     * material byte (its own flags use bits 0..2); 0 outside a block. Five
     * bits hold every id above. Sodium's vertex has no spare light bits, so
     * the plant-top flag is not sent: a pack derives it from the texture
     * corner instead.
     */
    public static int sodiumBits() {
        if (ACTIVE.get() == 0) {
            return 0;
        }
        int material = CURRENT.get()[0];
        return material > 0 ? (material & 31) << 3 : 0;
    }

    private static final ThreadLocal<int[]> SODIUM_EXTERNAL = ThreadLocal.withInitial(() -> new int[1]);

    /** The id a translucent quad Sodium re-writes after sorting was meshed with. */
    public static int sodiumExternalBits() {
        return SODIUM_EXTERNAL.get()[0];
    }

    public static void setSodiumExternalBits(int bits) {
        SODIUM_EXTERNAL.get()[0] = bits;
    }

    private static boolean isMetal(String name) {
        if (name.contains("copper")) {
            // Weathered copper has lost its shine.
            return !name.contains("weathered") && !name.contains("oxidized");
        }
        if (name.endsWith("_block") && (name.startsWith("iron") || name.startsWith("gold")
                || name.startsWith("netherite"))) {
            return true;
        }
        return name.equals("iron_bars") || name.equals("iron_door") || name.equals("iron_trapdoor")
                || name.endsWith("chain") || name.contains("anvil") || name.equals("cauldron")
                || name.endsWith("_cauldron") || name.equals("hopper") || name.equals("lightning_rod")
                || name.equals("heavy_core");
    }

    static int classify(BlockState state) {
        Integer cached = CACHE.get(state);
        if (cached != null) {
            return cached;
        }
        int material = compute(state);
        CACHE.put(state, material);
        return material;
    }

    private static int compute(BlockState state) {
        Block block = state.getBlock();
        String name = BuiltInRegistries.BLOCK.getKey(block).getPath();
        if (block instanceof LeavesBlock || name.endsWith("_leaves")) {
            return LEAVES;
        }
        if (block instanceof NetherPortalBlock || name.equals("end_portal") || name.equals("end_gateway")) {
            return PORTAL;
        }
        if (block instanceof BaseFireBlock || name.contains("campfire")) {
            return FIRE;
        }
        if (block instanceof TorchBlock || block instanceof LanternBlock || name.contains("torch")
                || name.contains("lantern") || name.contains("candle") || name.equals("end_rod")) {
            return state.getLightEmission() > 0 ? TORCH : DEFAULT;
        }
        if (block instanceof LilyPadBlock) {
            return LILY;
        }
        if (block instanceof VineBlock || name.contains("vines") || name.equals("hanging_roots")
                || name.equals("glow_lichen") || name.contains("weeping") || name.contains("twisting")) {
            return state.getLightEmission() > 0 ? EMISSIVE : VINE;
        }
        if (block instanceof DoublePlantBlock && state.hasProperty(BlockStateProperties.DOUBLE_BLOCK_HALF)) {
            return state.getValue(BlockStateProperties.DOUBLE_BLOCK_HALF) == DoubleBlockHalf.UPPER
                    ? TALL_UPPER
                    : TALL_LOWER;
        }
        if (block instanceof SugarCaneBlock) {
            return DEFAULT;
        }
        if (block instanceof VegetationBlock && !name.contains("mushroom") && !name.contains("fungus")
                && !name.contains("coral") && !name.contains("lily")) {
            return PLANT;
        }
        if (name.equals("snow") || name.equals("snow_block") || name.equals("powder_snow")) {
            return SNOW;
        }
        if (name.contains("ice")) {
            return ICE;
        }
        if (block instanceof TransparentBlock || block instanceof HalfTransparentBlock || name.contains("glass")) {
            return GLASS;
        }
        if (state.getLightEmission() > 0) {
            return EMISSIVE;
        }
        if (name.startsWith("nether_") && name.endsWith("_ore")) {
            return NETHER_ORE;
        }
        if (name.endsWith("_ore") || name.equals("ancient_debris")) {
            return ORE;
        }
        if (isMetal(name)) {
            return METAL;
        }
        if (name.startsWith("polished_") || name.startsWith("smooth_") || name.contains("glazed_terracotta")
                || name.contains("quartz") || name.equals("obsidian") || name.contains("amethyst")) {
            return POLISHED;
        }
        return DEFAULT;
    }
}
