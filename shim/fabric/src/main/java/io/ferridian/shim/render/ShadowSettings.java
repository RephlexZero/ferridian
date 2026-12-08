package io.ferridian.shim.render;

/**
 * Shadow map knobs. Environment-driven for now so a pack author can try a
 * resolution without rebuilding the shim: {@code FERRIDIAN_SHADOW_RES}
 * (texels, default 2048), {@code FERRIDIAN_SHADOW_DISTANCE} (blocks from the
 * camera the map covers, default 128), {@code FERRIDIAN_SHADOWS=0} to turn
 * the pass off entirely.
 */
record ShadowSettings(boolean enabled, int resolution, float halfExtent, float distortion, float depthRange) {
    static ShadowSettings fromEnvironment() {
        boolean enabled = !"0".equals(System.getenv("FERRIDIAN_SHADOWS"));
        int resolution = clampPowerOfTwo(intEnv("FERRIDIAN_SHADOW_RES", 2048), 512, 8192);
        float distance = Math.max(32.0f, Math.min(512.0f, intEnv("FERRIDIAN_SHADOW_DISTANCE", 128)));
        // 0.85 is BSL's default: most of the map's texels go to the first
        // few dozen blocks, where a shadow edge is actually looked at.
        return new ShadowSettings(enabled, resolution, distance, 0.85f, 256.0f);
    }

    private static int intEnv(String name, int fallback) {
        String value = System.getenv(name);
        if (value == null || value.isEmpty()) {
            return fallback;
        }
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException error) {
            return fallback;
        }
    }

    private static int clampPowerOfTwo(int value, int min, int max) {
        int clamped = Math.max(min, Math.min(max, value));
        return Integer.highestOneBit(clamped);
    }
}
