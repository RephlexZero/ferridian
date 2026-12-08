package io.ferridian.shim.packs;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class SettingsGlslTest {
    private static final String SOURCE = String.join("\n",
            "#ifndef FERRIDIAN_SETTINGS_GLSL",
            "#define FERRIDIAN_SETTINGS_GLSL",
            "#define EXPOSURE              1.0",
            "// @screen Lighting",
            "#define SUN_BRIGHTNESS        1.5   // [0.0 4.0] Sunlight on the world",
            "#define SKY_EXPOSURE          1.35  // the sky itself",
            "#define HELD_LIGHT            1     // [OFF ON] held torches light the world",
            "#define BLOCKLIGHT_COLOR      vec3(1.0, 0.60, 0.30)",
            "#define BLUR 2.0 // [0.0 4.0 step=0.5]",
            "// @screen Debug",
            "#define DEBUG_VIEW            0     // [0=Normal 1=Shadow_visibility 2=Depth] debug views",
            "#define SAMPLES 8 // [4 8 16 32]",
            "#define FANCY",
            "// #define CHEAP_FOG // cheaper fog",
            "// #define NOT_A_FLAG 2",
            "#endif");

    @Test
    void parsesEveryAnnotationShapeAndDegradesForUnannotatedLines() {
        List<PackOption> options = SettingsGlsl.parse(SOURCE);
        Map<String, PackOption> byId = new java.util.HashMap<>();
        options.forEach(o -> byId.put(o.id(), o));

        assertFalse(byId.containsKey("FERRIDIAN_SETTINGS_GLSL"), "include guards are not options");
        assertFalse(byId.containsKey("BLOCKLIGHT_COLOR"), "vectors are not shown");
        assertFalse(byId.containsKey("NOT_A_FLAG"), "a commented define with a value is just a comment");

        PackOption exposure = byId.get("EXPOSURE");
        assertEquals(PackOption.Kind.SLIDER, exposure.kind());
        assertFalse(exposure.annotated());
        assertEquals("", exposure.screen());
        assertEquals(0.0, exposure.min());
        assertEquals(2.0, exposure.max(), "unannotated: a range guessed from the default");

        PackOption sun = byId.get("SUN_BRIGHTNESS");
        assertEquals(PackOption.Kind.SLIDER, sun.kind());
        assertEquals("Lighting", sun.screen());
        assertEquals(4.0, sun.max());
        assertEquals("Sunlight on the world", sun.description());
        assertEquals("Sun Brightness", sun.label());

        assertEquals("the sky itself", byId.get("SKY_EXPOSURE").description());
        assertEquals(PackOption.Kind.TOGGLE, byId.get("HELD_LIGHT").kind());
        assertEquals(0.5, byId.get("BLUR").step());

        PackOption debug = byId.get("DEBUG_VIEW");
        assertEquals(PackOption.Kind.CHOICE, debug.kind());
        assertEquals("Debug", debug.screen());
        assertEquals(List.of("0", "1", "2"), debug.choices());
        assertEquals("Shadow visibility", debug.display("1"));

        assertEquals(List.of("4", "8", "16", "32"), byId.get("SAMPLES").choices());
        assertEquals(PackOption.FLAG_ON, byId.get("FANCY").defaultValue());
        assertEquals(PackOption.FLAG_OFF, byId.get("CHEAP_FOG").defaultValue());
    }

    @Test
    void rewritesOnlyTheNamedDefinesKeepingTheirComments() {
        String out = SettingsGlsl.rewrite(SOURCE, Map.of(
                "SUN_BRIGHTNESS", "0.25",
                "HELD_LIGHT", "0",
                "FANCY", PackOption.FLAG_OFF,
                "CHEAP_FOG", PackOption.FLAG_ON,
                "FERRIDIAN_SETTINGS_GLSL", "boom"));
        assertTrue(out.contains("#define SUN_BRIGHTNESS 0.25  // [0.0 4.0] Sunlight on the world"), out);
        assertTrue(out.contains("#define HELD_LIGHT 0  // [OFF ON]"), out);
        assertTrue(out.contains("// #define FANCY\n"), out);
        assertTrue(out.contains("\n#define CHEAP_FOG  // cheaper fog"), out);
        assertTrue(out.contains("#define FERRIDIAN_SETTINGS_GLSL\n"), "guards are never rewritten");
        assertTrue(out.contains("#define EXPOSURE              1.0\n"), "untouched lines stay byte-identical");
        // Re-parsing the rewritten text sees the new values as its defaults.
        assertEquals("0.25", SettingsGlsl.parse(out).stream()
                .filter(o -> o.id().equals("SUN_BRIGHTNESS")).findFirst().orElseThrow().defaultValue());
        assertEquals(SOURCE, SettingsGlsl.rewrite(SOURCE, Map.of()));
    }

    @Test
    void anOverridableDefaultIsStillAnOption() {
        // `#ifndef X` then `#define X 0`: a tool (F7, `ferridian debug view`)
        // may define X first. Only a bare guarded `#define X` is an include guard.
        // The choices come from the view list the dev tools read too.
        String source = String.join("\n",
                "#ifndef FERRIDIAN_SETTINGS_GLSL",
                "#define FERRIDIAN_SETTINGS_GLSL",
                "// @screen Debug",
                "",
                "// 0 normal, 1 shadow visibility, 2 shadow map depth (top-left inset),",
                "// 3 normals, 4 lightmap (r = block, g = sky), 5 material id.",
                "#ifndef DEBUG_VIEW // `ferridian debug view` and F7 override it at runtime",
                "#define DEBUG_VIEW            0",
                "#endif",
                "#endif");
        List<PackOption> options = SettingsGlsl.parse(source);
        assertEquals(List.of("DEBUG_VIEW"), options.stream().map(PackOption::id).toList());
        PackOption debug = options.get(0);
        assertEquals("Debug", debug.screen());
        assertEquals(PackOption.Kind.CHOICE, debug.kind());
        assertEquals(List.of("0", "1", "2", "3", "4", "5"), debug.choices());
        assertEquals("Normal", debug.display("0"));
        assertEquals("Shadow map depth (top-left inset)", debug.display("2"));
        assertEquals("Lightmap (r = block, g = sky)", debug.display("4"));
        assertEquals("Material id", debug.display("5"));
        String out = SettingsGlsl.rewrite(source, Map.of("DEBUG_VIEW", "3"));
        assertTrue(out.contains("#ifndef DEBUG_VIEW // `ferridian debug view`"), out);
        assertTrue(out.contains("#define DEBUG_VIEW 3"), out);
        assertTrue(out.contains("#define FERRIDIAN_SETTINGS_GLSL\n"), out);
    }

    @Test
    void anOrdinaryCommentAboveIsNotAViewList() {
        String source = String.join("\n",
                "// 2 cascades cover 64 blocks; more cost more.",
                "#define CASCADES 2",
                "// Steps: 0 off, 1 low, 2 high.",
                "#define STEPS 1",
                "// 0 off, 1 on",
                "",
                "#define DETACHED 1",
                "// 0 off, 1 low",
                "#define MISSING_DEFAULT 3");
        Map<String, PackOption> byId = new java.util.HashMap<>();
        SettingsGlsl.parse(source).forEach(o -> byId.put(o.id(), o));
        assertEquals(PackOption.Kind.SLIDER, byId.get("CASCADES").kind(), "one entry is a description");
        assertEquals(PackOption.Kind.SLIDER, byId.get("STEPS").kind(), "the list must start the comment");
        assertEquals(PackOption.Kind.SLIDER, byId.get("DETACHED").kind(), "a blank line ends the block");
        assertEquals(PackOption.Kind.SLIDER, byId.get("MISSING_DEFAULT").kind(), "the default must be listed");
    }

    @Test
    void slidersSnapClampAndSpellValuesTheWayGlslDoes() {
        PackOption sun = SettingsGlsl.parse(SOURCE).stream()
                .filter(o -> o.id().equals("SUN_BRIGHTNESS")).findFirst().orElseThrow();
        assertEquals("4.0", sun.format(9.0));
        assertEquals("0.0", sun.format(-1));
        assertEquals("1.25", sun.format(1.2512));
        assertEquals("1.5", sun.sanitize("1.5"));
        assertEquals("1.5", sun.sanitize("not a number"), "garbage falls back to the default");
        PackOption samples = SettingsGlsl.parse(SOURCE).stream()
                .filter(o -> o.id().equals("SAMPLES")).findFirst().orElseThrow();
        assertEquals("8", samples.sanitize("7"), "a choice outside the list falls back to the default");
    }
}
