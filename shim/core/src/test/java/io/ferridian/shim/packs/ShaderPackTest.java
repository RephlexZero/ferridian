package io.ferridian.shim.packs;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ShaderPackTest {
    private static Path repo() {
        return Path.of(System.getProperty("ferridian.repo"));
    }

    @Test
    void readsTheHousePack() {
        Path ferrous = repo().resolve("packs/ferrous");
        ShaderPack pack = ShaderPack.load("ferrous", ferrous, null, null, false);
        assertEquals("ferrous", pack.name());
        assertTrue(pack.resourcePack().isPresent());
        assertTrue(pack.option("ao_strength").isPresent(), "a [[constant]] is an option");
        assertEquals(PackOption.Source.POST_CONSTANT, pack.option("ao_strength").get().source());
        assertEquals("1.35", pack.option("ao_strength").get().defaultValue());
        assertEquals("0.55", pack.option("bloom_intensity").get().defaultValue(),
                "a default between slider steps survives unsnapped");
        assertTrue(pack.option("SUN_BRIGHTNESS").isPresent(), "a settings.glsl define is an option");
        assertEquals(PackOption.Source.GEOMETRY_DEFINE, pack.option("SUN_BRIGHTNESS").get().source());
        assertTrue(pack.usable());
        // (An unbuilt checkout reports "no built post chain"; nothing else.)
        assertTrue(pack.problems().stream().allMatch(p -> p.startsWith("no built post chain")),
                pack.problems().toString());

        // The annotations ferrous carries for the menu.
        assertEquals(List.of("Low", "Medium", "High", "Ultra"), List.copyOf(pack.profiles().keySet()));
        assertEquals("AO radius", pack.option("ao_radius").get().label());
        assertEquals("Lighting", pack.option("SUN_BRIGHTNESS").get().screen());
        assertEquals(PackOption.Kind.TOGGLE, pack.option("HELD_LIGHT").get().kind());
        assertEquals(PackOption.Kind.CHOICE, pack.option("DEBUG_VIEW").get().kind());
        assertEquals("Normals", pack.option("DEBUG_VIEW").get().display("3"));
        // A [[constant]] with named values is a preset picker, not a slider.
        PackOption grade = pack.option("grade").get();
        assertEquals(PackOption.Kind.CHOICE, grade.kind());
        assertEquals(List.of("0", "1", "2", "3", "4"), grade.choices());
        assertEquals("0", grade.defaultValue());
        assertEquals("Warm", grade.display("1"));
        assertEquals("0", grade.sanitize("7"), "an unknown preset falls back to the default");
        assertTrue(pack.screens().containsAll(List.of("Lighting", "Sky and Clouds", "Weather", "Materials", "Debug", "Water and Dimensions")),
                pack.screens().toString());
        OptionValues low = new OptionValues();
        low.applyProfile(pack, "Low");
        assertEquals("0", low.get(pack.option("HELD_LIGHT").get()));
        assertEquals("Low", low.matchingProfile(pack));
        assertEquals("High", new OptionValues().matchingProfile(pack), "defaults are the High profile");

        // Only the shim reads TAA_JITTER, so flipping it needs no recompile.
        assertFalse(pack.geometryReads("TAA_JITTER"));
        assertTrue(pack.geometryReads("SUN_BRIGHTNESS"));
        assertTrue(pack.geometryReads("HELD_LIGHT"));
        assertTrue(pack.geometryReads("DEBUG_VIEW"));
    }

    @Test
    void aDefineCountsAsReadOnlyWhenASourceUsesIt(@TempDir Path dir) throws Exception {
        Path rp = dir.resolve("p/resourcepack");
        Path settings = rp.resolve(SettingsGlsl.PATH);
        Files.createDirectories(settings.getParent());
        Files.createDirectories(rp.resolve("assets/minecraft/shaders/core"));
        Files.writeString(rp.resolve("pack.mcmeta"), "{}");
        Files.writeString(settings, String.join("\n",
                "#define USED 1      // [0 1] read by terrain",
                "#define SHIM_ONLY 1 // [0 1] mentions USED in a comment only",
                "#define DERIVED 2",
                "#define FROM_DERIVED (DERIVED * 2)",
                "/* #define BLOCK_COMMENTED 1",
                "   UNUSED_IN_COMMENT */",
                "#ifdef GUARDED",
                "#endif",
                ""));
        Files.writeString(rp.resolve("assets/minecraft/shaders/core/terrain.fsh"),
                "#moj_import <ferridian:settings.glsl>\n// SHIM_ONLY is not read here\n"
                        + "void main() { float x = USED * FROM_DERIVED; }\n");
        ShaderPack pack = ShaderPack.load("p", dir.resolve("p"), null, null, false);
        assertTrue(pack.geometryReads("USED"));
        assertFalse(pack.geometryReads("SHIM_ONLY"), "comments do not count");
        assertTrue(pack.geometryReads("DERIVED"), "a define built from another reads it");
        assertTrue(pack.geometryReads("FROM_DERIVED"));
        assertTrue(pack.geometryReads("GUARDED"), "an #ifdef in settings.glsl reads it");
        assertFalse(pack.geometryReads("UNUSED_IN_COMMENT"));
    }

    @Test
    void linkedShadersCountAndNoShadersMeansUnknown(@TempDir Path dir) throws Exception {
        Path rp = dir.resolve("p/resourcepack");
        Path settings = rp.resolve(SettingsGlsl.PATH);
        Files.createDirectories(settings.getParent());
        Files.createDirectories(rp.resolve("assets/minecraft/shaders"));
        Files.writeString(rp.resolve("pack.mcmeta"), "{}");
        Files.writeString(settings, "#define LINKED 1\n#define NOT_READ 1\n");
        assertTrue(ShaderPack.load("p", dir.resolve("p"), null, null, false).geometryReads("NOT_READ"),
                "with no shaders found, every define may be read");
        Path elsewhere = Files.createDirectories(dir.resolve("checkout/core"));
        Files.writeString(elsewhere.resolve("terrain.fsh"), "void main() { float x = LINKED; }\n");
        Files.createSymbolicLink(rp.resolve("assets/minecraft/shaders/core"), elsewhere);
        ShaderPack pack = ShaderPack.load("p", dir.resolve("p"), null, null, false);
        assertTrue(pack.geometryReads("LINKED"), "a linked-in shader is read");
        assertFalse(pack.geometryReads("NOT_READ"));
    }

    @Test
    void miniTomlReadsTheShapesPackTomlUses() {
        Map<String, Object> doc = MiniToml.parse(String.join("\n",
                "[pack]",
                "name = \"x\" # trailing comment",
                "authors = [",
                "  \"a\", \"b # not a comment\",",
                "]",
                "[[constant]]",
                "name = \"gain\"",
                "default = 1.5",
                "[[constant]]",
                "name = \"on\"",
                "default = true",
                "[[profile]]",
                "name = \"Low\"",
                "values = { gain = 0.5, SHADOWS = 0 }"));
        assertEquals(List.of("a", "b # not a comment"), ((Map<?, ?>) doc.get("pack")).get("authors"));
        assertEquals(2, ((List<?>) doc.get("constant")).size());
        Map<?, ?> profile = (Map<?, ?>) ((List<?>) doc.get("profile")).get(0);
        assertEquals(0.5, ((Map<?, ?>) profile.get("values")).get("gain"));
    }

    @Test
    void profilesResetThenApplyAndValuesRoundTripThroughTheFile(@TempDir Path dir) throws Exception {
        Path pack = dir.resolve("p");
        Files.createDirectories(pack.resolve("resourcepack/assets/ferridian/shaders/include"));
        Files.writeString(pack.resolve("resourcepack/pack.mcmeta"), "{}");
        Files.writeString(pack.resolve("resourcepack/" + SettingsGlsl.PATH),
                "#define SHADOWS 1 // [OFF ON]\n#define SUN 1.5 // [0.0 4.0]\n");
        Files.writeString(pack.resolve("pack.toml"), String.join("\n",
                "[pack]", "name = \"P\"", "version = \"1\"",
                "[[constant]]", "name = \"gain\"", "type = \"f32\"", "default = 1.0", "min = 0.0", "max = 2.0",
                "[[profile]]", "name = \"Low\"", "values = { gain = 0.5, SHADOWS = 0 }",
                "[[profile]]", "name = \"High\"", "values = { gain = 1.0 }"));
        ShaderPack p = ShaderPack.load("p", pack, null, null, false);
        OptionValues values = new OptionValues();
        values.set(p.option("SUN").orElseThrow(), "3.0");
        assertNull(values.matchingProfile(p), "a hand-tuned value is Custom");
        values.applyProfile(p, "Low");
        assertEquals("1.5", values.get(p.option("SUN").orElseThrow()), "a profile starts from defaults");
        assertEquals("0", values.get(p.option("SHADOWS").orElseThrow()));
        assertEquals("Low", values.matchingProfile(p));
        assertEquals(Map.of("SHADOWS", "0"), values.changed(p, PackOption.Source.GEOMETRY_DEFINE));
        assertEquals(Map.of("gain", "0.5"), values.changed(p, PackOption.Source.POST_CONSTANT));

        Path file = dir.resolve("p.txt");
        values.save(file, p);
        Files.writeString(file, Files.readString(file) + "gain=99\nUNKNOWN=1\n");
        OptionValues loaded = OptionValues.load(file, p);
        assertEquals("2.0", loaded.get(p.option("gain").orElseThrow()), "a hand-edited value is clamped");
        assertEquals("0", loaded.get(p.option("SHADOWS").orElseThrow()));
        assertEquals("High", new OptionValues().matchingProfile(p), "all-default matches a no-op profile");
    }

    @Test
    void aBrokenPackLoadsWithProblemsInsteadOfThrowing(@TempDir Path dir) throws Exception {
        Path pack = dir.resolve("broken");
        Files.createDirectories(pack.resolve("resourcepack"));
        Files.writeString(pack.resolve("pack.toml"), "[pack\nname = = =\n[[pass]]\nname=\"x\"");
        ShaderPack p = ShaderPack.load("broken", pack, null, null, false);
        assertTrue(!p.usable());
        assertTrue(p.problems().size() >= 2, p.problems().toString());
    }
}
