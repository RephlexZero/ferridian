// TerrainPatch.java -- hand-patch Minecraft 26.2's terrain shaders and compile
// them with the game's *own* shader toolchain, for TIER3-ROUTES.md §2.3/§5.
//
// Run through build.sh (which assembles the classpath from a local
// PrismLauncher install); this file is a single-file Java program
// (`java TerrainPatch.java <out-dir>`), not part of any Gradle build.
//
// What "the game's own toolchain" means here, concretely -- every step below
// calls the real 26.2 class, loaded from the real client jar, not a
// re-implementation of it:
//
//   1. Source text: assets/minecraft/shaders/core/terrain.{vsh,fsh} and their
//      #moj_import includes, read out of the client jar.
//   2. Preprocessing: com.mojang.blaze3d.preprocessor.GlslPreprocessor
//      itself, subclassed exactly the way ShaderManager$1 subclasses it
//      (absolute imports resolve to <ns>:shaders/include/<path>, each import
//      included once per shader, results joined with ""), so #moj_import
//      expansion, #version handling and #line insertion are Mojang's code.
//   3. Per-pipeline defines: GlslPreprocessor.injectDefines with the real
//      RenderPipelines.{SOLID,CUTOUT,TRANSLUCENT}_TERRAIN getShaderDefines()
//      -- the same call VulkanDevice.compileShader makes.
//   4. GLSL -> SPIR-V: com.mojang.blaze3d.vulkan.glsl.GlslCompiler's own
//      createIntermediary(), which applies the global defines and calls
//      LWJGL's shaderc (the exact native the game ships, from the
//      lwjgl-shaderc-natives jar on this classpath) with GlslCompiler's own
//      options object -- nothing about target env, auto-binding or
//      optimisation level is restated here.
//   5. Rebinding: the same sequence GlslCompiler.compile() runs before it
//      hands modules to Vulkan -- addToBindGroup (private, called by
//      reflection) over vertex then fragment module, then
//      IntermediaryShaderModule.rebind() for each: vertex inputs to the
//      pipeline's vertex-format element order, fragment inputs to the vertex
//      module's reflected output order, and every uniform block/sampler to
//      its index in the combined bind-group entry list.
//
//      One consequence measured here, not argued: before rebind ever runs,
//      IntermediaryShaderModule.createFromSpirv renumbers *every* stage
//      output to its index in SPIRV-Cross's reflected output list, which
//      follows the order main() first writes them -- overriding any
//      layout(location = N) in the source. So a new fragment output written
//      before fragColor's store takes location 0 and pushes fragColor off
//      the game's single colour attachment. The patches below therefore
//      write their outputs after that store; the *-written-first variants
//      keep the failure on record. (Fragment *inputs* are rebound by name,
//      so varying declaration order is irrelevant -- also kept as a variant.)
//
// The one step NOT replicated is the last thing compile() does:
// createVulkanShaderModule + VulkanRenderPipeline.compile, which need a live
// VulkanDevice. The rebound SPIR-V is written to disk instead, and the
// pipeline state that call would have built is restated by hand in
// crates/testkit/tests/mc_terrain_patch.rs (see its module doc).
//
// Standing repo rule: Mojang's GLSL is never committed. This file contains
// only *our* patch text plus the anchors (declaration lines and one body
// line) it splices against; the source it patches is read from the jar at
// run time, and everything it writes goes under the output directory
// (default: target/mc-terrain-patch, gitignored).

import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.preprocessor.GlslPreprocessor;
import com.mojang.blaze3d.shaders.ShaderType;
import com.mojang.blaze3d.vertex.VertexFormat;
import com.mojang.blaze3d.vertex.VertexFormatElement;
import com.mojang.blaze3d.vulkan.VulkanBindGroupLayout;
import com.mojang.blaze3d.vulkan.glsl.GlslCompiler;
import com.mojang.blaze3d.vulkan.glsl.IntermediaryShaderModule;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.UnaryOperator;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import net.minecraft.client.renderer.RenderPipelines;
import net.minecraft.resources.Identifier;

public class TerrainPatch {

    // ---- the patches ------------------------------------------------------
    //
    // Each patch is a list of edits. An edit names the regex it anchors to,
    // and must match exactly where it says it does or the run fails -- a
    // patch that silently stops applying when Mojang edits the shader is the
    // failure mode §2.4 is about, so this fails closed.

    /** Which anchor kind an edit keys on -- reported, because §2.6 distinguishes them. */
    enum AnchorKind { DECLARATION, BODY }

    record Edit(String what, AnchorKind kind, Pattern anchor, Placement placement, UnaryOperator<String> splice) {}

    enum Placement { AFTER_LAST_MATCH, BEFORE_FIRST_MATCH, REPLACE_ONLY_MATCH }

    static Edit insertAfterLast(String what, AnchorKind kind, String regex, String text) {
        return new Edit(what, kind, Pattern.compile(regex, Pattern.MULTILINE), Placement.AFTER_LAST_MATCH, m -> m + "\n" + text);
    }

    static Edit insertBeforeFirst(String what, AnchorKind kind, String regex, String text) {
        return new Edit(what, kind, Pattern.compile(regex, Pattern.MULTILINE), Placement.BEFORE_FIRST_MATCH, m -> text + "\n" + m);
    }

    static Edit replaceOnly(String what, AnchorKind kind, String regex, UnaryOperator<String> f) {
        return new Edit(what, kind, Pattern.compile(regex, Pattern.MULTILINE), Placement.REPLACE_ONLY_MATCH, f);
    }

    static String apply(String source, List<Edit> edits, StringBuilder log) {
        for (Edit e : edits) {
            Matcher m = e.anchor().matcher(source);
            List<int[]> hits = new ArrayList<>();
            while (m.find()) hits.add(new int[] {m.start(), m.end()});
            if (hits.isEmpty()) {
                throw new IllegalStateException("patch anchor not found (" + e.what() + "): " + e.anchor().pattern());
            }
            if (e.placement() == Placement.REPLACE_ONLY_MATCH && hits.size() != 1) {
                throw new IllegalStateException("patch anchor must match exactly once, matched " + hits.size()
                        + " times (" + e.what() + "): " + e.anchor().pattern());
            }
            int[] hit = e.placement() == Placement.AFTER_LAST_MATCH ? hits.get(hits.size() - 1) : hits.get(0);
            String matched = source.substring(hit[0], hit[1]);
            source = source.substring(0, hit[0]) + e.splice().apply(matched) + source.substring(hit[1]);
            log.append("    ").append(e.kind()).append("  ").append(e.what()).append('\n');
        }
        return source;
    }

    // Declaration anchors: the in/out lines §2.6 measured as stable across
    // four releases. Matched as "the last out/in declaration", not by name,
    // so they keep working if Mojang renames one of the four varyings.
    static final String LAST_VSH_OUT = "^out [^;]+;[ \\t]*$";
    static final String FSH_IN = "^in [^;]+;[ \\t]*$";
    static final String FSH_FRAGCOLOR = "^out vec4 fragColor;[ \\t]*$";

    // Body anchors. 26.2's fragment shader multiplies the atlas sample by
    // vertexColor in one expression; the sample is an unnamed temporary, so
    // there is no declared name to key albedo on -- this one line is it.
    static final String FSH_SAMPLE_TIMES_VERTEX_COLOR = "^([ \\t]*)vec4 color = (.+) \\* vertexColor;[ \\t]*$";
    // The camera-relative position: 26.2's vertex shader names it `pos` and
    // feeds it to gl_Position on the next line.
    static final String VSH_GL_POSITION = "^[ \\t]*gl_Position = [^;]+;[ \\t]*$";

    record SignalWrites(String albedo, String light, String material) {}

    static final SignalWrites HONEST = new SignalWrites("ferridianAlbedoSample", "vertexColor", "vec4(texCoord0, 0.0, 1.0)");

    // The store to the declared output fragColor (one line in 26.2).
    static final String FSH_FRAGCOLOR_STORE = "^[ \\t]*fragColor = [^;]+;[ \\t]*$";

    /**
     * Whether the new outputs carry layout(location = N). Measured: it makes
     * no difference under the game's toolchain, because
     * IntermediaryShaderModule.createFromSpirv renumbers every stage output
     * to its index in SPIRV-Cross's reflected output list, overwriting
     * whatever the GLSL declared. Kept as a variant so that stays measured.
     */
    enum OutputLocations { EXPLICIT, BARE }

    /**
     * Where the new output stores go relative to fragColor's. That reflected
     * order follows the order glslang first emits each output variable,
     * i.e. the order main() first writes them -- so this, not the
     * declaration, decides which output becomes location 0, the one colour
     * attachment the game's terrain pass actually has.
     */
    enum WriteOrder { AFTER_FRAGCOLOR, BEFORE_FRAGCOLOR }

    static String outDecl(OutputLocations locs, int location, String name) {
        return (locs == OutputLocations.EXPLICIT ? "layout(location = " + location + ") " : "") + "out vec4 " + name + ";";
    }

    /** (a) §2.3 rows 1-3: fragment shader only. */
    static List<Edit> fragmentSignals(SignalWrites w, OutputLocations locs, WriteOrder order) {
        String writes = "    ferridianAlbedo = " + w.albedo() + ";\n"
                + "    ferridianLight = " + w.light() + ";\n"
                + "    ferridianMaterial = " + w.material() + ";";
        List<Edit> edits = new ArrayList<>();
        edits.add(insertAfterLast("fsh: declare albedo/light/material outputs after fragColor", AnchorKind.DECLARATION,
                FSH_FRAGCOLOR,
                outDecl(locs, 1, "ferridianAlbedo") + "\n" + outDecl(locs, 2, "ferridianLight") + "\n"
                        + outDecl(locs, 3, "ferridianMaterial")));
        edits.add(replaceOnly("fsh: name the atlas sample before it is multiplied by vertexColor", AnchorKind.BODY,
                FSH_SAMPLE_TIMES_VERTEX_COLOR, line -> {
                    Matcher m = Pattern.compile(FSH_SAMPLE_TIMES_VERTEX_COLOR, Pattern.MULTILINE).matcher(line);
                    if (!m.matches()) throw new IllegalStateException("re-match failed");
                    String indent = m.group(1);
                    return indent + "vec4 ferridianAlbedoSample = " + m.group(2) + ";\n"
                            + indent + "vec4 color = ferridianAlbedoSample * vertexColor;"
                            + (order == WriteOrder.BEFORE_FRAGCOLOR ? "\n" + writes : "");
                }));
        if (order == WriteOrder.AFTER_FRAGCOLOR) {
            edits.add(insertAfterLast("fsh: write the three signals after the fragColor store", AnchorKind.BODY,
                    FSH_FRAGCOLOR_STORE, writes));
        }
        return edits;
    }

    /** (b) §2.3 row 4: forward position from the vertex shader, differentiate it in the fragment shader. */
    static List<Edit> vertexPosition(String qualifier) {
        return List.of(
                insertAfterLast("vsh: declare position varying after the last out", AnchorKind.DECLARATION,
                        LAST_VSH_OUT, qualifier + "out vec3 ferridianPosition;"),
                insertAfterLast("vsh: write the camera-relative `pos` after gl_Position", AnchorKind.BODY,
                        VSH_GL_POSITION, "    ferridianPosition = pos;"));
    }

    static List<Edit> fragmentNormal(String qualifier, boolean varyingFirst, String normalExpr) {
        Edit declareIn = varyingFirst
                ? insertBeforeFirst("fsh: declare position varying BEFORE the existing ins", AnchorKind.DECLARATION,
                        FSH_IN, qualifier + "in vec3 ferridianPosition;")
                : insertAfterLast("fsh: declare position varying after the last in", AnchorKind.DECLARATION,
                        FSH_IN, qualifier + "in vec3 ferridianPosition;");
        return List.of(
                declareIn,
                insertAfterLast("fsh: declare normal output after the signal outputs", AnchorKind.DECLARATION,
                        "^.*out vec4 ferridianMaterial;$", outDecl(OutputLocations.BARE, 4, "ferridianNormal")),
                insertAfterLast("fsh: write the derivative normal after the signal writes", AnchorKind.BODY,
                        "^[ \\t]*ferridianMaterial = [^;]+;$", "    ferridianNormal = vec4(" + normalExpr + ", 1.0);"));
    }

    static final String NORMAL = "normalize(cross(dFdx(ferridianPosition), dFdy(ferridianPosition)))";

    record Variant(String name, String purpose, List<Edit> vsh, List<Edit> fsh) {}

    static List<Edit> concat(List<Edit> a, List<Edit> b) {
        List<Edit> out = new ArrayList<>(a);
        out.addAll(b);
        return out;
    }

    static List<Edit> fullFragment(SignalWrites w, String qualifier, boolean varyingFirst, String normalExpr) {
        return concat(fragmentSignals(w, OutputLocations.BARE, WriteOrder.AFTER_FRAGCOLOR),
                fragmentNormal(qualifier, varyingFirst, normalExpr));
    }

    static List<Variant> variants() {
        List<Variant> v = new ArrayList<>();
        v.add(new Variant("vanilla", "unpatched; validates the harness against the game's own output", List.of(), List.of()));
        v.add(new Variant("fragment-only",
                "(a) albedo/light/material outputs, stored after fragColor; vertex shader left pristine",
                List.of(), fragmentSignals(HONEST, OutputLocations.BARE, WriteOrder.AFTER_FRAGCOLOR)));
        v.add(new Variant("fragment-only-written-first",
                "(a) with the three stores placed before fragColor's: which output does location 0 go to?",
                List.of(), fragmentSignals(HONEST, OutputLocations.BARE, WriteOrder.BEFORE_FRAGCOLOR)));
        v.add(new Variant("fragment-only-written-first-explicit-locations",
                "as written-first, but with layout(location = 1..3) on the new outputs: does an explicit location survive?",
                List.of(), fragmentSignals(HONEST, OutputLocations.EXPLICIT, WriteOrder.BEFORE_FRAGCOLOR)));
        v.add(new Variant("full", "(a) + (b): adds the position varying and the derivative normal",
                vertexPosition(""), fullFragment(HONEST, "", false, NORMAL)));
        v.add(new Variant("full-varying-declared-first",
                "as full, but the fsh declares the new varying before the existing four (vsh after): does name-matched rebind make order irrelevant?",
                vertexPosition(""), fullFragment(HONEST, "", true, NORMAL)));
        // Sabotage: each must still compile, and each must fail exactly the test it targets.
        v.add(new Variant("sabotage-normal-swapped-derivatives", "cross(dFdy, dFdx): every normal flipped",
                vertexPosition(""), fullFragment(HONEST, "", false,
                        "normalize(cross(dFdy(ferridianPosition), dFdx(ferridianPosition)))")));
        v.add(new Variant("sabotage-normal-flat-varying",
                "position varying declared flat: derivatives vanish inside a primitive",
                vertexPosition("flat "), fullFragment(HONEST, "flat ", false, NORMAL)));
        v.add(new Variant("sabotage-albedo-after-lighting", "albedo written after the vertexColor multiply",
                vertexPosition(""), fullFragment(new SignalWrites("color", HONEST.light(), HONEST.material()),
                        "", false, NORMAL)));
        v.add(new Variant("sabotage-light-includes-texture", "lighting written as the lit, textured colour",
                vertexPosition(""), fullFragment(new SignalWrites(HONEST.albedo(), "color", HONEST.material()),
                        "", false, NORMAL)));
        v.add(new Variant("sabotage-material-dropped", "material proxy written as a constant",
                vertexPosition(""), fullFragment(new SignalWrites(HONEST.albedo(), HONEST.light(), "vec4(0.0, 0.0, 0.0, 1.0)"),
                        "", false, NORMAL)));
        return v;
    }

    // ---- the game's toolchain, driven -------------------------------------

    static String readAsset(Identifier id) throws IOException {
        String path = "assets/" + id.getNamespace() + "/" + id.getPath();
        try (InputStream in = TerrainPatch.class.getClassLoader().getResourceAsStream(path)) {
            if (in == null) throw new IOException("not in the client jar: " + path);
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    /** ShaderManager$1, restated: same resolution rules, same import-once set. */
    static GlslPreprocessor preprocessorFor(Identifier shaderFile) {
        return new GlslPreprocessor() {
            private final Set<Identifier> importedLocations = new HashSet<>();

            @Override
            public String applyImport(boolean relative, String path) {
                Identifier id;
                if (relative) {
                    String parent = shaderFile.getPath();
                    String dir = parent.substring(0, parent.lastIndexOf('/') + 1);
                    id = Identifier.fromNamespaceAndPath(shaderFile.getNamespace(),
                            net.minecraft.util.FileUtil.normalizeResourcePath(dir + path));
                } else {
                    id = Identifier.parse(path).withPrefix("shaders/include/");
                }
                if (!importedLocations.add(id)) return null;
                try {
                    return readAsset(id);
                } catch (IOException e) {
                    return "#error " + e.getMessage();
                }
            }
        };
    }

    static String loadPreprocessed(Identifier shaderId, ShaderType type, List<Edit> edits, StringBuilder log) throws IOException {
        String ext = type == ShaderType.VERTEX ? ".vsh" : ".fsh";
        Identifier file = Identifier.fromNamespaceAndPath(shaderId.getNamespace(), "shaders/" + shaderId.getPath() + ext);
        String raw = readAsset(file);
        // The patch is applied to the asset text, before preprocessing --
        // exactly where a resource pack overriding core/terrain.{vsh,fsh}
        // would put it.
        String patched = apply(raw, edits, log);
        return String.join("", preprocessorFor(file).process(patched));
    }

    static void writeSpirv(IntermediaryShaderModule module, Path out) throws IOException {
        ByteBuffer spirv = module.spirv().duplicate().order(ByteOrder.LITTLE_ENDIAN);
        spirv.rewind();
        byte[] bytes = new byte[spirv.remaining()];
        spirv.get(bytes);
        Files.write(out, bytes);
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            System.err.println("usage: java TerrainPatch.java <out-dir>");
            System.exit(2);
        }
        Path outRoot = Path.of(args[0]);
        Files.createDirectories(outRoot);

        Map<String, RenderPipeline> pipelines = new LinkedHashMap<>();
        pipelines.put("solid_terrain", RenderPipelines.SOLID_TERRAIN);
        pipelines.put("cutout_terrain", RenderPipelines.CUTOUT_TERRAIN);
        pipelines.put("translucent_terrain", RenderPipelines.TRANSLUCENT_TERRAIN);

        Method addToBindGroup = GlslCompiler.class.getDeclaredMethod(
                "addToBindGroup", List.class, IntermediaryShaderModule.class, RenderPipeline.class);
        addToBindGroup.setAccessible(true);

        StringBuilder report = new StringBuilder();
        report.append("toolchain: Minecraft client jar classes GlslPreprocessor, GlslCompiler, IntermediaryShaderModule\n");
        report.append("lwjgl: ").append(org.lwjgl.Version.getVersion()).append('\n');
        int failures = 0;

        try (GlslCompiler compiler = new GlslCompiler()) {
            for (Variant variant : variants()) {
                Path dir = outRoot.resolve(variant.name());
                Files.createDirectories(dir);
                report.append("\nvariant ").append(variant.name()).append(": ").append(variant.purpose()).append('\n');
                for (Map.Entry<String, RenderPipeline> pe : pipelines.entrySet()) {
                    RenderPipeline pipeline = pe.getValue();
                    StringBuilder editLog = new StringBuilder();
                    try {
                        String vshSrc = GlslPreprocessor.injectDefines(
                                loadPreprocessed(pipeline.getVertexShader(), ShaderType.VERTEX, variant.vsh(), editLog),
                                pipeline.getShaderDefines());
                        String fshSrc = GlslPreprocessor.injectDefines(
                                loadPreprocessed(pipeline.getFragmentShader(), ShaderType.FRAGMENT, variant.fsh(), editLog),
                                pipeline.getShaderDefines());
                        // Kept for local debugging only (target/ is gitignored): this is Mojang's text, patched.
                        Files.writeString(dir.resolve(pe.getKey() + ".vsh.glsl"), vshSrc);
                        Files.writeString(dir.resolve(pe.getKey() + ".fsh.glsl"), fshSrc);

                        IntermediaryShaderModule vs = compiler.createIntermediary(
                                pipeline.getVertexShader().toDebugFileName(), vshSrc, ShaderType.VERTEX);
                        IntermediaryShaderModule fs = compiler.createIntermediary(
                                pipeline.getFragmentShader().toDebugFileName(), fshSrc, ShaderType.FRAGMENT);

                        // GlslCompiler.compile(), minus the two VulkanDevice calls.
                        List<VulkanBindGroupLayout.Entry> entries = new ArrayList<>();
                        addToBindGroup.invoke(null, entries, vs, pipeline);
                        addToBindGroup.invoke(null, entries, fs, pipeline);
                        List<String> vsOutputs = new ArrayList<>();
                        // SpvVariable is package-private, so its record accessor is reached reflectively.
                        for (Object output : (List<?>) IntermediaryShaderModule.class.getMethod("outputs").invoke(vs)) {
                            Method name = output.getClass().getDeclaredMethod("name");
                            name.setAccessible(true);
                            vsOutputs.add((String) name.invoke(output));
                        }
                        List<String> vertexElements = new ArrayList<>();
                        for (VertexFormat format : pipeline.getVertexFormatBindings()) {
                            if (format == null) continue;
                            for (VertexFormatElement element : format.getElements()) vertexElements.add(element.name());
                        }
                        vs.rebind(vertexElements, entries);
                        fs.rebind(vsOutputs, entries);

                        writeSpirv(vs, dir.resolve(pe.getKey() + ".vsh.spv"));
                        writeSpirv(fs, dir.resolve(pe.getKey() + ".fsh.spv"));
                        StringBuilder bindings = new StringBuilder();
                        for (int i = 0; i < entries.size(); i++) {
                            bindings.append(i).append(' ').append(entries.get(i).type()).append(' ')
                                    .append(entries.get(i).name()).append('\n');
                        }
                        Files.writeString(dir.resolve(pe.getKey() + ".bindings"), bindings.toString());
                        // The pipeline state VulkanRenderPipeline.compile would build from, read off the
                        // real RenderPipeline object, so the Rust harness can check it restates it correctly.
                        StringBuilder state = new StringBuilder();
                        for (VertexFormat format : pipeline.getVertexFormatBindings()) {
                            if (format == null) continue;
                            state.append("vertex_stride ").append(format.getVertexSize()).append('\n');
                            for (VertexFormatElement element : format.getElements()) {
                                state.append("vertex_element ").append(element.name()).append(' ')
                                        .append(element.format()).append(' ').append(element.offset()).append('\n');
                            }
                        }
                        state.append("topology ").append(pipeline.getPrimitiveTopology()).append('\n');
                        state.append("cull ").append(pipeline.isCull()).append('\n');
                        state.append("polygon_mode ").append(pipeline.getPolygonMode()).append('\n');
                        state.append("depth_stencil ").append(pipeline.getDepthStencilState()).append('\n');
                        for (var target : pipeline.getColorTargetStates()) {
                            state.append("color_target ").append(target).append('\n');
                        }
                        Files.writeString(dir.resolve(pe.getKey() + ".pipeline"), state.toString());

                        report.append("  ").append(pe.getKey()).append(": compiled + rebound (defines ")
                                .append(pipeline.getShaderDefines().values()).append(")\n");
                        report.append("    vertex elements -> locations: ").append(vertexElements).append('\n');
                        report.append("    vsh outputs (fsh inputs matched by name, in this order): ").append(vsOutputs).append('\n');
                        report.append("    bind group: ").append(entries.stream().map(VulkanBindGroupLayout.Entry::name).toList()).append('\n');
                        if (pe.getKey().equals("solid_terrain")) report.append("    edits:\n").append(editLog);
                        vs.close();
                        fs.close();
                    } catch (Exception e) {
                        failures++;
                        Throwable cause = e instanceof java.lang.reflect.InvocationTargetException ite ? ite.getCause() : e;
                        report.append("  ").append(pe.getKey()).append(": FAILED: ").append(cause).append('\n');
                    }
                }
            }
        }

        Files.writeString(outRoot.resolve("report.txt"), report.toString());
        System.out.print(report);
        if (failures > 0) {
            System.err.println(failures + " compile(s) failed");
            System.exit(1);
        }
    }
}
