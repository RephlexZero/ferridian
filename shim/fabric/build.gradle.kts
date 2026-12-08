// Fabric entrypoint. Everything loader-agnostic (the generated contract, the
// native bridge into the Vulkan layer) lives in shim/core; this module adds
// only what Fabric itself requires: the loom toolchain, the Minecraft/Loader
// dependency set, and FerridianShim's ClientModInitializer.

plugins {
    java
    id("net.fabricmc.fabric-loom")
}

// So `project(":core").sourceSets` below is safe to read: core's own
// build.gradle.kts must have been evaluated first.
evaluationDependsOn(":core")

group = "io.ferridian"
version = "0.1.0"

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}

// The shader menus, keys and pack manager are shared with the NeoForge shim.
sourceSets.main {
    java.srcDir("../common/src/main/java")
    resources.srcDir("../common/src/main/resources")
}

repositories {
    // Mod Menu's API (compile only) and the compatibility test set below.
    maven("https://api.modrinth.com/maven") {
        name = "Modrinth"
        content { includeGroup("maven.modrinth") }
    }
}

// Other mods to run alongside the shim in `gradle :fabric:runClient`, for
// compatibility testing: -Pferridian.compat=sodium,lithium (or =all). The
// default dev run stays lean. Versions are Modrinth version ids for 26.3;
// docs/src/players/compatibility.md records what each one did.
val compatMods = mapOf(
    "fabric-api" to "maven.modrinth:fabric-api:EQKgpeKu", // 0.165.0+26.3
    "sodium" to "maven.modrinth:sodium:g6ju16VJ", // mc26.3-0.9.3-beta.1
    "lithium" to "maven.modrinth:lithium:fWv5bnZk", // mc26.3-0.26.3
    "distanthorizons" to "maven.modrinth:distanthorizons:TGgEbP9A", // 3.3.4-26.3
    "modmenu" to "maven.modrinth:modmenu:kyy7dbrZ", // 21.0.0
    "placeholder-api" to "maven.modrinth:placeholder-api:lXytLqWj", // 3.2.0+26.3
    "entityculling" to "maven.modrinth:entityculling:X1g3VhTx", // 1.11.3
    "immediatelyfast" to "maven.modrinth:immediatelyfast:3MP9UR23", // 1.17.1+26.3
    "continuity" to "maven.modrinth:continuity:Jt2sCWTQ", // 3.0.1+26.3
    "lambdynamiclights" to "maven.modrinth:lambdynamiclights:rylKnJ4M", // 4.13.0+26.3
)
// What a mod needs to load at all.
val compatRequires = mapOf(
    "modmenu" to listOf("fabric-api", "placeholder-api"),
    "entityculling" to listOf("fabric-api"),
    "continuity" to listOf("fabric-api"),
    "lambdynamiclights" to listOf("fabric-api"),
)
val compatSelected: Set<String> = providers.gradleProperty("ferridian.compat").orNull
    ?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }
    ?.flatMap { if (it == "all") compatMods.keys.toList() else listOf(it) }
    ?.flatMap { listOf(it) + compatRequires[it].orEmpty() }
    ?.toSet()
    .orEmpty()
compatSelected.filterNot(compatMods::containsKey).forEach {
    throw GradleException("unknown -Pferridian.compat mod '$it'; known: ${compatMods.keys}")
}

dependencies {
    minecraft("com.mojang:minecraft:${providers.gradleProperty("minecraft_version").get()}")
    // Minecraft is unobfuscated as of 26.1: no mappings dependency at all
    // (Fabric stopped maintaining third-party mappings from 26.1 onward).
    implementation("net.fabricmc:fabric-loader:${providers.gradleProperty("loader_version").get()}")

    implementation(project(":core"))

    // The "configure" button on Mod Menu's mod list. Optional at runtime:
    // the entrypoint class is only loaded when Mod Menu is installed.
    compileOnly(compatMods.getValue("modmenu")) { isTransitive = false }
    // Sodium's chunk renderer, for the geometry stage under Sodium. Optional
    // at runtime: its mixins (ferridian.sodium.mixins.json) apply and its
    // bridge class loads only when Sodium is installed.
    compileOnly(compatMods.getValue("sodium")) { isTransitive = false }
    // Distant Horizons' renderer, to write its LOD depth into the game's
    // (ferridian.dh.mixins.json, applied only when it is installed).
    compileOnly(compatMods.getValue("distanthorizons")) { isTransitive = false }

    compatSelected.forEach { runtimeOnly(compatMods.getValue(it)) { isTransitive = false } }
}

loom {
    runs {
        named("client") {
            // 26.x's Vulkan backend is opt-in (OpenGL remains the default
            // until removal, ~2027); this is the engine's actual seam, so
            // dev-testing the shim against the OpenGL backend proves nothing.
            programArgs("--graphicsBackend", "VULKAN")
            // Debug-utils labels are what the layer classifies passes
            // against. --renderDebugLabels turns them on without also
            // demanding the Khronos validation layer be installed; set
            // -Pferridian.validation=true to get full validation as well.
            programArgs("--renderDebugLabels")
            if (providers.gradleProperty("ferridian.validation").orNull == "true") {
                programArgs("--vulkanValidation", "true")
            }
            // Joins the committed dev save instead of idling at the title
            // screen, so real per-frame world passes (terrain, entities,
            // sky, ...) actually render for the layer to observe. quickPlay
            // only *joins* a save of this exact name — it never creates one;
            // "New World" is the save the first real-game session created
            // (via xdotool through the vanilla create-world screen).
            programArgs("--quickPlaySingleplayer", "New World")
        }
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    options.release.set(25)
}

// Minecraft 26.x ships unobfuscated, so Loom never wires a remapJar task
// here (named == intermediary, nothing to remap) — meaning its usual
// include()/jar-in-jar mechanism, which hooks into remapJar, has nothing to
// attach to. Embed core's classes directly into the plain jar task instead:
// this is what Fabric Loader actually loads at runtime.
tasks.jar {
    from(project(":core").sourceSets.main.get().output)
}
