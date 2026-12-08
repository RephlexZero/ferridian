// NeoForge entrypoint. Everything loader-agnostic (the generated contract,
// the native bridge into the Vulkan layer) lives in shim/core; this module
// adds only what NeoForge itself requires: the ModDevGradle toolchain, the
// NeoForge dependency, and FerridianShim's @Mod entrypoint registered on
// FMLClientSetupEvent. Mirrors shim/fabric/build.gradle.kts wherever the two
// toolchains let it.

plugins {
    java
    id("net.neoforged.moddev")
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

// The shader menus, keys and pack manager are shared with the Fabric shim:
// one source directory compiled by both loaders' own Minecraft toolchains
// (it touches only vanilla classes).
sourceSets.main {
    java.srcDir("../common/src/main/java")
    resources.srcDir("../common/src/main/resources")
}

dependencies {
    implementation(project(":core"))
}

neoForge {
    // Verified against maven.neoforged.net/releases (see shim/gradle.properties
    // for how): the latest stable (non "-beta") build in the 26.2.0.x series,
    // whose own POM depends on net.neoforged:neoform:26.2-2 — i.e. it really
    // is built against Minecraft 26.2, matching minecraft_version and the
    // Fabric side's target.
    setVersion(providers.gradleProperty("neoforge_version").get())

    runs {
        create("client") {
            client()
            // Same rationale as shim/fabric's loom { runs { client { ... } } }:
            // 26.x's Vulkan backend is opt-in and is the engine's actual
            // interception seam, so dev-testing against the OpenGL backend
            // would prove nothing; debug-utils labels (what the layer
            // classifies passes against) are gated behind Mojang's own
            // validation flag, not free on every run.
            programArgument("--graphicsBackend")
            programArgument("VULKAN")
            programArgument("--vulkanValidation")
            programArgument("true")
            // The layer classifies the game's passes by their debug labels,
            // CompositeMarker's anchor among them (as on Fabric).
            programArgument("--renderDebugLabels")
            // See shim/fabric/build.gradle.kts: quickPlay only *joins* a save
            // of this exact name — it never creates one; "New World" is the
            // save the first real-game session created.
            programArgument("--quickPlaySingleplayer")
            programArgument("New World")
        }
    }

    mods {
        create("ferridian_shim") {
            sourceSet(sourceSets["main"])
        }
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    options.release.set(25)
}

// Same reasoning as shim/fabric/build.gradle.kts: Minecraft 26.x ships
// unobfuscated, so there is no remap step here either for ModDevGradle to
// hook an include()/jar-in-jar mechanism into. Embed core's classes directly
// into the plain jar task instead — this is what FancyModLoader actually
// loads at runtime.
tasks.jar {
    from(project(":core").sourceSets.main.get().output)
}
