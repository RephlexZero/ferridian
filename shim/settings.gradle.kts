pluginManagement {
    repositories {
        maven("https://maven.fabricmc.net/") { name = "Fabric" }
        maven("https://maven.neoforged.net/releases/") { name = "NeoForged" }
        mavenCentral()
        gradlePluginPortal()
    }
    plugins {
        // Resolved here because the project-level plugins {} block cannot
        // read gradle.properties through `extra` in the Kotlin DSL.
        id("net.fabricmc.fabric-loom") version providers.gradleProperty("loom_version").get()
        id("net.neoforged.moddev") version providers.gradleProperty("moddev_version").get()
    }
}

rootProject.name = "ferridian-shim"

// core: loader-agnostic contract + native bridge. fabric and neoforge: the
// two loader entrypoints, each depending on core and adding only what that
// loader itself requires (Loom vs. ModDevGradle toolchain, loader-specific
// entrypoint annotation).
include("core", "fabric", "neoforge")
