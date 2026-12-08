// Loader-agnostic Java: the generated contract (src/main/generated) plus the
// native-method bridge into the Vulkan layer's cdylib. No Fabric/Loom
// dependency here — every loader entrypoint module (fabric/, eventually
// neoforge/) depends on this one and adds only what that loader requires.

plugins {
    java
}

group = "io.ferridian"
version = "0.1.0"

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}

sourceSets {
    main {
        java {
            srcDir("src/main/generated")
        }
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    options.release.set(25)
}

// Unit tests for the loader-agnostic pack/options logic the menus run on
// (src/main/java/io/ferridian/shim/packs): no Minecraft on this classpath,
// so they run in seconds and pin the settings.glsl convention exactly.
repositories {
    mavenCentral()
}

dependencies {
    testImplementation(platform("org.junit:junit-bom:5.14.4"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.test {
    useJUnitPlatform()
    // The tests read the house pack straight from the repo.
    systemProperty("ferridian.repo", rootDir.parentFile.absolutePath)
}
