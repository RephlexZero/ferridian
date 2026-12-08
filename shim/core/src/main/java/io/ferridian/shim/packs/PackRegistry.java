package io.ferridian.shim.packs;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Properties;

/**
 * Where packs, the player's per-pack options and the selection live:
 *
 * <pre>
 * &lt;game dir&gt;/ferridian/packs/&lt;pack&gt;/      one folder per installed pack (see {@link ShaderPack})
 * &lt;game dir&gt;/ferridian/packs/&lt;pack&gt;.txt  that pack's changed options
 * &lt;game dir&gt;/ferridian/ferridian.properties which pack, and whether shaders are on
 * </pre>
 *
 * Plus the development pack, when {@code FERRIDIAN_PACK} (a built post chain)
 * or {@code FERRIDIAN_RESOURCEPACK} (a geometry stage) is set, as
 * {@code tools/dev.sh} and {@code tools/capture.sh} do: listed first, and
 * selected at every launch that sets them, so a dev run always runs the pack
 * it was started with.
 */
public final class PackRegistry {
    public static final String DEV_PREFIX = "dev:";

    private final Path packsDirectory;
    private final Path stateDirectory;
    private final Map<String, String> environment;

    /**
     * @param packsDirectory where installed packs are found
     * @param stateDirectory where the selection and options files are kept
     *     ({@code packsDirectory}'s parent normally; a capture run points it
     *     at its own output so it never reads or leaves a player's state)
     */
    public PackRegistry(Path packsDirectory, Path stateDirectory, Map<String, String> environment) {
        this.packsDirectory = packsDirectory;
        this.stateDirectory = stateDirectory;
        this.environment = environment;
    }

    public Path packsDirectory() {
        return packsDirectory;
    }

    /** Every pack: the dev pack (if any) first, then installed ones by name. */
    public List<ShaderPack> scan() {
        List<ShaderPack> packs = new ArrayList<>();
        developmentPack().ifPresent(packs::add);
        List<ShaderPack> installed = new ArrayList<>();
        if (Files.isDirectory(packsDirectory)) {
            try (DirectoryStream<Path> entries = Files.newDirectoryStream(packsDirectory, Files::isDirectory)) {
                for (Path entry : entries) {
                    installed.add(ShaderPack.load(entry.getFileName().toString(), entry, null, null, false));
                }
            } catch (IOException error) {
                System.err.println("[ferridian] cannot list " + packsDirectory + ": " + error);
            }
        }
        installed.sort(Comparator.comparing(pack -> pack.name().toLowerCase(java.util.Locale.ROOT)));
        packs.addAll(installed);
        return packs;
    }

    /** The pack the environment names, if it does. */
    public Optional<ShaderPack> developmentPack() {
        Path built = path("FERRIDIAN_PACK");
        Path resourcePack = path("FERRIDIAN_RESOURCEPACK");
        if (built == null && resourcePack == null) {
            return Optional.empty();
        }
        Path directory = built != null ? built.getParent() : resourcePack.getParent();
        if (directory == null) {
            directory = built != null ? built : resourcePack;
        }
        if (resourcePack == null && built != null) {
            // Same resolution the geometry stage always used: resourcepack/
            // beside the built directory, else inside it.
            for (Path candidate : new Path[] {directory.resolve("resourcepack"), built.resolve("resourcepack")}) {
                if (Files.isRegularFile(candidate.resolve("pack.mcmeta"))) {
                    resourcePack = candidate;
                    break;
                }
            }
        }
        String name = directory.getFileName() == null ? "dev" : directory.getFileName().toString();
        return Optional.of(ShaderPack.load(DEV_PREFIX + name, directory, resourcePack, built, true));
    }

    private Path path(String variable) {
        String value = environment.get(variable);
        return value == null || value.isEmpty() ? null : Path.of(value).toAbsolutePath().normalize();
    }

    /** That pack's options file. */
    public Path optionsFile(ShaderPack pack) {
        String id = pack.id().startsWith(DEV_PREFIX) ? "dev-" + pack.id().substring(DEV_PREFIX.length()) : pack.id();
        return stateDirectory.resolve("packs").resolve(id.replaceAll("[^A-Za-z0-9._ -]", "_") + ".txt");
    }

    public Path configFile() {
        return stateDirectory.resolve("ferridian.properties");
    }

    /** The saved selection: {@code enabled} and {@code pack} (an id). */
    public Properties loadConfig() {
        Properties config = new Properties();
        if (Files.isRegularFile(configFile())) {
            try (Reader reader = Files.newBufferedReader(configFile(), StandardCharsets.UTF_8)) {
                config.load(reader);
            } catch (IOException | RuntimeException error) {
                System.err.println("[ferridian] ignoring unreadable " + configFile() + ": " + error);
            }
        }
        return config;
    }

    public void saveConfig(boolean enabled, String packId) {
        Properties config = new Properties();
        config.setProperty("enabled", Boolean.toString(enabled));
        if (packId != null) {
            config.setProperty("pack", packId);
        }
        try {
            Files.createDirectories(configFile().getParent());
            try (Writer writer = Files.newBufferedWriter(configFile(), StandardCharsets.UTF_8)) {
                config.store(writer, "Ferridian shader pack selection");
            }
        } catch (IOException error) {
            System.err.println("[ferridian] cannot save " + configFile() + ": " + error);
        }
    }
}
