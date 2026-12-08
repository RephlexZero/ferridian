#!/usr/bin/env bash
# build.sh -- hand-patch Minecraft 26.2's terrain.{vsh,fsh} (TIER3-ROUTES.md
# §2.3's albedo/lighting/material outputs and two-shader derivative normal)
# and compile them through the game's own Blaze3D shader classes and LWJGL
# shaderc, producing rebound SPIR-V for crates/testkit/tests/mc_terrain_patch.rs.
#
# Usage:
#   tools/mc-terrain-patch/build.sh [out-dir]          # default: target/mc-terrain-patch
#   FERRIDIAN_GPU_TESTS=1 FERRIDIAN_MC_TERRAIN_SPV=target/mc-terrain-patch \
#     cargo nextest run -p ferridian-testkit --test mc_terrain_patch
#
# Needs a local PrismLauncher install that has launched Minecraft 26.2 once
# (so the client jar, its libraries and LWJGL 3.4.1's natives are on disk),
# plus a JDK new enough for 26.2's class files (`mise which java`, temurin-25
# per mise.toml, is used when available). No network access.
#
# Overrides: PRISM_DIR (default ~/.local/share/PrismLauncher), MC_VERSION
# (default 26.2), LWJGL_VERSION (default: read from the version's meta), JAVA.
#
# Standing repo rule: Mojang's GLSL is never committed. Everything this writes
# -- the patched, preprocessed GLSL included, for local debugging -- lands in
# the output directory, which defaults to the gitignored target/.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out_dir="${1:-$repo_root/target/mc-terrain-patch}"
prism="${PRISM_DIR:-$HOME/.local/share/PrismLauncher}"
mc_version="${MC_VERSION:-26.2}"
libraries="$prism/libraries"
mc_meta="$prism/meta/net.minecraft/$mc_version.json"
client_jar="$libraries/com/mojang/minecraft/$mc_version/minecraft-$mc_version-client.jar"

for f in "$mc_meta" "$client_jar"; do
  if [[ ! -f "$f" ]]; then
    echo "error: $f not found -- launch Minecraft $mc_version once through PrismLauncher first (or set PRISM_DIR)" >&2
    exit 1
  fi
done
command -v jq >/dev/null || { echo "error: jq is required to read Prism's library metadata" >&2; exit 1; }

lwjgl_version="${LWJGL_VERSION:-$(jq -r '.requires[]? | select(.uid == "org.lwjgl3") | (.suggests // .equals)' "$mc_meta")}"
lwjgl_meta="$prism/meta/org.lwjgl3/$lwjgl_version.json"
[[ -f "$lwjgl_meta" ]] || { echo "error: $lwjgl_meta not found" >&2; exit 1; }

# Every library the version lists that applies to Linux (natives included),
# resolved from Maven coordinates to Prism's on-disk layout.
classpath="$client_jar"
while IFS= read -r coord; do
  IFS=: read -r group artifact version classifier <<<"$coord"
  jar="$libraries/${group//.//}/$artifact/$version/$artifact-$version${classifier:+-$classifier}.jar"
  if [[ -f "$jar" ]]; then
    classpath+=":$jar"
  else
    echo "warning: library not on disk, skipping: $coord" >&2
  fi
done < <(jq -r '.libraries[] | select((.rules // []) | map(.os.name) | (length == 0 or index("linux") != null)) | .name' \
  "$mc_meta" "$lwjgl_meta")

java_bin="${JAVA:-}"
if [[ -z "$java_bin" ]] && command -v mise >/dev/null; then
  java_bin="$(cd "$repo_root" && mise which java 2>/dev/null || true)"
fi
java_bin="${java_bin:-java}"

mkdir -p "$out_dir/lwjgl-natives"
out_dir="$(cd "$out_dir" && pwd)"
# Run from inside the output directory: Minecraft's logging config creates
# logs/latest.log in the working directory as soon as the classes load.
cd "$out_dir"
exec "$java_bin" \
  --enable-native-access=ALL-UNNAMED \
  -Dorg.lwjgl.system.SharedLibraryExtractPath="$out_dir/lwjgl-natives" \
  -cp "$classpath" \
  "$repo_root/tools/mc-terrain-patch/TerrainPatch.java" "$out_dir"
