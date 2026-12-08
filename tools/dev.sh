#!/usr/bin/env bash
# tools/dev.sh [pack-dir] — play a pack in the dev client, with hot reload.
#
# A thin shim over `ferridian dev` (tools/ferridian; docs/src/pack-authors/cli.md):
# it checks both halves, builds the Vulkan layer and the post chain, launches
# Minecraft into the "New World" dev save under the one-client lock, and on
# every save re-checks the changed half offline. A clean geometry edit is
# hot-reloaded (shaders only); a broken one never reaches the game and its
# errors show in the terminal and the in-game overlay.
#
# Environment: NO_LAYER=1 runs the geometry shaders only (no Vulkan layer, no
# post chain). If slangc or the dev save are missing, run
# `ferridian doctor --fix` once (it pulls the pinned slangc out of the
# ferridian-mesa:harness image, like this script used to).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
pack="$(realpath "${1:-$root/packs/ferrous}")"

args=(dev)
[[ "${NO_LAYER:-0}" == "1" ]] && args+=(--no-layer)

cargo build --release -q -p ferridian --manifest-path "$root/Cargo.toml"
FERRIDIAN_HOME="$root" exec "$root/target/release/ferridian" --pack "$pack" "${args[@]}"
