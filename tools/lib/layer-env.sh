# Sourced by tools/dev.sh and tools/capture.sh: build what a client needs to
# run a pack, and export the environment the layer and the shim read.
#
#   ferridian_gradle <args>         gradle in shim/, from PATH or mise
#   ferridian_build_layer           cargo build of the layer + packc (release)
#   ferridian_build_pack <pack>     packc build, on the host if a slangc is
#                                   around (FERRIDIAN_SLANGC, doctor --fix's
#                                   cache, PATH), else in the
#                                   ferridian-mesa:harness container
#   ferridian_layer_env <pack>      export VK_* + FERRIDIAN_* for the layer
#   ferridian_geometry_env <pack>   export FERRIDIAN_RESOURCEPACK only

ferridian_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Gradle (and the JDK 25 it needs) from PATH, else through mise, which pins
# both in mise.toml.
ferridian_gradle() {
  if command -v gradle >/dev/null 2>&1; then
    (cd "$ferridian_root/shim" && gradle "$@")
  elif command -v mise >/dev/null 2>&1; then
    (cd "$ferridian_root/shim" && mise exec -- gradle "$@")
  else
    echo "gradle not found: run 'mise install', or put gradle 9.8+ and JDK 25 on PATH" >&2
    return 127
  fi
}

# The same order as `ferridian check`: FERRIDIAN_SLANGC, the pinned copy
# `ferridian doctor --fix` installs, then PATH.
ferridian_slangc() {
  local version cached
  version="$(sed -n 's/^ARG SLANG_VERSION=//p' "$ferridian_root/ci/mesa.Dockerfile")"
  cached="${XDG_CACHE_HOME:-$HOME/.cache}/ferridian/slang-$version/bin/slangc"
  if [[ -n "${FERRIDIAN_SLANGC:-}" && -x "${FERRIDIAN_SLANGC}" ]]; then
    echo "${FERRIDIAN_SLANGC}"
  elif [[ -x "$cached" ]]; then
    echo "$cached"
  else
    command -v slangc 2>/dev/null || true
  fi
}

ferridian_build_layer() {
  (cd "$ferridian_root" && cargo build --release -q -p ferridian-vk-layer -p packc)
}

# Run packc with the given arguments, wherever a slangc is.
ferridian_packc() {
  if [[ -n "$(ferridian_slangc)" ]]; then
    (cd "$ferridian_root" && FERRIDIAN_SLANGC="$(ferridian_slangc)" ./target/release/packc "$@")
  elif docker image inspect ferridian-mesa:harness >/dev/null 2>&1; then
    local args=()
    for arg in "$@"; do
      # Paths inside the repo become paths inside the container's /work.
      args+=("${arg/#$ferridian_root//work}")
    done
    docker run --rm ${FERRIDIAN_DOCKER_FLAGS:-} --user "$(id -u):$(id -g)" \
      -v "$ferridian_root:/work" -w /work ferridian-mesa:harness ./target/release/packc "${args[@]}"
  else
    echo "no slangc: run 'ferridian doctor --fix' (downloads the pinned one), set FERRIDIAN_SLANGC," >&2
    echo "or build the container: docker build -f ci/mesa.Dockerfile -t ferridian-mesa:harness ." >&2
    return 1
  fi
}

ferridian_build_pack() {
  ferridian_packc build "$(realpath "$1")"
}

ferridian_geometry_env() {
  local pack
  pack="$(realpath "$1")"
  if [[ -d "$pack/resourcepack" ]]; then
    export FERRIDIAN_RESOURCEPACK="${FERRIDIAN_RESOURCEPACK:-$pack/resourcepack}"
  fi
}

ferridian_layer_env() {
  local pack
  pack="$(realpath "$1")"
  ferridian_geometry_env "$pack"
  export VK_ADD_LAYER_PATH="$ferridian_root/target/layer-manifest"
  export VK_INSTANCE_LAYERS=VK_LAYER_FERRIDIAN_overlay
  export FERRIDIAN_PACK="$pack/build"
  export FERRIDIAN_LAYER_LIB="$ferridian_root/target/release/libferridian_vk_layer.so"
  export FERRIDIAN_LOG="${FERRIDIAN_LOG:-ferridian_vk_layer=info}"
  mkdir -p "$VK_ADD_LAYER_PATH"
  sed "s|\"library_path\": *\"[^\"]*\"|\"library_path\": \"$FERRIDIAN_LAYER_LIB\"|" \
    "$ferridian_root/crates/vk-layer/manifest/VkLayer_FERRIDIAN_overlay.json" \
    > "$VK_ADD_LAYER_PATH/VkLayer_FERRIDIAN_overlay.json"
}
