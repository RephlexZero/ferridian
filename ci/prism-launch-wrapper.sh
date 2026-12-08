#!/usr/bin/env bash
# ci/prism-launch-wrapper.sh — arm the Ferridian layer around a PrismLauncher
# launch, so the pack you are editing is the pack the game renders with.
#
# PrismLauncher runs this as its "wrapper command": it invokes
#
#     ci/prism-launch-wrapper.sh /path/to/java -Xmx... net.fabricmc...
#
# so this script's job is to set the environment the layer's contract expects
# and then `exec "$@"` — the game process *becomes* this process, inheriting
# the environment. Nothing here launches Minecraft itself; Prism does that.
#
# This is a wrapper script rather than entries in Prism's own "Environment
# Variables" box for two reasons. It lives in the repo, so the launch
# configuration is reviewable and survives an instance being recreated; and
# it can rebuild the artifacts first, which a static env list cannot. Editing
# a .slang file and hitting Launch is then enough to see the change.
#
# Env knobs (all optional):
#   FERRIDIAN_PRISM_PACK       repo-relative pack dir (default: packs/ferrous)
#   FERRIDIAN_PRISM_NO_BUILD=1 skip the rebuild and use whatever is staged
#   FERRIDIAN_PRISM_LOG        layer log level (default: info)
#
# Output: a log alongside the game's own, at target/prism/wrapper.log, because
# anything this script prints to stdout lands in Prism's console mixed into
# Minecraft's output where it is easy to miss.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/target/prism"
LOG_FILE="${OUT_DIR}/wrapper.log"
mkdir -p "${OUT_DIR}"

log() { printf '[ferridian-prism] %s\n' "$*" | tee -a "${LOG_FILE}" >&2; }
die() { log "error: $*"; exit 1; }

: > "${LOG_FILE}"
log "run at $(date -Is), repo ${REPO_ROOT}"

PACK_REL="${FERRIDIAN_PRISM_PACK:-packs/ferrous}"
PACK_SRC="${REPO_ROOT}/${PACK_REL}"
[[ -f "${PACK_SRC}/pack.toml" ]] || die "no pack.toml under ${PACK_REL}"

# --- 1. Rebuild, unless told not to ---------------------------------------
#
# The layer builds on the host with cargo. The pack does not: `packc` shells
# out to slangc, which is pinned in ci/mesa.Dockerfile and is not installed
# on the host, so the pack build runs in that image. It takes about six
# seconds with the image cached, which is cheap enough to pay every launch in
# exchange for never wondering whether the .spv on disk matches the .slang
# you just edited.
if [[ "${FERRIDIAN_PRISM_NO_BUILD:-0}" != "1" ]]; then
    log "building ferridian-vk-layer + packc (release)"
    cargo build --release --manifest-path "${REPO_ROOT}/Cargo.toml" \
        -p ferridian-vk-layer -p packc >>"${LOG_FILE}" 2>&1 \
        || die "cargo build failed — see ${LOG_FILE}"

    IMAGE_TAG="${FERRIDIAN_HARNESS_IMAGE:-ferridian-mesa:harness}"
    # The image is local-only (never pushed under this tag), so a `docker
    # image prune` or a fresh machine leaves nothing to run and `docker run`
    # fails trying to pull it. Build it on demand, as ci/run-live-client.sh
    # does; only the first launch after that pays the cost.
    if ! docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
        log "${IMAGE_TAG} not present — building from ci/mesa.Dockerfile (slow, once)"
        docker build -f "${REPO_ROOT}/ci/mesa.Dockerfile" -t "${IMAGE_TAG}" "${REPO_ROOT}" \
            >>"${LOG_FILE}" 2>&1 \
            || die "failed to build ${IMAGE_TAG} — see ${LOG_FILE}"
    fi

    log "building ${PACK_REL} via ${IMAGE_TAG}"
    docker run --rm --user "$(id -u):$(id -g)" \
        -v "${REPO_ROOT}:/work" -w /work \
        "${IMAGE_TAG}" \
        ./target/release/packc build "/work/${PACK_REL}" >>"${LOG_FILE}" 2>&1 \
        || die "pack build failed — see ${LOG_FILE}"
else
    log "FERRIDIAN_PRISM_NO_BUILD=1 — using whatever is already staged"
fi

[[ -d "${PACK_SRC}/build" ]] || die "no built pack at ${PACK_SRC}/build"

# --- 2. Stage the layer next to its manifest ------------------------------
#
# The Vulkan loader reads the manifest JSON and resolves its `library_path`
# relative to the manifest's own directory, so the .so and the .json have to
# sit together in a directory that VK_ADD_LAYER_PATH points at. target/release
# holds every other build artifact too, so the layer gets its own staging dir.
LAYER_DIR="${OUT_DIR}/layer"
mkdir -p "${LAYER_DIR}"
cp "${REPO_ROOT}/target/release/libferridian_vk_layer.so" "${LAYER_DIR}/" \
    || die "built cdylib not found at target/release/libferridian_vk_layer.so"
cp "${REPO_ROOT}/crates/vk-layer/manifest/VkLayer_FERRIDIAN_overlay.json" "${LAYER_DIR}/" \
    || die "layer manifest missing"

# --- 3. The layer's environment contract ----------------------------------
#
# VK_ADD_LAYER_PATH *adds* to the loader's search path rather than replacing
# it (VK_LAYER_PATH would replace, hiding the system's own implicit layers and
# with them anything the driver needs). VK_INSTANCE_LAYERS then asks for ours
# by name. FERRIDIAN_PACK and FERRIDIAN_LAYER_LIB are the layer's own, read in
# crates/vk-layer/src/hooks.rs and by the Fabric shim's native bridge.
#
# Deliberately NOT set: VK_ICD_FILENAMES. The CI harness pins lavapipe there
# because goldens have to be reproducible; this is the opposite situation, a
# human looking at the thing on real hardware, so the loader is left to
# enumerate the host GPU normally.
export VK_ADD_LAYER_PATH="${LAYER_DIR}${VK_ADD_LAYER_PATH:+:${VK_ADD_LAYER_PATH}}"
export VK_INSTANCE_LAYERS="VK_LAYER_FERRIDIAN_overlay"
export FERRIDIAN_PACK="${PACK_SRC}/build"
export FERRIDIAN_LAYER_LIB="${LAYER_DIR}/libferridian_vk_layer.so"
# Log level. "compositing armed" only means the pack loaded; the proof that
# the layer is actually drawing is the throttled "camera state at composite
# time" line. If the previous run captured the one without ever reaching the
# other, the interesting question moves to whether the game emitted any
# debug-utils labels at all -- and that is only visible at trace. Escalate
# automatically rather than making someone relaunch twice to find out.
# A `trace` marker file forces the level, and nothing clears it but the
# person who made it. The automatic escalation below reads the *previous*
# run's capture, which any other invocation of this script -- a smoke test, a
# `vulkaninfo` check -- overwrites, so on its own it is too easy to defeat
# accidentally while debugging. The marker is the deliberate version.
LEVEL="${FERRIDIAN_PRISM_LOG:-info}"
PREV_GAME_LOG="${OUT_DIR}/game.prev.log"
if [[ -z "${FERRIDIAN_PRISM_LOG:-}" && -e "${OUT_DIR}/TRACE" ]]; then
    LEVEL="trace"
    log "target/prism/TRACE present — forcing trace (delete that file to stop)"
elif [[ -z "${FERRIDIAN_PRISM_LOG:-}" && -s "${PREV_GAME_LOG}" ]] \
    && grep -q "compositing armed" "${PREV_GAME_LOG}" \
    && ! grep -q "camera state at composite time" "${PREV_GAME_LOG}"; then
    LEVEL="trace"
    log "WARNING: the previous run armed the pack but never composited."
    log "WARNING: raising this run to trace so the debug-utils labels (or"
    log "WARNING: their absence) are visible. Set FERRIDIAN_PRISM_LOG=info"
    log "WARNING: to override."
fi
export FERRIDIAN_LOG="ferridian_vk_layer=${LEVEL}"

log "pack     ${FERRIDIAN_PACK}"
log "layer    ${FERRIDIAN_LAYER_LIB}"
log "log      ${FERRIDIAN_LOG}"
log "exec     $1 (+ $(($# - 1)) args)"

# --- 4. Force Minecraft onto its Vulkan backend ---------------------------
#
# A Vulkan layer is invisible to a game rendering through OpenGL, and the
# failure mode is silent: the game launches, the pack "does nothing", and
# nothing in any log says why. 26.2 picks its backend from
# `preferredGraphicsBackend` in options.txt, which defaults to "default" and
# is not a promise of Vulkan.
#
# The flag is appended here rather than left to Prism's own settings or to
# options.txt because this script already owns the command line, and because
# it is the same mechanism the CI harness uses and proves every run
# (shim/fabric/build.gradle.kts passes --graphicsBackend VULKAN the same way).
# One place to get it right instead of three.
# Before that, look at how the *last* run went. Minecraft keeps a marker
# across a startup that never completed, and on the next launch it recovers
# by forcing the graphics API to OpenGL -- overriding the flag below without
# failing, so the game comes up looking perfectly normal and the layer is
# simply not in the frame. The only evidence is one WARN line in the middle
# of a very long log. Any crash during startup arms this, so it is worth
# saying out loud rather than rediscovering.
#
# Prism passes the instance directory as --gameDir, so the previous log is
# findable without this script knowing anything about Prism's layout.
PREV_GAMEDIR=""
for ((i = 1; i <= $#; i++)); do
    if [[ "${!i}" == "--gameDir" ]]; then j=$((i + 1)); PREV_GAMEDIR="${!j:-}"; break; fi
done
PREV_LOG="${PREV_GAMEDIR}/logs/latest.log"
if [[ -n "${PREV_GAMEDIR}" && -f "${PREV_LOG}" ]]; then
    if grep -q "forcing preferred graphics API to OpenGL" "${PREV_LOG}"; then
        log "WARNING: the previous run came up on OpenGL because Minecraft"
        log "WARNING: detected a failed startup before it and fell back."
        log "WARNING: the layer cannot attach to an OpenGL frame, so the pack"
        log "WARNING: did nothing that run. This run should recover by itself"
        log "WARNING: if the previous one exited cleanly."
    elif grep -q "Using graphics backend OpenGL" "${PREV_LOG}"; then
        log "WARNING: the previous run used the OpenGL backend, so the layer"
        log "WARNING: was not in the frame. Check that --graphicsBackend is"
        log "WARNING: reaching the game."
    fi
fi

# --- 4. Get the game's own arguments to the game --------------------------
#
# Appending to this script's argv does NOT work, and that is the single
# reason nothing composited for five launches. Prism's main class is
# org.prismlauncher.EntryPoint, and its `main(String[] args)` ignores args
# entirely: it reads System.in line by line, `key value` per line, until a
# line reading `launch`. Minecraft's own argv is assembled from the `param`
# lines. Anything put on the java command line goes to EntryPoint and is
# discarded without a word.
#
# So the arguments are injected into that stream instead: each one as its own
# `param` line, in front of the `launch` that ends it. `--graphicsBackend`
# takes a value, so the flag and the value are two separate params -- the
# list becomes Minecraft's argv array, one element per line.
#
# Which arguments, and why:
#
#   --graphicsBackend VULKAN   A Vulkan layer is invisible to an OpenGL
#                              frame. 26.2 may well choose Vulkan by itself
#                              on capable hardware, but "may well" is not a
#                              promise, and its safe-mode recovery after a
#                              failed startup actively forces OpenGL.
#
#   --renderDebugLabels        The layer classifies passes by watching
#                              VK_EXT_debug_utils labels, and this is what
#                              makes Minecraft emit them. In 26.2,
#                              VulkanDebug.create(verbosity, wantsDebugLabels,
#                              ...) returns its Enabled variant when either
#                              is set, and Enabled *enables the extension*
#                              either way -- but beginDebugGroup is gated on
#                              wantsDebugLabels alone. So seeing
#                              VK_EXT_debug_utils in the game's enabled
#                              extension list proves nothing about labels.
#                              Loom's runClient sets this by itself, which is
#                              why every CI run has had labels and no one
#                              noticed the dependency.
#
# Both are bare boolean flags in 26.2's Main (`parser.accepts(...)` with no
# `.withRequiredArg()`), so they take no value; only --graphicsBackend does.
MC_ARGS=(--graphicsBackend VULKAN --renderDebugLabels)

# Validation is genuinely optional and off by default: it costs real
# performance on every call and, contrary to what
# shim/fabric/build.gradle.kts says, it is not what enables the labels.
if [[ "${FERRIDIAN_PRISM_VALIDATION:-0}" == "1" ]]; then
    MC_ARGS+=(--vulkanValidation)
    log "adding --vulkanValidation (FERRIDIAN_PRISM_VALIDATION=1; costs performance)"
fi

log "injecting as Prism params: ${MC_ARGS[*]}"

# Forward Prism's stdin verbatim, inserting our params just before `launch`.
# If no `launch` line ever arrives this is a pure pass-through, so a
# non-Prism caller (or a protocol change) degrades to doing nothing rather
# than to corrupting the stream.
inject_params() {
    local line injected=0
    while IFS= read -r line; do
        if [[ "${line}" == "launch" && "${injected}" -eq 0 ]]; then
            local arg
            for arg in "${MC_ARGS[@]}"; do
                printf 'param %s\n' "${arg}"
            done
            injected=1
        fi
        printf '%s\n' "${line}"
    done
}


# The layer logs to stderr, which reaches Prism's console but not the game's
# own latest.log -- so the one stream that says whether compositing actually
# happened is the one that is hardest to go back and read. Tee it to a file
# while leaving Prism's console untouched.
#
# `exec` with process substitution keeps the game as this process (Prism
# tracks the pid it launched) while stderr goes to both places.
# Rotate rather than truncate, so the previous run's evidence survives this
# one starting -- including when "this one" is a smoke test rather than a game.
GAME_LOG="${OUT_DIR}/game.log"
[[ -s "${GAME_LOG}" ]] && mv "${GAME_LOG}" "${OUT_DIR}/game.prev.log"
: > "${GAME_LOG}"
log "layer output also captured to ${GAME_LOG}"
exec 2> >(tee -a "${GAME_LOG}" >&2)



exec "$@" < <(inject_params)
