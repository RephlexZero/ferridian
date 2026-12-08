#!/usr/bin/env bash
# ci/run-live-client.sh — the real-game harness, as a command instead of a
# paragraph (README "Real-game harness recipe").
#
# End to end: build the layer cdylib + reference pack, boot an actual
# Minecraft 26.2 Fabric client under Xvfb with the layer armed, and capture
# a screenshot of whatever it composites. This is how M2 was closed and how
# the reversed-Z bug was found; it should stay a one-command rerun, not a
# session of hand-typed workarounds.
#
# Usage (from anywhere in the repo, on the host):
#   ci/run-live-client.sh [--pack=DIR] [--fresh-world] [--gpu] [--keep] [--trace] [--time=VALUE]
#
#   --pack=DIR     repo-relative directory holding the pack.toml to build and
#                  arm (default: packs/reference). This is how you point the
#                  harness at a pack other than the reference one.
#   --fresh-world  delete the harness's "New World" save first and recreate
#                  it (see WORLD SAVE below). Use after a renderer change
#                  that might affect world generation, or if the save looks
#                  wedged, or when an existing save predates --time support
#                  (see CHEATS below — the harness will tell you to do this).
#   --gpu          run on the host's real GPU (mounts /dev/dri) instead of
#                  lavapipe. Off by default: goldens are pinned to lavapipe,
#                  so that's the reproducible default; --gpu is for eyeballing
#                  against real hardware.
#   --keep         leave the Xvfb/game processes running after the
#                  screenshot instead of tearing them down (debugging aid).
#   --trace        FERRIDIAN_LOG=ferridian_vk_layer=trace instead of =info,
#                  for the per-pass attachment map mentioned in the recipe.
#   --time=VALUE   in-game time of day to set (and freeze) before the
#                  screenshot: one of day/noon/night/midnight, or a raw tick
#                  number — the exact same vocabulary `/time set` accepts,
#                  passed straight through. Default: noon (see TIME OF DAY
#                  below for why). This is what makes the screenshot's sky/
#                  sun state reproducible instead of "whatever time it was
#                  when quickplay happened to finish joining".
#
# Output: a PNG at target/live-client/screenshot.png (gitignored: target/ is
# already ignored repo-wide) plus the Xvfb and gradle logs alongside it for
# when something goes wrong.
#
# CONTAINER, NOT SANDBOX: the original recipe's `apt-get download` + `dpkg -x`
# + binary-patched-xkbcomp-path ceremony was working around a rootless
# sandbox with no user namespaces. This script runs inside ci/mesa.Dockerfile
# (as your own uid, not root — see the --user note below), which already has
# Xvfb/xdotool/x11-apps as ordinary apt packages at their normal paths — none
# of that ceremony is needed here, so it isn't reproduced. See the Dockerfile
# comment above that package list.
#
# WORLD SAVE: shim/fabric/build.gradle.kts (owned by the NeoForge-shim work,
# not this script) hardcodes `--quickPlaySingleplayer "New World"` — quickPlay
# only *joins* a save of that exact name, it never creates one. This script
# can't rename that save (editing shim/ is out of scope here) but it CAN
# control what's in it: on first run (or --fresh-world) it scripts the
# vanilla "Create New World" flow via xdotool with a fixed seed
# ($WORLD_SEED below), so the save is deterministic and reproducible even
# though its name is fixed. The save then lives under shim/fabric/run/saves/,
# which is already gitignored (`/shim/**/run`) and persists across harness
# runs like any other build output — nothing game-derived gets committed.
#
# CHEATS: `/time set` and `/gamerule` (see TIME OF DAY) only work with cheats
# allowed, so ci/live-client-create-world.sh now flips "Allow Commands: ON"
# on the Create New World screen before creating the save. That flag is
# baked into level.dat at creation time — it can't be toggled after the
# fact from outside the game — so a save created before this change (or by
# an older checkout) is missing it. Detecting that silently and pressing on
# anyway would mean `/time set noon` failing with "You do not have
# permission" and the screenshot quietly landing at whatever time the save
# happened to load at: exactly the confounded-comparison failure mode this
# whole change exists to close off. So instead: on save reuse, this script
# checks for a marker file this script itself writes right after a
# cheats-enabled creation succeeds (SAVE_DIR/.ferridian-cheats-enabled,
# inside the gitignored save dir, so it never gets committed) and dies with
# an explicit "rerun with --fresh-world" instead of guessing.
#
# TIME OF DAY: the screenshot is this project's primary visual evidence, and
# an uncontrolled capture time made two runs of the same fixed-seed save
# land at visibly different points in the day/night cycle — confounding a
# before/after comparison, and making a bug that only reproduces at a
# particular sun elevation impossible to ask for on demand. `--time`
# (default noon — an actual argument, not a placeholder: noon gives the
# starkest, least ambiguous "sun is up" state, as far from the
# sunrise/sunset terminator as day gets, which is exactly the state you want
# when the alternative is "whatever time it happened to be") drives
# `/time set <value>` through the in-game chat once the world has settled,
# immediately followed by `/gamerule advance_time false` so the clock
# stays put rather than drifting during the settle-and-capture that follows
# — a slow capture is exactly the kind of run-to-run variance this exists to
# remove, so freezing it matters even though the 45s settle alone only
# costs a few in-game seconds of drift at vanilla's day-night pacing.
# `advance_time` is this game's renamed `doDaylightCycle` — confirmed live
# (MC 26.2) by asking the game itself: `doDaylightCycle` fails command
# parsing outright ("Incorrect argument for command"), and `/gamerule <TAB>`
# lists this build's actual (snake_case) gamerule names, of which
# `advance_time` is the one next to `advance_weather` and the one that,
# set to false, actually freezes the clock — confirmed via
# crates/vk-layer's own "camera state at composite time" log (see below):
# consecutive readings a couple of seconds apart reported the identical
# sun vector and world-time once this gamerule was set, where before it
# they were changing every reading.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"

IMAGE_TAG="${FERRIDIAN_HARNESS_IMAGE:-ferridian-mesa:harness}"
WORLD_NAME="New World"
WORLD_SEED="${FERRIDIAN_HARNESS_SEED:-ferridian-reference-harness}"
OUT_DIR_REL="target/live-client"

FRESH_WORLD=0
USE_GPU=0
# Which pack to build and arm. Repo-relative so it survives the re-exec into
# the container, where the repo is bind-mounted at a different absolute path.
PACK_SRC_REL="packs/reference"
KEEP_RUNNING=0
LOG_LEVEL="info"
# Deterministic by default — see TIME OF DAY above for why noon specifically.
TIME_SPEC="noon"

for arg in "$@"; do
    case "$arg" in
        --fresh-world) FRESH_WORLD=1 ;;
        --gpu) USE_GPU=1 ;;
        --keep) KEEP_RUNNING=1 ;;
        --trace) LOG_LEVEL="trace" ;;
        --pack=*) PACK_SRC_REL="${arg#*=}" ;;
        --time=*) TIME_SPEC="${arg#*=}" ;;
        -h|--help)
            sed -n '1,90p' "${BASH_SOURCE[0]}" | grep -E '^#( |$)' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

log() { echo "[run-live-client] $*" >&2; }
die() { echo "[run-live-client] error: $*" >&2; exit 1; }

# Validate --time up front, on the host, before spending a `docker build` on
# a typo: the same day/noon/night/midnight/<tick> vocabulary `/time set`
# itself accepts, so this is the whole mapping table — no separate lookup
# needed, just pass TIME_SPEC straight through to the chat command later.
case "${TIME_SPEC}" in
    day|noon|night|midnight) ;;
    *[!0-9]*|"") die "--time must be day, noon, night, midnight, or a raw tick number (got '${TIME_SPEC}')" ;;
    *) ;;
esac

# ---------------------------------------------------------------------------
# Host side: build/reuse the pinned Mesa image and re-exec ourselves inside
# it, as the host's own uid/gid rather than the image's default root (see
# the --user block below for why).
# ---------------------------------------------------------------------------
if [[ "${FERRIDIAN_HARNESS_IN_CONTAINER:-0}" != "1" ]]; then
    command -v docker >/dev/null 2>&1 || die "docker is required on the host to run this harness"

    log "building/reusing ${IMAGE_TAG} from ci/mesa.Dockerfile (cached layers make reruns fast)"
    docker build -f "${REPO_ROOT}/ci/mesa.Dockerfile" -t "${IMAGE_TAG}" "${REPO_ROOT}" \
        || die "failed to build the harness container image"

    # The rustup/cargo volumes below are world-writable in the *image*, but a
    # named volume outlives the image: anything that ever wrote into it as
    # root leaves directories the harness's own --user uid can no longer add
    # files to. That stays invisible until the workspace gains a dependency
    # the volume hasn't cached yet, at which point cargo fails to *open* a
    # .crate file it is trying to download and the failure reads like a
    # corrupt registry rather than a permission one. Re-assert the promise
    # the volume is supposed to keep, once per run: it is a no-op when
    # nothing has broken it, and it costs a second when something has.
    for volume in ferridian-rustup ferridian-cargo-registry; do
        docker run --rm -v "${volume}:/v" "${IMAGE_TAG}" \
            chmod -R a+rwX /v >/dev/null 2>&1 || true
    done

    # Run as the host uid/gid, not root: everything this script writes
    # (target/live-client, the "New World" save under shim/fabric/run) lands
    # on a bind mount into the real repo, and a root-owned file there is a
    # file the host user can no longer clean up or regenerate without sudo
    # (learned the hard way — the first version of this script ran as root
    # and left an unremovable saves/ tree behind). $HOME moves inside the
    # workspace too so Gradle/mise's per-user caches follow the same
    # ownership instead of trying to write under a /root no non-root uid
    # can use.
    DOCKER_ARGS=(
        run --rm
        --user "$(id -u):$(id -g)"
        -e FERRIDIAN_HARNESS_IN_CONTAINER=1
        -e FERRIDIAN_HARNESS_SEED="${WORLD_SEED}"
        -e HOME="/workspace/${OUT_DIR_REL}/home"
        -v "${REPO_ROOT}:/workspace"
        # Cache the Rust toolchain/registry across runs so a rerun after a
        # shader edit doesn't rebuild the whole workspace from scratch.
        # Same volume names the devcontainer uses, so a devcontainer session
        # and this harness share warm caches; both are world-writable by
        # construction (ci/mesa.Dockerfile chmods them a+rwX), so an
        # arbitrary --user here is fine. Gradle/mise's own caches live under
        # $HOME instead (see above) rather than another named volume,
        # precisely because those must NOT default back to a root-owned
        # /root.
        -v ferridian-rustup:/usr/local/rustup
        -v ferridian-cargo-registry:/usr/local/cargo/registry
        -w /workspace
    )
    if [[ "${USE_GPU}" == "1" ]]; then
        DOCKER_ARGS+=(--device=/dev/dri --group-add video)
    fi
    ARGS=()
    [[ "${FRESH_WORLD}" == "1" ]] && ARGS+=(--fresh-world)
    [[ "${USE_GPU}" == "1" ]] && ARGS+=(--gpu)
    [[ "${KEEP_RUNNING}" == "1" ]] && ARGS+=(--keep)
    [[ "${LOG_LEVEL}" == "trace" ]] && ARGS+=(--trace)
    ARGS+=("--pack=${PACK_SRC_REL}")
    ARGS+=("--time=${TIME_SPEC}")

    exec docker "${DOCKER_ARGS[@]}" "${IMAGE_TAG}" bash ci/run-live-client.sh "${ARGS[@]}"
fi

# ---------------------------------------------------------------------------
# Container side.
# ---------------------------------------------------------------------------
cd "${REPO_ROOT}"

OUT_DIR="${REPO_ROOT}/${OUT_DIR_REL}"
mkdir -p "${OUT_DIR}"

# $HOME defaults to whatever the host-side re-exec set (a path under
# target/live-client, owned by the invoking user via the bind mount — see
# the docker-args comment above). A direct in-container invocation (e.g. an
# already-open devcontainer/CI shell that sets FERRIDIAN_HARNESS_IN_CONTAINER
# itself) may have a perfectly good $HOME already; only redirect Gradle's
# cache if the caller didn't set one up.
: "${HOME:="${OUT_DIR}/home"}"
mkdir -p "${HOME}"
export HOME
export GRADLE_USER_HOME="${GRADLE_USER_HOME:-${HOME}/.gradle}"

XVFB_LOG="${OUT_DIR}/xvfb.log"
GRADLE_LOG="${OUT_DIR}/gradle-client.log"
CREATE_LOG="${OUT_DIR}/gradle-create-world.log"
SCREENSHOT_PNG="${OUT_DIR}/screenshot.png"
DISPLAY_NUM=":99"
XVFB_PID=""
GAME_PGID=""

cleanup() {
    if [[ "${KEEP_RUNNING}" == "1" ]]; then
        log "leaving Xvfb (display ${DISPLAY_NUM}) and any game process running (--keep)"
        return
    fi
    if [[ -n "${GAME_PGID}" ]]; then
        kill -TERM -- "-${GAME_PGID}" 2>/dev/null || true
        sleep 2
        kill -KILL -- "-${GAME_PGID}" 2>/dev/null || true
    fi
    if [[ -n "${XVFB_PID}" ]]; then
        kill "${XVFB_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# Only java + gradle: the harness doesn't need the cargo-* supply-chain
# tools mise.toml also pins (nextest/deny/vet), and those install from
# source, which is minutes this script has no reason to spend.
log "provisioning java + gradle (mise install)"
export MISE_TRUSTED_CONFIG_PATHS="${REPO_ROOT}"
mise trust "${REPO_ROOT}/mise.toml" >/dev/null 2>&1 || true
mise install java gradle >/dev/null || die "mise install java gradle failed"
JAVA_HOME="$(mise where java)"
export JAVA_HOME
# mise's gradle install root has an extra gradle-<version>/ nesting level
# (unlike java, which is flat), so find bin/gradle rather than assuming a
# fixed relative path.
GRADLE_BIN="$(find "$(mise where gradle)" -maxdepth 3 -type f -name gradle -print -quit)"
[[ -n "${GRADLE_BIN}" ]] || die "could not locate the mise-installed gradle binary"
export PATH="${JAVA_HOME}/bin:$(dirname -- "${GRADLE_BIN}"):${PATH}"

command -v "${FERRIDIAN_SLANGC:-slangc}" >/dev/null 2>&1 || [[ -x "${FERRIDIAN_SLANGC:-}" ]] \
    || die "slangc not found (FERRIDIAN_SLANGC=${FERRIDIAN_SLANGC:-unset}) — this script must run in ci/mesa.Dockerfile, which pins it"

# --- 1. Build the layer cdylib and stage it with its manifest -------------
log "building ferridian-vk-layer (release)"
cargo build --release -p ferridian-vk-layer -p packc \
    || die "cargo build failed"

LAYER_DIR="${OUT_DIR}/layer"
mkdir -p "${LAYER_DIR}"
LAYER_LIB="${LAYER_DIR}/libferridian_vk_layer.so"
cp "${REPO_ROOT}/target/release/libferridian_vk_layer.so" "${LAYER_LIB}" \
    || die "built cdylib not found at target/release/libferridian_vk_layer.so"
cp "${REPO_ROOT}/crates/vk-layer/manifest/VkLayer_FERRIDIAN_overlay.json" "${LAYER_DIR}/" \
    || die "layer manifest missing"
log "layer staged at ${LAYER_DIR}"

# --- 2. Build the pack ------------------------------------------------------
PACK_SRC="${REPO_ROOT}/${PACK_SRC_REL}"
[[ -f "${PACK_SRC}/pack.toml" ]] \
    || die "no pack.toml under ${PACK_SRC_REL} (pass --pack=<repo-relative-dir>)"
log "building ${PACK_SRC_REL}"
"${REPO_ROOT}/target/release/packc" build "${PACK_SRC}" \
    || die "packc build failed for ${PACK_SRC_REL}"
PACK_DIR="${PACK_SRC}/build"
[[ -d "${PACK_DIR}" ]] || die "expected pack artifact at ${PACK_DIR}"

# --- 3. Locate lavapipe's ICD manifest (or leave unset for --gpu) ---------
if [[ "${USE_GPU}" == "1" ]]; then
    log "using the real GPU (--gpu): not pinning VK_ICD_FILENAMES, letting the loader enumerate /dev/dri"
    ICD_ENV=()
else
    LVP_ICD="$(find /usr/share/vulkan/icd.d -iname '*lvp_icd*.json' -print -quit)"
    [[ -n "${LVP_ICD}" ]] || die "lavapipe ICD manifest not found under /usr/share/vulkan/icd.d — is this really ci/mesa.Dockerfile?"
    log "pinning lavapipe: VK_ICD_FILENAMES=${LVP_ICD}"
    ICD_ENV=(VK_ICD_FILENAMES="${LVP_ICD}")
fi

# --- 4. Start Xvfb ----------------------------------------------------------
log "starting Xvfb on ${DISPLAY_NUM} (854x480x24, matching Minecraft's default window)"
rm -f "/tmp/.X${DISPLAY_NUM#:}-lock"
Xvfb "${DISPLAY_NUM}" -screen 0 854x480x24 -nolisten tcp >"${XVFB_LOG}" 2>&1 &
XVFB_PID=$!
for _ in $(seq 1 50); do
    if DISPLAY="${DISPLAY_NUM}" xdpyinfo >/dev/null 2>&1; then
        break
    fi
    sleep 0.2
done
DISPLAY="${DISPLAY_NUM}" xdpyinfo >/dev/null 2>&1 || die "Xvfb did not come up on ${DISPLAY_NUM} (see ${XVFB_LOG})"
log "Xvfb ready (pid ${XVFB_PID})"

# Shared env every game launch needs; FERRIDIAN_PACK/LAYER_LIB/LOG are the
# layer's own contract (crates/vk-layer/src/hooks.rs, shim FerridianShim.java).
common_env=(
    DISPLAY="${DISPLAY_NUM}"
    "${ICD_ENV[@]}"
    VK_ADD_LAYER_PATH="${LAYER_DIR}"
    VK_INSTANCE_LAYERS="VK_LAYER_FERRIDIAN_overlay"
    FERRIDIAN_PACK="${PACK_DIR}"
    FERRIDIAN_LAYER_LIB="${LAYER_LIB}"
    FERRIDIAN_LOG="ferridian_vk_layer=${LOG_LEVEL}"
)

SAVE_DIR="${REPO_ROOT}/shim/fabric/run/saves/${WORLD_NAME}"
# See CHEATS above.
CHEATS_MARKER_NAME=".ferridian-cheats-enabled"

# --- 4b. Suppress the first-run accessibility onboarding screen ------------
# A brand-new run dir (no options.txt yet) boots straight into "Welcome to
# Minecraft! Would you like to enable the Narrator or visit the Accessibility
# Settings?" before anything else. That screen is exactly the kind of thing
# a screen-scripted client should never have to click through: verified live
# (MC 26.2), Minecraft itself persists the choice as `onboardAccessibility`
# in options.txt once dismissed, so writing that key ourselves ahead of time
# prevents the screen from ever existing rather than racing it with a
# fixed-timing click. Do this before the FIRST launch of any kind (both the
# throwaway world-creation boot and the real one), unconditionally and
# idempotently, since either could be the first process to ever touch this
# run dir.
RUN_DIR="${REPO_ROOT}/shim/fabric/run"
OPTIONS_FILE="${RUN_DIR}/options.txt"
mkdir -p "${RUN_DIR}"
if [[ -f "${OPTIONS_FILE}" ]]; then
    if grep -q '^onboardAccessibility:' "${OPTIONS_FILE}"; then
        sed -i 's/^onboardAccessibility:.*/onboardAccessibility:false/' "${OPTIONS_FILE}"
    else
        printf 'onboardAccessibility:false\n' >>"${OPTIONS_FILE}"
    fi
else
    # Minimal file: Minecraft fills in every other key with its own default
    # on first read. narrator/narratorHotkey are belt-and-suspenders — with
    # onboardAccessibility:false the prompt never renders regardless, but an
    # explicit narrator:0 keeps a screen-reader off even if something else
    # ever routes through the accessibility menu.
    cat >"${OPTIONS_FILE}" <<'EOF'
onboardAccessibility:false
narrator:0
narratorHotkey:true
EOF
fi
log "onboardAccessibility:false written to ${OPTIONS_FILE} (suppresses the first-run accessibility prompt)"

# --- 5. Ensure the "New World" save exists, deterministically --------------
if [[ "${FRESH_WORLD}" == "1" && -d "${SAVE_DIR}" ]]; then
    log "--fresh-world: removing existing save at ${SAVE_DIR}"
    rm -rf "${SAVE_DIR}"
fi

if [[ ! -f "${SAVE_DIR}/level.dat" ]]; then
    log "no '${WORLD_NAME}' save yet — scripting its creation once (seed: ${WORLD_SEED})"
    # Menu-clicking doesn't need the per-pass attachment map, and at --trace
    # it's actively counterproductive: a full trace log of every draw call
    # through several menu screens runs to six figures of lines and the I/O
    # alone measurably slows frame pacing, which is the last thing a
    # screen-scripted xdotool flow needs. Force a quiet level here regardless
    # of what the real run asked for.
    create_env=()
    for kv in "${common_env[@]}"; do
        case "${kv}" in
            FERRIDIAN_LOG=*) create_env+=(FERRIDIAN_LOG=ferridian_vk_layer=warn) ;;
            *) create_env+=("${kv}") ;;
        esac
    done
    "${SCRIPT_DIR}/live-client-create-world.sh" \
        "${REPO_ROOT}" "${DISPLAY_NUM}" "${WORLD_NAME}" "${WORLD_SEED}" "${CREATE_LOG}" \
        "${create_env[@]}" \
        || die "scripted world creation failed — see ${CREATE_LOG} and ${OUT_DIR}/create-world-*.png for exactly which step it was on"
    [[ -f "${SAVE_DIR}/level.dat" ]] || die "world creation flow finished but ${SAVE_DIR}/level.dat still missing"
    # See CHEATS above: live-client-create-world.sh always flips "Allow
    # Commands: ON" now, so mark that this save has it — the sentinel
    # --time relies on below to tell a cheats-enabled save apart from one
    # made by an older checkout. Lives inside SAVE_DIR so --fresh-world's
    # rm -rf takes it with the rest of the save.
    touch "${SAVE_DIR}/${CHEATS_MARKER_NAME}" || die "could not write the cheats-enabled marker at ${SAVE_DIR}/${CHEATS_MARKER_NAME}"
    log "'${WORLD_NAME}' save created at ${SAVE_DIR} (cheats enabled)"
else
    log "reusing existing '${WORLD_NAME}' save at ${SAVE_DIR} (pass --fresh-world to regenerate)"
    # A save from before this change (or from a run of an older checkout)
    # was created with "Allow Commands: OFF" — level.dat's allowCommands
    # flag is baked in at creation and this script cannot flip it after the
    # fact. Pressing on would make `/time set` below fail with "You do not
    # have permission" and the screenshot would silently land at whatever
    # time the save happened to load at — precisely the confounded capture
    # this whole change exists to prevent. Fail loudly instead.
    [[ -f "${SAVE_DIR}/${CHEATS_MARKER_NAME}" ]] \
        || die "'${WORLD_NAME}' predates cheat-enabled world creation (no ${CHEATS_MARKER_NAME} marker) — /time set and /gamerule need cheats, which can only be set at world-creation time; rerun with --fresh-world to recreate it with Allow Commands: ON"
fi

# --- 6. Launch the real client, armed, and screenshot it --------------------
log "launching gradle -p shim :fabric:runClient with the layer armed"
setsid env "${common_env[@]}" \
    gradle -p "${REPO_ROOT}/shim" :fabric:runClient \
    >"${GRADLE_LOG}" 2>&1 &
GAME_PID=$!
GAME_PGID="$(ps -o pgid= "${GAME_PID}" | tr -d ' ')"

log "waiting for the game window (pid ${GAME_PID}, pgid ${GAME_PGID}); this includes a full Gradle+Loom+MC boot"
WINDOW_ID=""
for _ in $(seq 1 180); do
    if ! kill -0 "${GAME_PID}" 2>/dev/null; then
        die "gradle runClient exited before a window appeared — see ${GRADLE_LOG}"
    fi
    WINDOW_ID="$(DISPLAY="${DISPLAY_NUM}" xdotool search --name "Minecraft" 2>/dev/null | tail -1 || true)"
    [[ -n "${WINDOW_ID}" ]] && break
    sleep 1
done
[[ -n "${WINDOW_ID}" ]] || die "no Minecraft window appeared within 180s — see ${GRADLE_LOG}"
log "window found (${WINDOW_ID}); giving the world time to finish loading/quickplay-joining"
sleep 45

# --- 6b. Set and freeze the in-game clock (see TIME OF DAY above) ----------
# Driven through the in-game chat with xdotool rather than, say, a
# level.dat/server.properties edit before launch: `advance_time` and
# `/time set` are runtime state, and this is the same interaction surface a
# player has, so it needs no more access to the game than quickplay already
# assumed. xdo() and log()/die() conventions match
# ci/live-client-create-world.sh for the same reason they're used there —
# this is screen-scripting the same kind of UI.
xdo() { DISPLAY="${DISPLAY_NUM}" xdotool "$@"; }

# Chat is opened with "t" (vanilla's default keybind for it) rather than
# "/" so the command below is typed out in full, including its leading
# slash, exactly as a player would type it — one fewer thing that depends
# on a menu/keybind default surviving a future Minecraft update. Enter both
# submits AND closes the chat box in vanilla, so there is no separate
# "close chat" step here: sending Escape afterward, on the assumption chat
# might still be open, would instead open the pause menu if it wasn't
# (Escape's other vanilla binding) and that pause overlay would land in the
# screenshot — worse than the thing being guarded against. If a future
# Minecraft version stops auto-closing chat on Enter, this will need an
# explicit Escape added back, guarded by actually checking chat state
# first.
#
# Verification: rather than an assert_advanced()-style pixel diff (the sky
# does visibly change, but "how much" depends on which two times are
# involved — noon-to-day is a small diff, noon-to-midnight is a large one,
# and a threshold that tolerates the former would miss a no-op on the
# latter), each command's own feedback line in the server log is the
# ground truth: vanilla logs every command a player runs as
# "[<player>: <feedback>]" via CommandSourceStack.sendSuccess. Its absence
# means the command never ran (chat didn't open, the window lost focus, or
# — see CHEATS above — cheats turned out not to be on despite the marker
# check) and this fails loudly on that instead of silently screenshotting
# whatever time the world loaded at.
run_chat_command() {
    local command="$1" description="$2"
    local before_lines
    before_lines="$(wc -l <"${GRADLE_LOG}")"
    # windowfocus, not windowactivate: this Xvfb session runs no window
    # manager (by design — one game window, nothing to manage), and
    # windowactivate needs a WM to honor _NET_ACTIVE_WINDOW (confirmed
    # live: it aborts with "Your windowmanager claims not to support
    # _NET_ACTIVE_WINDOW"). windowfocus calls XSetInputFocus directly,
    # which needs no WM cooperation.
    xdo windowfocus --sync "${WINDOW_ID}" || die "could not focus the Minecraft window (${WINDOW_ID}) to run ${description}"
    xdo key t
    sleep 1
    # Belt-and-suspenders against stale input: select-all + backspace is a
    # no-op on the empty box "t" should have just opened, but costs nothing,
    # and guards against any leftover text if a previous command somehow
    # didn't close chat cleanly on Enter.
    xdo key ctrl+a
    xdo key BackSpace
    xdo type -- "${command}"
    sleep 1
    xdo key Return
    sleep 1
    # (Minecraft) [<player>: <feedback>] — the space right after "(Minecraft)"
    # excludes lines like "(Minecraft) Player661[local:...] logged in with
    # entity id ..." (the bracket there isn't the first character after the
    # space, so it can't match). Parentheses are literal in grep's default
    # basic-regex mode and must NOT be backslash-escaped (that turns them
    # into a capture group instead); the square brackets around the
    # feedback body DO need escaping since basic regex treats a bare
    # [...] as a bracket expression.
    local feedback_pattern='\[Server thread/INFO\] (Minecraft) \[.*:.*\]'
    for _ in $(seq 1 10); do
        if tail -n "+$((before_lines + 1))" "${GRADLE_LOG}" | grep -q "${feedback_pattern}"; then
            log "${description} acknowledged: $(tail -n "+$((before_lines + 1))" "${GRADLE_LOG}" | grep "${feedback_pattern}" | tail -1)"
            return 0
        fi
        sleep 1
    done
    die "no command feedback seen in ${GRADLE_LOG} within 10s after ${description} — did the window have focus, and is '${WORLD_NAME}' actually cheats-enabled (see ${SAVE_DIR}/${CHEATS_MARKER_NAME})?"
}

log "setting the clock to '${TIME_SPEC}' and freezing it"
run_chat_command "/time set ${TIME_SPEC}" "/time set ${TIME_SPEC}"
run_chat_command "/gamerule advance_time false" "/gamerule advance_time false"
# A third command, `/time query daytime`, was tried here to get the exact
# tick into ${GRADLE_LOG} next to the screenshot — but this build's /time
# query also doesn't take vanilla's argument ("Can't find element
# 'minecraft:daytime' of type 'minecraft:timeline'", confirmed live) and,
# worse, a failed command prints its error into the in-game chat overlay,
# which would then sit in the corner of the very screenshot this is all
# for. Not worth chasing: crates/vk-layer's own throttled "camera state at
# composite time" log (surfaced right after the screenshot below) already
# gives a capture-time reading with no chat interaction and no extra risk
# to what lands on screen.
log "letting the chat feedback (~10s default fade) and any time-set light-recalc settle before capturing"
sleep 12

# --- 7. Screenshot -----------------------------------------------------------
log "capturing screenshot"
XWD_RAW="${OUT_DIR}/screenshot.xwd"
DISPLAY="${DISPLAY_NUM}" xwd -root -silent -out "${XWD_RAW}" \
    || die "xwd failed to capture the display"
xwdtopnm <"${XWD_RAW}" 2>>"${OUT_DIR}/xwdtopnm.log" | pnmtopng >"${SCREENSHOT_PNG}" 2>>"${OUT_DIR}/pnmtopng.log" \
    || die "xwd->png conversion failed (see ${OUT_DIR}/xwdtopnm.log, ${OUT_DIR}/pnmtopng.log)"
[[ -s "${SCREENSHOT_PNG}" ]] || die "screenshot.png came out empty"

# Best-effort only: crates/vk-layer logs a throttled (~2s) "camera state at
# composite time" line at FERRIDIAN_LOG=info, which — unlike the shim's own
# one-time "first real camera published" line from world join — has an
# entry from close to whenever this screenshot was actually taken. Not
# fatal if absent (e.g. --trace/--gpu changed what got logged, or the
# compositor never resolved a tap this run) since it's corroborating
# evidence for the sun elevation, not the mechanism that sets it.
LAST_CAMERA_LINE="$(grep "camera state at composite time" "${GRADLE_LOG}" | tail -1 || true)"
if [[ -n "${LAST_CAMERA_LINE}" ]]; then
    log "camera state nearest capture time: ${LAST_CAMERA_LINE}"
else
    log "no 'camera state at composite time' line found in ${GRADLE_LOG} (non-fatal — see FERRIDIAN_LOG/--trace)"
fi

log "screenshot written to ${SCREENSHOT_PNG}"
log "done"
