#!/usr/bin/env bash
# ci/live-client-create-world.sh — one-time helper for ci/run-live-client.sh.
#
# shim/fabric/build.gradle.kts (out of scope for this change — see the note
# in run-live-client.sh) hardcodes `--quickPlaySingleplayer "New World"`.
# quickPlay only *joins* a save of that exact name; it has never been able
# to create one. So the very first time this harness runs (or after
# --fresh-world), there is no save to join, and we have to make one.
#
# What actually happens when quickPlay's target is missing (verified live,
# 2026-09, MC 26.2/Fabric 0.19.3/Loom 1.17.14): the game boots to a
# "Failed to Quick Play / Could not find world with the provided identifier"
# screen with one button, "Back to World List" — which, because the
# singleplayer list is empty, lands directly on the vanilla "Create New
# World" screen with the world name field already prefilled "New World",
# landed on its "Game" tab. So the flow is: back out of the quickplay-failed
# screen, turn on "Allow Commands" (still on the Game tab — see
# run-live-client.sh's CHEATS note for why this is needed at all), switch to
# the World tab, type our fixed seed into the seed field, hit Create New
# World, wait for terrain generation, then save-and-quit to persist the
# result — leaving a save named "New World" whose content (seed, spawn,
# terrain, cheats-allowed) is fully determined by this script, not by
# whatever a human happened to click through in some earlier session.
#
# run-live-client.sh writes onboardAccessibility:false to options.txt before
# ever launching gradle, specifically so the one-time "Welcome to Minecraft!
# Would you like to enable the Narrator..." prompt this flow used to have to
# click through never renders at all. Good — but this script does not rely
# on that alone: every step below asserts the screen actually changed before
# moving on. A run where the accessibility prompt is somehow still showing
# (a future Minecraft update ignoring the option, say) fails LOUDLY on the
# very first click instead of blind-clicking through four more steps against
# a screen that never moved and only discovering the problem when level.dat
# turns out to be missing at the very end. That silent-failure shape is
# exactly what broke here before (see the git history of this file).
#
# Assertion mechanism: there is no OCR here, so "is this the screen I
# expect" is approximated by "did the screen change at all after this
# action" — measured as the mean per-pixel difference (0-255 scale) between
# consecutive full-display PNG captures, via pngtopnm | pamarith -difference
# | pamsumm -mean (netpbm, already installed for screenshot capture). A
# byte-size-based version of this was tried first and didn't separate
# reliably (a real screen transition measured only a 15% file-size delta,
# within the same range the panorama background's own drift produced on a
# static screen); per-pixel mean difference separates cleanly — see
# MEAN_DIFF_STABLE/MEAN_DIFF_ADVANCE below for the actual numbers. If a
# future UI change shrinks that margin, recalibrate by rerunning (the
# numbered create-world-*.png captures are always kept in $OUT_DIR) and
# diffing pairs from a known-good run the same way.
#
# Screen coordinates below are absolute pixels against the harness's fixed
# 854x480 Xvfb screen (Minecraft's own default window size) and were read
# off real xwd captures of this exact flow — they are not guesses. If a
# Minecraft/Loom update reflows these menus, re-derive them the same way:
# look at the numbered PNG files this script drops next to the log.
set -euo pipefail

REPO_ROOT="$1"
DISPLAY_NUM="$2"
WORLD_NAME="$3"
WORLD_SEED="$4"
LOG_FILE="$5"
shift 5
# Remaining args: NAME=VALUE env pairs (DISPLAY, VK_*, FERRIDIAN_*) that the
# real launch also uses — the world-creation boot must be wired identically
# (same layer, same pack) since it's a real game session like any other.
ENV_ARGS=("$@")

OUT_DIR="$(dirname -- "${LOG_FILE}")"
SHOT_PREFIX="${OUT_DIR}/create-world"

# Screen-change detection is pixel-based (pngtopnm | pamarith -difference |
# pamsumm -mean — all part of the netpbm package ci/mesa.Dockerfile already
# installs for screenshot capture), not byte-size-based. Byte size was
# tried first and doesn't separate reliably: a real "Failed to Quick Play"
# -> "Create New World" transition measured only a 15% file-size delta —
# below any threshold that also tolerates the panorama background's own
# size drift (observed up to ~17% between two captures of the *same*
# static screen). Mean per-pixel difference (0-255 scale) separates these
# cleanly: same-screen panorama motion measured 0.03-2.0 across several
# real samples; the same real transition measured 24.6 — over 10x the
# noise ceiling. MEAN_DIFF_STABLE/MEAN_DIFF_ADVANCE below sit in that gap
# with wide margin on both sides. If a future UI change shrinks that
# margin, recalibrate the same way: rerun with FERRIDIAN_LOG unchanged
# (screenshots are always kept) and diff the numbered create-world-*.png
# captures pairwise with the same three commands.
MEAN_DIFF_STABLE=4
MEAN_DIFF_ADVANCE=10
# The seed field's interior, cropped (see mean_diff's CROP param below):
# typing a real seed there measured a whole-frame diff of only 3.8 (too
# close to the noise band for comfort) but a much larger, better-separated
# diff once cropped to just the field. Coordinates are 854x480-relative,
# same caveat as the click coordinates below.
SEED_FIELD_CROP="130,163,550,20"
SEED_FIELD_ADVANCE=15
# The "Allow Commands" toggle on the Game tab (the tab the create-world
# screen actually lands on — see the click below), cropped to the button
# itself: same reasoning as the seed field above, a label flipping
# "OFF"->"ON" is a small change against the full 854x480 frame. Bounds read
# off a real capture of this screen (create-world-7.png from a prior run):
# the button spans roughly x=217-635, y=262-304.
ALLOW_COMMANDS_CROP="217,262,418,42"
ALLOW_COMMANDS_ADVANCE=5
STABLE_TRIES=15
# A still-black/loading frame is trivially "stable" (two identical black
# captures a second apart look exactly as settled as two identical real
# screens do) — observed directly: the boot wait locked onto a 6385-byte
# black frame this way, so the real black->"Failed to Quick Play"
# transition happened invisibly afterward and got misattributed to the
# next click's effect. Any real Minecraft menu (panorama + text + a button)
# runs well over this in file size; a bare loading frame does not, and
# checking byte size here (rather than running a pixel diff) is a cheap
# way to skip past it without doing image conversion on every single
# still-loading frame.
MIN_BOOT_BYTES=20000

log() { echo "[create-world] $*" >&2; }
die() { echo "[create-world] error: $*" >&2; exit 1; }

xdo() { DISPLAY="${DISPLAY_NUM}" xdotool "$@"; }

shot_n=0
last_shot_path=""
last_shot_bytes=0

# Capture a full-display screenshot unconditionally — these aren't just a
# debugging aid anymore, assert_advanced() below depends on them existing
# for every step. A handful of small PNG files per run, never committed
# (target/ is gitignored repo-wide).
#
# Sets last_shot_path/last_shot_bytes as globals rather than returning the
# size on stdout: this function must be called directly (never as
# `x="$(snap)"`), because a command-substitution subshell would silently
# swallow both those assignments AND any `die` inside this function —
# capture it once that way while debugging this script and every "screen
# didn't change" check quietly stops checking anything.
snap() {
    shot_n=$((shot_n + 1))
    local raw="${SHOT_PREFIX}-${shot_n}.xwd"
    local png="${SHOT_PREFIX}-${shot_n}.png"
    DISPLAY="${DISPLAY_NUM}" xwd -root -silent -out "${raw}" 2>/dev/null \
        || die "xwd screenshot capture failed (step ${shot_n}) — is the X server still up on ${DISPLAY_NUM}?"
    xwdtopnm <"${raw}" 2>/dev/null | pnmtopng >"${png}" 2>/dev/null \
        || die "xwd->png conversion failed for ${raw}"
    rm -f "${raw}"
    last_shot_path="${png}"
    last_shot_bytes="$(stat -c%s "${png}")"
}

# mean_diff A B [CROP] -> mean absolute per-sample pixel difference
# (0-255 scale) between two PNG captures, as a plain decimal on stdout, or
# empty output if any step of the pipeline failed. This function is always
# called as `x="$(mean_diff ...)"`, so it deliberately does NOT call die()
# itself — a die() in here would only kill the command-substitution
# subshell, not the script (the same trap snap() avoids by never being
# called that way). Callers must check for an empty result and die()
# themselves instead.
#
# CROP (optional) is "LEFT,TOP,WIDTH,HEIGHT" in source pixels, passed to
# pamcut. Whole-frame comparison dilutes a real but small change (typing a
# few characters into one text field) against the other ~99% of the
# 854x480 frame, which is exactly what happened calibrating this against
# the seed field: typing a real seed measured a whole-frame mean diff of
# only 3.8, versus 24-26 for the surrounding full-screen transitions and
# an 0.03-2.0 noise band — technically above the noise band, but with far
# less margin than a full-frame comparison gets elsewhere. Cropping to just
# the field's interior concentrates the same real change into a much
# larger fraction of a much smaller sample, and excludes the animated
# panorama entirely (the field interior is a solid color when empty).
mean_diff() {
    local a="$1" b="$2" crop="${3:-}"
    local pa="${OUT_DIR}/.diff-a.pnm" pb="${OUT_DIR}/.diff-b.pnm"
    pngtopnm "${a}" >"${pa}" 2>/dev/null || return 0
    pngtopnm "${b}" >"${pb}" 2>/dev/null || return 0
    if [[ -n "${crop}" ]]; then
        local cl ct cw ch
        IFS=',' read -r cl ct cw ch <<<"${crop}"
        pamcut -left "${cl}" -top "${ct}" -width "${cw}" -height "${ch}" "${pa}" >"${pa}.crop" 2>/dev/null || return 0
        pamcut -left "${cl}" -top "${ct}" -width "${cw}" -height "${ch}" "${pb}" >"${pb}.crop" 2>/dev/null || return 0
        mv "${pa}.crop" "${pa}"
        mv "${pb}.crop" "${pb}"
    fi
    pamarith -difference "${pa}" "${pb}" 2>/dev/null | pamsumm -mean 2>/dev/null | awk '{print $NF}'
}

# require_mean_diff A B [CROP] -> mean_diff A B [CROP] in the
# MEAN_DIFF_RESULT global, or die() if the pipeline failed. Sets a global
# rather than printing to stdout, and must be called directly
# (`require_mean_diff a b`, never `x="$(require_mean_diff a b)"`) — same
# reasoning as snap(): call it via command substitution and its die() only
# kills that subshell, silently leaving MEAN_DIFF_RESULT unset instead of
# stopping the script.
MEAN_DIFF_RESULT=""
require_mean_diff() {
    MEAN_DIFF_RESULT="$(mean_diff "$1" "$2" "${3:-}")"
    [[ -n "${MEAN_DIFF_RESULT}" ]] \
        || die "pixel-diff computation failed comparing $1 and $2 (pngtopnm/pamarith/pamsumm/pamcut) — is netpbm's full pam toolset installed in this image?"
}

# is_below THRESHOLD VALUE -> true if VALUE < THRESHOLD, both plain decimals.
# awk instead of bash arithmetic since mean_diff's output isn't an integer.
is_below() { awk -v t="$1" -v v="$2" 'BEGIN{exit !(v < t)}'; }

# Snap repeatedly until two consecutive captures agree within
# MEAN_DIFF_STABLE (menu fades / the title panorama's motion have settled),
# leaving the last capture in last_shot_path/last_shot_bytes either way.
# Without this, comparing a snapshot taken mid-fade against the previous
# step produces a diff that has nothing to do with whether the click
# actually landed — that's exactly what happened the first time this
# rewrite ran: the boot capture caught the Mojang splash mid-fade over the
# quickplay-failed screen, and the big diff after the very next click was
# really the splash finishing, not the click's effect — the click had in
# fact missed, and assert_advanced only caught it one step later. Settling
# before every comparison removes that whole class of false positive.
# $1 (optional): minimum acceptable byte size for a capture to count toward
# stability — see MIN_BOOT_BYTES above. Below it, the stability window
# resets instead of matching, so a static-but-still-loading frame can never
# satisfy settle() on its own.
settle() {
    local min_bytes=${1:-0}
    local prev_path="" cur_bytes
    for _ in $(seq 1 "${STABLE_TRIES}"); do
        snap
        cur_bytes=${last_shot_bytes}
        if (( cur_bytes >= min_bytes )); then
            if [[ -n "${prev_path}" ]]; then
                require_mean_diff "${prev_path}" "${last_shot_path}"
                is_below "${MEAN_DIFF_STABLE}" "${MEAN_DIFF_RESULT}" && return 0
            fi
            prev_path="${last_shot_path}"
        else
            prev_path=""
        fi
        sleep 1
    done
    return 1
}

# Wait for the screen to settle, then confirm it actually moved since the
# snapshot before this action — by more than panorama/fade noise would
# explain. $1 is what we just did, for the error message; $2 (optional) is
# what we expected to land on. Requires last_shot_path to already point at
# a real "before" capture (the caller must have snapped/settled at least
# once already).
# $3/$4 (optional): a pamcut CROP spec ("LEFT,TOP,WIDTH,HEIGHT") and the
# diff threshold to use with it, for a step whose real effect is localized
# (see the mean_diff comment above) — defaults to the full frame and
# MEAN_DIFF_ADVANCE.
assert_advanced() {
    local action="$1"
    local expected="${2:-a different screen}"
    local crop="${3:-}"
    local threshold="${4:-${MEAN_DIFF_ADVANCE}}"
    local prev_path=${last_shot_path}
    settle || log "warning: screen hadn't settled ${STABLE_TRIES}s after ${action} (still animating?) — comparing the last capture anyway"
    require_mean_diff "${prev_path}" "${last_shot_path}" "${crop}"
    if is_below "${threshold}" "${MEAN_DIFF_RESULT}"; then
        die "expected ${expected} after ${action}, but the screen barely changed (mean pixel diff ${MEAN_DIFF_RESULT}, threshold ${threshold}${crop:+, cropped to ${crop}}) — still looks like the previous screen; see ${prev_path} and ${last_shot_path}"
    fi
    log "screen advanced after ${action} (mean pixel diff ${MEAN_DIFF_RESULT}${crop:+, cropped to ${crop}})"
}

wait_for_window() {
    local tries=$1
    for _ in $(seq 1 "${tries}"); do
        if xdo search --name "Minecraft" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

log "launching a throwaway gradle runClient to create '${WORLD_NAME}' (seed: ${WORLD_SEED})"
setsid env "${ENV_ARGS[@]}" \
    gradle -p "${REPO_ROOT}/shim" :fabric:runClient \
    >"${LOG_FILE}" 2>&1 &
GAME_PID=$!
GAME_PGID="$(ps -o pgid= "${GAME_PID}" | tr -d ' ')"
trap 'kill -TERM -- "-${GAME_PGID}" 2>/dev/null || true' EXIT

wait_for_window 180 || { log "no window appeared — see ${LOG_FILE}"; exit 1; }
sleep 1
# Baseline capture — nothing to compare against yet, just establishes
# last_shot_path for the first real assert_advanced() below. Settle first:
# the window can appear before the Mojang splash has finished fading into
# whatever screen is under it, and comparing against a mid-fade baseline
# produces meaningless deltas for every step that follows. With
# onboardAccessibility:false already in options.txt, the settled screen
# should be "Failed to Quick Play" (quickPlay's target doesn't exist), not
# the accessibility prompt.
settle "${MIN_BOOT_BYTES}" || log "warning: boot screen hadn't settled on real content after ${STABLE_TRIES}s (still loading/animating?) — using the last capture anyway"
log "boot screen settled at ${last_shot_bytes} bytes (${last_shot_path}) — expecting the quickplay-failed screen"

# run-live-client.sh only calls this script when
# shim/fabric/run/saves/<WORLD_NAME>/level.dat is absent (and --fresh-world
# removes the whole save dir first), so quickPlay is expected to fail here
# every time: "Failed to Quick Play" with one button, "Back to World List",
# which — because the singleplayer list is then empty — lands straight on
# the "Create New World" screen. If onboardAccessibility somehow didn't
# suppress the first-run prompt, this click lands on its "Continue" button
# instead of "Back to World List" and assert_advanced below catches the
# mismatch immediately (the accessibility screen doesn't advance to the
# create-world screen from a click at this position).
log "backing out of the failed quickplay to the world list"
xdo mousemove 425 297 click 1
sleep 2
assert_advanced "backing out of the failed quickplay" "the create-world screen"

# The create-world screen lands on its "Game" tab (confirmed live: this is
# the tab shown right after "Back to World List", not "World"), which is
# also where "Allow Commands" lives — no tab switch needed for this one.
# ci/run-live-client.sh's --time drives /time set and /gamerule through the
# in-game chat after the world loads, and both need cheats allowed; that
# flag can only be set here, at creation, so this script always turns it on
# rather than making it conditional on whether this particular invocation
# asked for --time (run-live-client.sh's default already does).
log "turning on Allow Commands (cheats) so the harness can drive /time and /gamerule later"
xdo mousemove 426 284 click 1
sleep 1
assert_advanced "clicking Allow Commands" "the button reading Allow Commands: ON" "${ALLOW_COMMANDS_CROP}" "${ALLOW_COMMANDS_ADVANCE}"

log "opening the World tab to set the seed"
xdo mousemove 427 27 click 1
sleep 1
assert_advanced "opening the World tab"

xdo mousemove 425 172 click 1
sleep 1
xdo type -- "${WORLD_SEED}"
sleep 1
assert_advanced "typing the seed into the seed field" "the seed field showing the typed seed" "${SEED_FIELD_CROP}" "${SEED_FIELD_ADVANCE}"

log "creating the world"
xdo mousemove 266 447 click 1
sleep 3
assert_advanced "clicking Create New World" "the in-game/loading screen"

log "waiting for terrain generation to finish"
for _ in $(seq 1 90); do
    if ! xdo search --name "Minecraft" >/dev/null 2>&1; then
        die "window vanished while waiting for world creation — see ${LOG_FILE}"
    fi
    if grep -q "logged in with entity id" "${LOG_FILE}" 2>/dev/null; then
        break
    fi
    sleep 1
done
grep -q "logged in with entity id" "${LOG_FILE}" 2>/dev/null \
    || die "never saw '<player> logged in with entity id' in ${LOG_FILE} after 90s — world creation likely stalled, not just slow"
sleep 3
snap

log "saving and returning to title (Escape -> Save and Quit to Title)"
xdo key Escape
sleep 1
xdo mousemove 425 347 click 1
sleep 4
assert_advanced "Save and Quit to Title" "the title screen"

log "quitting the throwaway client"
kill -TERM -- "-${GAME_PGID}" 2>/dev/null || true
sleep 2
kill -KILL -- "-${GAME_PGID}" 2>/dev/null || true
trap - EXIT
