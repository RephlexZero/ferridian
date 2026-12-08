#!/usr/bin/env bash
# ci/prism-setup.sh — point a PrismLauncher instance at this working tree, so
# "Launch" in Prism runs the mod and the pack you are editing right now.
#
# What it wires, and why each one is a symlink rather than a copy:
#
#   mods/ferridian-shim.jar  -> shim/fabric/build/libs/fabric-0.1.0.jar
#         A copy goes stale the moment you rebuild the shim and gives you no
#         warning that it has; a symlink cannot.
#
#   shaderpacks/ferrous      -> packs/ferrous
#         Ferridian does not read Prism's shaderpacks/ directory — that is
#         Iris's convention and the layer knows nothing about it. The link is
#         there so the pack is visible and browsable from inside the instance
#         folder, which is where anyone will look for it. What actually
#         arms the pack is FERRIDIAN_PACK, set by the launch wrapper.
#
# It also bumps the instance onto the Minecraft version the repo targets,
# because a shim built against 26.2 will not load on 1.21.11, and points
# Prism's wrapper command at ci/prism-launch-wrapper.sh.
#
# Safe to re-run: every step checks its own state first. Nothing is deleted —
# displaced mods are moved into mods/.ferridian-displaced/ and the edited
# config files are backed up next to themselves.
#
# Usage:
#   ci/prism-setup.sh [--instance=NAME_OR_PATH] [--pack=REPO_REL_DIR]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTANCE_ARG="Ferridian"
PACK_REL="packs/ferrous"

for arg in "$@"; do
    case "${arg}" in
        --instance=*) INSTANCE_ARG="${arg#*=}" ;;
        --pack=*)     PACK_REL="${arg#*=}" ;;
        -h|--help)    sed -n '2,25p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)            echo "unknown argument: ${arg}" >&2; exit 2 ;;
    esac
done

log() { printf '[prism-setup] %s\n' "$*"; }
die() { printf '[prism-setup] error: %s\n' "$*" >&2; exit 1; }

# Versions come from shim/gradle.properties rather than being repeated here,
# so this script cannot drift away from what the shim is actually compiled
# against — that mismatch is exactly the failure this script exists to fix.
GRADLE_PROPS="${REPO_ROOT}/shim/gradle.properties"
[[ -f "${GRADLE_PROPS}" ]] || die "shim/gradle.properties not found"
MC_VERSION="$(sed -n 's/^minecraft_version=//p' "${GRADLE_PROPS}")"
LOADER_VERSION="$(sed -n 's/^loader_version=//p' "${GRADLE_PROPS}")"
[[ -n "${MC_VERSION}" && -n "${LOADER_VERSION}" ]] \
    || die "could not read minecraft_version/loader_version from shim/gradle.properties"
log "shim targets Minecraft ${MC_VERSION}, Fabric loader ${LOADER_VERSION}"

# --- Locate the instance ---------------------------------------------------
if [[ -d "${INSTANCE_ARG}" ]]; then
    INSTANCE="$(cd "${INSTANCE_ARG}" && pwd)"
else
    FOUND=""
    for root in "${HOME}/.local/share/PrismLauncher/instances" \
                "${HOME}/.var/app/org.prismlauncher.PrismLauncher/data/PrismLauncher/instances"; do
        if [[ -d "${root}/${INSTANCE_ARG}" ]]; then FOUND="${root}/${INSTANCE_ARG}"; break; fi
    done
    [[ -n "${FOUND}" ]] || die "no PrismLauncher instance named '${INSTANCE_ARG}' (pass --instance=/full/path)"
    INSTANCE="${FOUND}"
fi
MC_DIR="${INSTANCE}/minecraft"
[[ -d "${MC_DIR}" ]] || die "${INSTANCE} has no minecraft/ directory — is it really an instance?"
log "instance ${INSTANCE}"

# Prism rewrites instance.cfg and mmc-pack.json from memory when it exits, so
# editing them underneath a running launcher silently loses the edit.
if pgrep -x prismlauncher >/dev/null 2>&1; then
    die "PrismLauncher is running — close it first, or it will overwrite these edits on exit"
fi

backup() { [[ -f "$1" && ! -f "$1.ferridian-bak" ]] && cp "$1" "$1.ferridian-bak" && log "backed up $(basename "$1")"; return 0; }

# --- 1. Bump the component versions ---------------------------------------
#
# PRISM_META is passed in so the bump can read Minecraft's own metadata for
# the LWJGL version it wants, rather than this script carrying a number that
# silently rots. It matters more than it looks: 26.2 renders through Vulkan
# via LWJGL's Vulkan bindings, and an LWJGL too old to have them fails at
# `NoClassDefFoundError: org/lwjgl/vulkan/VK` -- the game starts, falls back,
# and the layer never sees a Vulkan instance to attach to.
PRISM_META="$(cd "${INSTANCE}/../.." && pwd)/meta"
backup "${INSTANCE}/mmc-pack.json"
MC_VERSION="${MC_VERSION}" LOADER_VERSION="${LOADER_VERSION}" PRISM_META="${PRISM_META}" \
python3 - "${INSTANCE}/mmc-pack.json" <<'PY'
import json, os, sys

path = sys.argv[1]
mc = os.environ["MC_VERSION"]
loader = os.environ["LOADER_VERSION"]
pack = json.load(open(path))

# Minecraft's metadata lists the LWJGL it was built against as a "suggests".
# If the file is not cached yet there is nothing truthful to say, so the
# component is left alone and the user is told, rather than guessing.
lwjgl = None
mc_meta = os.path.join(os.environ["PRISM_META"], "net.minecraft", f"{mc}.json")
if os.path.exists(mc_meta):
    for req in json.load(open(mc_meta)).get("requires", []):
        if req.get("uid") == "org.lwjgl3":
            lwjgl = req.get("suggests") or req.get("equals")
if lwjgl is None:
    print(f"[prism-setup]   warning: no cached metadata for Minecraft {mc};"
          " leaving the LWJGL version alone (launch once to fetch it, then re-run)")

# Prism re-resolves anything marked volatile (LWJGL, intermediary mappings)
# from the version it derives for the pinned components, so only the two
# components a human would actually pick need setting here. The cachedRequires
# entries are Prism's own resolution cache; they are dropped rather than
# rewritten, because a stale cache pointing at 1.21.11 is worse than no cache,
# and no cache just means Prism resolves on next launch.
wanted = {"net.minecraft": mc, "net.fabricmc.fabric-loader": loader,
          "net.fabricmc.intermediary": mc}
if lwjgl is not None:
    wanted["org.lwjgl3"] = lwjgl
changed = []
for comp in pack["components"]:
    uid = comp["uid"]
    if uid in wanted and comp.get("version") != wanted[uid]:
        changed.append(f"{uid} {comp.get('version')} -> {wanted[uid]}")
        comp["version"] = wanted[uid]
        comp.pop("cachedVersion", None)
        comp.pop("cachedRequires", None)
        comp.pop("cachedName", None)

json.dump(pack, open(path, "w"), indent=4)
open(path, "a").write("\n")
for line in changed:
    print(f"[prism-setup]   {line}")
if not changed:
    print("[prism-setup]   component versions already correct")
PY

# --- 2. Point Prism's wrapper command at the repo -------------------------
backup "${INSTANCE}/instance.cfg"
WRAPPER="${REPO_ROOT}/ci/prism-launch-wrapper.sh"
[[ -x "${WRAPPER}" ]] || die "${WRAPPER} is missing or not executable"
WRAPPER="${WRAPPER}" python3 - "${INSTANCE}/instance.cfg" <<'PY'
import os, sys

path = sys.argv[1]
wrapper = os.environ["WRAPPER"]
# instance.cfg is INI-shaped but the [UI] section holds quoted base64 blobs
# that configparser would happily reformat, so this edits the [General]
# section by line rather than parsing and re-emitting the whole file.
# OverrideJavaLocation is switched OFF rather than pointed at a newer JDK:
# the instance pinned java-runtime-delta (Java 21), and Minecraft 26.2 needs
# Java 25 (Prism's own metadata says compatibleJavaMajors [25], runtime
# "epsilon"). With AutomaticJava already true, dropping the override lets
# Prism pick the right runtime itself and keep picking it when the target
# Minecraft moves again -- a hardcoded path here would just be the same bug
# with a newer number in it.
want = {"OverrideCommands": "true", "WrapperCommand": wrapper,
        "OverrideJavaLocation": "false", "AutomaticJava": "true"}
lines = open(path).read().splitlines()
seen, out, section = set(), [], None
for line in lines:
    if line.startswith("["):
        if section == "General":
            for k, v in want.items():
                if k not in seen:
                    out.append(f"{k}={v}")
                    print(f"[prism-setup]   added {k}")
        section = line.strip("[]")
    key = line.split("=", 1)[0] if "=" in line else None
    if section == "General" and key in want:
        seen.add(key)
        if line != f"{key}={want[key]}":
            print(f"[prism-setup]   {key} -> {want[key]}")
        line = f"{key}={want[key]}"
    out.append(line)
if section == "General":
    for k, v in want.items():
        if k not in seen:
            out.append(f"{k}={v}")
            print(f"[prism-setup]   added {k}")
open(path, "w").write("\n".join(out) + "\n")
PY

# --- 3. Displace mods that do not belong to this Minecraft ----------------
#
# The shim declares no fabric-api dependency (shim/fabric/src/main/resources/
# fabric.mod.json), so a fabric-api built for another Minecraft is not a
# missing dependency here, just a mod that will refuse to load and take the
# launch down with it. Moved aside rather than deleted.
MODS="${MC_DIR}/mods"
mkdir -p "${MODS}"
DISPLACED="${MODS}/.ferridian-displaced"
shopt -s nullglob
for jar in "${MODS}"/*.jar; do
    name="$(basename "${jar}")"
    [[ -L "${jar}" ]] && continue          # our own symlink, or a deliberate one
    mkdir -p "${DISPLACED}"
    mv "${jar}" "${DISPLACED}/${name}"
    log "displaced ${name} -> mods/.ferridian-displaced/"
done
shopt -u nullglob

# --- 4. The symlinks -------------------------------------------------------
SHIM_JAR="${REPO_ROOT}/shim/fabric/build/libs/fabric-0.1.0.jar"
if [[ ! -f "${SHIM_JAR}" ]]; then
    log "shim jar not built yet — building it now (this is the slow step, once)"
    (cd "${REPO_ROOT}" && mise exec -- gradle -p shim :fabric:build -q) \
        || die "gradle :fabric:build failed"
fi
[[ -f "${SHIM_JAR}" ]] || die "expected shim jar at ${SHIM_JAR}"

link() { # link <target> <linkname>
    local target="$1" link="$2"
    if [[ -L "${link}" ]]; then
        [[ "$(readlink -f "${link}")" == "$(readlink -f "${target}")" ]] && { log "ok      $(basename "${link}") -> ${target}"; return; }
        rm "${link}"
    elif [[ -e "${link}" ]]; then
        die "${link} exists and is not a symlink — move it aside yourself, this script will not clobber real files"
    fi
    ln -s "${target}" "${link}"
    log "linked  $(basename "${link}") -> ${target}"
}

link "${SHIM_JAR}" "${MODS}/ferridian-shim.jar"
mkdir -p "${MC_DIR}/shaderpacks"
link "${REPO_ROOT}/${PACK_REL}" "${MC_DIR}/shaderpacks/$(basename "${PACK_REL}")"

log "done. Launch '${INSTANCE_ARG}' in Prism; the wrapper rebuilds the layer and"
log "the pack first, and logs what it armed to target/prism/wrapper.log."
