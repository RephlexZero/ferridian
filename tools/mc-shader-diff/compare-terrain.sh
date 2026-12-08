#!/usr/bin/env bash
# compare-terrain.sh -- cross-version stability probe for Route 3a (TIER3-ROUTES.md §2.5).
#
# Answers, for a set of Minecraft client jars: did the terrain vertex format,
# the terrain shader interface, its #moj_import graph, or the shape of the
# RenderPipeline.Builder API change between them? A structural SPIR-V/pipeline
# patch keyed to any of these is exactly as fragile as whichever of them moves.
#
# Usage:
#   tools/mc-shader-diff/compare-terrain.sh <label>=<path/to/client.jar> [<label>=<jar> ...]
#
# Example (the run this script was built for):
#   tools/mc-shader-diff/compare-terrain.sh \
#     1.21.8=~/.local/share/PrismLauncher/libraries/com/mojang/minecraft/1.21.8/minecraft-1.21.8-client.jar \
#     1.21.10=~/.local/share/PrismLauncher/libraries/com/mojang/minecraft/1.21.10/minecraft-1.21.10-client.jar \
#     1.21.11=~/.local/share/PrismLauncher/libraries/com/mojang/minecraft/1.21.11/minecraft-1.21.11-client.jar \
#     26.2=~/.local/share/PrismLauncher/libraries/com/mojang/minecraft/26.2/minecraft-26.2-client.jar
#
# Pass versions in the order you want them diffed pairwise (usually release
# order). At least a JDK javap on PATH is required; `mise exec -- javap` is
# used automatically when a `mise.toml` with a `java` tool is present, since
# javap must be at least as new as the class file version it reads (Minecraft
# has shipped class file versions ahead of whatever `javap` happens to be
# on a given machine's PATH).
#
# What this script does NOT do: it does not decide which obfuscated class is
# "DefaultVertexFormat" or "RenderPipelines" for you. It locates candidates
# (by cross-referencing well-known, stably-named literals: the string
# "core/terrain" and the type descriptor for VertexFormat$Builder) and prints
# where to look; a human confirms the field/format mapping with `javap -c`
# on the printed candidate, exactly as this probe's own write-up did. This is
# deliberate: guessing wrong silently would produce a false stability/
# fragility verdict, which is worse than not automating that step at all.
#
# Standing repo rule: never commit Mojang's GLSL or bytecode listings anywhere
# in this repo. This script's own *output* --  javap disassembly, extracted
# shader text -- is written under $OUT_DIR (default: a mktemp directory,
# never inside the repo) for your own local reading. Only checksums, counts,
# and structural (in/out/uniform/#moj_import) declaration *lines* -- which
# are short identifier/type facts, not shader bodies -- are safe to quote
# back into a doc; don't paste this script's javap -c output into one.

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <label>=<jar> <label>=<jar> [...]" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-$(mktemp -d /tmp/mc-shader-diff.XXXXXX)}"
mkdir -p "$OUT_DIR"
echo "# working dir: $OUT_DIR (not inside the repo; rm -rf it when done)"

JAVAP=(javap)
if command -v mise >/dev/null 2>&1 && [[ -f mise.toml || -f "$(git rev-parse --show-toplevel 2>/dev/null)/mise.toml" ]]; then
  JAVAP=(mise exec -- javap)
fi

TERRAIN_VSH_PATH="assets/minecraft/shaders/core/terrain.vsh"
TERRAIN_FSH_PATH="assets/minecraft/shaders/core/terrain.fsh"

labels=()
declare -A jar_of

for arg in "$@"; do
  label="${arg%%=*}"
  jar="${arg#*=}"
  jar="${jar/#\~/$HOME}"
  if [[ ! -f "$jar" ]]; then
    echo "error: $label -> $jar does not exist" >&2
    exit 1
  fi
  labels+=("$label")
  jar_of[$label]="$jar"
done

# --- per-version extraction -------------------------------------------------
for label in "${labels[@]}"; do
  jar="${jar_of[$label]}"
  d="$OUT_DIR/$label"
  mkdir -p "$d"
  echo
  echo "== $label ($jar) =="

  # Shader assets: path is asset-based, so obfuscation never affects this.
  vsh_entry=$(unzip -l "$jar" | awk '{print $4}' | grep -m1 -iE "shaders/core/terrain\.vsh$" || true)
  fsh_entry=$(unzip -l "$jar" | awk '{print $4}' | grep -m1 -iE "shaders/core/terrain\.fsh$" || true)
  if [[ -z "$vsh_entry" || -z "$fsh_entry" ]]; then
    echo "  ! could not find core/terrain.{vsh,fsh} at the expected path in this jar"
    echo "    (older/newer versions may use a different path -- search this jar's"
    echo "    file list by hand: unzip -l '$jar' | grep -i terrain)"
  else
    unzip -p "$jar" "$vsh_entry" > "$d/terrain.vsh"
    unzip -p "$jar" "$fsh_entry" > "$d/terrain.fsh"
    echo "  terrain.vsh: $(wc -c < "$d/terrain.vsh") bytes, sha256 $(sha256sum "$d/terrain.vsh" | cut -d' ' -f1)"
    echo "  terrain.fsh: $(wc -c < "$d/terrain.fsh") bytes, sha256 $(sha256sum "$d/terrain.fsh" | cut -d' ' -f1)"
    grep -nE '^(in|out|uniform|#moj_import)' "$d/terrain.vsh" > "$d/terrain.vsh.decls" || true
    grep -nE '^(in|out|uniform|#moj_import)' "$d/terrain.fsh" > "$d/terrain.fsh.decls" || true
  fi

  # Obfuscation status + stably-named class checks.
  has_dvf=$(unzip -l "$jar" | grep -qF "com/mojang/blaze3d/vertex/DefaultVertexFormat.class" && echo yes || echo no)
  has_rps=$(unzip -l "$jar" | grep -qF "net/minecraft/client/renderer/RenderPipelines.class" && echo yes || echo no)
  has_bgl=$(unzip -l "$jar" | grep -qF "com/mojang/blaze3d/pipeline/BindGroupLayout.class" && echo yes || echo no)
  has_topo=$(unzip -l "$jar" | grep -qF "com/mojang/blaze3d/PrimitiveTopology.class" && echo yes || echo no)
  echo "  DefaultVertexFormat.class present (unobfuscated): $has_dvf"
  echo "  RenderPipelines.class present (unobfuscated):     $has_rps"
  echo "  BindGroupLayout.class exists at all:               $has_bgl"
  echo "  PrimitiveTopology.class exists at all:             $has_topo"
  if [[ "$has_dvf" == no ]]; then
    echo "  -> this jar's per-game usage classes are obfuscated (Blaze3D's own"
    echo "     low-level API classes -- VertexFormat, RenderPipeline,"
    echo "     RenderPipeline\$Builder -- typically keep their real names anyway)."
  fi

  # RenderPipeline$Builder's method signatures: this class has kept its real
  # name in every jar examined while building this probe, so a plain `javap -p`
  # diff of it directly answers "did the pipeline-construction API shape
  # change" without needing to solve the obfuscation problem at all.
  mkdir -p "$d/classes"
  unzip -qo "$jar" "com/mojang/blaze3d/pipeline/RenderPipeline\$Builder.class" -d "$d/classes" 2>/dev/null || true
  if [[ -f "$d/classes/com/mojang/blaze3d/pipeline/RenderPipeline\$Builder.class" ]]; then
    "${JAVAP[@]}" -p "$d/classes/com/mojang/blaze3d/pipeline/RenderPipeline\$Builder.class" \
      > "$d/RenderPipeline_Builder.sig.txt" 2>&1
    grep -c '^  public com.mojang.blaze3d.pipeline.RenderPipeline\$Builder with' \
      "$d/RenderPipeline_Builder.sig.txt" > "$d/RenderPipeline_Builder.method_count.txt" || echo 0 > "$d/RenderPipeline_Builder.method_count.txt"
    echo "  RenderPipeline\$Builder public 'with*' method count: $(cat "$d/RenderPipeline_Builder.method_count.txt")"
  fi

  # Best-effort candidates for the obfuscated DefaultVertexFormat/RenderPipelines
  # equivalents, for a human to confirm with `javap -c`. Only attempted when
  # the real names are absent (i.e. an obfuscated jar).
  if [[ "$has_dvf" == no || "$has_rps" == no ]]; then
    ex="$d/allclasses"
    mkdir -p "$ex"
    unzip -qo "$jar" -d "$ex" >/dev/null
    if [[ "$has_rps" == no ]]; then
      cand=$(grep -rlaZ "core/terrain" --include="*.class" "$ex" 2>/dev/null | tr '\0' '\n' | grep -v '^com/mojang\|^net/minecraft/resources' | head -1 || true)
      echo "  RenderPipelines candidate (contains the literal 'core/terrain'): ${cand:-<none found>}"
    fi
    if [[ "$has_dvf" == no ]]; then
      best=""; best_n=0
      while IFS= read -r f; do
        n=$(grep -oa 'VertexFormat\$Builder' "$f" | wc -l)
        if (( n > best_n )); then best_n=$n; best="$f"; fi
      done < <(grep -rlaZ 'VertexFormat\$Builder' --include="*.class" "$ex" 2>/dev/null | tr '\0' '\n')
      echo "  DefaultVertexFormat candidate (most VertexFormat\$Builder refs, $best_n): ${best:-<none found>}"
    fi
    echo "  -> confirm with: $ex \$ javap -c -p <candidate>, then search for"
    echo "     'core/terrain' (RenderPipelines) or read off the LDC string"
    echo "     sequence before each putstatic (DefaultVertexFormat)."
  fi
done

# --- pairwise diffs between consecutive labels ------------------------------
echo
echo "== pairwise diffs (consecutive labels, in the order given) =="
for ((i = 0; i + 1 < ${#labels[@]}; i++)); do
  a="${labels[$i]}"; b="${labels[$((i + 1))]}"
  echo
  echo "--- $a -> $b ---"
  for f in terrain.vsh terrain.fsh; do
    da="$OUT_DIR/$a/$f"; db="$OUT_DIR/$b/$f"
    if [[ -f "$da" && -f "$db" ]]; then
      if cmp -s "$da" "$db"; then
        echo "  $f: byte-identical"
      else
        echo "  $f: differs (sha256 changed)"
        if ! cmp -s "$da.decls" "$db.decls" 2>/dev/null; then
          echo "    declaration-line diff (in/out/uniform/#moj_import):"
          diff -u "$da.decls" "$db.decls" 2>/dev/null | sed 's/^/      /' || true
        else
          echo "    declaration lines (in/out/uniform/#moj_import) unchanged -- body-only edit"
        fi
      fi
    fi
  done
  sa="$OUT_DIR/$a/RenderPipeline_Builder.sig.txt"; sb="$OUT_DIR/$b/RenderPipeline_Builder.sig.txt"
  ca="$OUT_DIR/$a/RenderPipeline_Builder.method_count.txt"; cb="$OUT_DIR/$b/RenderPipeline_Builder.method_count.txt"
  if [[ -f "$sa" && -f "$sb" ]]; then
    if cmp -s "$sa" "$sb"; then
      echo "  RenderPipeline\$Builder API shape: unchanged"
    else
      na=$(cat "$ca" 2>/dev/null || echo '?'); nb=$(cat "$cb" 2>/dev/null || echo '?')
      if [[ "$na" == "$nb" ]]; then
        echo "  RenderPipeline\$Builder API shape: text differs but public 'with*' method count is unchanged ($na)"
        echo "    -- likely cosmetic obfuscated-type-parameter churn only (see full diff below); confirm by eye"
      else
        echo "  RenderPipeline\$Builder API shape: CHANGED -- public 'with*' method count $na -> $nb"
      fi
      diff -u "$sa" "$sb" | sed 's/^/    /' || true
    fi
  fi
done
