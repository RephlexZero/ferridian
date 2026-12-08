#!/usr/bin/env bash
# tools/bench.sh <out-dir> [configs] [runs] [shots] — frame-time benchmark of
# the dev save, built on tools/capture.sh.
#
#   configs: comma-separated, default "vanilla,geometry,full"
#            vanilla   an empty resource pack, no shadows, no layer
#            geometry  the ferrous geometry shaders, no layer
#            full      geometry plus the Vulkan layer's post chain (LAYER=1)
#   runs:    client launches per config (default 3), interleaved so drift
#            in the machine's state lands on every config alike
#   shots:   capture.sh shot list (default $BENCH_SHOTS below)
#
# Every shot settles as in a capture, then its frames are timed for
# FERRIDIAN_CAPTURE_BENCH seconds (default 6) with vsync and the frame cap
# off. Each run's log is <out>/<config>-<n>/client.log; the summary, one row
# per config and shot with the median over runs and the min-max spread, is
# printed and written to <out>/summary.tsv. Extra environment passes through
# (FERRIDIAN_SHADOW_RES, FERRIDIAN_GPU_TIMING=1, ...).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$(realpath -m "${1:?usage: tools/bench.sh <out-dir> [configs] [runs] [shots]}")"
configs="${2:-vanilla,geometry,full}"
runs="${3:-3}"
BENCH_SHOTS="noon:6000:-60:10@0.5,71,-399.5,forest:4000:-30:4@800.5,71,801.5,mobs:6000:-60:10:mobs@0.5,71,-399.5,night:18000:-60:10@0.5,71,-399.5"
shots="${4:-$BENCH_SHOTS}"
mkdir -p "$out"

# The vanilla baseline: a resource pack with nothing in it.
empty="$root/target/bench-empty-pack"
mkdir -p "$empty"
cp "$root/packs/ferrous/resourcepack/pack.mcmeta" "$empty/pack.mcmeta"

export FERRIDIAN_CAPTURE_UNCAPPED=1
export FERRIDIAN_CAPTURE_BENCH="${FERRIDIAN_CAPTURE_BENCH:-6}"

for run in $(seq 1 "$runs"); do
  for config in ${configs//,/ }; do
    dir="$out/$config-$run"
    echo "== $config, run $run -> $dir" >&2
    case "$config" in
      vanilla) env FERRIDIAN_RESOURCEPACK="$empty" FERRIDIAN_SHADOWS=0 FERRIDIAN_ENTITY_SHADOWS=0 LAYER=0 \
                 "$root/tools/capture.sh" "$dir" "$shots" >/dev/null ;;
      geometry) env LAYER=0 "$root/tools/capture.sh" "$dir" "$shots" >/dev/null ;;
      full) env LAYER=1 "$root/tools/capture.sh" "$dir" "$shots" >/dev/null ;;
      *) echo "unknown config $config" >&2; exit 2 ;;
    esac
  done
done

# [ferridian-bench] name: N frames, F fps mean, median M ms, p95 P ms, p99 Q ms, max X ms
python3 - "$out" "$configs" "$runs" <<'EOF'
import re, statistics, sys
from pathlib import Path
out, configs, runs = Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3])
line = re.compile(r"\[ferridian-bench\] (\S+): (\d+) frames, ([\d.]+) fps mean, median ([\d.]+) ms, "
                  r"p95 ([\d.]+) ms, p99 ([\d.]+) ms, max ([\d.]+) ms")
rows = {}
for config in configs:
    for run in range(1, runs + 1):
        log = out / f"{config}-{run}" / "client.log"
        if not log.exists():
            continue
        for m in line.finditer(log.read_text(errors="replace")):
            name = m.group(1)
            rows.setdefault((config, name), []).append(
                (float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6))))
header = "config\tshot\truns\tfps_median\tfps_min\tfps_max\tframe_ms_median\tp95_ms\tp99_ms"
lines = [header]
for (config, name), samples in rows.items():
    fps = [s[0] for s in samples]
    lines.append("\t".join([config, name, str(len(samples)),
        f"{statistics.median(fps):.1f}", f"{min(fps):.1f}", f"{max(fps):.1f}",
        f"{statistics.median(s[1] for s in samples):.2f}",
        f"{statistics.median(s[2] for s in samples):.2f}",
        f"{statistics.median(s[3] for s in samples):.2f}"]))
text = "\n".join(lines) + "\n"
(out / "summary.tsv").write_text(text)
print(text, end="")
EOF
