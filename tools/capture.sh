#!/usr/bin/env bash
# tools/capture.sh <out-dir> [shots] — launch the dev client, take scripted
# screenshots of the dev save with the ferrous geometry shaders, and quit.
#
#   shots: comma-separated name:time:yaw:pitch[:flag...][@[dim:]x,z|@[dim:]x,y,z]
#          (default: $DEFAULT_SHOTS below — views of the committed dev save,
#          "New World": a river with a village across it, and a birch wood)
#   flags: rain; hand (torch in hand, HUD on); held=<item> (that in hand instead,
#          e.g. held=soul_torch); flash (hold a lightning
#          flash on); wet (hold the air wet after rain: a rainbow); thunder (a
#          thunderstorm); third (third-person camera,
#          the player's body in view); ground (stand on the surface below);
#          mobs (a row of frozen shadow casters and a chest seven blocks ahead);
#          blocks (a row of material test blocks under a stained-glass canopy);
#          eye=lava / eye=powder_snow (that block at the camera's eye);
#          fight (an @end: shot keeps the dragon fight: by default the
#          dragon is killed first, since the game hides the End sky and
#          pulls the fog in to 96 blocks while its boss bar is up);
#          lights (a grey wall ten blocks ahead with a row of different light
#          sources in front of it, for coloured block light);
#          cave (a tunnel 180 blocks long carved ahead, torches down its
#          floor: shoot it from deep underground, @x,y,z, for cave fog);
#          pbrwall (a wall of the blocks tools/labpbr-testpack.py covers, five
#          blocks ahead); pan=dyaw/dpitch (turn that many degrees a frame
#          for the 30 frames before the grab, landing on the shot's angles:
#          against a still shot of the same angles, a measure of temporal
#          reprojection); move=dx/dz[/still] (slide that many blocks a frame
#          over the same frames, arriving at the spot `still` frames before
#          the grab: walking, and stopping); burst=N (also grab the N-1
#          frames before the last, as name-1 .. name-(N-1), to see flicker)
#          bob=phase (view bobbing frozen at that walk phase, as if
#          walking: 0.5 is a step's top, 1.0 its foot down)
#          shader menus: set=OPTION=value, profile=Name, pack=Name,
#          shaders=off|on (each through the screens' own widgets), and
#          packs / options / options=Page (leave that screen open for the shot;
#          underscores stand for spaces: options=Sky_and_Clouds)
#
# The clouds, the rain and the geometry stage's clock stand still during the
# shots (a shot waits for rain to finish easing in or out), an
# @x,z shot lands on the same spot, and every shot ends with the same 64-frame
# run-up (the temporal-AA jitter restarts at its first frame), so two runs
# nearly match (FERRIDIAN_CAPTURE_LIVE=1 lets time run).
#
# Extra environment is passed through (FERRIDIAN_CAPTURE_AT=x,y,z,
# FERRIDIAN_SHADOW_RES, FERRIDIAN_PACK + VK_* for the Vulkan layer, ...).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$(realpath -m "${1:?usage: tools/capture.sh <out-dir> [shots]}")"
mkdir -p "$out"
rm -f "$out"/*.png
# Shader menu state (pack choice, options) a run's shots set: each run starts clean.
rm -rf "$out/ferridian-state"
export FERRIDIAN_CAPTURE="$out"
DEFAULT_SHOTS="noon:6000:-60:10@0,-400,morning:1500:-60:6,sunset:12300:-60:6,night:18000:-60:10,overcast:6000:-60:10:rain,forest:4000:-30:4@800,800"
export FERRIDIAN_CAPTURE_SHOTS="${2:-$DEFAULT_SHOTS}"
export FERRIDIAN_RESOURCEPACK="${FERRIDIAN_RESOURCEPACK:-$root/packs/ferrous/resourcepack}"
python3 "$root/tools/check-shaders.py" "$FERRIDIAN_RESOURCEPACK"
# LAYER=1: also run the Vulkan layer's post chain (built here, as tools/dev.sh
# does).
source "$root/tools/lib/layer-env.sh"
if [[ "${LAYER:-0}" == "1" ]]; then
  ferridian_build_layer
  ferridian_build_pack "$root/packs/ferrous" >/dev/null
  ferridian_layer_env "$root/packs/ferrous"
fi
# INSTALLED=1: no dev pack. The game sees only the packs installed in
# shim/fabric/run/ferridian/packs/ and picks one through its menus (pack=
# shots), as a player's game does; with LAYER=1 the layer starts idle.
if [[ "${INSTALLED:-0}" == "1" ]]; then
  unset FERRIDIAN_RESOURCEPACK FERRIDIAN_PACK
fi
export -f ferridian_gradle
export ferridian_root
# One game client at a time across every checkout and worktree: parallel
# clients fight over the GPU and skew each other's frame times. The wait
# for the lock does not count against CAPTURE_TIMEOUT.
lock="${FERRIDIAN_CLIENT_LOCK:-/tmp/ferridian-client.lock}"
# Shots change the world (time, weather, the mobs and blocks test beds), and
# the game saves it on quit: snapshot the saves under the lock and put them
# back afterwards, so captures never edit the dev save.
# FERRIDIAN_CAPTURE_KEEP_WORLD=1 keeps the shots' edits.
export CAPTURE_TIMEOUT="${CAPTURE_TIMEOUT:-300}" FERRIDIAN_CAPTURE_KEEP_WORLD="${FERRIDIAN_CAPTURE_KEEP_WORLD:-0}"
flock "$lock" bash -c '
  saves="$ferridian_root/shim/fabric/run/saves"
  snapshot="$saves.capture-snapshot"
  if [[ "$FERRIDIAN_CAPTURE_KEEP_WORLD" != "1" && -d "$saves" ]]; then
    rm -rf "$snapshot"
    cp -a --reflink=auto "$saves" "$snapshot"
    trap '"'"'rm -rf "$saves" && mv "$snapshot" "$saves"'"'"' EXIT
  fi
  timeout "$CAPTURE_TIMEOUT" bash -c "ferridian_gradle :fabric:runClient --console=plain -q"
' > "$out/client.log" 2>&1 || {
  echo "client exited with $?; tail of $out/client.log:" >&2
  grep -E "ERROR|Exception|\[ferridian" "$out/client.log" | tail -20 >&2
  exit 1
}
grep -E "\[ferridian\]" "$out/client.log" || true
ls "$out"/*.png
if command -v magick >/dev/null; then
  magick montage "$out"/*.png -tile 2x -geometry 960x506+4+4 "$out/montage.jpg" && echo "$out/montage.jpg"
fi
