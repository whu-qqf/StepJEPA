#!/usr/bin/env bash
# Run from an isolated git archive of deploy/wys_shadow, never in the site checkout.
set -eo pipefail
umask 077
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$here"
case "${1:-}" in
  offline) ;;
  shadow)
    [[ "${SITE_STATIC_CONFIRMED:-}" == yes ]] || { echo 'Site must confirm stationary conditions first.' >&2; exit 2; }
    [[ -s offline.json ]] || { echo 'Run offline in this directory first.' >&2; exit 2; }
    ;;
  *) echo 'Use run.sh offline or run.sh shadow.' >&2; exit 2 ;;
esac
[[ $# == 1 ]] || { echo 'No extra options accepted.' >&2; exit 2; }
if git ls-files --error-unmatch -- run.sh >/dev/null 2>&1; then
  echo 'Extract deploy/wys_shadow to a separate directory first.' >&2
  exit 2
fi
sha256sum -c SHA256SUMS
base=/workspace/unitree-jetson-container
site=${WYS_SITE_REPO:-"$base/StepJEPA-validation-cf13bfd"}
py=${WYS_PYTHON:-/opt/conda/envs/robomimic/bin/python}
env_file=${WYS_ENV_SH:-"$base/env.sh"}
rev=1f9270068884f29f5be77202c37b830c37697df0
export GIT_OPTIONAL_LOCKS=0
check_site() {
  [[ "$(git -C "$site" rev-parse HEAD)" == "$rev" ]] || { echo "Expected $rev" >&2; return 1; }
  git -C "$site" diff --quiet HEAD -- deploy || { echo 'Tracked deploy files have changes.' >&2; return 1; }
  if ps -C stepjepa_state,stepjepa_motion -o pid=,comm=; then
    echo 'Existing StepJEPA process. Leave it untouched.' >&2
    return 1
  fi
}
check_site
[[ -x "$py" ]] || { echo "Missing $py" >&2; exit 2; }
# Only these tracked files are needed. No rig, motor client or old weights.
runtime="$here/runtime-$1"
mkdir "$runtime"
git -C "$site" archive "$rev" deploy/{__init__,calibration,errors,g1,joystick,monitor,observations,orin_shadow,sdk2_state,shared_sensors,velocity,vision}.py deploy/stepjepa/{__init__,runtime,fast_runtime}.py deploy/run_orin_shadow.sh deploy/realsense_g1.yaml | tar -x -C "$runtime"
ln -s "$here/weights" "$runtime/deploy/stepjepa/weights"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
echo "WYS_RESULT_DIR=$here"
if [[ "$1" == offline ]]; then
  "$py" -B check.py offline 2>&1 | tee offline.log
  test -s offline.json
  check_site
  exit 0
fi

test -e /sys/class/net/enP8p1s0 || { echo 'Missing enP8p1s0' >&2; exit 2; }
receiver="$site/outputs/sdk2/stepjepa_state"
[[ -x "$receiver" && -f "$receiver" ]] || { echo 'Missing read-only SDK2 receiver.' >&2; exit 2; }
mkdir -p "$runtime/outputs/sdk2" "$here/roslog"
ln -s "$receiver" "$runtime/outputs/sdk2/stepjepa_state"
sha256sum "$receiver" > receiver.sha256
source "$env_file"
set -eo pipefail
cd "$here"
export ROS_LOG_DIR="$here/roslog" STEPJEPA_ENV_SH="$env_file"
export STEPJEPA_DEPTH_TOPIC=/camera/camera/depth/image_rect_raw
export STEPJEPA_INFO_TOPIC=/camera/camera/depth/camera_info
export STEPJEPA_PYTHON="$here/reader.sh" WYS_PYTHON="$py"
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
# The stock camera launcher owns only the camera it starts. Keep its log local.
sed 's|>/tmp/stepjepa_realsense.log|>"$ROOT/camera.log"|' "$runtime/deploy/run_orin_shadow.sh" > "$runtime/deploy/camera_shadow.sh"
grep -Fq '>"$ROOT/camera.log"' "$runtime/deploy/camera_shadow.sh"
bash -n "$runtime/deploy/camera_shadow.sh"
"$py" -B check.py preflight 2>&1 | tee preflight.log
check_site
rc=0
bash "$runtime/deploy/camera_shadow.sh" --sdk2-interface enP8p1s0 --seconds 60 2>&1 | tee shadow.log || rc=$?
"$py" -B check.py postflight 2>&1 | tee postflight.log
check_site
sha256sum -c receiver.sha256
git -C "$site" status --short
echo "WYS_RESULT_DIR=$here"
[[ "$rc" == 0 ]] || exit "$rc"
grep -F 'LIVE_ACTOR_OK' shadow.log
grep -F 'finished:' shadow.log
test -s frames.npz
cat summary.json
echo 'WYS_SHADOW_RECORDED'
