#!/usr/bin/env bash
# Optional one-shot diagnostic. Receiving files or reading a message never starts a capture.
set -eo pipefail
if [[ "$#" != 0 || "${ORIN_CAPTURE_011:-}" != once ]]; then
    echo 'Read 011-server.md first. No capture without site confirmation.' >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
(cd "$here" && sha256sum -c SHA256SUMS)
BASE=${WYS_BASE:-/workspace/unitree-jetson-container}
cd "$BASE" || exit 1
source "$BASE/env.sh" || exit 1
set -eo pipefail
cd "$BASE/StepJEPA-validation-cf13bfd"
PY=${WYS_PYTHON:-/opt/conda/envs/robomimic/bin/python}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" GIT_OPTIONAL_LOCKS=0
HEAD_SHA=$(git rev-parse HEAD)
echo "HEAD=$HEAD_SHA"
test "$HEAD_SHA" = 1f9270068884f29f5be77202c37b830c37697df0 || { echo "Unexpected HEAD. Stop here."; exit 1; }
git status --short
sha256sum -c - <<'ORIN_HASHES'
4d94902d6ea5367f2ef2d18c5c21370a1d393a7d8be4c8b06861d0a753f7e308  deploy/shared_sensors.py
5c658a1c126cace035786bb75222f61912c1b8bae4f4a41e7f390891d6118deb  deploy/sdk2_state.py
15f96608abedc7d49cb467136bfd6b8ad318da2880b36ef9cf2c936a0741ec75  deploy/g1.py
5c0c6fd34fda6085645cdcb7b2807c51f37e0f567117621e01173042067a6dec  deploy/observations.py
ORIN_HASHES
test -x outputs/sdk2/stepjepa_state || { echo "Missing read-only SDK2 receiver"; exit 1; }
echo '8bd490218e70e7a7aebec91dc9e181d8348f4659a1f34e0d5cbbcad802d79939  outputs/sdk2/stepjepa_state' | sha256sum -c -
if ps -C stepjepa_state,stepjepa_motion -o pid=,comm=; then echo "Existing StepJEPA process. Stop here."; exit 1; fi
"$PY" -B -c 'import rclpy, nav_msgs.msg, numpy, scipy, torch; print("Imports OK")'
umask 077
OUT=$(mktemp -d "$HOME/stepjepa-dynamic011.XXXXXXXX")
echo "OUT=$OUT"
export ROS_LOG_DIR="$OUT/roslog"
cp "$here"/{dynamic.py,compare.py,kinematic_velocity.py,test_graph.py,capture.sh,SHA256SUMS} "$OUT/"
(cd "$OUT" && sha256sum -c SHA256SUMS)
status=0
"$PY" -B -u "$OUT/dynamic.py" 2>&1 | tee "$OUT/run.log" || status=$?
echo "CAPTURE_EXIT=$status"
echo "OUT=$OUT"
git status --short
if ps -C stepjepa_state,stepjepa_motion -o pid=,comm=; then echo "Inspect process ownership, do not kill unrelated processes"; status=1; fi
(cd "$OUT" && sha256sum dynamic.py run.log *.npy *.npz *.json 2>/dev/null) || true
if [[ $status == 0 ]]; then
    grep -qx DYNAMIC_READONLY_CHECKS_COMPLETE "$OUT/run.log" || exit 1
    "$PY" -B -u "$OUT/compare.py" 2>&1 | tee "$OUT/offline.log" || status=$?
fi
echo "SCRIPT_EXIT=$status"
exit "$status"
