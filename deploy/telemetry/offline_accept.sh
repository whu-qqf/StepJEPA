#!/usr/bin/env bash
# CPU-only tests. No live simulator, sensor, motion executable or middleware.
set -euo pipefail
if (( $# < 4 || $# > 5 )); then
    echo "usage: bash offline_accept.sh D_STAGE SDK2_ROOT ENTRY_JSON NEW_OUTPUT [G1_XML]" >&2
    exit 2
fi
stage=$(realpath -e "$1")
sdk=$(realpath -e "$2")
entry=$(realpath -e "$3")
out=$(realpath -m "$4")
xml=()
if (( $# == 5 )); then xml=(--xml "$(realpath -e "$5")"); fi
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset STEPJEPA_D_TAP_V1
py=${PYTHON:-python3}
bundle="$stage/deploy/stepjepa/weights"
test -f "$stage/trial.json"
test -d "$bundle"
mkdir -m 700 "$out"
"$py" -m deploy.telemetry.replay plan --seconds 145 | tee "$out/plan.json"
"$py" -m unittest deploy.telemetry.test_store stepjepa.tests.test_shared_sensors
bash deploy/telemetry/build_offline.sh "$sdk" "$out/drive"
"$py" -um deploy.telemetry.fixture --dest "$out/run" --entry "$entry" \
    --bundle "$bundle" --profile "$stage/trial.json" --drive "$out/drive" > "$out/fixture.log"
"$py" -m deploy.telemetry.replay check "$out/run" | tee "$out/check.json"
"$py" -m deploy.telemetry.replay replay "$out/run" --bundle "$bundle" \
    --drive "$out/drive" "${xml[@]}" > "$out/replay.json"
"$py" -m deploy.telemetry.inspect_seq "$out/run" 7058 > "$out/7058.json"
"$py" -m deploy.telemetry.bench "$out/bench" --seconds 5 > "$out/bench.json"
echo D_TRACE_CPU_OFFLINE_OK
