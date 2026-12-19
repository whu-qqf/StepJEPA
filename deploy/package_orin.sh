#!/usr/bin/env bash
# Build a read-only shadow package with a MuJoCo replay, no training checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
sample="${1:-deploy/sample}"
archive="${2:-outputs/stepjepa_orin.tar.gz}"
mkdir -p "$(dirname "$archive")"
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
root="$temp/stepjepa_orin"
mkdir -p "$root"/{sample,deploy/stepjepa/weights}
cp "$sample"/{summary.json,rollout.npz} "$root/sample/"
cp deploy/{compare_velocity.py,velocity_audit.py,G1_VELOCITY_zh.md,calibration.py,errors.py,shared_sensors.py,vision.py,run_orin_shadow.sh,realsense_g1.yaml} "$root/deploy/"
cp deploy/{__init__.py,G1_ORIN.md,G1_ORIN_zh.md,g1.py,joystick.py,observations.py,monitor.py,orin_shadow.py,sdk2_state.py,velocity.py,velocity.pt,replay.py} "$root/deploy/"
mkdir -p "$root/deploy/sdk2"
cp deploy/sdk2/{CMakeLists.txt,state.cpp,state.hpp} "$root/deploy/sdk2/"
cp deploy/stepjepa/{__init__.py,runtime.py,fast_runtime.py} "$root/deploy/stepjepa/"
cp deploy/stepjepa/weights/{actor.ts,bev_sru.ts,bev_sru_cuda.ts,foothold_predictor.ts} "$root/deploy/stepjepa/weights/"
cp stepjepa/LICENSE "$root/"
(cd "$root" && find deploy sample LICENSE -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -czf "$archive" -C "$temp" stepjepa_orin
sha256sum "$archive"
