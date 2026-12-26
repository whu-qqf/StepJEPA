#!/usr/bin/env bash
# No ROS / DDS, sensor reads, or motor processes.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python_bin="${STEPJEPA_PYTHON:-/opt/conda/envs/robomimic/bin/python}"
if [[ ! -x "$python_bin" && -z "${STEPJEPA_PYTHON:-}" ]]; then python_bin=python3; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mode="${1:-cpu}"
trt=OFF
extra=()
case "$mode" in
    cpu) ;;
    fp32)
        trt=ON
        tool="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
        if [[ ! -x "$tool" ]]; then tool=$(command -v trtexec); fi
        extra=(--trtexec "$tool")
        ;;
    sdk)
        : "${SDK2_ROOT:?Set SDK2_ROOT to local SDK2 source}"
        cmake -S deploy/sdk2 -B outputs/sdk2 -DSDK2_ROOT="$SDK2_ROOT" -DSTEPJEPA_MOTION=OFF -DCMAKE_BUILD_TYPE=Release
        cmake --build outputs/sdk2 --target stepjepa_state -j2
        cmake -S deploy/sdk2 -B outputs/rig -DSDK2_ROOT="$SDK2_ROOT" -DSTEPJEPA_MOTION=ON -DCMAKE_BUILD_TYPE=Release
        cmake --build outputs/rig --target stepjepa_state stepjepa_motion stepjepa_drive_test -j2
        "$python_bin" -m deploy.native_onnx.check --drive-test
        exit 0
        ;;
    *) echo "usage: bash offline.sh cpu|fp32|sdk" >&2; exit 2 ;;
esac
mkdir -p outputs
run=$(mktemp -d "$PWD/outputs/$mode.XXXXXXXX")
echo "E_RUN_DIR=$run"
if [[ $(uname -m) == aarch64 ]]; then
    archive=onnxruntime-linux-aarch64-1.21.0
    tar -xzf "$archive.tgz" --no-same-owner -C "$run"
    ORT_ROOT="$run/$archive"
fi
: "${ORT_ROOT:?Set ORT_ROOT to the host ORT C++ distribution}"
cmake -S deploy/native_onnx -B "$run/build" -DCMAKE_BUILD_TYPE=Release \
    -DORT_ROOT="$ORT_ROOT" -DSTEPJEPA_TRT="$trt"
cmake --build "$run/build" -j2
"$python_bin" -m deploy.native_onnx.verify bundle "$run/build/replay" "$run/result" \
    --backend "$mode" "${extra[@]}"
"$python_bin" -m deploy.native_onnx.check "$run"
if [[ "$mode" == fp32 ]]; then
    STEPJEPA_E_RUN="$run" "$python_bin" -m deploy.native_onnx.adapter
    printf 'export STEPJEPA_E_RUN=%q\n' "$run"
fi
