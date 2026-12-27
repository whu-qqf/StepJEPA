set -euo pipefail
F=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
S=$(realpath "$F/../..")
D=${S%/*}
P=/workspace/watch_your_step/.venv/bin/python
CK="$S/stepjepa/weights/e_plus_r2_300/E0/stage2_final.pt"
W=$S/deploy/stepjepa/weights
export D S F CK W PYTHONDONTWRITEBYTECODE=1 WYS_BEV_BF16=1 NVIDIA_TF32_OVERRIDE=0 PYTHONHASHSEED=0
export PYTHONPATH="$S/stepjepa/vendor/rsl_rl_3_3_0:$S/stepjepa/scripts:$S/stepjepa:$S:$S/experiments/ev_r2"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${CUDA_VISIBLE_DEVICES:-}" in
  GPU-4a07b79d-f75c-968f-702d-3d33678668bb|GPU-cd52fc40-d183-57e0-34ae-ae2589be3469) ;;
  *) echo "Select available GPU 3 or 1 by UUID" >&2; exit 1;;
esac
export TMPDIR="$D/tmp/$CUDA_VISIBLE_DEVICES"
export XDG_CACHE_HOME=$TMPDIR CUDA_CACHE_PATH=$TMPDIR
mkdir -p "$TMPDIR" "$D/logs" "$D/evaluation"
cd "$TMPDIR"
echo "ab460d5a82f85aeefb7d1f243d3490f9e7ea95546c4cb3332c77b85fbf62f347  $CK" | sha256sum -c -
echo "b083e06c68ad2db6cb619562a5aa305ed7552bb9e1324df9c43de8835b5ef47d  $D/inputs/profile.json" | sha256sum -c -
