set -euo pipefail
J=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
S=$(realpath "$J/../..")
D=${S%/*}
P=/workspace/watch_your_step/.venv/bin/python
CK="${D%/*}/bev_full_no_fpm_3000_3000/bev_full/stage2_final.pt"
W=$S/deploy/stepjepa/weights
F=$S/experiments/f_control
V=$D/evaluation
export D S J F CK W V P PYTHONDONTWRITEBYTECODE=1 WYS_BEV_BF16=1 NVIDIA_TF32_OVERRIDE=0 PYTHONHASHSEED=0
export PYTHONPATH="$J:$S/stepjepa/vendor/rsl_rl_3_3_0:$S/stepjepa/scripts:$S/stepjepa:$S:$F:$S/experiments/ev_r2:$S/experiments/f3"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^GPU-[a-f0-9-]{36}$ ]]
[[ "$CUDA_VISIBLE_DEVICES" != GPU-9601a4b8-9c13-cea8-f208-f5898c43c76b ]]
[[ $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index --format=csv,noheader) =~ ^[0-4]$ ]]
export TMPDIR="$D/tmp/$CUDA_VISIBLE_DEVICES"
export XDG_CACHE_HOME=$TMPDIR CUDA_CACHE_PATH=$TMPDIR
mkdir -p "$TMPDIR" "$D/logs" "$V"
cd "$TMPDIR"
sha256sum -c - <<EOF
1c4e49c63f0cb4dff0d952dd22d780e884e021c8466ca8f1cdd9e94800e406af  $CK
b083e06c68ad2db6cb619562a5aa305ed7552bb9e1324df9c43de8835b5ef47d  $D/inputs/profile.json
7bf75094e9a35b7f2e18ef8956ca9ceb0ce5b9dfe775cc8e5371e7ea1d4427e3  $W/bev_sru_checkpoint.pt
5ea154e5282c6b7ac8493fd1cc67817a06a77d62f2dd60bfa21c9ca233326f41  $S/stepjepa/weights/wys_teacher/model_30000.pt
EOF
