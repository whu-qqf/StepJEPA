set -euo pipefail
export J=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
export CUDA_VISIBLE_DEVICES=GPU-cd52fc40-d183-57e0-34ae-ae2589be3469
source "$J/../f_control/env.sh"
export CK=${D%/*}/e_plus_r2_300/E0/stage2_final.pt
echo "ab460d5a82f85aeefb7d1f243d3490f9e7ea95546c4cb3332c77b85fbf62f347  $CK" | sha256sum -c -
export R=$S/experiments/ev_r2 V=$D/evaluation
M=/workspace/superlocomotion/external/roboparty_train/.venv/bin/python
run_mj() {
    CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PYTHONPATH:$S/experiments/f3:$F" "$M" -u "$J/mj_flat.py" "$@"
}
