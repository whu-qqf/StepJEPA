set -euo pipefail
S=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../.." && pwd -P)
D=${S%/*}
B=${D%/*}/equivariant_substep_delay_3000_3000
R=${D%/*}/e_plus_r1_300
P=/workspace/watch_your_step/.venv/bin/python
E=$D/evaluation
W=$S/deploy/stepjepa/weights
CK=$B/elev_support/stage2_final.pt
export D S E R B CK
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$S/stepjepa/vendor/rsl_rl_3_3_0:$S/stepjepa/scripts:$S/stepjepa:$S"
export PYTHONDONTWRITEBYTECODE=1 WYS_BEV_BF16=1 NVIDIA_TF32_OVERRIDE=0 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=$D/tmp XDG_CACHE_HOME=$D/tmp CUDA_CACHE_PATH=$D/tmp
select_device(){
    case "$1" in
       E0) export CUDA_VISIBLE_DEVICES=GPU-4a07b79d-f75c-968f-702d-3d33678668bb ;;
       EV2) export CUDA_VISIBLE_DEVICES=GPU-cd52fc40-d183-57e0-34ae-ae2589be3469 ;;
       *) return 1 ;;
    esac
    export TMPDIR="$D/tmp/$1" XDG_CACHE_HOME="$D/tmp/$1" CUDA_CACHE_PATH="$D/tmp/$1"
    cd "$TMPDIR"
}
cd "$D"
