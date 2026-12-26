set -euo pipefail
LAB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
SRC=$(dirname "$(dirname "$LAB")")
DATA=$(dirname "$SRC")
P=/workspace/watch_your_step/.venv/bin/python
M=/workspace/superlocomotion/external/roboparty_train/.venv/bin/python
W=$SRC/deploy/stepjepa/weights
E=$DATA/evaluation
export WYS_BEV_BF16=1 NVIDIA_TF32_OVERRIDE=0 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$DATA/tmp XDG_CACHE_HOME=$DATA/tmp CUDA_CACHE_PATH=$DATA/tmp
export PYTHONPATH="$SRC/stepjepa/vendor/rsl_rl_3_3_0:$SRC/stepjepa/scripts:$SRC/stepjepa:$SRC:$SRC/experiments/f3"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
