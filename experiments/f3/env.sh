F2=/workspace/jepa_supplement/bev_sru_closed_loop/f2_sym_straight_probe_800
DATA=/workspace/superlocomotion/migrated_workspace/f3_equivariant_probe_800
ROOT=$DATA
SRC=$ROOT/source
LAB=$SRC/experiments/f3
F=/workspace/jepa_supplement/bev_sru_closed_loop/f_lowspeed_straight_probe_800
D=/workspace/jepa_supplement/bev_sru_closed_loop/wys_full_dr_sym_straight_3000_3000
P=/workspace/watch_your_step/.venv/bin/python
M=/workspace/superlocomotion/external/roboparty_train/.venv/bin/python
export TMPDIR=$ROOT/tmp WYS_BEV_BF16=1 NVIDIA_TF32_OVERRIDE=0 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$SRC/stepjepa/vendor/rsl_rl_3_3_0:$SRC/stepjepa/scripts:$SRC/stepjepa"
export F_OUT="$ROOT/diagnostics"
export CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME=$DATA/tmp CUDA_CACHE_PATH=$DATA/tmp
GPU=GPU-4a07b79d-f75c-968f-702d-3d33678668bb
