set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/r2:$PWD:$PWD/stepjepa:$PWD/stepjepa/scripts:$PWD/stepjepa/tests:$PWD/experiments/f_control:$PWD/stepjepa/vendor/rsl_rl_3_3_0"
/workspace/watch_your_step/.venv/bin/python -m pytest -p no:cacheprovider -qs experiments/bf_b/test_probe.py experiments/r2/test_stair.py experiments/f_control/test_field.py experiments/f1/test_f1.py stepjepa/tests/test_{bev_full,student_symmetry,substep_delay,velocity}.py
/workspace/superlocomotion/external/roboparty_train/.venv/bin/python -m unittest -v test_velocity.VelocityTests.test_com_reference
