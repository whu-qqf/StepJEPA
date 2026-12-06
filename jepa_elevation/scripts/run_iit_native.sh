#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$project_root/.venv_iit"
# Kit otherwise loads the system cuDNN 9.8 before PyTorch's required 9.19.
iit_cudnn_dir="$project_root/.venv_iit/lib/python3.12/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$iit_cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$iit_cudnn_dir/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
uv run --project "$project_root/external/IsaacLab_iit_author" --no-sync python \
  "$project_root/external/sensors2heightmap-isaaclab_source/tested/closed_loop_eval.py" \
  --terrain_model_path "$project_root/artifacts/iit_native/l2_relief_w3_derived.pt" \
  --checkpoint "$project_root/external/sensors2heightmap-isaaclab_source/example_policy/go2/concurrent_se_vision/exported/policy.pt" \
  --heightmap predicted --num_envs 16 --num_steps 100 \
  --results "$project_root/artifacts/iit_native/closed_loop_smoke.csv" \
  --device cuda:2 --visualizer none "$@"
