#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$project_root/.venv_iit"
iit_cudnn_dir="$project_root/.venv_iit/lib/python3.12/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$iit_cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$iit_cudnn_dir/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
uv run --project "$project_root/external/IsaacLab_iit_author" --no-sync python \
  "$project_root/external/sensors2heightmap-isaaclab_source/train/collect_sensors2heightmap.py" \
  --task Locomotion-Go2-Rough-Vision --sensor realsense_d435 --robot go2 \
  --checkpoint "$project_root/external/sensors2heightmap-isaaclab_source/example_policy/go2/concurrent_se_vision/exported/policy.pt" \
  --sensor_errors sensor --num_envs 8 --num_steps 100 --steps_per_chunk 100 \
  --dataset_path "$project_root/artifacts/iit_depth_smoke" --seed 7 \
  --device cuda:2 --visualizer none "$@"
