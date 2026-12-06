#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$project_root/.venv_iit"
iit_cudnn_dir="$project_root/.venv_iit/lib/python3.12/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$iit_cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$iit_cudnn_dir/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
uv run --project "$project_root/external/IsaacLab_iit_author" --no-sync python \
  "$project_root/external/sensors2heightmap-isaaclab_source/train/terrain_reconstruction_mlp.py" \
  --dataset_path "$project_root/artifacts/iit_depth_smoke" \
  --model_path "$project_root/artifacts/iit_native/depth_pipeline_smoke.pt" \
  --no-step_on_message --epochs 1 --batch_size 2 --segment_length 8 \
  --samples_per_epoch 8 --max_val_samples 4 --num_workers 0 --device cuda:2 "$@"
