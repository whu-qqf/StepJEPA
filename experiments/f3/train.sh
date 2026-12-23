#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
cd "$DATA"
echo "a5acdf7d233aa39dc2fc4076d3dd5fb0f19e176ca17bd9bbd33910ddd06de229  $D/elev_support/stage2_final.pt" | sha256sum -c -
name=$1
shift
exec "$P" -u "$SRC/stepjepa/scripts/train_bev_sru_guidewalk.py" \
 --teacher /workspace/StepJEPA/stepjepa/weights/wys_teacher/model_30000.pt \
 --reconstructor /workspace/StepJEPA/deploy/stepjepa/weights/bev_sru_checkpoint.pt \
 --task FPM-G1-WYS-DR-v0 --mode elev_support --num-envs 1024 --headless --device cuda:0 \
 --wys-observation-noise --student-symmetry-augmentation --straight-coverage --lowspeed-straight-rewards \
 --equivariant-actor --straight-hold-mode full_segment --stage2-sym-loss-weight 0.0 --stage2-flat-bc-weight 0.5 \
 --warm-start-stage2 "$D/elev_support/stage2_final.pt" --stage1-iterations 0 \
 --stage2-iterations 800 --stage2-restart-after 800 --action-delay-steps 0 --output "$DATA/$name" "$@"
