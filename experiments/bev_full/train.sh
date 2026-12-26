#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$1
shift
cd "$DATA"
exec "$P" -u "$SRC/stepjepa/scripts/train_bev_sru_guidewalk.py" \
    --teacher "$SRC/stepjepa/weights/wys_teacher/model_30000.pt" --reconstructor "$W/bev_sru_checkpoint.pt" \
    --task FPM-G1-WYS-DR-v0 --mode bev_full --num-envs 1024 --headless --device cuda:0 \
    --wys-observation-noise --student-symmetry-augmentation --straight-coverage \
    --lowspeed-straight-rewards --straight-hold-mode full_segment --equivariant-actor \
    --joint-limit-rewards --stage2-flat-bc-weight 0.5 --stage2-sym-loss-weight 0.0 \
    --action-delay-steps 0 --stage1-iterations 3000 --stage2-iterations 3000 \
    --stage2-restart-after 1000 --seed 411 "$@"
