#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
model="$1"; shift
case "$model" in E0) w=-.03; gpu=E0; knee=9.; mode=mean; acc=0.;; EV2) w=-.09; gpu=EV2; knee=8.5; mode=mean_max; acc=-.12;;*) exit 2;;esac
select_device "$gpu"
case "$1" in
  smoke) out="$D/smoke/$model"; run=(--stage2-iterations 5 --stage2-restart-after 2 --save-interval 1 --smoke) ;;
  train) out="$D/$model"; run=(--stage2-iterations 300 --stage2-restart-after 0 --save-interval 50) ;;
  *) exit 2 ;;
esac
test ! -e "$out"; mkdir -p "$D/logs"
exec "$P" -u "$S/stepjepa/scripts/train_bev_sru_guidewalk.py" \
    --teacher "$S/stepjepa/weights/wys_teacher/model_30000.pt" \
    --reconstructor "$W/bev_sru_checkpoint.pt" --task FPM-G1-WYS-DR-v0 \
    --mode elev_support --num-envs 1024 --headless --device cuda:0 \
    --wys-observation-noise --student-symmetry-augmentation --straight-coverage \
    --lowspeed-straight-rewards --straight-hold-mode full_segment --equivariant-actor --equivariant-fpm \
    --joint-limit-rewards --substep-action-delay --action-delay-profile orin_v1 \
    --action-delay-jitter .10 --action-delay-max-ms 30 --action-delay-steps 0 \
    --joint-speed-penalty --joint-speed-penalty-weight "$w" \
    --joint-speed-soft-limit-knee "$knee" --joint-speed-soft-limit-ankle 8.5 \
    --joint-speed-penalty-mode "$mode" --action-acc-l2-weight "$acc" \
    --stage2-flat-bc-weight .5 --stage2-sym-loss-weight 0 \
    --stage1-iterations 0 "${run[@]}" --warm-start-stage2 "$CK" --output "$out"
