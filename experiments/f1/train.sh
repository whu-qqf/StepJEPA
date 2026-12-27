#!/bin/bash
source "$(dirname "$0")/env.sh"
case "$1" in
 smoke*) extra=(--smoke);;
 F1) extra=();;
 *) exit 2;;
esac
out="$D/$1"
test ! -e "$out"
exec "$P" -u "$S/stepjepa/scripts/train_bev_sru_guidewalk.py" \
    --teacher "$S/stepjepa/weights/wys_teacher/model_30000.pt" \
    --reconstructor "$W/bev_sru_checkpoint.pt" --task FPM-G1-WYS-DR-v0 \
    --mode elev_support --num-envs 1024 --headless --device cuda:0 \
    --wys-observation-noise --student-symmetry-augmentation --straight-coverage \
    --lowspeed-straight-rewards --straight-hold-mode full_segment --equivariant-actor --equivariant-fpm \
    --joint-limit-rewards --substep-action-delay --action-delay-profile orin_v1 \
    --action-delay-jitter .10 --action-delay-max-ms 30 --action-delay-steps 0 \
    --joint-speed-penalty --joint-speed-penalty-weight -.03 --action-acc-l2-weight 0 \
    --stage2-flat-bc-weight .5 --stage2-sym-loss-weight 0 --stage1-iterations 0 \
    --stage2-iterations 500 --stage2-restart-after 0 --warm-start-stage2 "$CK" \
    --stage2-bc-weight 2 --stage2-learning-rate 5e-5 --stage2-action-std .15 --save-interval 100 --seed 411 \
    --deployment-actuator-emulation --field-profile "$D/inputs/profile.json" --field-position --field-rate \
    --no-field-envelope --field-effort --field-plant-pd --output "$out" "${extra[@]}"
