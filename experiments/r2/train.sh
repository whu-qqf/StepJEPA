#!/bin/bash
source "$(dirname "$0")/env.sh"
iterations=600
extra=(--extreme-wall)
case "$1" in
 probe_r1_sw1416)
   wall=-.025
   iterations=100
   extra+=(--feet-stumble-weight -1 --terrain-swing-clearance-weight .35 --speed-wall-weight "${wall}");;
 smoke2|smoke0|BF-R2-BC2|BF-R2-BC0-Stair)
   wall=-.025
   if [[ -s $D/logs/r2_wall.txt ]]; then wall=$(cat "$D/logs/r2_wall.txt"); fi
   up=2
   if [[ $1 == smoke0 || $1 == BF-R2-BC0-Stair ]]; then up=0; fi
   if [[ $1 == smoke* ]]; then extra+=(--smoke); fi
   extra+=(--stage2-up-stairs-bc-weight "$up" --r2-stairs --up-stairs-terrain pyramid_stairs_inv --riser-impulse-weight -8
           --toe-blocked-weight -3 --edge-clearance-weight 2 --toe-landing-weight 8
           --speed-wall-weight "${wall}");;
 *) exit 2;;
esac
out="$D/$1"
test ! -e "$out"
exec "$P" -u "$S/stepjepa/scripts/train_bev_sru_guidewalk.py" \
    --teacher "$S/stepjepa/weights/wys_teacher/model_30000.pt" \
    --reconstructor "$W/bev_sru_checkpoint.pt" --task FPM-G1-WYS-DR-v0 \
    --mode bev_full --num-envs 1024 --headless --device cuda:0 \
    --wys-observation-noise --student-symmetry-augmentation --straight-coverage \
    --lowspeed-straight-rewards --straight-hold-mode full_segment --equivariant-actor \
    --joint-limit-rewards --substep-action-delay --action-delay-profile orin_v1 \
    --action-delay-jitter .10 --action-delay-max-ms 30 --action-delay-steps 0 \
    --stage2-flat-bc-weight .5 --stage2-sym-loss-weight 0 --stage1-iterations 0 \
    --stage2-iterations "$iterations" --stage2-restart-after 0 --warm-start-stage2 "$CK" \
    --stage2-bc-weight 2 --stage2-learning-rate 5e-5 --stage2-action-std .15 --save-interval 100 --seed 411 \
    --deployment-actuator-emulation --field-profile "$D/inputs/profile.json" --field-position --no-field-rate \
    --no-field-envelope --field-effort --field-plant-pd --output "$out" "${extra[@]}"
