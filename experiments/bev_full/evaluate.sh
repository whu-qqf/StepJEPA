#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
cd "$E"
exec 8>queue.lock
flock -n 8
trap 'echo "Evaluation failed on line $LINENO" >&2' ERR
export F_CKPT=$DATA/bev_full/stage2_final.pt SIM_BUNDLE=$E/sim_bundle
bash "$LAB/export.sh" "$DATA/bev_full" "$E" > "$E/export.log" 2>&1
for stage in 2 1; do
    for oc in 0 50; do
        name=stage${stage}_course_$oc
        if [[ ! -s $name.json ]]; then
            date "+%F %T $name"
            CUDA_VISIBLE_DEVICES=$gpu "$P" -u "$LAB/evaluate_8m_courses.py" --headless --device cuda:0 \
                --strategy "bev_full S$stage" --checkpoint "$DATA/bev_full/stage${stage}_final.pt" \
                --occlusion "$oc" --student --mode bev_full --wys-actor-encoding --num-envs 224 \
                --bev "$W/bev_sru_checkpoint.pt" --output "$E/$name.json" > "$name.log" 2>&1
            test -s "$name.json"
        fi
    done
done
for kind in flat multi; do
    export F_OUT=$E/Final_$kind MULTISPEED=0
    if [[ $kind == multi ]]; then export MULTISPEED=1; fi
    mkdir -p "$F_OUT"
    if [[ ! -s $F_OUT/isaac_summary.csv ]]; then
        CUDA_VISIBLE_DEVICES=$gpu "$P" -u "$SRC/experiments/f3/flat_isaac.py" --headless --device cuda:0 > "isaac_$kind.log" 2>&1
        test -s "$F_OUT/isaac_summary.csv"
    fi
    if [[ ! -s $F_OUT/mujoco_summary.csv ]]; then
        "$M" -u "$SRC/experiments/f3/flat_mj.py" > "mujoco_$kind.log" 2>&1
        test -s "$F_OUT/mujoco_summary.csv"
    fi
done
"$P" "$LAB/report.py"
date '+%F %T complete' | tee complete.txt
