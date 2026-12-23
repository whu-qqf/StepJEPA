#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT/evaluation"
FIXED=$(dirname "$F")/fixed_course_8m
ln -s "$FIXED/fixed_course_terrain.py" fixed_course_terrain.py
sed "s@/workspace/StepJEPA/@$SRC/@g" "$FIXED/evaluate_8m_courses.py" > evaluate_8m_courses.py
for oc in 0 50; do
    nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.free --format=csv
    export CUDA_VISIBLE_DEVICES=$GPU
    "$P" -u evaluate_8m_courses.py --headless --device cuda:0 --strategy 'F3 equivariant probe S2' --checkpoint "$ROOT/probe_800/stage2_final.pt" --occlusion "$oc" --student --mode elev_support --wys-actor-encoding --num-envs 224 --bev "$SRC/deploy/stepjepa/weights/bev_sru_checkpoint.pt" --output "$ROOT/evaluation/F3_course_$oc.json" > "F3_course_$oc.log" 2>&1
    test -s "F3_course_$oc.json"
done
