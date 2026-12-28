#!/bin/bash
source "$(dirname "$0")/env.sh"
trap 'echo $? > "$D/logs/smoke.status"' EXIT
for run in smoke2 smoke0; do
    bash "$J/train.sh" "$run" > "$D/logs/$run.log" 2>&1
done
CUDA_VISIBLE_DEVICES='' "$P" "$J/check.py" 5 | tee "$D/logs/check5.log"
