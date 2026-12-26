#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
case "$gpu" in
    GPU-4a07b79d-f75c-968f-702d-3d33678668bb|GPU-cd52fc40-d183-57e0-34ae-ae2589be3469) ;;
    *) exit 2 ;;
esac
cd "$DATA"
[[ ! -e bev_full ]]
echo $$ > logs/evaluation.pid
bash "$LAB/train.sh" "$gpu" --output "$DATA/bev_full" > logs/train.log 2>&1 &
trainer=$!
echo "$trainer" > logs/train.pid
wait "$trainer"
test -s bev_full/stage2_final.pt
exec bash "$LAB/evaluate.sh" "$gpu"
