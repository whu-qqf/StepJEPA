#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 9>"$D/logs/train.lock"
flock -n 9
test ! -e "$D/F1"
test ! -e "$D/logs/train.status"
test "$(git -C "$S" branch --show-current)" = experiment-f1-control-adaptation
test -z "$(git -C "$S" status --porcelain)"
git -C "$S" rev-parse HEAD > "$D/logs/commit.txt"
CUDA_VISIBLE_DEVICES='' "$P" "$J/check.py" smoke 5
grep -q '33 passed' "$D/logs/unit.log"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.free,utilization.gpu --format=csv
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 14000
mkdir -p "$D/baseline"
ln -s "$CK" "$D/baseline/stage2_0.pt"
setsid bash "$J/evaluate.sh" "$$" 9>&- > "$D/logs/evaluation.log" 2>&1 </dev/null &
echo "$!" > "$D/logs/evaluation.pid"
trap 'echo "$?" > "$D/logs/train.tmp"; mv "$D/logs/train.tmp" "$D/logs/train.status"' EXIT
bash "$J/train.sh" F1 > "$D/logs/F1.log" 2>&1 &
trainer=$!
echo "$trainer" > "$D/logs/train.pid"
echo "Trainer $trainer queue $(cat "$D/logs/evaluation.pid") $(date)"
wait "$trainer"
