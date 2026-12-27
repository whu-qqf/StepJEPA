#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 9>logs/run.lock
flock -n 9
test ! -e E0
test ! -e EV2
grep -q '^smoke PASS' logs/check_smoke.log
git -C "$S" rev-parse HEAD > logs/commit.txt
echo $$ > logs/queue.pid
date
bash "$D/bin/train.sh" E0 train > logs/train_E0.log 2>&1 & a=$!
bash "$D/bin/train.sh" EV2 train > logs/train_EV2.log 2>&1 & b=$!
echo "$a" > logs/train_E0.pid
echo "$b" > logs/train_EV2.pid
echo "E0=$a EV2=$b"
ok=1
wait "$a" || ok=0
wait "$b" || ok=0
test "$ok" -eq 1 || { echo "Check training errors"; exit 1; }
"$P" bin/check.py train > logs/check_train.log
date
exec bash "$D/bin/evaluate.sh"
