#!/bin/bash
set -euo pipefail
J=$(dirname "$(realpath "$0")")
S=$(realpath "$J/../..")
D=${S%/*}
[[ $1 != "$2" ]]
for gpu in "$1" "$2"; do (export CUDA_VISIBLE_DEVICES=$gpu; source "$J/env.sh"); done
cd "$S"
test "$(git branch --show-current)" = experiment-bev-full-b-clearance
test -z "$(git status --porcelain)"
test ! -e "$D/BF-B-BC2"
test ! -e "$D/BF-B-BC0"
git rev-parse HEAD > "$D/logs/commit.txt"
CUDA_VISIBLE_DEVICES='' /workspace/watch_your_step/.venv/bin/python "$J/check.py" 5
function start_arm() {
    local name=$1
    echo "$2" >"$D/logs/$name.gpu"
    CUDA_VISIBLE_DEVICES=$2 setsid bash -c '
        bash "$1/train.sh" "$2" & trainer=$!
        echo "$trainer" > "$3/logs/$2.pid"
        wait "$trainer"
        echo $? > "$3/logs/$2.status"
    ' _ "$J" "$name" "$D" </dev/null >"$D/logs/$name.log" 2>&1 &
}
start_arm BF-B-BC2 "$1"
start_arm BF-B-BC0 "$2"
for i in {1..20}; do
    if [[ -s "$D/logs/BF-B-BC2.pid" && -s "$D/logs/BF-B-BC0.pid" ]]; then break; fi
    sleep .2
done
CUDA_VISIBLE_DEVICES=$1 setsid bash "$J/evaluate.sh" "$2" </dev/null >"$D/logs/evaluation.log" 2>&1 &
echo $! >"$D/logs/evaluation.pid"
sleep 2
cat "$D/logs/"*.pid
