#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 8>"$D/logs/evaluation.lock"
flock -n 8
trap 'echo "Queue failed at $LINENO, $(date)" >&2' ERR
trap 'echo $? > "$D/logs/evaluation.status"' EXIT
export GIT_TERMINAL_PROMPT=0
run_logs=$(mktemp -d "$D/logs/queue.XXXXXX")
echo "Evaluation logs $run_logs, paired GPU $CUDA_VISIBLE_DEVICES, secondary $1"
for arm in BF-R2-BC2 BF-R2-BC0-Stair; do
    pid=$(cat "$D/logs/$arm.pid")
    while [[ ! -s "$D/logs/$arm.status" ]]; do
        if ! kill -0 "$pid" 2>/dev/null; then sleep 2; test -s "$D/logs/$arm.status"; break; fi
        sleep 15
    done
    test "$(cat "$D/logs/$arm.status")" = 0
done
CUDA_VISIBLE_DEVICES='' "$P" "$J/check.py" 20
CUDA_VISIBLE_DEVICES='' "$P" "$J/check.py" 600
git -C "$S" diff --exit-code "$(cat "$D/logs/commit.txt")" -- stepjepa experiments deploy
if [[ ! -s "$V/weights.sha256" ]]; then
    sha256sum "$CK" "$D"/BF-R2-BC{2,0-Stair}/stage2_{100,200,300,400,500,600,final}.pt "$W/bev_sru_checkpoint.pt" "$S/stepjepa/weights/wys_teacher/model_30000.pt" > "$V/weights.sha256"
fi
sha256sum -c "$V/weights.sha256"
for suite in stairs sparse flat; do
    reps=8
    if [[ $suite == flat ]]; then reps=4; fi
    if [[ -s "$D/raw/$suite/meta.json" ]]; then continue; fi
    echo "$(date) FP32 paired $suite"
    for attempt in 1 2; do
        temp=$(mktemp -d "$D/tmp/$suite.XXXXXX")
        if WYS_BEV_BF16=0 "$P" -u "$J/paired.py" --suite "$suite" --reps "$reps" --deployment-actuator-emulation             --headless --device cuda:0 --out "$temp/batch" > "$run_logs/${suite}_$attempt.log" 2>&1 && [[ -s "$temp/batch/meta.json" ]]; then
            mkdir -p "$D/raw"; mv -T "$temp/batch" "$D/raw/$suite"; break
        fi
    done
    test -s "$D/raw/$suite/meta.json"
done
CUDA_VISIBLE_DEVICES='' "$P" "$J/report.py"
function checkpoint_path() {
    if [[ $1 == BEV ]]; then echo "$CK"; else echo "$D/${1%_*}/stage2_${1##*_}.pt"; fi
}
function courses() {
    export CUDA_VISIBLE_DEVICES=$1
    source "$J/env.sh"
    oc=$2
    while read -r model; do
        file="$V/$model/course_$oc.json"
        mkdir -p "$V/$model"
        if [[ -s $file ]]; then continue; fi
        echo "$(date) $model 14 terrains occlusion $oc on $CUDA_VISIBLE_DEVICES"
        for attempt in 1 2; do
            if "$P" -u "$S/experiments/bf_b/full14.py" --headless --device cuda:0 --strategy "$model" --checkpoint "$(checkpoint_path "$model")"                 --occlusion "$oc" --student --mode bev_full --wys-actor-encoding --num-envs 896                 --bev "$W/bev_sru_checkpoint.pt" --output "$file.tmp" > "$run_logs/${model}_${oc}_$attempt.log" 2>&1 && [[ -s "$file.tmp" ]]; then
                mv "$file.tmp" "$file"; break
            fi
        done
        test -s "$file"
    done < "$V/models.txt"
}
courses "$1" 50 & worker50=$!
courses "$CUDA_VISIBLE_DEVICES" 0 & worker0=$!
while read -r model; do
    if [[ "$model" == BEV ]]; then continue; fi
    bash "$J/export.sh" "$(checkpoint_path "$model")" "$V/$model" > "$run_logs/export_$model.log" 2>&1
done < "$V/models.txt"
wait "$worker0"
wait "$worker50"
sha256sum -c "$V/weights.sha256"
CUDA_VISIBLE_DEVICES='' "$P" "$J/report.py" --final
bash "$J/publish.sh"
echo "Completed $V/report.md $(date)"
