#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
cd "$S"
branch=experiment-f1-control-adaptation
test "$(git branch --show-current)" = "$branch"
test "$(git rev-parse HEAD)" = "$(cat "$D/logs/commit.txt")"
test -z "$(git status --porcelain)"
dest=stepjepa/weights/f1_control_adaptation_500
results=experiments/f1/results
test ! -e "$dest" && test ! -e "$results" || exit 1
mkdir -p "$dest" "$results"
cp "$V"/{report.md,by_delay.csv,comparison.csv,scores.csv,episodes.csv,phases.csv,joints.csv,summary.csv,mujoco.csv,best.txt} "$results/"
cp "$D/F1"/{config.json,layout_warm_start.json,field.jsonl,training.jsonl,delay_diagnostics.jsonl,joint_speed_diagnostics.jsonl} "$dest/"
cp "$V/best.txt" "$dest/"
best=$(cat "$V/best.txt")
for model in "$best" F1_500; do
    dir="$dest/$model"
    if [[ -d "$dir" ]]; then continue; fi
    mkdir -p "$dir"
    cp -r "$V/$model/"{sim_bundle,onnx_cpu} "$dir/"
    cp "$D/F1/stage2_${model#F1_}.pt" "$dir/stage2.pt"
    cmp "$dir/stage2.pt" "$dir/sim_bundle/student_stage2_${model#F1_}.pt"
done
for model in E0 "$best"; do cp "$V/$model/full.json" "$results/${model}_full.json"; done
cp "$D/F1/stage2_final.pt" "$dest/F1_500/"
if [[ -s "$D/logs/train_source.txt" ]]; then cp "$D/logs/train_source.txt" "$dest/training_commit.txt"; else cp "$D/logs/commit.txt" "$dest/training_commit.txt"; fi
(cd "$dest"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS; sha256sum -c SHA256SUMS)
(cd "$results"; sha256sum *.csv *.json *.md *.txt > SHA256SUMS; sha256sum -c SHA256SUMS)
git add -f -- "$dest" "$results"
git diff --cached --check
git commit -m "Publish F1 selected and terminal checkpoints, verified CPU exports and paired evaluations"
for retry in 1 2 3; do
    if git push -u origin "HEAD:refs/heads/$branch" && test "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" = "$(git rev-parse HEAD)"; then
        git rev-parse HEAD > "$D/logs/published.txt"
        exit 0
    fi
    sleep 15
done
exit 1
