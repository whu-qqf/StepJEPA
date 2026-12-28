#!/bin/bash
set -euo pipefail
cd "$S"
branch=experiment-bev-full-b-clearance
test "$(git branch --show-current)" = "$branch"
test "$(git rev-parse HEAD)" = "$(cat "$D/logs/commit.txt")"
test -z "$(git status --porcelain)"
dest=stepjepa/weights/bev_full_b_clearance_600
results=experiments/bf_b/results
test ! -e "$dest"
test ! -e "$results"
mkdir -p "$dest" "$results"
cp "$V"/{*.csv,report.md,models.txt,best.txt,weights.sha256} "$results/"
cp "$D/logs"/{commit.txt,train_source.txt,rewards_5.csv,rewards_20.csv,rewards_600.csv,check5.log} "$results/"
for arm in BF-B-BC2 BF-B-BC0; do
    mkdir -p "$dest/$arm"
    cp "$D/$arm"/{config.json,layout_warm_start.json,field.jsonl,training.jsonl,delay_diagnostics.jsonl,joint_speed_diagnostics.jsonl,stage2_final.pt} "$dest/$arm/"
done
while read -r model; do
    for oc in 0 50; do cp "$V/$model/course_$oc.json" "$results/${model}_$oc.json"; done
    if [[ $model == BEV ]]; then continue; fi
    dir="$dest/$model"
    mkdir -p "$dir"
    cp -r "$V/$model/"{sim_bundle,onnx_cpu} "$dir/"
    cp "$D/${model%_*}/stage2_${model##*_}.pt" "$dir/stage2.pt"
done <"$V/models.txt"
for dir in "$dest" "$results"; do
    (cd "$dir"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS; sha256sum -c SHA256SUMS)
done
git add -f -- "$dest" "$results"
git diff --cached --check
git commit -m "Publish paired BEV Full B-chain results and verified no-FPM CPU bundles" -- "$dest" "$results"
for retry in 1 2 3; do
    if git push -u origin "HEAD:refs/heads/$branch" && test "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" = "$(git rev-parse HEAD)"; then
        git rev-parse HEAD > "$D/logs/published.txt"
        exit 0
    fi
    sleep 15
done
exit 1
