#!/bin/bash
# Publish only explicitly listed R2 outputs, never a deployment or a working directory.
source "$(dirname "$0")/env.sh"
cd "$S"
branch=experiment-ev-r2
test "$(git branch --show-current)" = "$branch"
git diff --cached --quiet
rel=stepjepa/weights/e_plus_r2_300
target="$S/$rel"
files=()
include() {
    local src=$1 dest=$2
    test -s "$src"
    mkdir -p "$(dirname "$target/$dest")"
    if [[ -e "$target/$dest" ]]; then
        cmp "$src" "$target/$dest"
    else
        cp "$src" "$target/$dest"
    fi
    files+=("$dest")
}
for m in E0 EV2; do
    include "$D/$m/config.json" "$m/config.json"
    include "$D/$m/stage2_final.pt" "$m/stage2_final.pt"
    for file in actor.onnx foothold_predictor.onnx bev_sru.onnx checks.json; do
        include "$E/$m/onnx_cpu/$file" "$m/onnx_cpu/$file"
    done
    for file in actor.ts foothold_predictor.ts bev_sru.ts manifest.json student_stage2_300.pt bev_sru_checkpoint.pt; do
        include "$E/$m/sim_bundle/$file" "$m/sim_bundle/$file"
    done
    cmp "$D/$m/stage2_final.pt" "$E/$m/sim_bundle/student_stage2_300.pt"
done
include "$D/logs/commit.txt" train.commit
if [[ "$1" == report ]]; then
    include "$E/report.md" report.md
    include "$E/E_vs_EV_vs_E0_vs_EV2.csv" E_vs_EV_vs_E0_vs_EV2.csv
    for m in E EV E0 EV2; do
        for file in "$E/$m"/{special,flat,full}_*ms.json; do
            include "$file" "$m/$(basename "$file")"
        done
    done
fi
cd "$target"
sha256sum "${files[@]}" > SHA256SUMS
sha256sum -c SHA256SUMS
git add -f -- SHA256SUMS "${files[@]}"
git diff --cached --check
if ! git diff --cached --quiet; then
    git commit -m "Publish verified E0 and EV2 $1 for matched simulation tests" -- SHA256SUMS "${files[@]}"
fi
for try in 1 2 3; do
    if git push origin "HEAD:refs/heads/$branch" &&
       [[ "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" == "$(git rev-parse HEAD)" ]]; then
        git rev-parse HEAD > "$D/logs/published_$1.commit"
        exit 0
    fi
    sleep 10
done
exit 1
