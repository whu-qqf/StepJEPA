#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 8>logs/eval.lock
flock -n 8
trap 'echo "Evaluation failed at line $LINENO on $(date)" >&2' ERR
grep -q '^train PASS' logs/check_train.log
echo "$$" >logs/evaluation.pid
git -C "$S" merge-base --is-ancestor "$(cat logs/commit.txt)" HEAD
git -C "$S" diff --exit-code "$(cat logs/commit.txt)" -- stepjepa/fpm stepjepa/scripts deploy
declare -A weights=([E]="$CK" [EV]="$R/EV/stage2_final.pt" [E0]="$D/E0/stage2_final.pt" [EV2]="$D/EV2/stage2_final.pt")
printf '%s  %s\n' cb5bc072f9b7c4d55ad679fc51669245ba4dc7f1f67d27d6647d99b74edb5d77 "$CK" \
    1aeb3157ff4a23c1e02e8b850156d6d726df15985b284a7d146987cc743c38f5 "$R/EV/stage2_final.pt" | sha256sum -c -
mkdir -p "$E"/{E,EV,E0,EV2}
if [[ ! -s "$E/weights.sha256" ]]; then
    sha256sum "${weights[@]}" "$W/bev_sru_checkpoint.pt" "$W/foothold_predictor.ts" > "$E/weights.sha256"
fi
sha256sum -c "$E/weights.sha256"
run_exports() {
    local model bundle
    for model in E0 EV2; do
        bundle="$E/$model/sim_bundle"
        if [[ ! -s "$bundle/manifest.json" ]]; then
            "$P" "$S/deploy/stepjepa/export_bundle.py" --student "${weights[$model]}" \
                --reconstructor "$W/bev_sru_checkpoint.pt" --foothold-model "$W/foothold_predictor.ts" \
                --output "$bundle" >"logs/export_$model.log" 2>&1
        fi
        if [[ ! -s "$E/$model/onnx_cpu/checks.json" ]]; then
            "$P" -u bin/verify_onnx.py "$E/$model" "$B/evaluation/onnx_cpu" "${weights[$model]}" \
                >"logs/onnx_$model.log" 2>&1
        fi
    done
    bash "$D/bin/publish.sh" weights
}
run_suite() {
    local suite=$1 ms=$2 count=$3 model file attempt
    for model in E0 EV2 E EV; do
        file="$E/$model/${suite}_${ms}ms.json"
        for attempt in 1 2; do
            if [[ -s "$file" ]]; then break; fi
            echo "$(date) $CUDA_VISIBLE_DEVICES $model $suite delay $ms ms attempt $attempt"
            "$P" -u "$D/bin/evaluate_8m_courses.py" --headless --device cuda:0 --strategy "$model" \
                --checkpoint "${weights[$model]}" --occlusion 0 --delay-ms "$ms" --suite "$suite" \
                --student --mode elev_support --wys-actor-encoding --num-envs "$count" \
                --bev "$W/bev_sru_checkpoint.pt" --output "$file" \
                >"$D/logs/isaac_${model}_${suite}_${ms}ms_${attempt}.log" 2>&1 || echo "Check Isaac log for $file"
        done
        if [[ ! -s "$file" ]]; then echo "Missing $file"; failed=1; fi
    done
}
lane() {
    local failed=0
    select_device "$1"
    run_suite flat "$2" 256
    run_suite special "$2" 1024
    run_suite special "$3" 1024
    run_suite full "$2" 896
    return "$failed"
}
run_exports & cpu=$!
lane E0 0 5 & zero=$!
lane EV2 15 10 & delayed=$!
echo "$(date) Export=$cpu Isaac_0_5=$zero Isaac_15_10=$delayed"
status=0
for pid in "$cpu" "$zero" "$delayed"; do
    wait "$pid" || { echo "Check worker $pid"; status=1; }
done
sha256sum -c "$E/weights.sha256"
"$P" bin/report.py
bash "$D/bin/publish.sh" report
echo "$(date) Completed $E/report.md"
exit "$status"
