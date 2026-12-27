#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 8>"$D/logs/evaluation.lock"
flock -n 8
trap 'echo "Evaluation failed on line $LINENO at $(date)" >&2' ERR
run_logs=$(mktemp -d "$D/logs/queue.XXXXXX")
echo "Evaluation logs: $run_logs on $CUDA_VISIBLE_DEVICES"
while [[ ! -e "$D/logs/train.status" ]]; do
    if ! kill -0 "${1:?missing trainer PID}" 2>/dev/null; then sleep 2; test -s "$D/logs/train.status"; break; fi
    sleep 10
done
test "$(cat "$D/logs/train.status")" = 0
CUDA_VISIBLE_DEVICES='' "$P" "$J/check.py" F1 500
git -C "$S" diff --exit-code "$(cat "$D/logs/commit.txt")" -- stepjepa experiments deploy
if [[ ! -e "$V/weights.sha256" ]]; then
    sha256sum "$CK" "$D/F1"/stage2_{100,200,300,400,500,final}.pt "$W/bev_sru_checkpoint.pt" "$W/foothold_predictor.ts" > "$V/weights.sha256"
fi
sha256sum -c "$V/weights.sha256"
run_flat_cpu() {
    export CUDA_VISIBLE_DEVICES=''
    for model in E0 F1_{100,200,300,400,500}; do
        bundle="$V/$model/sim_bundle"
        weight="$D/F1/stage2_${model#F1_}.pt"
        if [[ $model = E0 ]]; then weight=$CK; fi
        mkdir -p "$V/$model"
        if [[ ! -s "$bundle/manifest.json" ]]; then
            "$P" "$S/deploy/stepjepa/export_bundle.py" --student "$weight" --reconstructor "$W/bev_sru_checkpoint.pt" \
                --foothold-model "$W/foothold_predictor.ts" --output "$bundle" > "$run_logs/export_$model.log" 2>&1
        fi
        cmp "$weight" "$bundle"/student_stage2_*.pt
    done
    if "$P" "$J/mj_protocol.py" "$V"; then
        echo "Reusing $V/mujoco.csv without running MuJoCo"
        return 0
    else
        status=$?
        if [[ $status != 2 ]]; then return "$status"; fi
    fi
    if [[ -e "$V/mujoco.csv" ]]; then
        cp -p "$V/mujoco.csv" "$run_logs/incomplete_mujoco.csv"
    fi
    run_mj > "$run_logs/mujoco.log" 2>&1
    "$P" "$J/mj_protocol.py" "$V"
}
run_flat_cpu & worker=$!
echo "CPU export + MuJoCo $worker"
for suite in stairs sparse flat; do
    reps=8
    if [[ $suite = flat ]]; then reps=4; fi
    if [[ -s "$D/raw/$suite/meta.json" ]]; then continue; fi
    echo "$(date) Isaac $suite"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.free,utilization.gpu --format=csv
    for attempt in 1 2; do
        temp=$(mktemp -d "$D/tmp/$suite.XXXXXX")
        # Avoid BEV autocast rounding across differently sized inference batches.
        WYS_BEV_BF16=0 "$P" -u "$F/evaluate.py" --suite "$suite" --reps "$reps" --deployment-actuator-emulation --f1 \
          --headless --device cuda:0 --out "$temp/batch" > "$run_logs/isaac_${suite}_$attempt.log" 2>&1 || echo "See $temp"
        if [[ -s "$temp/batch/meta.json" ]]; then mkdir -p "$D/raw"; mv -T "$temp/batch" "$D/raw/$suite"; break; fi
    done
    test -s "$D/raw/$suite/meta.json"
done
CUDA_VISIBLE_DEVICES='' "$P" "$F/summarize.py"
wait "$worker"
export PYTHONPATH="$PYTHONPATH:$F"
CUDA_VISIBLE_DEVICES='' "$P" "$J/report.py"
best=$(cat "$V/best.txt")
for model in "$best" F1_500; do
    if [[ ! -s "$V/$model/onnx_cpu/checks.json" ]]; then
        CUDA_VISIBLE_DEVICES='' "$P" -u "$R/verify_onnx.py" "$V/$model" \
            "${D%/*}/equivariant_substep_delay_3000_3000/evaluation/onnx_cpu" \
            "$D/F1/stage2_${model#F1_}.pt" > "$run_logs/onnx_$model.log" 2>&1
    fi
done
for model in "$best" E0; do
    weight="$D/F1/stage2_${model#F1_}.pt"
    if [[ $model = E0 ]]; then weight=$CK; fi
    file="$V/$model/full.json"
    for attempt in 1 2; do
        if [[ -s "$file" ]]; then break; fi
        echo "$(date) 14 courses $model"
        "$P" -u "$R/evaluate_8m_courses.py" --headless --device cuda:0 --strategy "$model" \
            --checkpoint "$weight" --occlusion 0 --delay-ms 0 --suite full --student --mode elev_support \
            --wys-actor-encoding --num-envs 896 --bev "$W/bev_sru_checkpoint.pt" --output "$file" \
            > "$run_logs/full_${model}_$attempt.log" 2>&1 || echo "See full course logs"
    done
    test -s "$file"
done
sha256sum -c "$V/weights.sha256"
CUDA_VISIBLE_DEVICES='' "$P" "$J/report.py" --final
bash "$J/publish.sh"
echo "Completed $V/report.md $(date)"
