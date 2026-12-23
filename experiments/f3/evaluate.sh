#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
E=$ROOT/evaluation
cd "$E"
export F_CKPT="$ROOT/probe_800/stage2_final.pt" SIM_BUNDLE="$E/sim_bundle"
pid=$(cat "$ROOT/logs/probe.pid")
until test -s "$F_CKPT" && grep -q 'saved stage2_final.pt' "$ROOT/logs/probe_800.log"; do
    kill -0 "$pid" || { echo "probe exited before checkpoint"; exit 1; }
    sleep 20
done
"$P" "$LAB/verify.py" probe_800
sha256sum --quiet -c "$ROOT/diagnostics/baseline.sha256"
sha256sum -c "$F/evaluation/F_weights.sha256" "$D/evaluation/weights.sha256" "$F2/evaluation/F2_weights.sha256"
sha256sum "$F_CKPT" > F3_weights.sha256
"$P" "$SRC/deploy/stepjepa/export_bundle.py" --student "$F_CKPT" --reconstructor "$SRC/deploy/stepjepa/weights/bev_sru_checkpoint.pt" --foothold-model "$SRC/deploy/stepjepa/weights/foothold_predictor.ts" --output "$SIM_BUNDLE" > export.log 2>&1
"$P" "$LAB/measure.py" "$D/elev_support/stage2_final.pt" "$F/probe_800/stage2_final.pt" "$F2/probe_800/stage2_final.pt" "$F_CKPT" | tee symmetry.log
mkdir -p F3_flat F3_multi
(
    F_OUT="$E/F3_multi" MULTISPEED=1 "$M" -u "$LAB/flat_mj.py" > multi_mujoco.log 2>&1
    F_OUT="$E/F3_flat" MULTISPEED=0 "$M" -u "$LAB/flat_mj.py" > flat_mujoco.log 2>&1
) &
mj=$!
nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=$GPU
F_OUT="$E/F3_multi" MULTISPEED=1 "$P" -u "$LAB/flat_isaac.py" --headless --device cuda:0 > multi_isaac.log 2>&1
F_OUT="$E/F3_flat" MULTISPEED=0 "$P" -u "$LAB/flat_isaac.py" --headless --device cuda:0 > flat_isaac.log 2>&1
test -s F3_flat/isaac_summary.csv
test -s F3_multi/isaac_summary.csv
bash "$LAB/course.sh" &
courses=$!
wait "$mj"
until test -s baselines.done; do
    kill -0 "$(cat "$ROOT/logs/baselines.pid")" || { echo "MuJoCo baselines incomplete"; exit 1; }
    sleep 15
done
CUDA_VISIBLE_DEVICES='' "$P" "$LAB/compare.py" --flat
wait "$courses"
bash "$LAB/finish.sh"
