#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$P" "$LAB/verify.py" smoke | tee "$ROOT/logs/smoke_verified.log"
"$P" "$SRC/deploy/stepjepa/export_bundle.py" --student "$ROOT/smoke/stage2_final.pt" \
    --reconstructor "$SRC/deploy/stepjepa/weights/bev_sru_checkpoint.pt" \
    --foothold-model "$SRC/deploy/stepjepa/weights/foothold_predictor.ts" \
    --output "$ROOT/diagnostics/smoke_bundle" > "$ROOT/logs/smoke_export.log" 2>&1
nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.free --format=csv | tee "$ROOT/logs/gpu_before.txt"
setsid bash "$LAB/train.sh" probe_800 > "$ROOT/logs/probe_800.log" 2>&1 </dev/null &
echo $! | tee "$ROOT/logs/probe.pid"
setsid bash "$LAB/evaluate.sh" > "$ROOT/logs/evaluation.log" 2>&1 </dev/null &
echo $! | tee "$ROOT/logs/evaluation.pid"
