#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$DATA/evaluation"
export PYTHONPATH="$PYTHONPATH:$SRC"
for model in D F F2; do
    export SIM_BUNDLE="${!model}/evaluation/sim_bundle"
    checkpoint="${!model}/probe_800/stage2_final.pt"
    if [[ $model == D ]]; then checkpoint="$D/elev_support/stage2_final.pt"; fi
    cmp "$checkpoint" "$SIM_BUNDLE"/student_stage2_*.pt
    for kind in multi flat; do
        export F_OUT="$PWD/${model}_$kind"
        mkdir -p "$F_OUT"
        if [[ $kind == multi ]]; then export MULTISPEED=1; else export MULTISPEED=0; fi
        "$M" -u "$LAB/flat_mj.py" > "$F_OUT/replay.log" 2>&1
    done
done
date -Is > baselines.done
