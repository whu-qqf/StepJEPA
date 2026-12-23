#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT/evaluation"
sha256sum --quiet -c "$ROOT/diagnostics/baseline.sha256"
"$P" "$LAB/compare.py"
sha256sum {D,F,F2,F3}_{multi,flat}/*.{csv,npz} F3_course_*.json F3_weights.sha256 sim_bundle/{manifest.json,actor.ts} D_vs_F_vs_F2_vs_F3_probe.csv report.md > results.sha256
sha256sum --quiet -c results.sha256
date -Is > complete.txt
