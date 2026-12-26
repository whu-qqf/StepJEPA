#!/bin/bash
source "$(dirname "$0")/env.sh"
student=$1/stage2_final.pt
bundle=$2/sim_bundle
bev=$W/bev_sru_checkpoint.pt
"$P" "$SRC/deploy/stepjepa/export_bundle.py" --student "$student" --reconstructor "$bev" --output "$bundle"
"$P" "$LAB/verify_export.py" --bundle "$bundle" --student "$student" --reconstructor "$bev"
