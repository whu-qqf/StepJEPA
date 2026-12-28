set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
mkdir -p "$2"
"$P" "$S/experiments/bf_b/export_bundle.py" --student "$1" --reconstructor "$W/bev_sru_checkpoint.pt" --output "$2/sim_bundle"
"$P" "$J/verify_export.py" --student "$1" --reconstructor "$W/bev_sru_checkpoint.pt" --bundle "$2/sim_bundle"
