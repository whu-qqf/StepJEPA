#!/bin/bash
source "$(dirname "$0")/env.sh"
base="$D/probe_r1_sw1416"
trap 'echo $? > "$D/logs/probe.status"' EXIT
if [[ ! -s "$base/stage2_final.pt" ]]; then
    bash "$J/train.sh" probe_r1_sw1416 > "$D/logs/probe_r1_sw1416.log" 2>&1
fi
CUDA_VISIBLE_DEVICES='' "$P" "$J/check.py" 100
for suite in stairs sparse flat; do
    reps=8
    if [[ $suite == flat ]]; then reps=4; fi
    if [[ -s "$base/raw/$suite/meta.json" ]]; then continue; fi
    temp=$(mktemp -d "$TMPDIR/probe.XXXXXX")
    WYS_BEV_BF16=0 "$P" -u "$J/paired.py" --wall-probe --suite "$suite" --reps "$reps" --deployment-actuator-emulation --headless --device cuda:0 --out "$temp/batch" > "$D/logs/probe_$suite.log" 2>&1
    test -s "$temp/batch/meta.json"
    mkdir -p "$base/raw"
    mv -T "$temp/batch" "$base/raw/$suite"
done
CUDA_VISIBLE_DEVICES='' "$P" "$J/report.py" --wall-probe
test -s "$base/evaluation/report.md"
date > "$D/logs/probe.pass"
