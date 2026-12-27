#!/bin/bash
source "$(dirname "$0")/env.sh"
exec "$P" -u "$F/evaluate.py" --suite "$1" --reps "$2" --deployment-actuator-emulation \
     --headless --device cuda:0 --out "$D/raw/${3:-$1}"
