#!/usr/bin/env bash
# Launch the StepJEPA supported-rig controller and start the depth camera if needed.
#
# The native controller can energize motors. Keep the robot suspended with an
# independent E-stop and pass --confirm-supported-and-exclusive explicitly.
#
# Example:
#   bash deploy/run_orin_rig.sh supported-rig --interface enP8p1s0 \
#     --unit-id YOUR_UNIT_ID --profile profile.measured.json \
#     --head head_measured.json --odom /dog_odom --pelvis-frame robot_center \
#     --confirm-supported-and-exclusive
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${STEPJEPA_PYTHON:-/opt/conda/envs/robomimic/bin/python}"
ENV_SH="${STEPJEPA_ENV_SH:-/workspace/unitree-jetson-container/env.sh}"
ROS_SETUP="${STEPJEPA_ROS_SETUP:-/opt/ros/humble/setup.bash}"
REALSENSE_SETUP="${STEPJEPA_REALSENSE_SETUP:-/workspace/unitree-jetson-container/instinct_nv/realsense_ws/install/setup.bash}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python interpreter: $PYTHON" >&2
  exit 1
fi
if [[ ! -f "$ENV_SH" ]]; then
  echo "Missing ROS/Unitree environment script: $ENV_SH" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$ENV_SH"
cd "$ROOT"
sha256sum --quiet -c SHA256SUMS
"$PYTHON" -m deploy.native_onnx.adapter

started_camera=0
camera_pid=""
cleanup() {
  if [[ "$started_camera" -eq 1 && -n "$camera_pid" ]] && kill -0 "$camera_pid" 2>/dev/null; then
    kill -INT "$camera_pid" 2>/dev/null || true
    wait "$camera_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if ! pgrep -f '[r]ealsense2_camera_node' >/dev/null 2>&1; then
  if [[ ! -f "$ROS_SETUP" || ! -f "$REALSENSE_SETUP" ]]; then
    echo "RealSense driver is not running and its setup scripts are missing." >&2
    exit 1
  fi
  echo "Starting RealSense depth driver (480x270@60 Hz)..."
  (
    unset CYCLONEDDS_URI
    source "$ROS_SETUP"
    source "$REALSENSE_SETUP"
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
    exec ros2 launch realsense2_camera rs_launch.py \
      enable_depth:=true enable_color:=false \
      depth_module.depth_profile:=480x270x60 \
      config_file:="$ROOT/deploy/realsense_g1.yaml"
  ) >/tmp/stepjepa_realsense.log 2>&1 &
  camera_pid=$!
  started_camera=1
  sleep 1.5
fi

"$PYTHON" -m deploy.rig "$@"
