#!/usr/bin/env bash
# Verified read-only StepJEPA shadow launcher for this G1 Orin.
#
# Examples:
#   bash deploy/run_orin_shadow.sh --seconds 60
#   bash deploy/run_orin_shadow.sh --view --seconds 60
#   bash deploy/run_orin_shadow.sh --head head_measured.json --odom /odom --seconds 60
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${STEPJEPA_PYTHON:-/opt/conda/envs/robomimic/bin/python}"
ENV_SH="${STEPJEPA_ENV_SH:-/workspace/unitree-jetson-container/env.sh}"
ROS_SETUP="${STEPJEPA_ROS_SETUP:-/opt/ros/humble/setup.bash}"
REALSENSE_SETUP="${STEPJEPA_REALSENSE_SETUP:-/workspace/unitree-jetson-container/instinct_nv/realsense_ws/install/setup.bash}"
DEPTH_TOPIC="${STEPJEPA_DEPTH_TOPIC:-/camera/camera/depth/image_rect_raw}"
INFO_TOPIC="${STEPJEPA_INFO_TOPIC:-/camera/camera/depth/camera_info}"
LOWSTATE_TOPIC="${STEPJEPA_LOWSTATE_TOPIC:-/lowstate}"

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

# Stationary is the safe default. Passing --head selects moving shadow; the
# caller must also supply --odom or --velocity-model.
stationary_args=(--stationary)
source_args=(--lowstate "$LOWSTATE_TOPIC")
for arg in "$@"; do
  case "$arg" in
    --head|--head=*) stationary_args=() ;;
    --lowstate|--lowstate=*|--sdk2-interface|--sdk2-interface=*) source_args=() ;;
  esac
done

"$PYTHON" -m deploy.orin_shadow \
  "${stationary_args[@]}" --device cuda:0 \
  --depth "$DEPTH_TOPIC" --info "$INFO_TOPIC" "${source_args[@]}" \
  "$@"
