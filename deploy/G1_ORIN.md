# StepJEPA on G1-29 with the factory head depth camera

[中文部署手册](G1_ORIN_zh.md)

This guide covers the read-only diagnostic tool. The full repository separately contains an opt-in, unverified supported-rig prototype documented in `deploy/G1_RIG_zh.md`. The portable package excludes that prototype.

The read-only tool runs in shadow mode. It has no motor publisher, no command service, and no controller handoff. Only the workstation simulator applies actions to a simulated model. The robot can keep running its own controller. Keep it stationary during initial inspection. Policy actions computed in shadow mode do not cause the next physical state, so this cannot establish closed-loop stability on a robot.

## 0. No hardware required

From a checkout, run `python -m deploy.replay deploy/sample --device cpu`. The reference is an eight-second simulation with four 15 cm rises, generated using the command in section 5. A workstation with PyTorch, NumPy and SciPy can run this check without a simulator. Use `python -m deploy.monitor deploy/sample/rollout.npz --time 3.32 --video` with OpenCV for an offline view of the recorded outputs.

Run `bash deploy/package_orin.sh` from the checkout root, copy `outputs/stepjepa_orin.tar.gz` to the Orin, and extract with `tar -xzf stepjepa_orin.tar.gz` in a fresh directory. The archive also includes the reference sample. Sections 2–4 apply only when live sensor data is available. Section 5 needs the full checkout.

## 1. Offline Orin check

Run from the parent directory of `deploy/`. Use the JetPack-compatible CUDA PyTorch build already installed on the Orin, plus NumPy, SciPy and OpenCV. For live viewing, Python must also see the Orin's ROS 2 installation, `unitree_hg` (only for the default ROS LowState source), `sensor_msgs`, and `nav_msgs`. Do not copy an x86 virtual environment to the Orin.

The portable archive includes a MuJoCo recording with four 15 cm steps. After extracting it, run

```bash
cd stepjepa_orin
sha256sum -c SHA256SUMS
python3 -c 'import numpy, scipy, cv2, torch; print(torch.__version__,torch.cuda.is_available())'
python3 -m deploy.replay sample --device cuda:0
```

Replay needs neither a robot nor ROS. It reruns the observation and inference path starting from 36×64 optical depth and policy-order joint data on 400 recorded steps. Use `--device cpu` to distinguish CUDA compatibility issues. Inspect action differences, P50 and P95 after 36 warm-up steps. The 50 Hz cycle allows 20 ms **including** sensor processing and scheduling. Replay latency alone excludes those costs. A maximum action deviation over 0.005 policy units fails this diagnostic.

## 2. Inspect the actual topics

Use a shell with the robot's existing ROS 2 and Unitree DDS workspace sourced. The tool uses ROS 2 subscriptions over DDS. It does not take over the camera. If the depth driver is already running, keep using it.

```bash
ros2 topic list -t
ros2 topic hz /lowstate
ros2 topic hz /camera/camera/depth/image_rect_raw
ros2 topic echo /camera/camera/depth/camera_info --once
```

Override topic names with `--depth`, `--info`, `--lowstate`, and `--odom` as needed. Confirm the following before interpreting the maps.

| Input | Required convention |
|---|---|
| `/lowstate` | `unitree_hg/msg/LowState`, standard G1-29 PR joint order, pelvis IMU in body axes, WXYZ and rad/s. Verify the IMU mount and joint mode on your firmware. |
| Depth | Rectified native depth optical-Z. `16UC1` in mm or `32FC1` in metres. RGB-aligned depth requires a corresponding calibration and transform. |
| `CameraInfo` | Matching optical frame and image dimensions. The rectified projection matrix P provides fx, fy, cx and cy. The adapter resamples the native rays onto the training 64×36 grid before cropping to 32×18. |
| `/odom` | Moving observations only. `nav_msgs/msg/Odometry` with linear velocity of the pelvis origin expressed in its body axes. A camera-frame or world-frame velocity needs conversion upstream. `--pelvis-frame` only changes the checked name. |

### Optional native G1 state receiver

For an independently verified G1-29 in PR coordinates, the SDK2 C++ receiver subscribes to `rt/lowstate` in DDS domain 0. It provides joint and pelvis IMU data only. Keep the other ROS sources, including odometry for the default moving observations. Never use multiple robots on the same state channel. Set `SDK` to an absolute [Unitree SDK2 checkout](https://github.com/unitreerobotics/unitree_sdk2) compatible with your firmware and `IFACE` to the verified robot interface. Build on the Orin itself from the package root.

```bash
cmake -S deploy/sdk2 -B outputs/sdk2 -DSDK2_ROOT="${SDK:?set SDK}" -DCMAKE_BUILD_TYPE=Release -DSTEPJEPA_LOOPBACK=OFF
cmake --build outputs/sdk2 --target stepjepa_state -j2
python3 -m deploy.sdk2_state --interface "${IFACE:?set IFACE}" --seconds 15
python3 -m deploy.orin_shadow --stationary --sdk2-interface "$IFACE" --device cuda:0 --seconds 60
```

The first check reports the count, latest tick, machine code and local pipe delay. It requires NumPy and the native receiver. Shadow inference also needs the ROS camera topics. Do not combine `--lowstate` and `--sdk2-interface`. The receiver validates CRC, PR mode, tick order, machine consistency and finite states. A 10 s startup timeout, a 250 ms interruption or an invalid packet terminates the stream. Clock alignment uses receipt time and requires the ROS system clock. The usual 20 ms joint freshness check still applies. No controller handoff or motor publishing is implemented. Section 6.4 of the Chinese guide includes the separate workstation DDS loopback test.

## 3. Stationary inspection

```bash
python3 -m deploy.orin_shadow --stationary --device cuda:0 --view --port 8765
```

`--view` enables the local diagnostic dashboard and is optional. Without it, the read-only shadow runs without the display process. The default sensor bridge keeps camera and 1 kHz LowState callbacks out of the 50 Hz inference process; `--no-bridge` is for debugging only.

On the viewing computer, replace USER and ORIN_IP with your login and address.

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@ORIN_IP
```

Open `http://127.0.0.1:8765/` locally. The process listens on loopback. It renders at about 10 Hz and dims stale data. The numeric labels show the two predicted footholds. Forward is up and left is left. The white arrow marks the yaw-aligned torso origin. Both height maps are in metres relative to that origin. Grey projected cells have no observation. Colours saturate outside the displayed range. Check the shape of a flat floor and the height difference at a known step before interpreting footholds.

Stationary mode assumes zero base linear speed and zero requested velocity. It rejects obvious motion. It defaults to the training head extrinsic, which is only a starting estimate. It cannot measure the actual installation. A large apparent floor slope warrants checking the mounting pitch, optical convention, IMU alignment and timestamps.

## 4. Moving shadow observations

The default path uses external pelvis-origin odometry. An experimental read-only alternative estimates pelvis COM velocity in body axes from the pelvis IMU and joints. It has only been evaluated in simulation. Rebuild the SDK2 reader to obtain SJ2 records with accelerometer data. Verify PR joints, pelvis IMU alignment, rad/s and specific force in m/s². With the robot stationary, check `python3 -m deploy.sdk2_state --interface "$IFACE" --seconds 15 --rest-model deploy/velocity.pt` before using the camera. The stationary median velocity and speed P95 should be near zero. Check against an independent synchronized reference during motion. With measured extrinsics and the camera running, the shadow command is

```bash
python3 -m deploy.orin_shadow --sdk2-interface "$IFACE" --head head_measured.json \
  --velocity-model deploy/velocity.pt --velocity-csv velocity_check.csv --seconds 60
```

Do not combine this option with `--odom` or `--stationary`. No position estimate is produced. The full checkout's separate supported-rig prototype accepts the bundled GRU as an explicit alternative to default external odometry. See `deploy/G1_RIG_zh.md`. This shadow package remains read-only.

### Default external odometry path

Use a measured transform from **camera FLU to torso_link** with xyz in metres and quaternion WXYZ. The camera origin is the depth optical centre. The columns of the FLU basis in ROS optical coordinates are forward (0,0,1), left (-1,0,0), up (0,-1,0). Compose that change of basis once with the optical-to-torso transform. The runtime handles the per-pixel optical-to-FLU conversion.

The file format below illustrates the training pose only. Replace it with measured values in `head_measured.json`.

```json
{"xyz":[0.0487988662,0.01,0.4378029938],"wxyz":[0.9135367613,0.0043633093,0.4067366431,0.0]}
```

```bash
python3 -m deploy.orin_shadow --head head_measured.json --odom /odom --command 0.3 0 0
```

`--command` is a hypothetical input to the shadow policy. The program never sends it to the robot. The previous action comes from the shadow actor. A velocity estimator is external to this adapter.

Camera and odometry stamps must use the same ROS clock as the node. LowState has no ROS header, so local receipt time approximates the joint sample time. Each 50 Hz tick uses the latest depth and the nearest recorded pose at exposure, with the current pose for the foothold transform. Slower cameras can supply the same image on successive ticks. There is no added synthetic image delay. The program rejects depth older than 80 ms, joints older than 20 ms, exposure-pose mismatch above 12 ms, or odometry older than 60 ms. These are diagnostic cutoffs, not guarantees of training-time alignment. Interrupted streams reset history. Repeated resets or excessive depth age invalidate temporal interpretation.

### Optional read-only joystick input

Run `python3 -m deploy.joystick --demo` without ROS or hardware. On Orin, verify the ROS 2 topic type `unitree_go/msg/WirelessController`, then use `python3 -m deploy.joystick --topic /wirelesscontroller` for diagnostics. Other controllers can still act on this same remote. Reading its messages does not disable physical motion.

For moving shadow inference only, replace `--command 0.3 0 0` with `--joystick /wirelesscontroller`. The three inputs (ly, −lx, −rx) use an independent 0.10 deadband and continuous scaling to [0, 1] m/s, ±0.2 m/s, and ±1 rad/s. Reverse input sets only the forward component to zero. Buttons are ignored. Invalid data or receipt gaps over 200 ms pause shadow inference and clear active history. This is not a physical stop mechanism.

From the package root, first check that the optional message type is installed and published.

```bash
ros2 interface show unitree_go/msg/WirelessController
ros2 topic info /wirelesscontroller --verbose
python3 -m deploy.joystick --topic /wirelesscontroller
```

The reader prints axes only. Quit with Ctrl+C. After confirming the calibrated head transform, pelvis odometry and existing sensor topics from sections 2–4, start the shadow dashboard.

```bash
python3 -m deploy.orin_shadow --head head_measured.json --odom /odom \
  --joystick /wirelesscontroller --device cuda:0 --view --port 8765 --seconds 60
```

A positive ly of 0.55 maps to 0.50 m/s forward. Negative lx and rx request left translation and left yaw. The dashboard reports the three requested velocities and the largest absolute policy action. These values are model inputs and outputs. No actual speed is measured by this display. The `--stationary` and `--command` flags cannot be used with `--joystick`. A missing or timed-out stream pauses inference until fresh valid data arrives. Receipt checks cannot detect repeated stale values from an upstream publisher.

## 5. Generate a fresh MuJoCo recording on a workstation

From the repository root with PyTorch, NumPy, SciPy, OpenCV and MuJoCo (tested with 3.11.0), run

```bash
python -m deploy.fetch_g1
python -m deploy.sim2sim --output outputs/flat
python -m deploy.sim2sim --stairs 4 --rise .15 --tread .38 --seconds 8 --output outputs/stairs
python -m deploy.replay outputs/stairs --device cpu
MUJOCO_GL=egl python -m deploy.monitor outputs/stairs/rollout.npz --scene --time 3.32 --video
```

The fetch command obtains the pinned G1 model and license from Google DeepMind's MuJoCo Menagerie in the user cache. Use `--viewer` for the interactive simulator on a desktop. Omit `--scene` to render only the maps without OpenGL. The video is rendered from the recorded joint poses. The scene uses nominal training joint drives, optical depth rays, pelvis velocity from simulation, a fixed command, and one frame of camera delay. The simulator guard stops on severe tilt or low world height. The number of stair edges passed in x is a position diagnostic. Inspect final height and trajectory as well. These short deterministic trials do not measure hardware reliability.

To build a portable shadow-only archive from this recording, run `bash deploy/package_orin.sh outputs/stairs`. The default destination is `outputs/stepjepa_orin.tar.gz`.

### 5.1 Offline controller and synthetic remote

Run these commands on a workstation with the full checkout and the cached MuJoCo model.

```bash
python -m deploy.sim2sim --targets limited --align-seconds .4 --remote-demo --output outputs/control_v1/remote
python -m deploy.replay outputs/control_v1/remote --device cpu
MUJOCO_GL=egl python -m deploy.monitor outputs/control_v1/remote/rollout.npz --scene --video
```

After a simulated posture transition, scripted sticks request forward motion, neutral, a left turn while walking, forward motion and a final zero velocity command. The controller keeps balancing during the stop request. The last row of the video displays the command, simulated planar speed and number of clamped targets. The in-memory mailbox gets a 29-joint SDK-order packet every 20 ms and the simulator reads it every 5 ms. A watchdog lapse, invalid input or disabled control latches a fault and ends the simulation. These checks use simulated time. They cannot detect a stalled host while the simulation clock is paused. No commands leave the process.

The default `--targets reference` reproduces the original drive targets and counts violations of the XML joint ranges. The optional `--targets limited` clamps the drive targets to these ranges. Both retain the accepted raw action in the next observation, as in training. In one limited four-step 15 cm ascent, the maximum target correction was 2.926 rad at the left ankle. In a 10 cm ascent the final lateral deviation was 1.114 m. Inspect the drive assumptions before considering hardware integration. See section 3.2 of the Chinese guide for exact comparisons. The workstation controller is excluded from the read-only Orin package.

### 5.2 Simulated drive comparison

Run the same trial with three independent closed loops.

```bash
for mode in reference limited compensated; do
    python -m deploy.sim2sim --targets "$mode" --stairs 4 --rise .15 --output "outputs/drive_audit/stairs15/$mode"
done
```

The experimental `compensated` mode keeps each position target within its XML range. In MuJoCo only, it adds the proportional term lost during clipping as an affine actuator bias. Both the bias and the combined actuator effort are independently bounded by the joint's effort limit. The default mode is unchanged. The controller's accepted action history stays in policy units in all three experiments.

Each physics tick checks the selected PD model against MuJoCo's actuator contribution to joint torque. The arrays `tau_reference`, `tau_limited` and `tau_compensated` evaluate all three laws on the same state. Only `tau_applied` records the selected simulated drive. Arrays use [policy frame, physics tick, SDK joint]. Compare `xyz` across separate closed loops for trajectory differences.

At a 0.6 m/s command on 15 cm steps, the maximum trajectory deviation from the reference fell from 54.85 cm to below 0.001 cm. At 0.8 m/s, the capped bias left 9.31 cm of deviation. These are single simulation trials. The optional SDK2 CDR test in section 3.4 of the Chinese guide only serializes and deserializes test fields in memory. It leaves mode and CRC fields at zero. Neither test verifies real motor behavior.
