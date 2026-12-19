# StepJEPA deployment

G1-29 单策略离线验证与起步诊断见 `G1_SIM_VALIDATION_zh.md`。

[G1-29 现场部署速查 · GitHub 与断网两种路径](G1_FIELD_zh.md)

[中文部署手册](G1_ORIN_zh.md) · See [G1-29 Sim2Sim and Orin shadow inference](G1_ORIN.md) for the read-only live dashboard, sensor contract, and offline replay.

`stepjepa/` contains a simulator independent inference runtime and the `elev_support` Stage 2, iteration 3000 weights from the unified domain-randomized run. Stage 2 was split across a 1,000-update process and a restarted 2,000-update process. The bundle includes the actor, frozen recurrent elevation and support model, and paired WYS foothold predictor. A platform adapter supplies calibrated camera input, robot state, and motor commands.

The checked in TorchScript bundle is ready to load. To export it again from training artifacts, run from the repository root in an environment with PyTorch:

```bash
python deploy/stepjepa/export_bundle.py \
  --student /path/to/stage2_final.pt \
  --reconstructor /path/to/bev_sru_jepa.pt \
  --foothold-model /path/to/foot_model_29002.pt
```

The exporter imports the model definition from `stepjepa/fpm/bev_sru.py`. It writes CPU and CUDA BEV artifacts because TorchScript tracing records device-specific constants in the recurrent warp. Use the bundle manifest to check both hashes.

## Runtime input

Call `StepJEPARuntime.step` at 50 Hz. It keeps temporal history and selects eight samples spaced 100 ms apart. Call `reset()` at the start of each episode. Inputs are:

- `depth`, a filtered 18 by 32 optical-Z image normalized to `[0, 1]`, with zero for invalid or out of range pixels.
- `state`, the 99-value actor state in WYS joint order. It concatenates body linear velocity, body angular velocity, projected gravity, joint positions, joint velocities, previous action, and commanded velocity.
- `fpm_state`, the 70-value WYS foot predictor state in the layout used by `fpm.mdp.observations.system_state`. Pass the current state at each call. The runtime retains it and evaluates the foot predictor with the preceding 20 ms state, matching the training observation cache. The returned foothold points are then transformed using the current `body_to_map` transform.
- `intrinsic`, the 3 by 3 camera matrix for the cropped image. Apply the training crop offsets once with `cx -= 16` and `cy -= 18`.
- `camera_to_map_quaternion` and `camera_to_map_translation`, the transform from the camera FLU frame (forward, left, up) to the yaw aligned map frame. Convert ROS optical-frame measurements into FLU before constructing this transform. Quaternions use WXYZ order and translation uses metres.
- `body_to_map`, a 2 by 3 affine transform from homogeneous body frame foot XY coordinates into map XY coordinates.

Use `depth_delay_frames=1` only when `depth` is the current synchronized camera frame and the adapter must reproduce the one-frame delay used during training. If the adapter already supplies that delayed frame, use `depth_delay_frames=0` to avoid applying the delay twice. The returned action is in policy units. Convert it to joint targets using `default_joint_position + 0.25 * action` in WYS joint order. The result also contains reconstructed height, support probability, and predicted foot points.

```python
from deploy.stepjepa.runtime import StepJEPARuntime

runtime = StepJEPARuntime("deploy/stepjepa/weights", device="cuda:0")  # loads the CUDA-specific BEV TorchScript artifact
runtime.reset(depth_delay_frames=1)
result = runtime.step(
    depth=depth_18x32,
    state=state_99,
    fpm_state=state_70,
    intrinsic=camera_intrinsic_3x3,
    camera_to_map_quaternion=camera_to_map_wxyz,
    camera_to_map_translation=camera_to_map_xyz,
    body_to_map=body_to_map_2x3,
)
action = result["action"]
```

The runtime checks input shapes and finite values. It does not estimate camera calibration or robot odometry. Validate those transforms against the training camera and scanner frames before hardware use.

## Experimental velocity estimator for the G1-29

The read-only alternative in `G1_ORIN_zh.md` section 9 uses `velocity.pt` (116,323 parameters).
Each 20 ms input contains the pelvis gyro, projected unit gravity, accelerometer
specific force, 29 joint offsets from Q0 and 29 joint velocities in WYS order.
A 67→128→96 encoder feeds a causal 128-unit GRU and a 128→64→3 head.
No policy action is required, so the estimator can run while another controller
is active. This is a learned gait-dependent estimate. It cannot observe absolute
velocity during arbitrary constant-speed sliding.

Training uses the pelvis rigid body's COM velocity in pelvis axes. The MuJoCo
label is the free joint translation rate rotated into pelvis axes plus the
cross product of angular velocity with the pelvis COM offset. A regression test
checks this against the COM Jacobian. The full checkout's supported-rig prototype accepts
`--velocity-model deploy/velocity.pt` as an alternative to external odometry.
See `G1_RIG_zh.md` for the distinct velocity reference points and required
offline checks. Both paths still need real hardware validation.

To reproduce the pilot with the cached G1 model, run these commands from the
repository root with MuJoCo, PyTorch, NumPy, SciPy and ONNX Runtime available.
Use a fresh directory for every collection. Training defaults to CUDA and can
also run with `--device cpu`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=outputs/velocity_repro
python -m deploy.velocity_sim "$d/train" --seed 1000 --count 192 --workers 12
python -m deploy.velocity_sim "$d/val" --seed 2000 --count 30 --workers 10
python -m deploy.velocity_train "$d"
python -m deploy.velocity_sim "$d/paired" --weights "$d/velocity.pt" --seed 5000 --count 60 --workers 12
```

Training uses 67,200 teacher frames and synthetic stationary samples. The
validation score combines clean and perturbed MAE with a stationary penalty.
The bundled weights were selected at epoch 116 of 120. The closed-loop test
uses 10 new seeds per condition for flat walking, turning, two stair height
ranges, stop/restart, and a stand/walk/stand policy handoff. Each rollout
lasts at most 7 seconds. The reference drives apply simulated position targets
directly. This experiment does not test the rig sender, physical drive limits,
network jitter or deployment timing.

| Velocity input | Fall guard / 60 | At top by 7 s / 20 | Closed-loop MAE x, y, z (m/s) |
|---|---:|---:|---|
| MuJoCo COM | 0 | 20 | — |
| Estimated | 0 | 19 | 0.0192, 0.0107, 0.0123 |
| Estimated with sensor perturbations | 0 | 19 | 0.0293, 0.0153, 0.0188 |
| Fixed zero | 60 | 0 | — |

The perturbation test adds white noise, bias and a 20 ms IMU lag to the
estimator input only. The guard triggers below 0.42 m world pelvis height or
above 60 degrees of tilt. The stair criterion checks final pelvis position
past the fourth edge and more than 0.55 m above the upper platform, with no
guard trip. It does not check both foot contacts. Two diagnostic extensions
reproduced the first 350 steps exactly. Seed 5008 (estimated) and 5026
(perturbed) first crossed the threshold at 7.38 and 7.14 seconds respectively.
Those extensions do not change the table. The full repository records the
protocol here. Generated trajectories and optimization logs remain local.
