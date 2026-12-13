# StepJEPA deployment

`stepjepa/` contains a simulator independent inference runtime and the evaluated `elev_support` Stage 2, iteration 1500 weights. The bundle includes the actor, frozen recurrent elevation and support model, and paired WYS foothold predictor. A platform adapter supplies calibrated camera input, robot state, and motor commands.

The checked in TorchScript bundle is ready to load. To export it again from training artifacts, run from the repository root in an environment with PyTorch:

```bash
python deploy/stepjepa/export_bundle.py \
  --student /path/to/stage2_1500.pt \
  --reconstructor /path/to/bev_sru_jepa.pt \
  --foothold-model /path/to/foot_model_29002.pt
```

The exporter imports the model definition from `watch_your_step/fpm/bev_sru.py`. The manifest in `deploy/stepjepa/weights/` records the exported artifact hashes.

## Runtime input

Call `StepJEPARuntime.step` at 50 Hz. It keeps temporal history and selects eight samples spaced 100 ms apart. Call `reset()` at the start of each episode. Inputs are:

- `depth`, a filtered 18 by 32 optical-Z image normalized to `[0, 1]`, with zero for invalid or out of range pixels.
- `state`, the 99-value actor state in WYS joint order. It concatenates body linear velocity, body angular velocity, projected gravity, joint positions, joint velocities, previous action, and commanded velocity.
- `fpm_state`, the 70-value WYS foot predictor state in the layout used by `fpm.mdp.observations.system_state`.
- `intrinsic`, the 3 by 3 camera matrix for the cropped image. Apply the training crop offsets once with `cx -= 16` and `cy -= 18`.
- `camera_to_map_quaternion` and `camera_to_map_translation`, the transform from camera coordinates to the yaw aligned map frame. Quaternions use WXYZ order and translation uses metres.
- `body_to_map`, a 2 by 3 affine transform from homogeneous body frame foot XY coordinates into map XY coordinates.

Use `depth_delay_frames=1` when the camera adapter has the one frame delay used during training. The returned action is in policy units. Convert it to joint targets using `default_joint_position + 0.25 * action` in WYS joint order. The result also contains reconstructed height, support probability, and predicted foot points.

```python
from deploy.stepjepa.runtime import StepJEPARuntime

runtime = StepJEPARuntime("deploy/stepjepa/weights", device="cuda:0")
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
