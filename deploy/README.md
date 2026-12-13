# StepJEPA G1 deployment

## Current StepJEPA bundle

`stepjepa/` contains the hardware-neutral runtime and the evaluated
`elev_support` Stage 2, iteration 1500 weights. The bundle includes the actor,
the frozen recurrent elevation/support model, and the WYS foothold predictor.
Inference runs without Isaac Sim. A platform adapter remains responsible for
camera acquisition and calibration, robot state estimation, and motor commands.

To rebuild the TorchScript files from the training artifacts, run from the
repository root in the StepJEPA Python environment:

```bash
python deploy/stepjepa/export_bundle.py \
  --student /path/to/stage2_1500.pt \
  --reconstructor /path/to/bev_sru_jepa.pt \
  --bev-source /path/to/bev_sru_jepa_source \
  --foothold-model /path/to/foot_model_29002.pt
```

The checked-in bundle is already built under `deploy/stepjepa/weights/`. Its
`manifest.json` lists source artifacts, file sizes, and SHA-256 hashes.

### Inference inputs

Call `StepJEPARuntime.step` once per policy update, at 50 Hz. The runtime keeps
the history buffers and selects eight samples spaced 100 ms apart. Call
`reset()` at the beginning of each episode. The inputs are:

- `depth`, a filtered 18 by 32 optical-Z image normalized to `[0, 1]`, with 0
  for invalid or out-of-range pixels.
- `state`, the 99-value actor state in WYS joint order. It concatenates body
  linear velocity, body angular velocity, projected gravity, joint positions,
  joint velocities, previous action, and commanded velocity.
- `fpm_state`, the 70-value WYS foot-predictor state, in the same layout used by
  `fpm.mdp.observations.system_state`.
- `intrinsic`, the 3 by 3 camera matrix for the already cropped 18 by 32 image.
  Derive its principal point from the simulator calibration with the training
  crop offsets applied once, `cx -= 16` and `cy -= 18`.
- `camera_to_map_quaternion` and `camera_to_map_translation`, which transform
  camera-frame points into the current yaw-aligned map frame. Quaternions use
  WXYZ order and translations use metres.
- `body_to_map`, a 2 by 3 affine transform from homogeneous base-frame foot XY
  coordinates into the map's XY frame.

`state` and depth use the temporal alignment from the training pipeline. Set
`depth_delay_frames=1` when the camera adapter observes the one-frame delay used
in training. The returned action is in policy units. Convert it to joint targets
as `default_joint_position + 0.25 * action`, in WYS training joint order. The result also
includes reconstructed height, support probability, and predicted foot points
for logging or visualization.

The `pack_states` helper in `deploy/observations.py` builds the 99-value actor
state and the 70-value foot-predictor state from named robot state vectors. Supply its
outputs together with the calibrated transforms described above.

Example:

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

The runtime validates shapes and finite values but does not estimate camera
calibration or robot odometry. Verify those transforms against the training
camera and scanner frames before hardware use.

## Previous JEPA-H artifact

`policy.pt`, `export_policy.py`, `runtime.py`, `observations.py`, and
`replay.py` at this directory's top level are retained for the earlier JEPA-H
local-patch policy. They do not load the StepJEPA checkpoint.

The earlier replay utility accepts synchronized samples from an NPZ and needs
only NumPy and PyTorch:

```bash
python deploy/replay.py --model deploy/policy.pt --input observations.npz --output predictions.npz
```
