# JEPA-H G1 deployment

The policy bundle uses the paired student and reconstructor from the risk-based
distillation run plus its frozen WYS FPM. TorchScript executes the full inference
graph without Isaac Sim. The deployment boundary follows Instinct Onboard's
separation of sensor acquisition, policy inference, and joint command handling.

Build from the repository root in the simulation environment:

```bash
export PYTHONPATH="$PWD/watch_your_step/vendor/rsl_rl_3_3_0:$PWD/watch_your_step:$PWD/jepa_elevation"
python deploy/export_policy.py --headless --run "$DISTILLED_DIR" --fpm "$FPM_CHECKPOINT" --output policy.pt
```

Replay uses only NumPy and PyTorch:

```bash
python deploy/replay.py --model deploy/policy.pt --input observations.npz --output predictions.npz
```

The NPZ stores one synchronized sample per 20 ms. The keys are `depth`,
`state` (99), `fpm_state` (70), and `body_to_scan` (2 by 3). Depth is either
normalized Hiking depth (18 by 32) or metric optical-axis depth already
calibrated/resampled to the training camera grid (36 by 64).
`observations.pack_states` converts named state fields to the two input layouts.
All joint vectors must follow the WYS training order. The scanner transform
maps homogeneous body-frame foot XY at body Z=0 to the current yaw-aligned
scanner XY. On hardware, obtain it from base orientation and torso kinematics
with the training scanner offset. The action output is in policy units.
The trained joint-target convention is nominal position plus 0.25 times the action.

For the G1 integration, connect the runtime at the Instinct Onboard agent
boundary. The platform adapter must supply synchronized RealSense depth, joint
feedback, the body-frame velocity estimate, and the scanner transform. The
motor command transport and hardware validation are pending this integration.
