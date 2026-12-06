# JEPA-H

JEPA-H reconstructs local terrain elevation from monocular depth history and proprioception, then uses the reconstructed terrain for humanoid waypoint locomotion. The policy combines the latest depth frame with two local elevation patches centered on predicted footholds.

- `jepa_elevation/` contains the Elev-JEPA model, depth pipeline, training scripts, and reconstruction baselines.
- `watch_your_step/` contains the WYS integration and the DAgger, PPO, and waypoint evaluation entry points.

## Simulation workflow

Use Isaac Lab 2.3.2 and a compatible Isaac Sim installation. Install the WYS package and add the reconstruction package and pinned RSL-RL source to the Python path.

```bash
ROOT="$(pwd)"
python -m pip install -e "$ROOT/watch_your_step"
export PYTHONPATH="$ROOT/watch_your_step/vendor/rsl_rl_3_3_0:$ROOT/watch_your_step/scripts:$ROOT/jepa_elevation${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT/watch_your_step"
```

Provide the pretrained WYS policy and colocated FPM checkpoint, and the pretrained Elev-JEPA checkpoint. The following commands use shell variables for their paths and the run directories.

```bash
python scripts/train_wys_dagger.py --headless --enable_cameras --device cuda:0 \
  --teacher "$WYS_CHECKPOINT" --reconstructor "$ELEV_CHECKPOINT" \
  --output "$DISTILLED_DIR" --num-envs 240 --iterations 2000 \
  --gated-fpm --adaptive-takeover --terrain-takeover --finetune-reconstructor \
  --teacher-decay-rounds 60

python scripts/train_jepah_ppo.py --headless --enable_cameras --device cuda:0 \
  --distilled "$DISTILLED_DIR" --output "$PPO_DIR"

python scripts/evaluate_jepah_waypoints.py --headless --enable_cameras --device cuda:0 \
  --distilled "$DISTILLED_DIR" --output "$EVAL_DIR" --method jepa_h --mask 50
```

Use `--mask 0` for unobstructed evaluation. The checkpoint paths in the distillation run's configuration must resolve on the evaluation machine. The released Hiking baseline additionally uses its ONNX exports and robot asset. See the component READMEs for the reconstruction and WYS dependencies and the bundled license files for upstream attribution.
