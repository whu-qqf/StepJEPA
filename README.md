# JEPA-H

JEPA-H reconstructs local terrain elevation from monocular depth history and proprioception, then uses the reconstructed terrain for humanoid waypoint locomotion. The policy combines the latest depth frame with two local elevation patches centered on predicted footholds.

- `jepa_elevation/` contains the Elev-JEPA model, depth pipeline, training scripts, and reconstruction baselines.
- `watch_your_step/` contains the WYS integration and the WYS teacher, DAgger, and waypoint evaluation entry points.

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
  --output "$DISTILLED_DIR" --num-envs 1024 --iterations 2000 \
  --gated-fpm --adaptive-takeover --terrain-takeover --finetune-reconstructor \
  --risk-takeover --risk-enter 0.8 --risk-release 0.35 \
  --risk-hold-steps 8 --risk-release-steps 4 --risk-student-fraction 0.2

python scripts/evaluate_jepah_waypoints.py --headless --enable_cameras --device cuda:0 \
  --distilled "$DISTILLED_DIR" --output "$EVAL_DIR" --method jepa_h --mask 50 --episodes-per-terrain 1000 --batch-per-terrain 100
```

Use `--mask 0` for unobstructed evaluation. The checkpoint paths in the distillation run's configuration must resolve on the evaluation machine. The released Hiking baseline additionally requires `--hiking-model` for its ONNX exports and `--hiking-urdf` for its robot asset and adjacent meshes. See the component READMEs for the reconstruction and WYS dependencies and the bundled license files for upstream attribution.

## Paper evaluation

The paper uses LazyDAgger-inspired risk-based teacher intervention during distillation. Use the local-patch student and its paired reconstruction checkpoint from the same distillation run. Evaluate `jepa_h`, `jepa_h_no_elev`, `reconstructed_elev_only`, `reference_elev_only`, `hiking` at both mask levels. Evaluate `wys` with `--mask 0`. These runs produce eleven JSON files with the first-episode outcome for each trial. Pass `--teacher` to locate the WYS checkpoint when moving the run to another machine.

For the offline reconstruction benchmark, use `jepa_elevation/scripts/evaluate_matched_reconstruction.py` with the prepared dataset, selected checkpoints, and EMC caches. Place the IIT checkout at `jepa_elevation/external/sensors2heightmap-isaaclab_source` and check out commit `496830427454b224619d41795559043c610c036c`. The evaluator checks the relevant upstream source hashes against the included manifest.

Run `python jepa_elevation/scripts/fetch_official_sources.py` from the repository root to install and verify the pinned Meta model sources for the additional Hiking and V-JEPA model tests.

## Paper

[Manuscript PDF](paper/main.pdf) · [LaTeX source](paper/main.tex)

Build from `paper/` with `latexmk -xelatex main.tex`.
