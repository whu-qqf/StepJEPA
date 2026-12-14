# Rebuilding the StepJEPA figures

This directory reproduces Figs. 1–7 from selected simulation records, the released inference models and the paper's results table. It works offline after installation. It does not run Isaac Sim, retrain models or repeat the evaluation.

## Quick start

Run these commands from the StepJEPA repository root on Linux with Python 3.11. Install the Tinos regular and bold fonts, pdfTeX and Poppler's `pdftoppm` first. On Debian or Ubuntu, the packages are `fonts-croscore`, `texlive-base` and `poppler-utils`. Matplotlib supplies STIXGeneral. Blender runs headless via the `bpy` wheel.

```bash
python3.11 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r paper/StepJEPA_figures/requirements.txt
python paper/StepJEPA_figures/build.py
```

Each build uses a temporary working directory. The default output is `paper/StepJEPA_figures/build/`. It contains a PDF and a PNG for each requested figure, editable SVGs for Figs. 2, 5 and 7, and numerical checks under `checks/`. The manuscript continues to use the published PDFs in `paper/figures/`. Font substitutions, renderer versions and CPU kernels can affect the appearance of a rebuild.

To rebuild only the traversal and comparison figures in another directory, run

```bash
python paper/StepJEPA_figures/build.py --figures 3 7 --output /tmp/stepjepa-figures
```

A separate installation of the Blender Python module can be supplied through `BPY_PATH`. Only the rendering subprocesses receive this extra import path. Figs. 2 and 7 work without Blender. Only Fig. 3 uses pdfTeX and Poppler.

## Inputs and checks

| Figure | Source under `src/` | How to interpret the output |
| --- | --- | --- |
| 1, 6 | `profiles/` | Recorded body poses and terrain cross sections. The four foot profiles include 23 cells each, with both raw and clamped reference heights in `checks/profiles/profiles.csv`. |
| 2 | `architecture/` | A stepping-stone crossing with no strip occlusion. The eight depth frames retain the sensor delay. Memory intensity is the RMS of 64 channels. Query coordinates come directly from the recorded student input. |
| 3 | `shots.json`, `render.py`, `challenge/`, `stones/` | Each silhouette uses a recorded G1 pose. Only one pose per route carries the elevation grid. The stair grid is at 2.96 s and the narrow-stone grid at 5.00 s. |
| 4 | `occlusion/` | Three half-image occlusion examples from rollout seed 611 and terrain seed 20260910. The verification script checks depth reprojection, reconstruction and the reference heights against mesh ray casts. |
| 5 | `control/` | The same observation as Fig. 2. The script reconstructs the 299 input values and checks the 29 recorded action means against the Stage 2 checkpoint and deployed actor. The rendered pose precedes the command. |
| 7 | `results/draw.py` | Reads `paper/figures/editable/closed_loop_comparison.csv`. Four Stage 1 locomotion percentages were estimated from vector bars in the earlier manuscript at commit `0181c04`. They do not enter the Stage 2 differences. |

For Fig. 3, `steps` and `ref` index poses sampled every 40 ms. The terminal flags are recorded every 20 ms. Each archive retains the selected episode at packed index 0. The original environment IDs index the terrain origins. The renderer selects narrow-stone samples by their horizontal position on the tread triangles, preserving the predicted elevation regardless of support score. The verifier checks the selection against mesh intersections and exports all 174 tread samples to `checks/tread_heights.csv`.

Keep this directory in the repository. Model replay imports `stepjepa/fpm` and reads `deploy/stepjepa/weights/`. The verification scripts check the relevant model hashes against the deployment manifest. The selected records support figure reproduction only. They are not a substitute for the full benchmark.

## Robot assets

The shared mesh in `src/challenge/robot.npz` and its link index come from the Unitree G1 visual geometry. The upstream BSD 3-Clause notice is in `src/G1-LICENSE`. See `stepjepa/fpm/assets/data/G1/NOTICE.md` for the original model revision.
