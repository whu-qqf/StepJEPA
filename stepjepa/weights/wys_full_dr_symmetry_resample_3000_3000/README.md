# Full WYS DR with symmetry and command resampling

These student checkpoints use the full WYS physical and proprioceptive domain randomization, clean teacher and frozen BEV-SRU inputs, WYS actor encoding, left-right student symmetry augmentation, and command resampling every 6--10 seconds with 10% standing episodes.

Training used seed 411 and 1,024 environments. The schedule is Stage 1 distillation for 3,000 iterations, followed by Stage 2 PPO for 1,000 iterations and a restarted 2,000 iterations, for 3,000 Stage 2 iterations in total. Stage 2 uses on-policy PPO ratio samples, log-ratio clipping at +/-2, KL early stopping at 0.03, action standard deviation clamped to [0.10, 0.20], bidirectional teacher BC, and the explicit mirror consistency loss.

- `elev_support/` is the 299-dimensional StepJEPA student and the deployment candidate.
- `depth8_only/` is the depth-only comparison student.
- `stage1_final.pt` is the completed 3,000-iteration distillation checkpoint.
- `stage2_final.pt` is the completed final Stage 2 checkpoint.

Each mode includes the original distillation run's `config.json` and the final PPO run's `stage2_config.json`. The latter records zero distillation iterations because PPO loaded the adjacent `stage1_final.pt`. The paths in both files refer to the training machine.

The files are raw training checkpoints. Use `deploy/stepjepa/export_bundle.py` to export the elevation student. The existing deployment bundle remains unchanged.
