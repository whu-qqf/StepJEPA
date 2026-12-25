# Final Equivariant 3000/3000 Weights

These checkpoints were trained on the isolated `final-equivariant-3000` branch.

- Stage 1: 3000 iterations
- Stage 2: 3000 iterations with restart after iteration 1000
- Seed: 411
- Mode: `elev_support`
- Equivariant actor: enabled
- Equivariant foothold predictor: enabled
- Joint-limit rewards: enabled with `dof_pos_limits=-2.0` and `action_target_pos_limits=-5.0`
- WYS observation noise, straight coverage, low-speed straight rewards, and full-segment straight hold: enabled

The hashes in `SHA256SUMS` identify the files in this directory.
