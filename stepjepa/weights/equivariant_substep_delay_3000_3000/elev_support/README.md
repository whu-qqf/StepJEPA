# Experiment E · Equivariant substep action delay

This directory contains the final `elev_support` student checkpoints from Experiment E. Training used seed 411, 1,024 environments, Stage 1 distillation for 3,000 iterations, and Stage 2 PPO for 3,000 iterations with a restart after 1,000 iterations.

The Stage 1 checkpoint is `stage1_final.pt`. The Stage 2 checkpoint is `stage2_final.pt`. `config.json` records the training setup with repository-relative teacher and reconstructor paths. Training logs and full evaluation outputs remain in the experiment data directory.

The run enabled Equivariant Actor and FPM, the `orin_v1` physical substep action delay profile, joint position limit rewards, and the knee and ankle speed penalty. These simulation checkpoints and evaluation results do not establish real-robot safety or hardware performance.

Run `sha256sum -c SHA256SUMS` from this directory to verify the uploaded files.
