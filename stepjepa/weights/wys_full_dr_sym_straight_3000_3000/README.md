# Experiment D · WYS Full DR with straight coverage

This directory contains the final `elev_support` student from Experiment D. It uses the full WYS physical and proprioceptive domain randomization, clean teacher and frozen BEV-SRU inputs, WYS actor encoding, student left-right symmetry augmentation, 6–10 s command resampling, 22 training terrain columns with two flat columns, and the flat-terrain straight-command coverage.

Training used seed 411, 1,024 environments, Stage 1 distillation for 3,000 iterations, and Stage 2 PPO for 3,000 iterations with the 1,000-iteration restart point. The final Stage 2 checkpoint is `elev_support/stage2_final.pt`. The Stage 1 checkpoint is `elev_support/stage1_final.pt`.

The copied `elev_support/config.json` uses repository-relative teacher and reconstructor paths. The original training-machine configuration and logs remain outside this Git branch.

`elev_support/inference_cpu_bundle/` is a simulator-free CPU TorchScript bundle. It contains the D Actor, CPU BEV-SRU, foothold predictor, frozen BEV-SRU checkpoint, and the Stage 2 checkpoint. It has no CUDA BEV artifact and is not an approval for hardware deployment. The Actor accepts the raw 299-D observation and applies `wys_rel_v1` internally. Do not apply the WYS encoding a second time.

`evaluation_summary/` contains small, read-only summaries for the 0% occlusion evaluation. The fixed-course protocol uses RouteVelocityCommand with target and heading feedback. The MuJoCo and Isaac flat tests are simulation diagnostics only. They do not establish real-robot safety or hardware performance.

Use `SHA256SUMS` to verify the uploaded files after checkout.

The runtime layout in `elev_support/layout_ppo.json` assigns 93 environments to flat terrain. The per-terrain counts and protocol are in `evaluation_summary/fixed_course_0.json`. The CSV copies use LF line endings. Run `sha256sum -c SHA256SUMS` from this directory.
