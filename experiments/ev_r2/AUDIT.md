# E+ round 2

Training base bc0b2a5587beba56455a1b744724e316c7504afb. Both runs load original E
stage2_final.pt (SHA256 cb5bc072f9b7c4d55ad679fc51669245ba4dc7f1f67d27d6647d99b74edb5d77)
and initialize fresh Adam at 5e-5, seed 411. Stage 2 uses the weighted sum below
times 0.02 s once. The update minimizes clipped on-policy PPO + value loss
+ BC (flat 0.5, complex 2) - 0.001 entropy, with zero symmetry loss weight.
Mirrored examples enter BC and value only. Frozen teacher has zero takeover.

Weights from E logs/formal_train.log and R1 logs/train_EV.log, checked against
the R2 smoke RewardManager. Disabled terms shown as zero.

| Term | E | EV | E0 | EV2 |
|---|---:|---:|---:|---:|
| track_lin_vel_xy_exp | 1.0 | 1.0 | 1.0 | 1.0 |
| track_ang_vel_z_exp | 1.0 | 1.0 | 1.0 | 1.0 |
| stand_still | 2.5 | 2.5 | 2.5 | 2.5 |
| lin_vel_z_l2 | -0.5 | -0.5 | -0.5 | -0.5 |
| ang_vel_xy_l2 | -0.05 | -0.05 | -0.05 | -0.05 |
| dof_torques_l2 | -1e-05 | -1e-05 | -1e-05 | -1e-05 |
| dof_acc_l2 | -2.5e-08 | -2.5e-08 | -2.5e-08 | -2.5e-08 |
| action_rate_l2 | -0.01 | -0.01 | -0.01 | -0.01 |
| undesired_contacts | -1.0 | -1.0 | -1.0 | -1.0 |
| joint_deviation_legs | -1.0 | -1.0 | -1.0 | -1.0 |
| joint_deviation_waist | -1.0 | -1.0 | -1.0 | -1.0 |
| joint_deviation_arms | -0.1 | -0.1 | -0.1 | -0.1 |
| upright_posture | 0.25 | 0.25 | 0.25 | 0.25 |
| termination_penalty | -20.0 | -20.0 | -20.0 | -20.0 |
| track_lin_vel_xy_fine_exp | 1.0 | 1.0 | 1.0 | 1.0 |
| straight_heading_drift_2s_exp | 1.0 | 1.0 | 1.0 | 1.0 |
| straight_lateral_drift_2s_exp | 0.75 | 0.75 | 0.75 | 0.75 |
| straight_ang_vel_z_exp | 0.5 | 0.5 | 0.5 | 0.5 |
| dof_pos_limits | -2.0 | -2.0 | -2.0 | -2.0 |
| action_target_pos_limits | -5.0 | -5.0 | -5.0 | -5.0 |
| joint_speed_limit_penalty | -0.03 | -0.09 | -0.03 | -0.09 |
| action_acc_l2 | 0 | 0 | 0 | -0.12 |

Knee L/R, ankle pitch L/R, roll L/R are joint indices 9,10,13,14,17,18.
E, EV and E0 sum squared speed excess over these axes (9/8.5 rad/s knee/ankle)
at 200 Hz and average four substeps. EV2 uses 8.5 throughout and averages
the mean and maximum of the four sums. No actuator changes or hard termination.
Implicit PD receives delayed position targets without a 12 rad/s target slew cap.
Orin v1 uses 5/55/30/7/3 percent at 0/5/10/15/20 ms plus 10 percent jitter.
Student history and PPO retain requested actions. The rate cost sums 29 squared
request differences clipped to ±5. The acceleration cost averages 29 squared
second differences. The old zero padding produced false a0 and a1-2a0 terms
after reset (disabled in both prior runs). We mask the first two requests per env.

Smoke iterations 2–5 had acceleration -0.02234 vs rate -0.03826 for EV2,
and forward MAE 0.07854 vs E0 0.07906 m/s. Retain -0.12. These short
rollouts cannot establish terrain success or foot clearance.

Use source as the worktree under e_plus_r2_300 and link bin to source/experiments/ev_r2.
Create logs, evaluation, tmp/E0 and tmp/EV2. Run bash bin/smoke.sh MODEL
for E0 and EV2 with stdout/stderr in logs/smoke_MODEL.log. Source bin/env.sh,
run "$P" bin/check.py smoke > logs/check_smoke.log and bash bin/launch.sh.

## Evaluation and handoff

The queue waits for both successful exits, checks all six interval checkpoints
and both final models, then runs bin/evaluate.sh. Flat trials run 64 environments
per speed. The special suite runs 1024 environments with 20 cm lip-to-lip gaps,
and the full R1 geometry runs 896 environments for four episodes each.
All four models use seed 611 and identical grids. Flat and full suites run
at 0/15 ms, the four special courses at 0/5/10/15 ms. Commands are open-loop
on flat and target-tracking on the routes. All suites use zero occlusion.

Only experiment-ev-r2 receives automatic uploads. Fetch that branch and
run `sha256sum -c SHA256SUMS` inside `stepjepa/weights/e_plus_r2_300`.
The E0 and EV2 folders contain stage2_final.pt, config.json, sim_bundle/
and onnx_cpu/. The latter includes CPU FP32 opset 17 models and checks.json.
Actor takes raw [1,299], FPM takes [1,70], and BEV-SRU takes
[1,8,2,21,23] and [1,8,99]. The sensor replay compares module outputs
on matched inputs using TorchScript feedback. The actor and FPM have exact
mirror checks. The BEV reconstructor has no structural mirror constraint.
The final report commit includes each trial summary, a CSV and report.md.
Server-side MuJoCo safety-chain testing is separate.
