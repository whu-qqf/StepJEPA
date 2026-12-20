# Full WYS DR student checkpoints

These checkpoints were trained with the WYS physical and proprioceptive domain randomization configuration.
The teacher and frozen BEV-SRU receive clean inputs. The actor uses the deterministic `wys_rel_v1` encoding.

Training schedule was Stage 1 distillation for 3,000 iterations, followed by Stage 2 PPO for 1,000 iterations and a resumed 2,000 iterations. Both modes used 1,024 environments and seed 411.

- `elev_support/` is the 299-dimensional StepJEPA student and is the deployment candidate.
- `depth8_only/` is the depth-only comparison student and is evaluated through the simulation entry points.

The checkpoints are raw training checkpoints. The deployment bundle must be generated with `deploy/stepjepa/export_bundle.py`, which embeds the `wys_rel_v1` actor encoding for the elev-support checkpoint.
