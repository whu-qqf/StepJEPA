# StepJEPA research and simulation package

This is the primary StepJEPA source package. It contains the recurrent BEV model, the two stage teacher guided student, training and evaluation entry points, and the Isaac Lab integration used for the G1 experiments. The simulator configuration and terrain framework build on Watch Your Step (WYS), which is credited below.

Install with `python -m pip install -e .`. Add `vendor/rsl_rl_3_3_0` and `scripts` to `PYTHONPATH` when running the scripts from this directory. The main training entry point is `scripts/train_bev_sru_guidewalk.py`. The evaluation entry points are `scripts/validate_locomotion.py` and `scripts/validate_corridor.py`.

The WYS teacher checkpoint and its paired foothold model are research inputs and are not included. The student and BEV reconstruction weights used by the paper are distributed in `../deploy/stepjepa/weights/`.

## Attribution and licenses

The environment is based on [Watch Your Step](https://github.com/leggedrobotics/watch_your_step) by ETH Zurich. The pinned Hiking camera implementation is included under `fpm/external/hiking_camera_source/` with its upstream license and source manifest. RSL-RL is included under `vendor/rsl_rl_3_3_0/` with its license, citation, and dependency notices. The G1 USD assets retain their upstream Unitree notices.
