# StepJEPA

StepJEPA combines joint embedding prediction with recurrent local elevation mapping for humanoid foothold control. This repository contains the paper, the Isaac Lab training and evaluation pipeline, and a simulator independent inference bundle for Unitree G1.

## Repository map

- `stepjepa/` is the primary research codebase. It contains StepJEPA training and evaluation methods alongside the Isaac Lab environment integration derived from WYS.
- `deploy/stepjepa/` contains the runtime, export utility, and evaluated Stage 2 weights.
- `paper/` contains the manuscript source, compiled PDF, and figures required to build it.

## Training and evaluation

The simulator pipeline requires Isaac Sim 5.1, Isaac Lab 2.3, PyTorch with CUDA, and a pretrained WYS teacher checkpoint with its paired foothold model. Install the project in the Isaac Lab Python environment:

```bash
python -m pip install -e stepjepa
export PYTHONPATH="$PWD/stepjepa/vendor/rsl_rl_3_3_0:$PWD/stepjepa/scripts${PYTHONPATH:+:$PYTHONPATH}"
```

The repository does not install Isaac Sim or Isaac Lab. Training and simulator evaluation require those to be installed in the environment. The WYS teacher checkpoint and its paired foothold model are included under `stepjepa/weights/wys_teacher/`.

Run Stage 1 distillation and Stage 2 fine-tuning on the nine WYS training terrains.

```bash
WYS_BEV_BF16=1 NVIDIA_TF32_OVERRIDE=0 python stepjepa/scripts/train_bev_sru_guidewalk.py \
  --headless --device cuda:0 \
  --teacher stepjepa/weights/wys_teacher/model_30000.pt \
  --reconstructor deploy/stepjepa/weights/bev_sru_checkpoint.pt \
  --mode elev_support --output /path/to/run
```

The default schedule runs 2,000 distillation iterations, then 500 and 1,000 PPO iterations. The output directory contains `stage1_final.pt`, `stage2_500.pt`, `stage2_final.pt`, and `training.jsonl`. Pass `--stage1-checkpoint` to start with PPO or `--stage2-resume` to start at PPO iteration 501, using a new output directory. `--stage2-iterations` sets the total PPO iteration count. For `--mode depth8_only`, omit `--reconstructor`.

The benchmark scripts accept the WYS environment checkpoint plus a closed loop student checkpoint. Use `--forward-biased` in the locomotion evaluator for the paper's `v_x=[0,1]`, `v_y=[-0.2,0.2]`, and `omega_z=[-1,1]` protocol. See `stepjepa/scripts/validate_locomotion.py` and `stepjepa/scripts/validate_corridor.py` for terrain sets, occlusion settings, and output options. The fixed 4.5 m narrow stepping stone route is enabled with `--challenge-terrains --sparse-platform-course --traversal-output` in the locomotion evaluator.

## Deployment

**[G1-29 现场速查 · 从 GitHub 克隆或离线拷贝到 Orin，检查相机、IMU 与 GRU](deploy/G1_FIELD_zh.md)**

**[中文部署手册 · 无机器人自检、MuJoCo、G1-29 与 Orin 只读观测](deploy/G1_ORIN_zh.md)** · [English instructions](deploy/G1_ORIN.md)

Try the [read-only joystick mapping](deploy/G1_ORIN.md#optional-read-only-joystick-input) with `python3 -m deploy.joystick --demo` from the repository root. This uses synthetic axes and only the Python standard library. See [遥控器操作与排查](deploy/G1_ORIN_zh.md#91-可选的遥控器输入) for the ROS 2 topic check and the optional shadow input.

Replay the included 400-frame staircase recording with Python, NumPy, SciPy and PyTorch. This step runs without MuJoCo, ROS or a robot.

```bash
python -m deploy.replay deploy/sample --device cpu
```

Run `bash deploy/package_orin.sh` in the repository root to create `outputs/stepjepa_orin.tar.gz` with the read-only adapter, models, both guides and sample. The packaged shadow adapter never publishes motor commands.

The full checkout contains a separate experimental G1-29 supported-rig controller in `deploy/rig.py`. The native publisher is excluded from default builds. It can energize motors even during alignment and has not been tested on hardware. See `deploy/G1_RIG_zh.md` for offline checks and limitations.

The InstinctLab G1-29 stand export is included in `deploy/stand_onboard.zip`. The optional dual-policy adapter loads the two checked ONNX graphs directly from the ZIP with ONNX Runtime. To verify and load the graphs offline, run `python -c 'from deploy.stand import Stand; Stand()'`. The read-only Orin archive excludes this controller and its weights.

The checked in deployment bundle runs without Isaac Sim. Start with [`deploy/README.md`](deploy/README.md) for its input layout, coordinate conventions, and TorchScript export command.

## Paper

Build the manuscript from `paper/` with `latexmk -xelatex main.tex`. The source and all referenced figures are included. To regenerate the seven figures from recorded samples, see `paper/StepJEPA_figures/README.md`.

## License

The StepJEPA project code is released under the MIT License in [`stepjepa/LICENSE`](stepjepa/LICENSE). Vendored third party code and robot assets retain their upstream licenses. See the notices in `stepjepa/` and `stepjepa/vendor/rsl_rl_3_3_0/` before redistributing those files.
