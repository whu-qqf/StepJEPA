# StepJEPA E 组 · G1 平地试验候选包

独立分支 `orin-e-flat`，只交付 G1 29 轴 PR 的 `elev_support`。本包不覆盖现有部署，没有自动启动、自动解除官方运控或自动接管逻辑。下载和离线验收不需要机器人。现场运行需要另行安排。

| 项目 | 固定版本 |
|---|---|
| 训练分支 | `experiment-e-substep-delay`，`bc0b2a5587beba56455a1b744724e316c7504afb` |
| E 组 Stage 2 第 3000 轮 | `stage2_final.pt`，SHA256 `cb5bc072f9b7c4d55ad679fc51669245ba4dc7f1f67d27d6647d99b74edb5d77` |
| 实际推理权重 | `bundle/{actor,foothold_predictor,bev_sru}.onnx`，来源见 `source_manifest.json` 和 `bundle/native.json` |
| 原生推理基础 | `254e3ef1c92d434969c85823b50c7446c3ad90e4`，增加共享库及 Python 接口 |
| 控制器基础 | `c713659c7746b4842d3bf7e5ae8393e7f26dd857`，沿用该版本的 `rig.py` 和 SDK2 驱动 |
| 现场推理路径 | Actor 和 FPM 用 ONNX Runtime CPU 1.21.0，BEV 用本机 TensorRT 10 FP32，关闭 TF32 |
| 观测和目标 | 99 维原始状态，Actor 内部 wys_rel_v1，299 → 29，WYS 顺序，Q0 + 0.25 × action |

部署不需要重新导出或反序列化训练 checkpoint。相机使用曝光时姿态，FPM 首次使用当前帧，随后使用前一帧。现场不额外延迟深度，不叠加训练时的随机延迟。历史动作使用上一次接受的原始输出，原生端发出 DROP 时撤回被拒绝的动作。保留位置、速率、effort、实测反馈保护、零速锁存与恢复失败互锁。单策略手柄平移速度上限仍为 0.30 m/s。

## 第一步 · 只在独立目录离线验收

使用现场已有的 Python 3.10 环境，需 NumPy 1.26、SciPy、PyTorch、OpenCV，以及 CMake、C++17。ARM64 的 ONNX Runtime C++ 包随附，许可证和第三方声明在压缩包内。x86_64 复测时另设 `ORT_ROOT` 指向本地 ORT C++ 根目录。每轮推理验收创建独立目录。请保留该路径，移动后重新构建。

```bash
set -e
sha256sum --quiet -c SHA256SUMS
export STEPJEPA_PYTHON=/opt/conda/envs/robomimic/bin/python
bash offline.sh cpu
bash offline.sh fp32
# SDK2_ROOT 由现场指定为含 include/unitree/idl/hg/LowState_.hpp 的 SDK2 源码目录
bash offline.sh sdk
```

- `cpu` 与 `fp32` 分别运行原生回放和经过 Python 的回放。每条路径各跑 400 帧 × 两种深度延迟。六字段逐元素误差应满足 `abs(diff) <= 1e-4 + 1e-4 * abs(ref)`，检查动作换序、零速、启停指令、拒绝回复、重置及无效输入。历史输入固定，回放只检验一致性。
- `fp32` 需要本机 CUDA 和 TensorRT 开发环境。可用 `TRTEXEC` 指定 trtexec 路径。核对 `result/report.json` 与 `adapter.json` 中的超差帧和耗时，耗时不含传感器采样和命令发送。数值通过不代表满足 20 ms 控制周期。
- `sdk` 仅编译读取器、控制器和内存测试，随后只执行内存测试。测试有模拟超速和锁存提示，结束应为 `E_MEMORY_DRIVE_TEST_OK`。不运行读取器或电机进程。
- 保留 FP32 成功时打印的 `export STEPJEPA_E_RUN=...`。两个现场入口都先核对文件清单、FP32 回执、引擎及共享库。不接受 CPU 回执或 FP16 引擎。失败时保留输出目录和错误信息。

## 后续现场阶段 · 与离线流程分开

仅在现场确认后安排。先核对设备、相机外参和实际里程计来源。随附 `deploy/head_g1_builtin.json` 是训练标称值。沿用 `/dog_odom` 与 `robot_center` 作为外部速度候选，物理参考点和低速误差仍待验证。包内未交付 GRU 或 Hiking 权重。

只读影子入口为 `deploy/run_orin_shadow.sh`。在已设置本机 FP32 回执路径、现场网卡和相机标定路径后，可单独使用以下命令。该入口会打开传感器，默认速度指令为零，显式传入 head 避免强制清零实测线速度。

```bash
bash deploy/run_orin_shadow.sh --seconds 30 --sdk2-interface "${IFACE:?}" \
  --head "${HEAD_JSON:?}" --odom /dog_odom --pelvis-frame robot_center
```

实机入口 `deploy/run_orin_rig.sh supported-rig` 能驱动电机，与影子入口分离。用 `python -m deploy.rig supported-rig --help` 离线查看参数。使用与本机匹配且有时限的已验收 profile、相机标定和本次本地编译的控制器。保留独立支撑、急停和控制权检查，现场明示确认后才可接管。姿态模式也会通电。先验收 HOLD，再单独验收锁定零指令的 POLICY，平地启停另行安排。保护锁零时关节仍会运动。不得用未锁存的仿真入口替代实机控制器。

本包不包含现场配置、原始实机数据、其他模型、训练环境或 MuJoCo 场景。服务器 CPU 校验不能推断 Orin 端耗时和实机站立或行走稳定性。
