# StepJEPA 部署手册｜G1 29 自由度、原装头部深度相机、机载 Orin

**现场直接克隆完整仓库时，先读仓库中的 `deploy/G1_FIELD_zh.md`。** 下文第 5 节按精简只读包编写。完整仓库中的回放样本路径是 `deploy/sample`。

**机器人不在身边时，先完成第 1–4 节。** 只想试遥控器映射，可直接看[第 9.1 节的离线演示](#91-可选的遥控器输入)。仓库带一段真实运行 MuJoCo 得到的 400 帧记录。只用 CPU 就能从深度和关节数据重新计算动作、查看地形重建、准备机载包。回放无需下载 G1 模型。

**本手册和便携部署包只提供只读观测。** 完整仓库另有默认关闭的支撑台控制原型，见 `deploy/G1_RIG_zh.md`，该原型未在实机上验证。

`deploy.orin_shadow` 订阅传感器，计算假想动作，显示重建结果。没有电机发布器、模式切换、遥控器接管或实机行走入口。`--command` 只改变送入网络的速度条件。上楼视频来自仿真。尚未用这台 Orin、原装相机和 G1 联机验证。不要把仿真动作转发到实机。

| 想做的事 | 在哪里运行 | 是否需要 G1 |
|---|---|---|
| 核对下载的权重和模型输出 | Linux 工作站，第 1–2 节 | 否 |
| 观看原始记录或生成新轨迹 | 工作站，第 2–3 节 | 否 |
| 准备只读部署包 | 工作站，第 4 节 | 否 |
| 核对 JetPack、CUDA 和推理耗时 | Orin，第 5 节 | 只需能登录 Orin |
| 检查深度、关节、坐标和时间对齐 | Orin 与查看电脑，第 6–8 节 | 需要实测话题 |
| 在已有控制器运行时观察预测 | Orin，第 9 节 | 还需实测外参和里程计或 GRU 估速 |
| 故障定位与留存记录 | 第 10–11 节 | 按故障类型 |

下面使用 Bash。工作站命令从完整仓库的根目录执行，机载命令从解压后的 `stepjepa_orin/` 执行。两个目录下都应该能看到 `deploy/`。命令块内的变量只在当前终端生效。

## 1. 工作站获取代码和准备环境

### 1.1 首次下载

```bash
git clone --depth 1 --branch main https://github.com/whu-qqf/StepJEPA.git
cd StepJEPA
git rev-parse HEAD
```

已有仓库就进入仓库，先执行 `git status -sb`。确认自己的修改已保存，再运行 `git pull --ff-only origin main`。若提示分叉，先检查本地提交，避免覆盖自己的工作。

### 1.2 选择 Python

在本项目服务器上，已有可用的 Python。每次打开新终端都可以运行这一段。

```bash
cd /workspace/StepJEPA
export PATH="/workspace/instinctlab51-env/bin:$PATH"
python -c 'import sys,torch,numpy,scipy,cv2; print(sys.executable,torch.__version__,torch.cuda.is_available())'
```

在另一台 Linux x86_64 电脑上，可以单独创建 CPU 环境。已经有上面可用的环境就跳过。下面的版本组合以本项目工作站的 Python 3.11 及依赖版本为参考，**不要将这段 CPU 安装命令用于 Orin**。

```bash
python3.11 -m venv .venv-deploy
source .venv-deploy/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 gymnasium==1.2.1
```

以后进入仓库后运行 `source .venv-deploy/bin/activate`。纯回放只需要 PyTorch、NumPy、SciPy。看图需要 OpenCV，完整测试还需要 Gymnasium 来加载训练侧的几何参考实现。无需安装 Isaac Sim、Isaac Lab、ROS 2 或训练环境。

### 1.3 核对推理文件

```bash
python - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path("deploy/stepjepa/weights")
files = json.loads((root/"manifest.json").read_text())["weights"]
for name, spec in files.items():
    data = (root/name).read_bytes()
    if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise RuntimeError(name)
    print("OK", name)
PY
```

完整仓库应当打印 6 个 OK。运行用到 `actor.ts`、`foothold_predictor.ts` 及与设备匹配的 `bev_sru.ts` 或 `bev_sru_cuda.ts`。两个训练检查点只用于重新导出。一般无需导出，不能将 CPU 文件改名当作 CUDA 文件。

## 2. 无机器人复测与看图

### 2.1 先跑同一条记录

```bash
python -m deploy.replay deploy/sample --device cpu
```

有可用 CUDA PyTorch 时再运行下列命令。

```bash
python -m deploy.replay deploy/sample --device cuda:0
```

样例来自第 3 节的 4 级 15 cm 楼梯，8 秒、50 Hz、每级踏面进深 38 cm，最后一级接平台，指令为向前 0.6 m/s。查看 `deploy/sample/summary.json` 可核对参数。回放以记录的 36×64 光轴深度、骨盆姿态、速度、策略顺序关节数据为输入，逐帧重建内部历史。它不测试 ROS 接线，也不让新动作改变下一帧物理状态。

| 输出 | 如何判断 |
|---|---|
| `frames` | 参考包应为 400 |
| `mean_max_abs.action` | 依次是相对参考动作的平均、最大绝对误差。最大值超过 0.005 策略单位会报错 |
| `feet_map / height / support_probability` | 前两项以米计，最后一项是概率差。检查是否有异常偏差。这三项只报告，不单独决定通过 |
| `p50_p95_ms` | 去掉前 36 步后的推理耗时中位数和第 95 百分位。每步总预算 20 ms，另需考虑采集、调度、解码和显示 |

服务器实测该样例 CPU 动作逐元素一致，CUDA 最大动作差约 0.00083。不同设备会有浮点误差。这里的参考值不能推算 Orin 帧率。

### 2.2 生成截图与视频

```bash
python -m deploy.monitor deploy/sample/rollout.npz --time 3.32 --video
ls -lh deploy/sample/terrain.png deploy/sample/terrain.mp4
```

这一步画的是记录里保存的模型输出，未重新仿真。去掉 `--video` 只生成截图。需要带机器人实体的上楼画面就继续第 3 节。

### 2.3 回归测试

```bash
PYTHONPATH="$PWD/stepjepa:$PWD" python -m unittest discover -s stepjepa/tests -v
```

检查末尾的 `OK`。无 CUDA 时 CUDA 专项会跳过。测试覆盖高程编码、历史时序、CPU/CUDA 模型、关节排列、模拟 ROS 深度与时间对齐、网页返回图片。模拟消息测试不依赖 ROS 2。

## 3. 工作站 MuJoCo 闭环验证（可选）

这一步会应用策略动作并计算下一步物理状态。没有安装 MuJoCo 时先执行第一条。项目服务器已安装。

```bash
python -m pip install mujoco==3.11.0
python -m deploy.fetch_g1
```

首次联网获取 [MuJoCo Menagerie 的 G1 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1)，默认保存到 `~/.cache/stepjepa/<版本号>/`。离线电脑可复制打印出的整个目录，包括 `assets/` 和 `LICENSE`，并给模拟器和带场景的渲染命令都传入 `--xml /实际位置/g1.xml`。

```bash
python -m deploy.sim2sim --seconds 8 --output outputs/flat
python -m deploy.sim2sim --stairs 4 --rise 0.10 --tread 0.38 --output outputs/stairs10
python -m deploy.sim2sim --stairs 4 --rise 0.15 --tread 0.38 --seconds 8 --output outputs/stairs15
cat outputs/stairs15/summary.json
python -m deploy.replay outputs/stairs15 --device cpu
```

默认使用 CPU、相机延迟 1 帧、指令 `--command 0.6 0 0`。可加 `--device cuda:0`。有桌面的电脑可加 `--viewer`，远程无桌面终端保持默认。重复实验请指定新的输出目录，同名文件会被覆盖。

检查 `termination`、`steps`、`final_xyz_m` 和轨迹。正常跑满是 `duration`、400 步。仿真保护触发是 `fall_guard` 并以状态码 2 结束。横向绕过或跌落也可能跨过某个 x 坐标，因此 `stair_edges_passed_x` 单独不能证明登顶。本次 CPU 参考终点如下，均为单次模拟。

| 地形 | 最终 x / m | 最终 y / m | 最终骨盆 z / m |
|---|---:|---:|---:|
| 平地 | 4.318 | +0.032 | 0.777 |
| 四级 10 cm | 4.391 | −0.148 | 1.177 |
| 四级 15 cm | 4.345 | −0.323 | 1.372 |

带实体机器人渲染可以直接使用仓库样例，或把输入改为新生成的 `outputs/stairs15/rollout.npz`。

```bash
MUJOCO_GL=egl python -m deploy.monitor deploy/sample/rollout.npz --scene --time 3.32 --video
```

输出仍在输入文件旁。渲染回放使用原始 `qpos`。无 EGL 的桌面可去掉 `MUJOCO_GL=egl`，无图形后端可去掉 `--scene`。仿真采用标称关节驱动和仿真骨盆速度，未覆盖实机延迟、足底滑移或安装误差。

### 3.1 模拟控制和摇杆回放

在完整仓库的工作站上运行下列命令。只访问本地模型文件。模拟总线没有网络发送能力，Orin 只读包不包含 `deploy/control.py` 和 `deploy/sim2sim.py`。

```bash
python -m deploy.sim2sim --targets limited --align-seconds 0.4 --remote-demo --output outputs/control_v1/remote
python -m deploy.replay outputs/control_v1/remote --device cpu
MUJOCO_GL=egl python -m deploy.monitor outputs/control_v1/remote/rollout.npz --scene --time 5 --video
```

打开同目录下的 `terrain.mp4`。底栏从左到右分别显示模拟控制阶段、三轴速度指令、MuJoCo 骨盆水平速度大小以及当帧被限幅的关节数。回放逐帧读取 `command`，旧样例沿用 `summary.json` 中的固定指令。

- 模拟器从默认姿态开始。`--align-seconds 0.4` 先用 20 步从初始关节角平滑过渡到默认角。此例初始角已等于默认角，因此这段主要体现重力下的姿态变化。只有各关节与默认角的偏差都在仿真容差 0.2 rad 内才启动策略。省略此选项时仅允许从默认姿态直接开始。
- 合成摇杆通过 `deploy/joystick.py` 的同一套死区和映射。按进入策略后的时间计，0–2 s 前进，2–3.5 s 回中，3.5–5.5 s 边走边左转，5.5–6.5 s 前进，6.5 s 起进入 `stopping` 并持续给策略零速度指令。策略仍在输出关节目标，仿真结束后才进入 `closed`。这段演示没有真实遥控器按键或急停。视频只含策略阶段，画面时间含预备阶段。
- 每 20 ms 生成一次目标，先按训练顺序计算 `Q0 + 0.25 * action`，再按 `q_sdk[WYS_FROM_SDK] = q_policy` 写入 29 个槽位。MuJoCo 按 SDK 关节名独立查找执行器，每 5 ms 读取一次。策略在模拟总线接受后才提交原始动作历史，匹配训练中的 `env.action_manager.action`。传给驱动器的目标角另行记录。
- 模拟状态、深度和遥控器的有效期分别为 40、150、200 ms。模拟总线拒绝重放、倒序和过期数据，目标连续 40 ms 未更新即触发故障。无效数据、使能释放或姿态保护触发时清空目标和推理历史，锁定故障并结束仿真。重连不会恢复策略。第 2 节单元测试注入这些异常。正常演示使用同一仿真时钟，Python 卡顿时仿真也暂停，不能验证真实通信延迟或独立硬件保护。

### 3.2 对照关节限幅对步态的影响

默认 `--targets reference` 沿用原仿真驱动目标并审计越界量。`--targets limited` 将目标裁剪到当前 MuJoCo XML 的关节范围。两种模式都保留仿真关节和力矩约束。模型范围与容差仅用于离线对照，没有针对这台 G1 标定。

```bash
python -m deploy.sim2sim --targets reference --stairs 4 --rise .15 --output outputs/control_v1/ref15
python -m deploy.sim2sim --targets limited --command 0 0 0 --output outputs/control_v1/zero
python -m deploy.sim2sim --targets limited --output outputs/control_v1/flat
python -m deploy.sim2sim --targets limited --stairs 4 --rise .10 --output outputs/control_v1/stairs10
python -m deploy.sim2sim --targets limited --stairs 4 --rise .15 --output outputs/control_v1/stairs15
```

每组 CPU 单次 8 秒，共 400 个策略步，初始姿态相同。结果仅供回归定位。

| 模式与地形 | 终点 x / y / z（m） | 原始目标越界帧数 | 单个目标最大裁剪量（rad） |
|---|---|---:|---:|
| 原始驱动，四级 15 cm | 4.345 / −0.323 / 1.372 | 230 | 0（只记录） |
| 限幅，平地零指令 | 0.014 / 0.005 / 0.781 | 0 | 0 |
| 限幅，平地前进 | 4.381 / 0.048 / 0.767 | 127 | 1.032 |
| 限幅，四级 10 cm | 4.267 / −1.114 / 1.172 | 229 | 2.389 |
| 限幅，四级 15 cm | 4.080 / 0.154 / 1.367 | 236 | 2.926 |

**重点检查脚踝。** 15 cm 限幅测试中，左踝俯仰目标曾达到 3.450 rad，模型将其限制在 0.524 rad。这是目标值，实际关节角要看 `q`。10 cm 试验末尾横向偏移 1.114 m。跑满时长不能证明限幅后的步态稳定。实机接入之前仍需独立核对驱动模型、允许目标、跟踪误差和足底接触。

`summary.json` 保存状态切换、故障原因、模拟发送次数和越界统计。`out_of_range_targets` 按关节和帧计数，`out_of_range_frames` 按帧去重。`rollout.npz` 中的 `target_raw_sdk`、`target_sdk`、`outside_sdk` 采用 SDK 顺序，`action`、`q`、`dq` 采用策略顺序。下列命令定位最大裁剪处。

```bash
python - <<'PY'
from deploy.g1 import SDK_NAMES, WYS_FROM_SDK
import numpy as np
with np.load("outputs/control_v1/stairs15/rollout.npz") as r:
    delta = abs(r["target_raw_sdk"] - r["target_sdk"])
    i, j = np.unravel_index(delta.argmax(), delta.shape)
    k = np.flatnonzero(WYS_FROM_SDK == j)[0]
    print(r["t"][i], SDK_NAMES[j], r["target_raw_sdk"][i,j], r["target_sdk"][i,j], r["q"][i,k])
PY
```

### 3.3 对照原始驱动、直接限幅和限幅补偿

本节只在完整仓库的工作站上运行。默认仍为 `reference`。新增 `--targets compensated` 是 MuJoCo 实验，不会向 G1 发布消息。不要把仿真补偿量直接发给实机。

训练侧见 `stepjepa/fpm/assets/__init__.py` 和 `stepjepa/fpm/env_cfg.py`。本次将训练配置中的 29 个关节按名称与 MuJoCo 对应，标称默认角、刚度、阻尼、转子惯量和力矩限值一致。训练 USD 与 XML 关节位置上下限差值最大约 0.000002 rad。训练中的增益、摩擦和质量随机化没有在此复现。MuJoCo 也没有逐关节复现 PhysX 速度限制。此核对不代表两种求解器或真实传动机构等价。

以左踝俯仰为例，标称刚度 28.501 N·m/rad，阻尼 1.814 N·m·s/rad，执行器范围 ±50 N·m。位置目标是 PD 驱动的输入。裁剪过大的目标会改变驱动力，即使当前关节还远没有到达限位。第 3.2 节 15 cm 直接限幅记录的 4.04 s，实际关节角为 −0.482 rad，速度为 −2.836 rad/s。按相同状态计算，原始目标产生 117.20 N·m 的未饱和 PD 请求，力矩限幅后为 50.00 N·m。直接裁剪目标角会得到 33.80 N·m。该次仿真实际施加的是 33.80 N·m。

补偿实验将位置目标限制在 XML 范围内，再向同一仿真执行器的仿射偏置项加入因裁剪缺失的比例项。偏置和总输出分别受力矩限值约束。若偏置先饱和，补偿可能不完全。没有叠加独立的外力。公式中的 `q`、`dq` 是每个 5 ms 物理步开始时的角度和角速度。

```text
r = Q0 + 0.25 * action
b = clip(r, q_min, q_max)
bias = clip(Kp * (r - b), -T, T)
tau = clip(Kp * (b - q) - Kd * dq + bias, -T, T)
```

复现 3 种处理的四级阶梯对照，保持权重、地形、初始姿态、动作历史和指令不变。

```bash
for mode in reference limited compensated; do
    python -m deploy.sim2sim --targets "$mode" --stairs 4 --rise .10 --output "outputs/drive_audit/stairs10/$mode"
    python -m deploy.sim2sim --targets "$mode" --stairs 4 --rise .15 --output "outputs/drive_audit/stairs15/$mode"
    python -m deploy.sim2sim --targets "$mode" --stairs 4 --rise .15 --command .8 0 0 --output "outputs/drive_audit/fast15/$mode"
done
```

下表为每种设置各一次 8 秒 CPU 闭环仿真。每行以同一时刻的原始策略骨盆位置为基准，取 400 个策略步中三维欧氏距离的最大值。零指令使用 `--command 0 0 0`，摇杆演示沿用第 3.1 节。

| 场景 | 直接裁剪最大轨迹差 | 加入补偿最大轨迹差 |
|---|---:|---:|
| 平地零指令 | 0 | 0 |
| 平地前进 0.6 m/s | 6.63 cm | < 0.001 cm |
| 摇杆演示 | 5.14 cm | < 0.001 cm |
| 10 cm 楼梯，指令 0.6 m/s | 97.24 cm | < 0.001 cm |
| 15 cm 楼梯，指令 0.6 m/s | 54.85 cm | < 0.001 cm |
| 15 cm 楼梯，指令 0.8 m/s | 49.62 cm | 9.31 cm |

`summary.json` 的 `drive` 字段给出同状态下的力矩差。每一步只实际运行选定驱动，另外两种用相同的当前角度和速度计算。三次独立闭环才用于比较轨迹。快走上楼的补偿实验中，左踝俯仰有两个物理步的力矩误差超过 0.000001 N·m，最大 4.14 N·m。保留偏置上限。以上结果只衡量与参考仿真的一致性。

`rollout.npz` 的 `drive_q_sdk`、`drive_dq_sdk`、`tau_raw_pd`、`tau_reference`、`tau_limited`、`tau_compensated` 和 `tau_applied` 按 [策略步, 物理子步, SDK 关节] 排列。最后一项来自 MuJoCo 的 `qfrc_actuator`，不含接触力和限位约束力。`bias_nm_sdk` 按 [策略步, SDK 关节] 排列。可参考 [MuJoCo 仿射驱动模型](https://mujoco.readthedocs.io/en/stable/computation/index.html#actuation-model) 和 [力矩限制](https://mujoco.readthedocs.io/en/stable/modeling.html#force-limits)。

### 3.4 可选的 SDK2 离线消息格式检查

本项需要完整仓库、G1 模型、C++17 和 Unitree SDK2 C++。环境变量 `SDK` 指向本地 SDK2 根目录。以下为 Linux x86_64 示例，先完成第 3.3 节仿真。

```bash
set -o pipefail
LIB="${SDK:?请先设置 SDK}/thirdparty/lib/x86_64"
g++ -std=c++17 -O2 stepjepa/tests/sdk2_roundtrip.cpp \
  -I"$SDK/include" -I"$SDK/thirdparty/include" -I"$SDK/thirdparty/include/ddscxx" \
  -L"$SDK/lib/x86_64" -L"$LIB" -lunitree_sdk2 -lddscxx -lddsc -pthread \
  -o outputs/drive_audit/sdk2_roundtrip
PYTHONPATH=. python stepjepa/tests/sdk2_samples.py outputs/drive_audit/*/compensated/rollout.npz | \
  LD_LIBRARY_PATH="$LIB:${LD_LIBRARY_PATH:-}" outputs/drive_audit/sdk2_roundtrip
```

工具仅在进程内检查 HG LowCmd 的 CDR 编解码，29 个关节按 SDK 顺序填入测试数值，最后 6 个槽位、全部模式字段和 CRC 保留初始零值。没有创建 DDS 节点。输出报告帧数和四项 float32 转换误差。该检查无法验证实机 PR 关节映射、CRC、控制权、网络时延、物理限位或掉线行为。Orin 只读包不包含这些控制和编解码测试。

## 4. 现在就准备好 Orin 部署包

在工作站仓库根目录执行。默认打包仓库附带的完整样例，无需运行第 3 节。

```bash
bash deploy/package_orin.sh
tar -tzf outputs/stepjepa_orin.tar.gz | head -25
(cd outputs && sha256sum stepjepa_orin.tar.gz > stepjepa_orin.tar.gz.sha256)
```

包含只读脚本、4 个策略相关推理文件、速度估计权重、中英文手册、样例和文件校验清单。包内没有优化器、MuJoCo 机器人模型、ROS 环境或 Python 解释器。若要换成你生成的轨迹，使用 `bash deploy/package_orin.sh outputs/stairs15 outputs/local_test.tar.gz`。

**机器人不在身边，可以在电脑上模拟一次解包验收。**

```bash
CHECK_DIR=$(mktemp -d)
tar -xzf outputs/stepjepa_orin.tar.gz -C "$CHECK_DIR"
(
  cd "$CHECK_DIR/stepjepa_orin" || exit 1
  sha256sum -c SHA256SUMS
  python -m deploy.replay sample --device cpu
  python -m deploy.orin_shadow --help
)
```

所有文件显示 OK，回放完成且能列出参数即可。现在可以停在这里。将 `outputs/stepjepa_orin.tar.gz` 和同名 `.sha256` 文件一并保存。

## 5. 拿到 Orin 后先离线验收

### 5.1 查看电脑上操作

确认 Orin 已按实验室既有流程开机，头部相机保持原装接线。使用授权的有线网络或局域网连接 Orin。先确认主机名、IP、登录账号和 SSH 指纹。以下示例中的账号与地址要换成实际值。只读检查不需要切换运动控制模式。

```bash
# 工作站，当前目录仍是 StepJEPA
read -rp '请输入 Orin 的 用户名@IP 地址: ' ORIN
ssh "$ORIN" 'hostname && uname -m && df -h "$HOME"'
scp outputs/stepjepa_orin.tar.gz outputs/stepjepa_orin.tar.gz.sha256 "$ORIN:~/"
ssh "$ORIN"
```

若 Orin 只在实验室内网可达，先把两个文件下载至查看电脑，再由该电脑执行 `scp`。修改源路径以匹配文件所在目录。

### 5.2 Orin 上操作

```bash
cd "$HOME"
sha256sum -c stepjepa_orin.tar.gz.sha256
RUN_DIR=$(mktemp -d "$HOME/stepjepa-check.XXXXXX")
tar -xzf stepjepa_orin.tar.gz -C "$RUN_DIR"
cd "$RUN_DIR/stepjepa_orin"
pwd
sha256sum -c SHA256SUMS
```

校验失败先停止并重新传输。记下 `pwd` 的绝对路径，重连 SSH 后需要回到这个目录。每次使用新解压目录可以避免混用不同版本的脚本与权重。

```bash
uname -m
cat /etc/nv_tegra_release
dpkg-query -W nvidia-jetpack || true
ls /opt/ros
python3 -V
python3 - <<'PY'
import sys, torch, numpy, scipy, cv2
print("Python", sys.executable)
print("Torch", torch.__version__, "CUDA build", torch.version.cuda)
print("CUDA available", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
print("NumPy / SciPy / OpenCV", numpy.__version__, scipy.__version__, cv2.__version__)
PY
```

预期架构为 `aarch64`。优先使用机载已有且与 ROS 2 Python 版本一致的环境。若缺 CUDA PyTorch，记录 JetPack/L4T 与 Python 版本，按 [NVIDIA Jetson PyTorch 安装说明](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) 选择对应包。避免用桌面版 pip 命令覆盖厂商环境。若只有系统 Python 缺 NumPy、SciPy 或 OpenCV，可先检查 `apt-cache policy python3-numpy python3-scipy python3-opencv`，确认兼容后按实验室的软件管理方式安装。没有 JetPack 元包时保留 L4T 版本信息。

```bash
set -o pipefail
python3 -m deploy.replay sample --device cpu | tee replay_cpu.log
python3 -m deploy.replay sample --device cuda:0 | tee replay_cuda.log
```

先确认两次都读到 400 帧，再看误差和耗时。若 CPU 通过但 CUDA 失败，检查 Torch 的 CUDA 支持及 `deploy/stepjepa/weights/bev_sru_cuda.ts`。保留完整错误信息。若耗时接近或超过 20 ms，先排查机载负载和温度。不能据此声称实现 50 Hz 实时闭环。

## 6. 确认 ROS 2、G1 和相机话题

默认使用 ROS 2 接收关节和 IMU。如果直接使用 SDK2 接收，请先看第 6.4 节。

### 6.1 Orin 上准备两个终端

每个 ROS 终端都需要加载相同的 ROS 2 与宇树消息环境。优先使用实验室已验证的启动脚本。下面以已经配置过的 `~/unitree_ros2/setup.sh` 为例。若脚本尚未配置，先核实它使用的 ROS 发行版、工作空间与 DDS 网卡，不能直接照抄其他机器的网卡名。

```bash
ip -br addr
# 仅在该脚本确实属于本机已配置环境时执行
source "$HOME/unitree_ros2/setup.sh"
echo "$ROS_DISTRO" "$RMW_IMPLEMENTATION" "${ROS_DOMAIN_ID:-0}"
ros2 pkg prefix unitree_hg
ros2 interface show unitree_hg/msg/LowState
python3 - <<'PY'
import rclpy, torch, cv2, numpy, scipy
from sensor_msgs.msg import Image, CameraInfo
from unitree_hg.msg import LowState
from nav_msgs.msg import Odometry
print("ROS and inference imports OK", torch.cuda.is_available())
PY
ros2 topic list -t
```

若缺少工作空间，先参照 [宇树 ROS 2 工程](https://github.com/unitreerobotics/unitree_ros2) 配置与设备匹配的消息和 DDS 网络。必须在同一 Python 环境中导入 ROS 消息与模型依赖。仅装 SDK2 Python 不能替代此入口使用的 ROS 消息包。

### 6.2 确认头部深度源

检查现有驱动。若已有深度和 CameraInfo 发布者，沿用它，避免重复打开同一相机。若没有，先查看 `lsusb`、`ls /dev/video*` 和 `ros2 node list`。使用该头部相机与本机固件对应的驱动。如果已确认是 RealSense，且安装了 ROS 2 的 `realsense2_camera` 包，可在独立终端检查并按需启动。

```bash
ros2 pkg prefix realsense2_camera
ros2 launch realsense2_camera rs_launch.py --show-args
# 仅在没有现有驱动、且本机 launch 支持这些参数时启动
ros2 launch realsense2_camera rs_launch.py enable_depth:=true enable_color:=false
```

驱动窗口保持运行，另开终端继续。不要默认头部原装相机一定使用上述驱动或话题名。程序直接读取原生校正深度，不需要 RGB、点云或分割结果。

### 6.3 用真实话题替换下列默认值

```bash
LOW=/lowstate
DEPTH=/camera/camera/depth/image_rect_raw
INFO=/camera/camera/depth/camera_info
ODOM=/odom

ros2 topic info "$LOW" --verbose
ros2 topic info "$DEPTH" --verbose
ros2 topic info "$INFO" --verbose
ros2 topic echo "$LOW" --once --field mode_pr
ros2 topic echo "$DEPTH" --once --no-arr
ros2 topic echo "$INFO" --once
```

逐个执行 `ros2 topic hz "$LOW"` 和 `ros2 topic hz "$DEPTH"`，运行数秒后用 Ctrl+C 结束。不同 ROS 发行版命令选项可能不同，可用 `ros2 topic echo --help` 核对。检查以下内容。

| 检查项 | 预期值与处理 |
|---|---|
| 关节 | `unitree_hg/msg/LowState`，G1 29 自由度，PR 关节坐标，`mode_pr=0`。按宇树索引读取前 29 项。不能只根据消息数组长度认定机型 |
| IMU | 确认 `imu_state` 的安装坐标与骨盆一致，姿态为 WXYZ，角速度单位 rad/s。若来源是躯干 IMU，需先按实际安装和腰部运动进行换算 |
| 深度 | `sensor_msgs/msg/Image`，已校正的光轴深度。支持 `16UC1` 毫米或 `32FC1` 米。核对驱动深度单位，不能用伪彩图或视线距离代替 |
| 内参 | `sensor_msgs/msg/CameraInfo`，与深度宽、高、`frame_id` 一致，矩阵 P 的 fx、fy 为正。默认按原生深度光心处理 |
| 时间 | 相机、里程计和 Orin 必须处在同一 ROS 时间基准。LowState 没有标准消息头，这里使用本机接收时刻近似关节采样时刻 |

静止模式只需要前三个话题，缺少 `/odom` 可以先做第 7 节。相机帧率低于 50 Hz 时可能连续使用同一帧。策略按 50 Hz 调度不代表相机也采到了 50 个独立画面。

### 6.4 可选的 SDK2 直接读关节和 IMU

默认仍使用 ROS 2 的 `/lowstate`。已有稳定 ROS 状态源时不用更换。若希望直接验证 G1 与 Orin 之间的 SDK2 通路，可以选此入口。它只替换关节和骨盆 IMU 的来源。头部深度、内参、运动里程计及可选摇杆仍按原有 ROS 2 路径处理。此时可跳过第 6.1–6.3 节中仅涉及 `unitree_hg` 和 `$LOW` 的 ROS 检查。

**先核实硬件。** 只适用于已经确认的 G1 29 自由度 PR 配置。消息有 35 个槽位，不足以证明当前机器人具备 29 个可用关节。核实当前固件的关节索引、IMU 安装方向、机器人网卡与网络隔离，现场只能有一个目标机器人的状态源。接收器固定订阅 DDS domain 0 的 `rt/lowstate`。不获取控制权，不修改运动模式，不发布电机指令。机载打包只带接收器源码，SDK 和可执行文件需要在 Orin 本机准备。

**编译接收器。** 使用与机器人匹配的 [Unitree SDK2 C++ 源码](https://github.com/unitreerobotics/unitree_sdk2)。以下命令在解压后的 `stepjepa_orin/` 根目录执行。将 `SDK` 改为已有源码的绝对路径。若需要获取源码，可在核对版本后用 `git clone https://github.com/unitreerobotics/unitree_sdk2.git "$HOME/unitree_sdk2"`。工作站 x86_64 上构建的二进制不能复制到 Orin。

```bash
SDK="$HOME/unitree_sdk2"
uname -m
cmake --version
test -e "$SDK/include/unitree/idl/hg/LowState_.hpp"
test -e "$SDK/lib/$(uname -m)/libunitree_sdk2.a"
cmake -S deploy/sdk2 -B outputs/sdk2 -DSDK2_ROOT="$SDK" -DCMAKE_BUILD_TYPE=Release -DSTEPJEPA_LOOPBACK=OFF
cmake --build outputs/sdk2 --target stepjepa_state -j2
ldd outputs/sdk2/stepjepa_state | grep -E 'ddsc|not found'
```

需要 CMake 3.16 以上及 C++17。若 `ldd` 出现 `not found`，先修复 SDK 库路径。编译结果引用该 SDK 的本机架构动态库，移动 SDK 目录后重新配置并构建。

**只检查状态通路。** 现场确认机器人处于稳定静止状态。在 `ip -br addr` 中查找接入机器人网络的真实网卡名。这里不预设网卡。此步不依赖 ROS、PyTorch 或相机，只需要 Python、NumPy 和已编译的接收器。

```bash
ip -br addr
read -r -p 'G1 network interface: ' IFACE
set -o pipefail
python3 -m deploy.sdk2_state --interface "$IFACE" --seconds 15 2>&1 | tee sdk2_state.log
```

检查 `READ ONLY`、`frames`、`tick`、`machine` 和 `pipe_delay_p95_ms`。最后一个数只计算最近最多 2000 个有效状态从本机 SDK 回调到 Python 接收的管道延时，不含网络传输、推理与电机响应。保存日志时一并记录机器人固件、SDK 版本和实际网卡。

| 提示 | 下一步 |
|---|---|
| `No LowState received in 10 s` | 核查网卡、domain 0、目标设备和网络。不要让程序自动切换网卡 |
| `bad_crc` | 核查 HG 消息版本、SDK 与固件，保留报错。不要跳过校验 |
| `not_PR`、`machine_changed` | 核实关节模式及状态来源，排查多设备混流 |
| `duplicate_or_old_tick` | 核查时序、重启、状态发布者。正常 32 位 tick 回绕已处理 |
| `invalid_joint`、`invalid_gyro`、`invalid_quaternion` | 先检查传感器数据与坐标配置 |
| `timeout`、`interrupted`、`stalled` | 检查网络掉线、系统调度及 Python 消费延迟。排除问题后手动重启 |

**接入原有静止影子推理。** 前一步结束后，加载第 6 节 ROS 环境并确认 `DEPTH`、`INFO`、`IFACE`。保持 ROS 使用系统时钟，禁用仿真时间。原始相机画面及内参必须已经发布。

```bash
python3 -m deploy.orin_shadow --stationary --sdk2-interface "$IFACE" \
  --depth "$DEPTH" --info "$INFO" --device cuda:0 --view --port 8765 --seconds 60 \
  2>&1 | tee sdk2_stationary.log
```

按第 7.2 节查看网页。第 8–9 节也可以把 `--lowstate "$LOW"` 替换为 `--sdk2-interface "$IFACE"`，二者互斥。运动状态下需要实测的头部外参，默认还需骨盆里程计。无里程计的只读实验见第 9 节。SDK2 的 `tau_est` 是反馈字段，不参与策略推理。

接收器按本机单调时钟标记到达时间，Python 扣除管道延时后对齐 ROS 时间。该时间只能近似关节采样时刻。影子推理仍要求最近状态不超过 20 ms，曝光附近状态相差不超过 12 ms。连续 250 ms 无有效状态、数据损坏或读进程异常时，SDK2 路径退出并需要手动排查。退出影子推理不会停止任何外部控制器。

**工作站可选回环。** 以下只适用于完整仓库。在独立的工作站进程中构建测试程序。程序固定使用本机 `lo`、DDS domain 137 和按进程隔离的测试话题。状态与测试命令在同一参与者内回环，所有命令槽位保持禁用，不会使用实际电机话题。

```bash
cmake -S deploy/sdk2 -B outputs/sdk2 -DSDK2_ROOT="$SDK" -DCMAKE_BUILD_TYPE=Release -DSTEPJEPA_LOOPBACK=ON
cmake --build outputs/sdk2 -j2
PYTHONPATH="$PWD/stepjepa:$PWD" python -m unittest discover -s stepjepa/tests -p test_sdk2_bridge.py -v
```

确认输出包含 `400 pairs`，不能只看末行的 OK，未构建测试程序时此项会跳过。使用样例的关节和 IMU 经 SDK2 回环，同时从同一记录读取深度与骨盆速度，重新计算 400 帧策略动作。此项没有测量跨机器网络或 Orin 实时性。与第 3.4 节不同，本项校验 SDK2 状态和测试命令的 CRC。校验规则依据[宇树 G1 官方示例](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/g1/low_level/g1_dual_arm_example.cpp)，无需运行该示例。

## 7. 静止实机检查与远程看图

### 7.1 Orin 上启动

由现场人员按既有流程确认机器人处于稳定静止状态。准备一块已知高度的台阶或平台供观察，保持机器人不动。相机能看到平台上下两层即可。运行命令前回到第 5 节解压目录，并加载第 6 节的环境变量。

```bash
pwd
ls deploy/orin_shadow.py
set -o pipefail
python3 -m deploy.orin_shadow --stationary --device cuda:0 --view --port 8765 \
  --depth "$DEPTH" --info "$INFO" --lowstate "$LOW" \
  --seconds 60 2>&1 | tee stationary.log
```

本版本默认用独立传感器桥接收 ROS 话题，网页诊断默认关闭；上面的 `--view` 只用于第 7.2–7.3 节看图。连续运行时去掉 `--view` 和 `--port`，可避免显示开销。`--no-bridge` 仅用于排查，高频消息会与推理争用 Python GIL。

第一次观察限制为 60 秒。去掉 `--seconds 60` 可持续运行至 Ctrl+C。无实测外参时程序会提示使用训练标称值。静止模式将骨盆线速度和假想速度指令设为零。检测到关节速度绝对值大于 0.3 rad/s 或角速度范数大于 0.15 rad/s 会暂停采样。它不能识别所有形式的运动。

### 7.2 查看电脑上打开浏览器

另开查看电脑终端，保持 SSH 隧道运行。若是新窗口，重新输入之前的账号和地址。

```bash
read -rp '请输入 Orin 的 用户名@IP 地址: ' ORIN
ssh -o ExitOnForwardFailure=yes -N -L 8765:127.0.0.1:8765 "$ORIN"
```

在查看电脑访问 `http://127.0.0.1:8765/`。服务只监听 Orin 本机回环地址。若本机 8765 已占用，仅把 `-L` 后第一个端口改为 8766，然后访问本机 8766。网页约每秒请求 8 次图像，和策略频率不同。显示 `No fresh samples` 或图像变暗表示没有新结果可用。

### 7.3 怎样读图

- **Optical depth** 是实际进入模型的 18×32 图像。输入先按 CameraInfo.P 重采样到训练视角 36×64，再裁去上方 18 行及左右各 16 列，做 3×3 高斯滤波，按 2.5 m 归一化。不要在相机驱动端重复裁剪。
- **Projected height** 是深度反投影。灰格表示没有有效观测。机器人手臂、膝盖等近景也可能进入深度画面。
- **Reconstructed height** 是模型估计，包含视觉盲区的补全。与投影图共享色标。高度以躯干局部地图原点为零，平地通常为负值。比较两个水平踏面的高度差，避免拿地面绝对值与零比较。
- **Support probability** 是支撑概率。标号 1、2 是 FPM 给出的两个预测落脚点，超出局部地图时不画圆点。它们不能当作真实足端接触测量。
- 地图上方为前，左侧为左，每格 5 cm。白箭头在躯干原点。局部网格前后范围为 −0.30 至 +0.80 m，左右约 ±0.50 m。5 cm 是水平格距，不代表垂直误差。

等历史窗口填满约 0.7 秒，先看平地是否持续倾斜，再看已知台阶在前方的位置和上下层高度差。需要保存当前网页图时，另开 Orin 终端执行下列命令。

```bash
curl --noproxy '*' --fail http://127.0.0.1:8765/frame.jpg -o stationary.jpg
```

网页只提供最新图像。截图用于定性检查，不能从配色精确读出厘米级误差。

## 8. 核对原装头部相机外参

相机内参来自 CameraInfo，外参需要现场核对。原装相机的实际安装误差、固件和光心坐标均未在服务器上确认。训练标称值相对 `torso_link` 的平移约为 (0.04880, 0.01000, 0.43780) m，俯角约 48°，只可作为量级参照。

1. 从深度图消息的 `header.frame_id` 取得深度光学坐标系名称。避免把外壳坐标系或彩色光心当作深度光心。
2. 在已加载 TF 的 Orin 终端查从深度光学系到躯干的变换。下面的第二个名字按现场输出替换。
3. 确认 TF 来源。若只是标称 URDF 或 TF 树不完整，需要用机器人已标定的安装变换或先做相机外参标定。平地和台阶检查只能发现明显错误，无法单独求得完整外参。

```bash
ros2 topic echo "$DEPTH" --once --field header
ros2 run tf2_ros tf2_echo torso_link camera_depth_optical_frame
```

这里的顺序表示把相机光学系中的点转换到 `torso_link`。记录 Translation（米）和 Quaternion（xyzw），然后按 Ctrl+C。若得到的是反向变换，必须先对整个刚体变换求逆。若给出的已经是相机 FLU 到躯干的变换，直接按下面的 JSON 字段保存，不要再做光学换轴。

### 从 ROS optical 转换为 FLU

ROS optical 为右、下、前，模型相机为前、左、上。需要将旋转矩阵右乘一次换轴矩阵，平移仍是同一光心在躯干系中的位置。下面程序在当前目录创建 `head_measured.json`，已有同名文件时会拒绝覆盖。输入数字以空格分隔，使用核对过的外参。

```bash
read -rp '深度光心相对 torso_link 的 x y z，单位 m: ' XYZ
read -rp 'optical 到 torso_link 的四元数 x y z w: ' XYZW
python3 - "$XYZ" "$XYZW" <<'PY'
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
xyz = np.asarray(sys.argv[1].split(), dtype=float)
xyzw = np.asarray(sys.argv[2].split(), dtype=float)
if xyz.shape != (3,) or not np.isfinite(xyz).all():
    raise ValueError("Expected three finite translations in metres")
if xyzw.shape != (4,) or not abs(np.linalg.norm(xyzw) - 1) < 0.02:
    raise ValueError("Expected a normalized ROS quaternion in XYZW order")
optical_from_flu = np.array([[0,-1,0],[0,0,-1],[1,0,0]])
torso_from_flu = Rotation.from_quat(xyzw) * Rotation.from_matrix(optical_from_flu)
data = dict(xyz=xyz.tolist(), wxyz=np.roll(torso_from_flu.as_quat(), 1).tolist())
print("Forward axis in torso", torso_from_flu.apply([1,0,0]))
print(json.dumps(data, indent=2))
with open("head_measured.json", "x") as f:
    json.dump(data, f, indent=2)
PY
```

确认相机前向轴在躯干坐标中与实际镜头方向一致。对于朝前下方的相机，通常前向分量为正、竖直分量为负。符号合理也不能替代实际标定。再次静止观察。

```bash
python3 -m deploy.orin_shadow --stationary --head head_measured.json \
  --depth "$DEPTH" --info "$INFO" --lowstate "$LOW" --device cuda:0 --seconds 60
```

程序用腰部 yaw、roll、pitch 关节与骨盆姿态计算躯干方向。相机外参应固定在躯干，不要在配置里手动叠加当前腰部角度或机器人世界位姿。

## 9. 运动状态下的影子推理

完成静止检查和外参核对，确认机器人由独立控制器管理后，才观察运动数据。下面两条路径互斥，不自动回退。两者都没有电机发布器。完整仓库中的吊架控制原型也可选择 GRU，默认仍使用外部里程计。详见 `deploy/G1_RIG_zh.md`。本手册中的影子程序始终只读。

**没有里程计时的实验路径**

`deploy/velocity.pt` 在 MuJoCo 上用监督学习训练，只估计骨盆刚体质心在骨盆轴下的三维线速度，不提供位置或完整里程计。估计器使用 50 Hz 的骨盆角速度、重力方向、加速度计比力及 29 个关节的位置与速度。输入不含策略动作、速度命令、相机或接触真值。SDK2 读取器要按 6.4 节重编以输出 SJ2。旧 SJ1 数据只能用于原有检查，缺少加速度时不会填零。

先在机器人确定静止时单独检查，`IFACE` 使用第 6.4 节核实的接口。此步无需 ROS、相机或外参。先确认固件提供的是骨盆 IMU，四元数为 WXYZ，角速度为 rad/s，比力为 m/s²，水平静止时约 [0, 0, 9.81]。该脚本只接收数据，结束接收后才计算估计值。

```bash
python3 -m deploy.sdk2_state --interface "${IFACE:?set IFACE}" --seconds 15 \
  --rest-model deploy/velocity.pt
```

记录三轴速度中位数和速度模长 P95（丢弃开头 1 秒）。静止时应接近零。加速度残差是比力与预期静止比力之差的模长中位数。大于 1 m/s²、时序异常或明显运动会报错，这些是排查门限。检查通过只表明当时数据符合基本假设。它不能检出所有轴向错误、打滑或运动时偏差。

随后按第 6 节加载 ROS 和相机。实际测量的外参文件沿用第 8 节，CSV 必须是新文件。

```bash
python3 -m deploy.orin_shadow --head head_measured.json \
  --sdk2-interface "${IFACE:?set IFACE}" --depth "$DEPTH" --info "$INFO" \
  --velocity-model deploy/velocity.pt --velocity-csv velocity_check.csv \
  --device cuda:0 --seconds 60
```

也可将 SDK2 参数换为 `--lowstate "$LOW"`，需要 ROS LowState 含 accelerometer。不要同时指定 `--stationary` 或 `--odom`。CSV 的时间是 LowState 在本机的接收时刻（ROS 时钟），后面是 vx、vy、vz 和重置次数。运动中应与独立参考系统同步对照，包括起停、转向、上下台阶和打滑。若参考系统给出骨盆原点在骨盆轴下的速度，先用 `v_com = v_origin + omega × r_com` 换到同一点，仿真中 r_com 约为 [0, 0, −0.07605] m，实物需核实。模型输出已经在质心处，不能再补一次。不得把估计值冒充骨盆原点里程计发布。尚未完成实机精度或稳定性验证。

**默认外部里程计路径**

以下命令沿用原有骨盆原点速度约定。

```bash
ros2 topic info "$ODOM" --verbose
ros2 topic echo "$ODOM" --once
ros2 topic hz "$ODOM"
```

确认类型为 `nav_msgs/msg/Odometry`。`twist.twist.linear` 应为骨盆原点的线速度，以骨盆坐标表达，单位 m/s。核查 `child_frame_id`、轴向和时间戳。若速度来自世界系或安装在相机位置的里程计，应由上游完成旋转及原点变换。改 `--pelvis-frame` 只改变检查的名字，不转换速度。

```bash
set -o pipefail
python3 -m deploy.orin_shadow --head head_measured.json \
  --depth "$DEPTH" --info "$INFO" --lowstate "$LOW" \
  --odom "$ODOM" --pelvis-frame pelvis --device cuda:0 \
  --command 0.3 0 0 --view --port 8765 --seconds 60 2>&1 | tee moving_shadow.log
```

`--command` 的顺序为前向速度、左向速度、偏航角速度，单位为 m/s、m/s、rad/s。命令仅供推理，默认是零。上一帧动作由影子策略自身缓存，和实际在用的控制器可能不同。运动画面可用于检验地形是否随姿态产生畸变，无法判断该策略驱动实机时会不会摔倒。

### 9.1 可选的遥控器输入

这条路径仿照 Instinct Onboard 的 G1 Parkour 接口读取 [宇树 WirelessController 消息](https://github.com/unitreerobotics/unitree_ros2/blob/master/cyclonedds_ws/src/unitree/unitree_go/msg/WirelessController.msg)。只读程序没有控制权，**宇树原厂控制器或其他订阅者仍可能响应同一只遥控器并驱动机器人**。程序不会拦截这些动作，也没有设置启停按键。现场未确认独立控制器状态前，不要用真实机器人试摇杆。优先使用离线演示。

#### 第一步 · 在没有机器人时核对方向和数值

在仓库根目录或解压后的 `stepjepa_orin/` 目录执行。这里仅使用 Python 标准库，不连接 ROS、相机或机器人，也不运行策略。

```bash
python3 -m deploy.joystick --demo
```

输出中的 L 是原始左杆 (lx, ly)，Rx 是原始右杆横轴。后面三个数是给模型的速度条件。依次核对下面五行。

| 演示 | 输入 (lx, ly, rx) | 预期输出 (vx, vy, wz) | 含义 |
|---|---|---|---|
| center | (0, 0, 0) | (0, 0, 0) | 回中 |
| forward | (0, 0.55, 0) | (0.50, 0, 0) | 直行 |
| left | (−1, 0, 0) | (0, 0.20, 0) | 左移 |
| turn right | (0, 0, 1) | (0, 0, −1) | 右转 |
| back | (0, −1, 0) | (0, 0, 0) | 不请求倒退 |

如果提示找不到 `deploy.joystick`，确认 `pwd` 和 `ls deploy/joystick.py`。旧的压缩包不含遥控器入口，请在更新后的仓库执行第 4 节打包步骤，再按第 5 节解压到新目录。

#### 第二步 · 只检查 Orin 收到的遥控器消息

在已加载宇树 ROS 2 环境的终端执行，见第 6.1 节。此步骤无需相机、模型或里程计。G1 本体状态使用 `unitree_hg`，遥控器单独使用 `unitree_go`。

```bash
ros2 topic list -t | grep -i wireless
ros2 interface show unitree_go/msg/WirelessController
python3 -c 'from unitree_go.msg import WirelessController; print(WirelessController)'
JOY=/wirelesscontroller
ros2 topic info "$JOY" --verbose
ros2 topic echo "$JOY" --once --qos-reliability best_effort
python3 -m deploy.joystick --topic "$JOY"
```

实际话题名不同时修改 `JOY`。确认消息类型、发布者数量及回中时的轴值。最后一个命令每秒打印约 10 次最新输入，Ctrl+C 退出。程序不通过 LowState 猜测遥控器字节布局。没有合适的独立话题时，仍可使用第 9 节的固定指令验证模型。

#### 第三步 · 将实时摇杆送入影子策略

先按第 7–9 节完成静止检查、相机标定、里程计核对和固定指令测试。结束上一次影子进程，避免端口冲突。以下命令从 Orin 部署包根目录运行，若更换过话题名或骨盆帧名，请替换对应参数。省略 `--joystick` 后的话题名时默认为 `/wirelesscontroller`。该选项与 `--command`、`--stationary` 互斥。

```bash
set -o pipefail
python3 -m deploy.orin_shadow --head head_measured.json \
  --depth /camera/camera/depth/image_rect_raw --info /camera/camera/depth/camera_info \
  --lowstate /lowstate --odom /odom --pelvis-frame pelvis --device cuda:0 \
  --joystick /wirelesscontroller --view --port 8765 --seconds 60 2>&1 | tee joystick_shadow.log
```

在查看电脑按第 7.2 节建立 SSH 隧道，访问 `http://127.0.0.1:8765/`。网页底部 SHADOW 行显示原始轴值、三维速度指令和 `Peak |action|`。最后一项是 29 维策略动作的最大绝对值，单位为策略单位。三个速度量是模型条件，不能当作实际速度。输入回中后，维持姿态等动作仍可能非零。

#### 映射规则与时间关系

| 输入 | 策略条件 | 范围 |
|---|---|---|
| 左杆前后 ly | 前推增加 vx，后拉只将 vx 清零 | 0 至 1 m/s |
| 左杆左右 lx | vy 取反向，左移为正 | ±0.2 m/s |
| 右杆左右 rx | wz 取反向，左转为正 | ±1 rad/s |

每步把同一组速度指令写入 99 维 Actor 状态的末三项和 70 维 FPM 状态的第 10–12 项。Actor 当步使用它，FPM 按运行时约定使用上一步缓存。无需手动额外延迟遥控器数据。

每轴先独立应用 0.10 死区，再将剩余行程线性映射到全范围。例如 ly=0.55 对应 vx=0.50 m/s。ry 和按键不参与推理。输入值越界、非有限、初次等待或超过 200 ms 未收到新消息时，本地影子推理暂停，有过有效推理时清空模型历史。该计时只反映本机收包间隔，无法检测上游持续重复发布旧值。暂停推理和摇杆回中都不能当作实机急停。

#### 遥控器排查

| 现象 | 操作 |
|---|---|
| `No module named unitree_go` | 在同一个终端核对工作空间与 Python。只安装 `unitree_hg` 不能提供该消息类型 |
| `Waiting for WirelessController` | 核对话题名、消息类型、发布者、DDS 网卡和域。用第二步的单条消息命令检查接收情况 |
| `Stale WirelessController stream` | 用 `ros2 topic hz /wirelesscontroller` 检查频率和最大间隔。若间隔常超过 0.2 秒，先检查发布端和调度 |
| `Expected joystick axes in [-1, 1]` | 核对消息数值和缩放，检查是否出现 NaN 或无穷值。不要把其他设备的整型轴值直接接入 |
| 能打印遥控器数据但网页无 SHADOW 行 | 确认正在运行的是带 `--joystick` 的新版程序。检查相机、LowState 和里程计是否都有效，第二步的终端工具本身不启动网页 |

### 9.2 日志判读

- `samples` 是推理成功的累计次数。每两秒大约新增 100 次对应接近 50 Hz。推理超出预算时处理频率会降低。
- `inference P95` 与 `depth age P95` 取最近最多 100 个成功样本。相机年龄为当前 ROS 时间减图像时间戳。实机不会再人为延迟一帧。
- `resets` 是重置历史的次数。有效输入中断或相邻推理起点间隔超过 35 ms 会重置。若持续增加，先检查传感器新鲜度、时间同步和机载负载。
- 深度使用曝光时刻附近的关节姿态，落脚点使用当前躯干变换。FPM 由运行时自动缓存上一步状态，调用者始终给当前状态。模型采用 8 帧历史、间隔 5 个决策步。在 50 Hz 下相邻样本相隔 100 ms，首末相距 0.7 s。

| 本版诊断程序的筛选条件 | 超出时的表现 |
|---|---|
| 深度年龄 ≤80 ms，当前关节年龄 ≤20 ms | 等待新数据并提示检查时钟 |
| 最近关节记录与曝光时间差 ≤12 ms | 拒绝本轮输入 |
| 运动模式里程计年龄 ≤60 ms | 等待里程计 |
| 任一最新输入超前本机 ROS 时间超过 2 ms | 拒绝本轮输入 |

这些是诊断程序的容差。满足条件仍需检查实际延迟和视角是否接近训练分布。尤其要注意帧重复、网络排队和 LowState 接收时间偏差。

## 10. 常见问题

| 现象 | 优先排查 |
|---|---|
| `No module named deploy` | 运行 `pwd` 和 `ls deploy`，回到仓库根目录或部署包根目录，再用 `python3 -m deploy.…` |
| `No module named fpm` 或 `gymnasium` | 完整测试需第 2.3 节的 PYTHONPATH 和 Gymnasium。机载回放不需要训练包 |
| 权重缺失或校验失败 | 完整仓库运行第 1.3 节，机载包运行 `sha256sum -c SHA256SUMS`，不要混用不同版本 |
| `rclpy`、`unitree_hg` 导入失败 | 在运行命令的同一终端重新加载 ROS 与宇树工作空间，检查 `which python3` 和 `ros2 pkg prefix unitree_hg` |
| `Waiting for depth, CameraInfo and LowState` | 用 `ros2 topic list -t` 和 `ros2 topic info --verbose` 逐个确认名字、类型、发布者和 QoS，检查 DDS 网卡、域、命名空间 |
| `Depth image and CameraInfo do not match` | 比对宽、高、光学 frame_id，确保同一相机、同一深度流 |
| `No depth in policy crop` | 检查镜头、量程、数据单位、有效视野以及是否使用了原生光轴深度 |
| `Check clock sync` 或重置频繁 | 核对相机时钟、`use_sim_time`、驱动时间戳、流频率和 CPU/GPU 负载，先找数据滞后的来源 |
| `Motion detected` | 确认实际静止。若正在运动，先准备合格的外参与里程计，避免强行使用静止模式 |
| 画面整片倾斜、落脚点左右反转 | 查 optical 与 FLU、xyzw 与 wxyz、安装方向、IMU 坐标系、腰部关节顺序和深度时间对应 |
| `Missing or stale pelvis odometry` | 查里程计发布者、时间和速度参考系。不要用全零速度伪装运动输入 |
| 网页打不开 | 确认命令含 `--view`；先用下方 GET 命令确认 Orin 本机服务。检查 SSH 端口转发、本地端口冲突及 60 秒试运行是否已结束 |
| 视频无编码器或 EGL 初始化失败 | 先去掉 `--video` 和 `--scene` 生成静态地图。前者需 OpenCV 的 mp4v 编码支持，后者需可用 OpenGL 后端 |

在 Orin 或已建隧道的电脑上检查网页，若改了本地端口需要相应替换。

```bash
curl --noproxy '*' -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8765/
curl --noproxy '*' -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8765/frame.jpg
```

首页 200 表示服务启动。图片 200 表示有新帧，503 表示尚未得到有效帧或上一帧距今超过 0.6 秒。

## 11. 结束与复现实验

1. 在影子推理窗口按 Ctrl+C，或等设定时间结束。该操作只停止本程序，机器人已有控制器仍按自身流程工作。
2. 关闭本次新开的 SSH 隧道。若为本次检查单独启动了相机驱动，确认没有其他使用者后再关闭。不要关闭原有机器人服务。
3. 保存本次 Git 提交号、部署包 SHA256、Orin 型号与 JetPack、PyTorch 版本、实测外参、各话题频率、截图以及下列记录。分享前删除主机名、IP 等不必要信息。

```text
日期与设备
Git 版本与包校验值
回放帧数 / CPU 和 CUDA 最大动作差 / 推理 P50 与 P95
深度格式、单位、帧率、光学 frame_id
LowState 模式、IMU 安装位置、关节接收频率
里程计 child_frame_id、速度单位与延迟
静止与运动观察时长 / samples / resets / depth age P95
平地倾斜、已知踏面高度差、盲区补全与落脚点观察
异常日志及对应时刻
```

此阶段的交付物是可复查的传感器、坐标和运行时记录。电机接管、实机保护、控制器切换和带保护的闭环试验需要单独设计与验证。

### 接口参考

- [宇树 G1 低层示例中的关节索引与 PR 坐标](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/low_level/g1_low_level_example.py) 用于核对索引。只读部署不需要运行该控制示例。
- [LowState 消息定义](https://github.com/unitreerobotics/unitree_ros2/blob/master/cyclonedds_ws/src/unitree/unitree_hg/msg/LowState.msg) 与 [Odometry 坐标约定](https://github.com/ros2/common_interfaces/blob/humble/nav_msgs/msg/Odometry.msg)。
- [tf2_echo 的变换方向与四元数输出](https://github.com/ros2/geometry2/blob/humble/tf2_ros/src/tf2_echo.cpp) 与 [RealSense ROS 驱动](https://github.com/realsenseai/realsense-ros)。
