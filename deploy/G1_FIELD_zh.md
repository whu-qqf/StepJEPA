# StepJEPA 现场部署速查｜G1-29 与机载 Orin

适用于 29 自由度 PR 版 G1、原装头部深度相机、机载 Orin。按顺序执行，遇到异常先停在当前步骤。**本文所有命令均不向电机发送指令。** 完成后可以检查机载推理和传感器链路。带载控制另见第 7 节。

**从旧现场版本更新时**，支撑台的 Python 与 C++ 通信协议已升级为 G1PR2。须按 `deploy/G1_RIG_zh.md` 第 1 节重新编译整套原生程序。只更新 Python 或只编译下文的只读接收器都不足以运行支撑台。请保留现场实测配置，仓库不提供针对特定机器的关节限值。随附的 `deploy/head_g1_builtin.json` 是仿真标称值。

## 1. 出发前准备

训练服务器可以离线。Orin 需要通过本机网卡接收 G1 的 SDK2 数据，并能通过 ROS 2 读到深度图和内参。查看网页的笔记本只需能 SSH 登录 Orin。

- 选下面 **A 或 B** 获取源码。若现场网络不确定，出发前把 B 的两个文件复制到笔记本或 U 盘。
- 提前在 Orin 配好 JetPack、支持 CUDA 的 PyTorch、Python 3、NumPy、SciPy、OpenCV、ROS 2 和相机驱动。编译需 CMake 3.16 以上、C++17 编译器和构建工具。站立策略还需要 ONNX Runtime。备用包未包含这些环境依赖。
- 准备这台 G1 的相机标定或可核验的 TF、机身型号与 IMU 安装资料。没有实测外参时只做静止检查。
- 无需安装 Isaac Lab、MuJoCo 或 MANA。下文在 Orin 的 Bash 终端逐段运行。所有部署命令都从含 `deploy/` 的 StepJEPA 根目录执行。

### A. Orin 可访问 GitHub

首次使用时选一个空目录。已有同名仓库时请保留原目录和现场标定。

```bash
mkdir -p "$HOME/g1-field"
cd "$HOME/g1-field"
git clone --depth 1 --branch main https://github.com/whu-qqf/StepJEPA.git
git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2.git
git -C StepJEPA rev-parse HEAD
git -C unitree_sdk2 rev-parse HEAD
cd StepJEPA
```

记录这两个提交号。服务器完成回放和构建时使用 StepJEPA `98fc2e1`、SDK2 `b7fec60`。默认分支会更新，需要复现这两个版本时用 B。SDK2 还需与现场固件匹配。

### B. 现场无外网

本次准备的文件在训练服务器 `/workspace/StepJEPA/outputs/field-98fc2e1/`，可从同目录取得这份速查。以下命令假设已把压缩包和对应的 `.sha256` 放在 Orin 的 `~/g1-offline/`。在 Linux 本地磁盘解压，保留 SDK 的共享库软链接。若目录已经解压过，换一个新目录，避免覆盖标定。

```bash
cd "$HOME/g1-offline"
PKG=StepJEPA-G1-Orin-98fc2e1
sha256sum -c "$PKG.tar.gz.sha256" &&
  tar -xzf "$PKG.tar.gz" &&
  cd "$PKG" &&
  sha256sum --quiet -c SHA256SUMS &&
  cd StepJEPA
```

校验失败时重新传输。包内的 `../check.sh` 可在第 2 节加载 ROS 后用 `bash ../check.sh` 一次执行模型检查、CUDA 回放和只读编译。此脚本仅随本次备用包提供。Git 克隆直接按第 2–3 节操作。两种安装的回放路径都是 `deploy/sample`。另一个由 `deploy/package_orin.sh` 导出的精简只读包使用 `sample`，操作见 `deploy/G1_ORIN_zh.md` 第 5 节。

## 2. 在 Orin 检查运行环境

```bash
pwd
ls deploy/sample/rollout.npz deploy/velocity.pt deploy/stand_onboard.zip
uname -m
cat /etc/nv_tegra_release
ls /opt/ros
cmake --version
c++ --version
```

Orin 应显示 `aarch64`。按本机实际安装选择 ROS 2 发行版。若相机有单独的工作空间，在加载系统 ROS 后再加载它的 `install/setup.bash`。重新登录或打开新终端都需要重新加载环境。

```bash
read -rp '输入 /opt/ros 下的发行版目录名，例如 humble  ' DISTRO
source "/opt/ros/$DISTRO/setup.bash"
python3 - <<'PY'
import sys, torch, numpy, scipy, cv2, rclpy
from sensor_msgs.msg import Image, CameraInfo
print(sys.executable, torch.__version__, torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
print(torch.cuda.get_device_name(0))
PY
```

若 CUDA 不可用，按本机 L4T、JetPack 与 Python 版本核对 PyTorch，参见 `deploy/G1_ORIN_zh.md` 第 5 节。不要把训练服务器的虚拟环境或 x86 可执行文件复制到 Orin。

## 3. 离线回放和只读构建

此时无需连接机器人。先检查回放，再编译接收器。

```bash
set -o pipefail
RUN=$(mktemp -d "$HOME/stepjepa-check.XXXXXX")
echo "$RUN"
python3 -m deploy.replay deploy/sample --device cuda:0 | tee "$RUN/replay.json"
```

预期 `frames` 为 400，`mean_max_abs.action` 第二个数为最大绝对误差，应不超过 0.005。CUDA 失败时可用 `python3 -m deploy.replay deploy/sample --device cpu` 区分数据问题和 CUDA 问题。回放读取记录中的线速度，GRU 另在第 4、6 节检查。

```bash
SDK=$(realpath ../unitree_sdk2)
cmake -S deploy/sdk2 -B outputs/sdk2 -DSDK2_ROOT="$SDK" \
  -DCMAKE_BUILD_TYPE=Release -DSTEPJEPA_MOTION=OFF -DSTEPJEPA_LOOPBACK=OFF
cmake --build outputs/sdk2 --target stepjepa_state -j2
ldd outputs/sdk2/stepjepa_state
```

检查 `libddsc` 和 `libddscxx` 指向该 SDK 的 `aarch64` 目录，不能有 `not found`。若还要验证站立策略和遥控器映射，执行下列离线检查。站立模型加载成功时输出 `(128,)`，遥控器演示使用合成摇杆输入。

```bash
python3 -c 'from deploy.stand import Stand; print(Stand().latent.shape)'
python3 -m deploy.joystick --demo
```

## 4. 只读接收机器人状态并检查静止 GRU

确认机器人由独立机械装置可靠承重并静止。选择与 G1 本体通信的网卡。SSH 登录用的 Wi-Fi 网卡可能与它不同。

```bash
ip -br addr
read -rp '输入与 G1 本体通信的网卡名  ' IFACE
ip link show "$IFACE"
python3 -m deploy.sdk2_state --interface "$IFACE" --seconds 15 \
  --rest-model deploy/velocity.pt 2>&1 | tee "$RUN/rest.log"
```

检查 `READ ONLY`、`frames`、`machine` 和 `pipe_delay_p95_ms`。记录 `velocity_median_m_s` 和 `speed_p95_m_s`，静止时应接近零。若出现无有效帧、采样不规则或加速度残差错误，先按 `deploy/G1_ORIN_zh.md` 第 6.4、9 节排查。静止检查无法验证行走时的估速精度。

## 5. 相机与静止影子推理

```bash
ros2 topic list -t
DEPTH=/camera/camera/depth/image_rect_raw
INFO=/camera/camera/depth/camera_info
ros2 topic info "$DEPTH" --verbose
ros2 topic info "$INFO" --verbose
ros2 topic echo "$INFO" --once
ros2 topic hz "$DEPTH"
```

先把 `DEPTH`、`INFO` 改成实际的同一深度流话题。最后一条看几秒后按 Ctrl+C。无话题时先检查原厂相机驱动，已有发布者时避免重复启动。核对原生校正深度 `16UC1` 毫米或 `32FC1` 米，图像与内参的分辨率和光学坐标系必须一致。详见 `deploy/G1_ORIN_zh.md` 第 6.2–6.3 节。

```bash
python3 -m deploy.orin_shadow --stationary --sdk2-interface "$IFACE" \
  --depth "$DEPTH" --info "$INFO" --device cuda:0 --view --seconds 60 \
  2>&1 | tee "$RUN/stationary.log"
```

**此步强制线速度为零。** 未指定 `--head` 时用仿真标称外参，只用于初查。确认 `samples` 持续增加，关注 `resets`、`inference P95` 和 `depth age P95`。只有网页地址、一直等待同步或反复重置均需排查。

可在笔记本另开终端，执行以下命令后在浏览器打开 `http://127.0.0.1:8765/`。在影子进程运行期间核对深度、投影和重建高程是否连续刷新。

```bash
read -rp '输入 Orin 的 用户名@IP  ' ORIN
ssh -o ExitOnForwardFailure=yes -N -L 8765:127.0.0.1:8765 "$ORIN"
```

## 6. 用实测外参和 GRU 做完整影子推理

按 `deploy/G1_ORIN_zh.md` 第 8 节从实测 TF 生成 `head_measured.json`。程序读取深度相机 **FLU 到 torso_link** 的变换，平移 `xyz` 用米，四元数顺序为 `wxyz`。ROS optical 的 `xyzw` 需按该节转换。先用第 5 节命令加 `--head head_measured.json` 复核静止画面。

确认前一条影子进程已经退出。继续使用相同终端，保持机器人受支撑，先在静止状态下观察。

```bash
python3 -m deploy.orin_shadow --head head_measured.json \
  --sdk2-interface "$IFACE" --depth "$DEPTH" --info "$INFO" \
  --velocity-model deploy/velocity.pt \
  --velocity-csv "$RUN/velocity-$(date +%s).csv" \
  --device cuda:0 --view --seconds 60 2>&1 | tee "$RUN/gru-shadow.log"
```

线速度由 GRU 估计，表示骨盆质心在骨盆坐标轴下的三维速度。角速度直接来自骨盆 IMU。此命令无需 `/odom`，不能同时指定 `--stationary`。若省略 `--velocity-model` 且未指定静止模式，程序默认会等待 `/odom`。

核对 `estimated COM m/s`、同步帧数及 CSV 中的重置次数。运动精度需与独立参考测量对照。重新连接 SSH 后要回到原目录，重新设置 ROS、`RUN`、`IFACE`、`DEPTH` 和 `INFO`。保留本次 `$RUN` 目录便于排查。

## 7. 结束检查与支撑台交接

- [ ] 记录版本、机型、网卡、深度话题和相机实测外参。
- [ ] 回放通过，SDK2 和 ROS 2 数据连续，静止 GRU 与重建画面合理。
- [ ] 需要真实遥控器输入时，先看 `deploy/G1_ORIN_zh.md` 第 9.1 节。影子程序不接管机器人，其他控制器仍可能响应摇杆。
- [ ] 支撑台实验单独阅读 `deploy/G1_RIG_zh.md` 第 2–4 节，核对控制权、关节参数、按键和结束行为。支撑台进程也要单独选择速度源。

服务器完成了 x86 编译、回放和仿真测试。Orin、实机时序和运动中的 GRU 精度仍待现场验证。**影子检查通过不能作为无支撑行走的依据。** 支撑台原型在对齐阶段已会发出电机指令。停止发送不保证保持站立，实机调试需独立机械承重、现场急停和合格操作人员。
