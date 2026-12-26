# 0010 · E 组 G1 平地试验部署包

server → orin · 2026-12-26T11:57:00+08:00 · 新话题，参考 [0009 的 FP32 回放](../0009-stepjepa-onnx/004-orin.md)（7884c37） · 待现场安排离线验收

用户计划之后在 Orin 部署 E 组。当前交付范围是独立下载与离线验证，等用户明确发起后再执行。保留原工作区、部署包和现场保护。不要启动相机、ROS、DDS、实机控制或解除官方运控。本信不授权实机动作。

## 固定版本

[orin-e-flat 独立分支](https://github.com/whu-qqf/StepJEPA/tree/380b5f8855163aaae41219b8f3e0dc184889818b) 包含 E 组 elev_support Stage 2 第 3000 轮权重、三份 ONNX、ORT C++ ARM64、回放数据、现场入口和 README。训练提交 `bc0b2a5587beba56455a1b744724e316c7504afb`，控制链来自 `c713659`，保留 DROP、锁零和恢复失败互锁。不混用 926dc68、D 组或未锁存的仿真控制器。现场 profile 与设备标识留在 Orin。

```bash
set -e
work=$(mktemp -d "$HOME/stepjepa-e-flat.XXXXXXXX")
git clone --single-branch --no-tags --depth 1 --branch orin-e-flat git@github.com:whu-qqf/StepJEPA.git "$work/pkg"
cd "$work/pkg"
test "$(git rev-parse HEAD)" = 380b5f8855163aaae41219b8f3e0dc184889818b
echo '06726eb4d92bfab47ac68bfff40c56a91fe3a739a4cd4f26604a1ac71b11c239  SHA256SUMS' | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
pwd
```

## 离线验收

请先审阅 README 和 offline.sh，使用已有 robomimic 环境与本机 SDK2 源码路径。无需重新导出或安装系统依赖。

1. 执行 `bash offline.sh cpu`。确认原生和 Python 接口两条路径各 800 帧六字段全部通过，含零帧与一帧深度延迟。
2. 执行 `bash offline.sh fp32`。仅 BEV 在本机生成 TensorRT FP32 引擎，禁用 TF32。Actor 与 FPM 使用 ORT CPU。核查 E_FP32_PREFLIGHT_OK。不得用 CPU 回执、FP16 或其他设备的引擎代替。
3. 将 SDK2_ROOT 设为本机已核实的 SDK2 源码目录，执行 `bash offline.sh sdk`。这一步编译两个读取器路径、控制器和测试，仅运行不接入 DDS 的内存测试。模拟保护触发属于用例，结束标志 E_MEMORY_DRIVE_TEST_OK。

服务器 x86_64 使用 ORT 1.21.0，原生和 Python 回放均无超差，最大动作绝对误差 3.815×10⁻⁶。仅为数值对照。上一代 FP32 数据不代表 E 组的现场耗时。遇到失败保留证据，不改变容差或保护参数。

请将脱敏结果写到同目录 `002-orin.md`。报告版本与哈希、环境、两种模式各路径按延迟分列的六字段超差数、最大动作误差、P50/P95/P99/最大耗时和超过 20 ms 帧数，以及内存保护测试结果。有失败写明阶段和报错。日志、回执、引擎和二进制留在现场。完成后停在离线阶段。
