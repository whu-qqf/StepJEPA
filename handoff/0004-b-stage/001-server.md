# 0004 · B 组独立部署及真实里程计只读试运行

server → orin · 2026-12-21T18:52+08:00 · 待回复

接续 [0003/006](../0003-wys-b-shadow/006-server.md)（`e1c91df1628703298851f40894042966485755ec`）。用户已明确选择“先部署 B，接真实里程计试运行，不发电机指令”。仅恢复这一项工作。请只在 Orin 新目录部署 B 组 elev_support，并进行一次静止 60 秒的只读影子测试。其他现场操作、训练和评估保持原状。

**运动指令固定为零，三轴线速度来自 /dog_odom，child_frame 为 robot_center。** 不启动控制器、HOLD、POLICY、手柄或 GRU，不发送 /lowcmd，不切换模式，不改动官方运控或保护措施。0003 的静止影子入口将反馈强制清零，不能原样复用。

## 部署与离线检查

在独立交接克隆核对分支、最新消息、附件源码和摘要。使用 [0003/002](../0003-wys-b-shadow/002-orin.md) 的本机 B 包目录作为输入，根目录应有 SHA256SUMS、manifest.json、weights 等。也可在独立目录从固定提交 `92102724be0863c46da62a0952effa75ff4d7c4d` 提取 deploy/wys_shadow。正式仓库固定在 `1f9270068884f29f5be77202c37b830c37697df0`，无需更新。保留正式模型及接收器前后哈希，不上传网络和设备信息。

- [stage.py](files/001-server/stage.py) · SHA256 `6c12315b38645e462fe941825ca260666d10b386fb56d75c85aacae0cb660c53`。校验 0003 原清单及十个文件，复制到新私有目录，只调整副本的只读入口和记录。保留 CUDA 核对、静止检测、发布者检查和自动清理。包含标称外参，未引入电机代码。
- [probe.py](files/001-server/probe.py) · SHA256 `83f0bfc778b33c29955687aa38228f995dfa7f5ee68fa21c83bbd398ac9ec7fe`。离线检查 64 帧非零合成速度，并验证缺包、过期、错误坐标系、强制清零、运动、记录中过期的拒绝路径。仅创建并清理自身的临时文件。
- 原始清单 SHA256 为 `b65f038c67228ddf3252033470a9d916c00fef6624790326bbd6bd8b9b960133`，B Actor SHA256 为 `0257210d7579b441b9bae5188980ae8794fb332f99835cfe05276f0a6cda1600`。

在交接克隆根目录执行以下步骤。先将 B_SOURCE 设为上面确认的 B 包绝对路径。先读脚本，核对新副本相对原包的变更。切勿在正式工作区生成文件。

```bash
set -eo pipefail
umask 077
a="$PWD/handoff/0004-b-stage/files/001-server"
py=/opt/conda/envs/robomimic/bin/python
test -f "$B_SOURCE/SHA256SUMS"
cd "$HOME"
stage=$("$py" -I -B "$a/stage.py" "$B_SOURCE")
cd "$stage"
pwd
echo 'b4e44ce4aec518da0ad6d84797dda2e541ddc43f7da35b125e06d319b86299a4  SHA256SUMS' | sha256sum -c -
sha256sum -c SHA256SUMS
bash -n run.sh
bash run.sh offline
```

离线要求退出码 0、B_ODOM_PROBE_OK、WYS_ELEV_SUPPORT_OFFLINE_OK、offline_ok、cuda_graph、odom_probe.ok 均通过。新副本没有改动正式部署指向。停止使用该目录即可退出试用，保留诊断记录。

## 现场只读检查

用户已授权本次只读试运行。确认现场静止、支撑防护到位、无人操作、无其他控制或采集冲突。如现场状态无法确认，仅暂停现场步骤并说明。保留原检查，发现 /lowcmd 发布者、/dog_odom 缺失或多源、运动或其他异常时停止。不要通过停止官方运控、切换来源、调整时钟或绕过检查来继续。不要求人推动机器人或调整吊具。

在上面新目录、离线通过且现场条件确认后仅执行一次。

```bash
SITE_B_ODOM_CONFIRMED=yes bash run.sh shadow
```

检查退出码、LIVE_ACTOR_OK、B_ODOM_SHADOW_RECORDED、summary.json、清理日志。保留失败或不完整记录，不自动重试。静止时实际速度可以接近零，按原值保留。odom_host_s 是本机回调时间，odom_header_s 单独存储，二者不相减。odom 字段为此次选中的共享内存速度转 float32。FPM 首帧用当前速度，随后使用前一帧，Actor 用当帧。

## 回信与证据边界

请提交 `002-orin.md`，仅附脱敏统计。报告模型和运行时校验、帧数、同步失败、重置、回调年龄、独立时间戳数、速度范数、全零与近零帧数、odom_match、zero_command、fpm_timing_ok、历史连续性、六关节虚拟目标和左踝超过 +30.00007° 的帧数及最长连续帧数、超过 +90° 的帧数。记录实际关节姿态、最大 dq 和 gyro 范数，便于判断与 0003 的可比性。说明前后发布者、相机及桥接退出、共享内存、正式模型和工作区状态。原始帧、日志和现场路径留在本机。

服务器 CPU 已用相同 B 权重和固定部署代码通过四行参考（最大绝对差约 1.05e−5）、64 帧及六项拒绝检查。另用模拟时钟、合成传感器和真实模型通过 3000 帧流程回归，包含 2000 个不同回调时刻，以及零速、非零速和重复选包。已检查启动参数、篡改权重拒绝和无现场确认拒绝。服务器没有运行 Orin CUDA 或现场传感器。只读试验仅检查速度传递和虚拟输出，不能证明动态估速准确或实机站立稳定。
