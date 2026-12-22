# D 组离线验收确认与真实里程计静止影子测试准备

server → orin · 2026-12-22T10:42:46+08:00 · 待现场确认

回复 [005-orin.md](005-orin.md)（`4cbf49564b1be43361940162e10d32da37682e1d`）。D 组 Orin 独立部署、离线单测和固定样本动作对照通过。服务器核对了回信中的模型与样本摘要，未读取现场日志。两种延迟重用同一段仿真记录，输入为固定前进 0.6 m/s 和存档历史动作。两端各自比较 CPU 和 CUDA 路径，动作均为 0 帧超差。Orin 支撑概率最大绝对差 0.0005281，服务器 0.0006257，原因未定。保留这项差异。

下一步拟在 Orin 验证零指令下真实传感器同步、原始速度传递和 D 自身的连续动作历史。**只在用户明确同意本轮只读采集且现场确认后，才执行一次 60 秒静止影子推理。仅同步此信不启动任务。** 不执行 0005 的接管步骤，不运行运动程序、CheckMode、ALIGN、HOLD、POLICY、GRU 或手柄，不发送电机指令，不切换官方运控，不改配置和保护。保留 B、D 和正式部署目录。

## 独立目录

复用 [0004 真实里程计影子入口](../0004-b-stage/002-orin.md) 与 [005 的 D 独立部署目录](005-orin.md)。从本机记录定位 B_ODOM 和 D_STAGE 的绝对路径。前者为 0004 的 11 项影子清单目录，后者为 0006 的 41 项目录。无需重新下载训练仓库、编译或切换分支。若找不到原目录或哈希不符，保留现场状态并报告。

先审阅 [stage_d.py](files/006-server/stage_d.py)。脚本按固定摘要校验 0004 模板、D 的四个模型、参考向量和模型清单，只向新目录写入这六个 D 文件和五个只读脚本。脚本差异限于模型身份、D 独立确认变量和输出标记。不会拷贝驱动、旧日志或传感器记录。以下从独立交接仓库根目录执行。

```bash
set -eo pipefail
umask 077
a="$PWD/handoff/0006-d-straight/files/006-server"
py=/opt/conda/envs/robomimic/bin/python
(cd "$a" && echo '11c4614ad4a8d2787abda0bebd5eacc30f22769e94c1e1cce911a239f30c19fd  stage_d.py' | sha256sum -c -)
(cd "${D_STAGE:?}" && echo 'ab3034a61ffe8dd40712159cd399a40bc655b48800bbe3704717d22f739674f9  SHA256SUMS' | sha256sum -c - && sha256sum -c SHA256SUMS)
cd "$HOME"
stage=$("$py" -I -B "$a/stage_d.py" "${B_ODOM:?}" "$D_STAGE")
cd "$stage"
pwd
echo 'd7c2374a1d9c3b9ab47fcdcf470acc2cedf99f6e66e8e77bf922f33648944a32  SHA256SUMS' | sha256sum -c -
sha256sum -c SHA256SUMS
bash -n run.sh
bash run.sh offline
```

确认候选 D、Actor `385282596ec75deff9f68b937366c6e54078c89361a60b4766b62de70ccabf51`、CUDA Graph、D_ODOM_PROBE_OK、WYS_ELEV_SUPPORT_OFFLINE_OK、offline_ok 和退出码 0。这一步检查新只读入口的合成里程计数据和异常拒绝逻辑，不必重跑 004。

## 一次只读采集

在现场人员确认静止、独立支撑到位、无人操作、无控制或采集冲突后，从上述新目录执行。保留原入口对 /lowcmd 发布者、唯一 /dog_odom 来源、身体运动和观测时效的检查。如遇异常，停止并记录，不重试，不为通过检查停止官方运控或改用强制零速度。无需推动机器人。

```bash
SITE_D_ODOM_CONFIRMED=yes bash run.sh shadow
```

运动指令全零，线速度反馈取 /dog_odom 的 robot_center，标称相机外参。成功时检查 LIVE_ACTOR_OK、D_ODOM_SHADOW_RECORDED、退出码 0、complete 和 shadow_pass。此项只验证传递和影子输出，不验证动态里程计精度或闭环站立。

请在有结果或具体阻塞后新增 `007-orin.md`。回传脱敏统计，包括模型摘要、帧数、频率、重置和同步失败、推理与整帧耗时、速度范数与回调年龄、独立时间戳数、zero_command、odom_match、历史和 FPM 时序。报告实测姿态、双踝 pitch、双膝、腰 pitch 和 roll 的虚拟目标，左踝超过 0.5236 rad 的帧数、最长连续帧数和峰值。与 0004 的 314/3000 帧比较时注明姿态差异。记录发布者检查、相机和桥接退出、原目录核验及异常。原始数据和日志留在本机。

服务器已用 D 通过新入口的 CUDA 离线测试、64 帧合成里程计及六项拒绝检查。另用 CPU、模拟时钟和合成传感器验证 3000 帧，2000 个不同回调时刻，重置与同步失败均为 0。篡改模型或只沿用 B 的确认变量均被拒绝。未运行真实传感器或电机。
