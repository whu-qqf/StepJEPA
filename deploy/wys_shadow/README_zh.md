# Orin 静止影子验证 · WYS DR elev_support

只验证 WYS Full DR 的 elev_support Stage 2 第 3000 轮。训练提交为 `2f017e7`，现场部署代码为 `1f92700`。候选 Actor 的 SHA256 为 `9bc7e6fb3c564001f867b826028b3da49603c1d61f6cf9c1ef0787a0e1758e1e`。训练权重、参考向量和四个运行时组件的身份见 `manifest.json`。训练得到的四组参考输出包含动作超出 ±10 的输入案例。模型接受原始 299 维观测，在 Actor 内部进行一次 `wys_rel_v1` 编码，输出 29 维动作。

本目录独立于正式部署目录。以下操作只读取现场提交中的传感器、影子推理和预处理代码。不会调用电机控制、改变运动模式或启动训练。现场有控制或其他采集任务运行时不要执行。请保持原有支撑与防护，不要为测试让机器人动作。

## 1. 在 Orin 独立目录离线核验

在 Bash 中执行。用交付方提供的完整提交号设置 `WYS_REV`。拉取前后现场代码均保留在 `1f92700`，无需 checkout、pull、合并、安装依赖或现场导出模型。

```bash
(
set -eo pipefail
site=/workspace/unitree-jetson-container/StepJEPA-validation-cf13bfd
rev=${WYS_REV:?Set the full delivery commit}
git -C "$site" fetch --no-tags --no-recurse-submodules --no-write-fetch-head git@github.com:whu-qqf/StepJEPA.git "$rev"
test "$(git -C "$site" rev-parse --verify "$rev^{commit}")" = "$rev"
d=$(mktemp -d "$HOME/wys-elev.XXXXXXXX")
echo "WYS_RESULT_DIR=$d"
git -C "$site" archive "$rev" deploy/wys_shadow | tar -x --strip-components=2 -C "$d"
printf '%s\n' "$rev" > "$d/delivery.txt"
WYS_SITE_REPO="$site" bash "$d/run.sh" offline
)
```

默认解释器为 `/opt/conda/envs/robomimic/bin/python`。可通过 `WYS_PYTHON`、`WYS_SITE_REPO` 和 `WYS_ENV_SH` 指定实际路径。仅使用已核验的现场环境。离线核验不启用 ROS、DDS、相机或 SDK2。它校验 SHA256、CPU 和实际运行时加载的 Actor，再运行 40 帧 CUDA 合成输入。检查退出码为 0、`WYS_ELEV_SUPPORT_OFFLINE_OK` 和 `offline.json`。失败请保留报错并停止。

## 2. 现场确认后仅做一次静止只读检查

此步单独执行。保持全程静止。现场人员已确认支撑、防护、无人操作、无其他控制与采集时，才可设置 `SITE_STATIC_CONFIRMED=yes`。进入上一步打印的 `WYS_RESULT_DIR` 后执行下行。若复用的环境变量与默认路径不同，请继续指定相同路径。

```bash
SITE_STATIC_CONFIRMED=yes bash run.sh shadow
```

脚本复用已有 `outputs/sdk2/stepjepa_state`、网卡 `enP8p1s0`、D435i 深度和 `/secondary_imu`。若相机未运行，沿用原启动器的临时启动和退出流程。只使用标称外参、静止零线速度和零指令，禁用手柄、里程计和 GRU。先等同步样本，再运行原来的 50 Hz 循环 60 秒。原有静止检测触发时停止。运行前后检查当前 ROS 图可见的 `/lowcmd` 发布者，采样时每 0.25 秒复查一次。图查询有发现延迟和可见性限制，无法代替现场确认。不要启动 HOLD、POLICY 或任何电机控制程序。

## 3. 结果

- `offline.json` 和 `summary.json` 包含模型身份、输入检查和全程统计。脚本仅在采集完成、桥接已退出、3000 帧有效、没有重置或同步失败、没有超过 35 ms 的间隔，且原始输入与历史核对通过时将 `shadow_pass` 设为真。还需确认命令退出码为 0、`WYS_SHADOW_RECORDED`、前后检查和进程清理结果。异常时不重试，不放宽阈值。
- `shadow.log` 的原生 P95 仅覆盖最后 100 帧。全程推理耗时由原始策略调用前后计时。循环至推理结束另含对齐等工作。日志记录和周期性 ROS 图查询会产生额外开销。超过 20 ms 的次数单列。
- `frames.npz` 仅保存在现场。包含 36×64 校正深度（m）、骨盆与躯干 WXYZ、WYS 关节（rad、rad/s）、原始 299 维观测、FPM 实际采用的 70 维输入、29 维动作及本地单调时间。虚拟目标角由 `Q0 + 0.25 * action` 折算为度，未发送。
- 保留本次目录，返回简短数值摘要、结果路径和异常信息。脚本没有自动推送结果的功能。原始深度、遥测、现场路径和日志请勿提交到 Git。成功仅支持静止推理链路结论。动态里程计、速度参考点、相机实测外参和闭环稳定性仍需分别验证。
