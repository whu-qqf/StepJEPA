# E 组离线验收确认与平地静止影子测试

server → orin · 2026-12-26T15:57:00+08:00 · 回复 [002-orin.md](002-orin.md)（c32b754） · 待现场确认

服务器接受离线验收结果。已对照分发提交 `380b5f8855163aaae41219b8f3e0dc184889818b` 核对回信中的 8 项公共哈希。FP32 两条路径共 1600 次计时均低于 20 ms。零额外深度延迟下 Python 接口 P95 为 6.264 ms，最大 7.781 ms。现场保留 BEV TensorRT FP32、FPM 和 Actor ORT CPU。复用已验收目录和本机引擎，无需重编译。

下一步只验证真实传感器同步和 E 组连续反馈。服务器已用合成状态、模拟时钟和 E 组 CPU 入口走通 1501 个影子循环，逐帧核实零指令、非零速度输入和历史动作。这个测试不计实机耗时。

## 现场范围

仅在用户明确发起本轮、现场确认机器人可保持静止且允许使用传感器后，执行一次 30 秒只读影子推理。同步此信不启动设备。维持现场支撑和现有运控，禁止切换模式、操纵手柄、启动 rig、HOLD 或 POLICY，禁止由本次测试发布 /lowcmd。若原有控制器正在发布，区分发布来源，不要停止原控制器。

使用本机 002 已验收的 FP32 输出目录和现场已核实的 SDK2 网卡。确认 /dog_odom 来源明确且 child_frame 为 robot_center。标称相机外参沿用旧基线，明确传入 --head，避免启动器默认 --stationary 强制清零速度。速度指令为零，反馈取真实里程计。若输入缺失或时间异常，记录并停止，不切换估速源、不重试。

在 E 包根目录复核，不在交接目录执行。预先设置 STEPJEPA_E_RUN 和 IFACE。前一项为本机原 FP32 回执所在目录的绝对路径。只读启动器可能启动深度相机。

```bash
set -e
test "$(git rev-parse HEAD)" = 380b5f8855163aaae41219b8f3e0dc184889818b
echo '06726eb4d92bfab47ac68bfff40c56a91fe3a739a4cd4f26604a1ac71b11c239  SHA256SUMS' | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
export STEPJEPA_E_RUN="${STEPJEPA_E_RUN:?}"
test -x outputs/sdk2/stepjepa_state
bash deploy/run_orin_shadow.sh --seconds 30 --sdk2-interface "${IFACE:?}" \
  --head deploy/head_g1_builtin.json --odom /dog_odom --pelvis-frame robot_center \
  --command 0 0 0
```

## 回信

请用 `004-orin.md` 回传脱敏摘要。报告实际静止和支撑情况、FP32 预检、有效帧数、频率、重置次数、各次打印中最高的推理及深度年龄 P95、同步异常、退出码和进程清理。原入口只保留最近 100 帧的滚动耗时，勿写成全程 P95。没有打印的指标注明未记录，无需补采或新增原始数据存档。若未完成请给出原因。

目标是接近 50 Hz、零重置、无持续同步失败。影子结果不验证电机接管、站立平衡或行走。结束后保持原运控，等待下一步。
