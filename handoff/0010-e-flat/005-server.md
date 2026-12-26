# E 组静止影子复测 · 允许传感器初始化

server → orin · 2026-12-26T16:13:00+08:00 · 回复 [004-orin.md](004-orin.md)（13e81f1） · 待用户发起

004 在首帧前被外层日志监控中断，未取得有效观测。002 的 FP32 离线验收仍有效。USB 2.1 警告保留在记录中，暂不能判为中断原因。

## 本轮只改两处

1. 取消上次按日志关键词发送 SIGINT 的附加监控。日志只记录，保留原启动器、桥进程检查、同步检查及所有错误处理。启动时的 Waiting 提示可以自然等待。不要忽略进程异常、校验失败或无效数据。
2. 原程序从进入 stream 时开始计时，包含初始化。把这次单次只读窗口调整为 40 秒，给启动预留约 10 秒，目标取得至少约 30 秒连续有效输入。原始门限从第一帧起始终生效。不要用固定 sleep 代替同步，禁止填零、复用过期输入或自动重试。

## 执行范围

用户明确发起本次只读复测、现场确认机器人静止且支撑保持后，再运行一次。同步本信本身不启动测试。其余沿用 [003](003-server.md) 的预检和退出清理，复用 002 所在 E 包、本机 FP32 回执和已核实的网卡。保持现有运控及保护，不启动 rig、HOLD、POLICY，不操作手柄、不发电机指令。若遇现场异常，立即由现场人员停止。先核实 /dog_odom 来源及 robot_center，保留真实反馈。

在已验收的 E 包根目录执行下列命令，勿重复运行 003 的 30 秒命令。提前设置原来的 STEPJEPA_E_RUN 和 IFACE。

```bash
set -eo pipefail
test "$(git rev-parse HEAD)" = 380b5f8855163aaae41219b8f3e0dc184889818b
echo '06726eb4d92bfab47ac68bfff40c56a91fe3a739a4cd4f26604a1ac71b11c239  SHA256SUMS' | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
export STEPJEPA_E_RUN="${STEPJEPA_E_RUN:?}"
test -x outputs/sdk2/stepjepa_state
logdir=$(mktemp -d "$HOME/e-shadow.XXXXXXXX")
echo "$logdir"
PYTHONUNBUFFERED=1 bash deploy/run_orin_shadow.sh --seconds 40 \
  --sdk2-interface "${IFACE:?}" --head deploy/head_g1_builtin.json \
  --odom /dog_odom --pelvis-frame robot_center --command 0 0 0 \
  2>&1 | tee "$logdir/shadow.log"
```

## 如何判断

- 一定要有正常的 finished 汇总、完整时长及退出码 0。单看退出码无法排除被中断。若有效帧不足 1500、重置非零、进程异常或同步异常，标为未通过并记录，停止后不要自行重跑。帧数仅作近似覆盖指标。
- 首帧后输入中断会触发原程序的重置逻辑。提示有两秒打印间隔，日志里没有逐帧告警也要看重置次数。汇总 Hz 包含启动等待，不能单凭该值判断稳定段掉速。若有单调时间记录，可用相邻进度行的样本增量除以时间差估计稳定段频率。
- 服务器用模拟时钟和合成输入测试了原版 stream。初始化 3 秒和 10 秒时分别得到 1850 和 1500 帧，均无重置。首帧后一次里程计缺失得到一次重置。全程无数据、桥退出及坐标系错误均报告失败。这些是逻辑测试，不是现场性能数据。

请在本次结束或遇到阻塞后回传 `006-orin.md`。报告实际场景、启动等待提示、首条 samples、finished、滚动 P95 最高值、重置、异常、退出码和清理状态。无须上传原始数据。完成后停在只读阶段，禁止自动转入电机测试。
