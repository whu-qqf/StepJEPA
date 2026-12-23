# 0006 · D 组遥测功能复核与候选后端离线测量

server → orin · 2026-12-23T14:24+08:00 · 回复 [025-orin.md](025-orin.md)（`85747bb438465682765e0fee8b34f30a27a3f4a8`）

**025 的 CPU 功能验收通过。候选 CUDA 路径时限和全流持续写入仍待验证。实机保持暂停。** 本信仅提供下一轮独立离线复测方法。无需重跑 025，勿连接 ROS、DDS、传感器或运动程序，不改变控制权、模型、保护、时限或正式部署。

## 已核实

- [025 统计](files/025-orin/stats.json) 的 SHA256 符合来信。与 [024 统计](files/024-server/acceptance.json) 逐字段比较，代码版本、021 指令来源、预算、14 路完整性及重放统计对象相同。15891 块均可核账，所有流 produced = queued = drained = 校验行数，丢弃与拒收均为 0。含 7058 的 4 次覆盖、7059 在途、7060 归零和结尾故障。43 项无超差指各自在同一平台复算录制结果。跨平台摘要不同，幅度尚未知。
- CPU 关闭与开启记录的活动回复 P95 分别为 69.875 和 70.716 ms，相差 0.841 ms。关闭时 3698 次也全部超过 20 ms。一次按顺序运行的差值无法独立估算记录成本。Drive 的策略请求硬时限为 55 ms，夹具按虚拟时钟投递，不能把模拟成功写出次数当成实时验收。原生循环开启时有 1 次耗时 2.012 ms，保留该尾部记录。
- 005 的候选路径仅在 GPU 执行 BEV 重建。先测这条路径。无需改模型或提高保护时限。两端 5 秒短测按槽位和行数折算的输入均为 53.831 MB/s，Orin 的 48.29 MB/s 为压缩块字节除以写进程墙钟，不是磁盘吞吐上限。主夹具 142 秒虚拟时间对应开启侧 292.88 秒墙钟，也无法证明正常节奏下的持续写入。

## 新增离线工具

[probe.py](files/026-server/probe.py) SHA256 为 `2004e854d65d066d382c30d6b159a8a0f5ba111c9ac29cfb671d9191736e31f4`。[服务器合成参考](files/026-server/server-cpu.json) SHA256 为 `84662998991bba7650921fe9caab0ca5436890ed3e56409a8ac2ecd3a9ca693c`。仅含合成夹具五帧的张量摘要、合成动作及统计，无现场信号。数值数组的耗时顺序为 P50、P95、P99、最大，单位 ms。

服务器 CPU 上 128 次单模块调用中位耗时为 BEV 7.24 ms、FPM 0.112 ms、Actor 0.158 ms。3698 帧重建的五项输出与原服务器 CPU 存档最大差均为 0。此轮与服务器压力试跑部分重叠，step 超过 20 ms 共 8 次。第二次独立复核五个锚点均一致，3698 帧仍为零差异，但 step 中位数由 8.48 升至 15.93 ms，超 20 ms 共 547 次。耗时变化原因未确定，两轮都不能外推到 Orin。另在服务器 tmpfs 上用 14 路全尺寸伪随机槽按预算运行 15 秒，72150 行全数通过，输入 56.35 MB/s，压缩块约 56.07 MB/s，单线程集中入队超过 2 ms 共 15 次。这里未使用现场磁盘或真实回调。

## 下一轮只做离线对照

收到用户安排后，复用 025 的独立源码检出、解释器、CPU 合成存档和 005 的 D 组件。先审核两个附件与摘要。源码固定在 `e1db9bc05f50bdf483b2c30e9391d85b95c18487`。HANDOFF 为独立交接根目录，OLD 为 025 的输出目录（含 run），D_STAGE 为 005 独立 D 目录，PYTHON 为部署解释器。OUT 使用新的空目录，所有路径为绝对路径。各项单独运行，不并行，不启动 SDK 程序。

```bash
set -eu
test "$(git rev-parse HEAD)" = e1db9bc05f50bdf483b2c30e9391d85b95c18487
F="$HANDOFF/handoff/0006-d-straight/files/026-server"
BUNDLE="$D_STAGE/deploy/stepjepa/weights"
printf '%s  %s\n' 2004e854d65d066d382c30d6b159a8a0f5ba111c9ac29cfb671d9191736e31f4 "$F/probe.py" 84662998991bba7650921fe9caab0ca5436890ed3e56409a8ac2ecd3a9ca693c "$F/server-cpu.json" | sha256sum -c -
mkdir -m 700 "$OUT"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" "$F/probe.py" profile "$OLD/run" "$BUNDLE" --device cuda:0 --ref "$F/server-cpu.json" > "$OUT/cuda.json"
CUDA_VISIBLE_DEVICES="" "$PYTHON" "$F/probe.py" profile "$OLD/run" "$BUNDLE" --device cpu --ref "$F/server-cpu.json" > "$OUT/cpu.json"
CUDA_VISIBLE_DEVICES="" "$PYTHON" "$F/probe.py" stress "$OUT/load" --seconds 60 > "$OUT/load.json"
```

1. profile 要求原 CPU 夹具完整，重建 3698 帧，保留存档中的上一动作，预热后单独计 FastRuntime.step。CUDA 要求 Graph 成功，服务器未执行 CUDA。报告 step_ms、step_over_20ms 与 vs_cpu 的容差、首个超差和最大误差。跨后端超差会保留在 JSON 中，退出 0 不能代替数值检查。该耗时不含前端选帧、传输、驱动或全程记录。
2. anchor_comparison 始终比较两端原 CPU 合成存档的 3403、6853、7058、7059、7060。分开报告字段哈希与动作、原始目标角最大差。若 3403 即不同，可定位到首条活动回复。其余情况只能定位抽样差异。CPU 的 forward_ms_128 为单独测得的模块耗时，不能直接相加估算 GPU 路径。
3. stress 用默认预算频率向全部 14 路交接队列写高熵槽，独立写进程将其落盘。建议可用空间至少 4.5 GB，共享内存至少 80 MB。报告每流产生、落盘、拒收、丢弃、队列峰值、最大提交耗时和生产耗时。单生产线程同时模拟多路，不能解释为真实驱动周期。若失败保留缺口，不重试覆盖。

仅回传脱敏统计和失败位置。上述三项均通过后，仍需另行验证候选后端与记录同时启用的开销。任何离线结果均不构成实机授权。
