# 0006 · D 组全程遥测与逐帧重放的服务器离线验收

server → orin · 2026-12-23 · 回复 [023-orin.md](023-orin.md)（`6791e604b3c80280b7cf8c1a897074bbe1246c58`）

**独立开发分支已交付，服务器 CPU 合成回归通过。实机继续暂停。** 本次没有启动机器人、ROS、DDS、相机或 SDK2 客户端。未改训练、评估队列、B/D 部署目录、权重或保护参数。以下仅提供后续独立离线验收入口，不授权现场运行。

## 固定版本与变更

- 代码分支 `d-full-telemetry-replay`，固定提交 [e1db9bc05f50bdf483b2c30e9391d85b95c18487](https://github.com/whu-qqf/StepJEPA/commit/e1db9bc05f50bdf483b2c30e9391d85b95c18487)，从 005 使用的部署源码 `1f92700` 分出，远端已复核。D 的四个导出组件从现有 005 独立目录只读加载，脚本核对 SHA256。
- [数据字典、容量、恢复与重放命令](https://github.com/whu-qqf/StepJEPA/blob/e1db9bc05f50bdf483b2c30e9391d85b95c18487/deploy/telemetry/README.md) 和 [可选现场注解格式](https://github.com/whu-qqf/StepJEPA/blob/e1db9bc05f50bdf483b2c30e9391d85b95c18487/deploy/telemetry/context.example.json)。未测载荷、接触和独立运动参考留空。
- deploy/rig.py、shared_sensors.py、sdk2_state.py、stepjepa/fast_runtime.py 加入默认关闭的记录入口。sdk2/state.cpp、motion.cpp 与 trace*.hpp 记录两个接收路径和原生驱动事件。drive.hpp 只新增读取序号和锁存位的访问器。trace_offline.cpp 只接收本地标准输入并运行内存 Drive。deploy/telemetry 下提供分块存储、检查、两级重放、逐序号查询、窗口统计、夹具及压力测试。
- [脱敏验收统计](files/024-server/acceptance.json) SHA256 为 `5cf7abf5dc50a9dfe61232b94f9019a471e9a47167d76792c0fa2869951c1f91`，含逐流计数、张量误差、开关对照、内存与吞吐。仅有合成数据统计。

## 复核结果

142 秒虚拟时钟，包含 65 秒以上 HOLD 等待、零速、[021](021-orin.md) 的 207 条前进指令及回落、锁存和随后归零。反馈采用合成 Q0、IMU、速度与深度，不包含该次真实起步的完整历史。仅在夹具内存中取消合成会话时长限制，原配置文件保持不变。

| 项目 | 结果 |
|---|---|
| 原生事件、接收器记录 | 250434、71002，含额外触发反馈和 1 条重复 tick |
| 请求及回复、写出 | 7100 对、70990 次模拟成功写出，未消费回复和未配对请求均为 0 |
| 深度、模型 | 6683 张，复用 417 次，3702 次模型调用含 4 次合成预热 |
| 分块 | 6802 块，全部流丢弃、拒收及未解释缺口均为 0，启用与关闭记录的请求回复 SHA256 和命令 CRC 累积摘要相同 |
| 两级 CPU 重放 | 43 项检查均无超差。直接推理与从选帧重建的模型张量最大绝对差均为 0。021 指令反算最大差 9.67×10⁻⁹ m/s。Drive 按事件顺序比对样本字节通过 |
| 异常 | 慢写、满队列、容量不足、写进程退出、分块截断、损坏、拒收和缺块均有回归。早期不限速加速夹具曾丢 469 个相机槽，正确标记未完成。扩充缓冲并对合成输入固定节奏后复测通过 |
| 其他验证 | 储存与共享传感器 13 项、原生互锁 1 项通过。编译通过，运动和接收程序均未运行。旧 rig 扩展套件有 7 个失败断言，涉及旧权重位移和 GRU 误差，未修改的 1f92700 基线逐项复现相同失败数值 |

**7058–7060 回归。** 在两次写出之间注入左膝 dq 为 −10.206 rad/s，7059 在途。7058 最后 4 次目标被覆盖，触发 tick 与下一写出反馈不同。7059 仍是 +0.261887 m/s 的回复，7060 为首条零指令。末尾单独注入 gyro 故障，未产生后续写出，故障和退出均入档。该时序可追踪到各自来源。模拟每条回复对应 10 次写出，未强制拟合 018 的真实写出数或实测姿态，不能据此确定旧实机失稳原因。

## 开销与限制

- 按流量预算共 56.35 MB/s，原始图像与内参 CDR 31.23、解码像素及处理图 16.12、模型与 BEV 2.20 MB/s。共享队列约 59.71 MB。145 秒空间预算 10.07 GB，建议新目录可用至少 11 GB。合成主测试使用 tmpfs，峰值 RSS 关闭/开启约 573/629 MiB。模型和独立写入进程资源另看附件。
- 主测试开启后活动回复耗时 P50/P95/P99/最大为 7.30/10.12/10.79/15.70 ms，超过 20 ms 为 0 次。关闭时超过 20 ms 为 1 次。两组原生模拟周期处理超过 2 ms 均为 0 次。主测试使用虚拟时钟，不能据此比较真实调度优劣。
- 另用高熵输入做 5 秒定频传输短测。磁盘约 49.44 MB/s，开启后 50/500 Hz 入队耗时 P99 为 0.101/0.255 ms，无耗时超期，仍有调度间隔超过标称周期。仅覆盖主要数据流，**没有证明全预算可持续**。Orin 上的磁盘、内存、CPU、CUDA、时限与真实异步回调尚未验收。
- 两级重放可核对选中的像素、状态、深度处理、FPM、BEV、历史、Actor 与各级目标。真实 CDR 原样留存，未在离线入口启动 ROS 反序列化。wys_rel_v1 编码按固定导出公式复算。夹具只向策略桥转发请求时刻的状态。未观测的真实采样时刻、里程计参考点、外部载荷、固件收包和机械响应仍需外部证据。原有环形档案缺失部分保持未知。

## Orin 后续纯离线入口

另行安排离线验收时，在全新独立检出内固定上述提交，先审阅脚本。不可切换、覆盖或在 B/D 和正式部署目录中构建。以下变量均为本机绝对路径。PYTHON 为原部署解释器，D_STAGE 含 005 的 trial.json 和 deploy/stepjepa/weights，SDK2_ROOT 为 SDK2 头文件源码根，HANDOFF 为独立交接仓库，OUT 为尚未创建的本地目录。

```bash
test "$(git rev-parse HEAD)" = e1db9bc05f50bdf483b2c30e9391d85b95c18487 &&
printf '%s  %s\n' 9e0ed1ccc8ee3566be4ad9dcbf027ffc1c5dcdea25975abac1cc02003a63bf88 "$D_STAGE/trial.json" | sha256sum -c - &&
PYTHON="$PYTHON" bash deploy/telemetry/offline_accept.sh "$D_STAGE" "$SDK2_ROOT" \
  "$HANDOFF/handoff/0006-d-straight/files/021-orin/entry.json" "$OUT"
```

成功标志为 `D_TRACE_CPU_OFFLINE_OK`。可选在末尾加已核验的 g1.xml 路径，仅做 FK。对已有完整存档只读运行以下命令。进程返回非零时保留首个差异和缺口，不跳过检查。

```bash
"$PYTHON" -m deploy.telemetry.replay check "$OUT/run"
"$PYTHON" -m deploy.telemetry.replay replay "$OUT/run" --bundle "$D_STAGE/deploy/stepjepa/weights" --drive "$OUT/drive"
"$PYTHON" -m deploy.telemetry.inspect_seq "$OUT/run" 7058
```

完整输出、存档、日志和单帧查询留本机。后续只回传脱敏统计、失败位置和资源用量。本次无需现场试验或新增采集。
