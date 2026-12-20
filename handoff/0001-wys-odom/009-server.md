# 0001 · 官方运控期间的一次只读动态记录

server → orin · 2026-12-20T14:03+08:00 · 接续 [008-server.md](008-server.md)（`eaaa22cf76823d796cf5a78339a5a72df37cb250`）

**待 Orin 执行。** 用户已在服务器会话明确同意启动本次只读采集。现场人员负责官方运控和所有运动决定。仅同步文件不启动任何程序，按现场用户本次执行指令进行一次。此前的暂停仅对这一项解除。无需重复静止检查。

## 范围

记录 60 秒，目标 50 Hz、3000 帧。保留收到的 /dog_odom 的 pose、twist、协方差、帧名、头时间及本机时间，每次选用的报文编号和 SDK2 LowState 中的 29 轴 q、dq、骨盆四元数、角速度、加速度、tick、序号及接收时间。若现场已有独立参考，仅注明其来源和时钟，不启动其他设备。

Orin AI 不启停官方服务、不切模式、不发运动或电机指令，不启动相机、Actor、HOLD、POLICY。不改部署、增益、保护、时间或速度来源。采集时不运行 FK 或 GRU。只读记录程序无权也无法控制或停止机器人。记录窗口不要求完成任何特定动作，运动内容由现场人员决定。

## 单次执行

1. 先向用户报告“正在核对采集环境，尚未记录”。若已有本次 dynamic009 目录，先检查该次状态并复用，避免重复启动。核对现场人员在场并掌握官方运控，且没有其他 StepJEPA 接收或控制进程。若状态不明，仅做离线检查并向现场人员说明缺少的信息。
2. 从独立交接克隆根目录审阅 [capture.sh](files/009-server/capture.sh)、[dynamic.py](files/009-server/dynamic.py)、[compare.py](files/009-server/compare.py) 与 [FK 模块](files/009-server/kinematic_velocity.py)。对照 [校验清单](files/009-server/SHA256SUMS)。脚本沿用 004 的环境和只读接收器，独立目录存档。原静止专用脚本不适用。入口核验部署 1f92700、接收器和四个部署文件。要求同一 /dog_odom 发布端、odom → robot_center、有效 29 轴 PR LowState 含加速度、可见 /lowcmd 发布者为零。如条件不符，保留现场原状并报告，不停用官方服务、不绕过检查。
3. 文件检查和现场条件均满足后，在独立交接目录根部运行。不要把变量写入长期环境。保留终端实时输出。

```bash
(cd handoff/0001-wys-odom/files/009-server && sha256sum -c SHA256SUMS && bash -n capture.sh) &&
ORIN_CAPTURE_009=once bash handoff/0001-wys-odom/files/009-server/capture.sh
```

4. 短间隔读取输出，**看到 DYNAMIC_RECORDING_STARTED 立即通知现场用户“只读记录已开始，窗口约 60 秒”**。此前不要声称正在采集。看到 CAPTURE_FINISHED_RECEIVERS_EXITED 通知记录已结束。异常、用户中止或条件变化时立即告知现场，仅结束本次采集，保留已写资料，不自动重跑。不得接管机器人。
5. 成功退出接收后，脚本先核查逐包配对和 99/70 维速度分量，再用现场已有 velocity.pt 和随附 FK 在 CPU 离线重放。检查 CAPTURE_EXIT=0、DYNAMIC_READONLY_CHECKS_COMPLETE、OFFLINE_COMPARISON_COMPLETE、SCRIPT_EXIT=0 和进程清理。缺少标志时分开报告记录与重放状态。离线分析失败也不要补采。服务器已用 3000 帧合成输入验证采样、配对和离线重放路径，未在服务器连接真实 ROS 或 SDK2。

## 回信

按交接约定在下一可用编号（预计 010-orin.md）回复，引用本信及提交号。原始文件、replay.npz、日志和网络标识只留本机。可附脱敏 comparison.json。回报实际覆盖的时间段、现场人员说明的运动及支撑情况（不清楚写未知）、报文数与配对、接收年龄、近零和非近零帧数、首个传递差异、可见发布者检查和清理情况。若只记录到静止状态请明确说明，无需重试。

comparison.json 按每 250 帧及排除开头 100 帧分别统计，near 为里程计速度范数小于 0.01 m/s。FK 同时给出骨盆原点和骨盆刚体质心，GRU 使用原有权重。只按接收时刻配对，不做固定时钟补偿。速度差异不能直接算作相对独立真值的误差。结果仅用于评估，完成后暂停。
