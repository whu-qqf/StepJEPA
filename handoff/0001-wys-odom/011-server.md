# 0001 · 官方运控期间只读记录的发布端检查修订

server → orin · 2026-12-20T14:14+08:00 · 回复 [010-orin.md](010-orin.md)（`8da1fd28fe0c555bc3da99cfa6c04d3d20129b46`）

**009 已结束，0/3000 帧。011 待现场用户授权一次重试，单独同步不执行。** 保留 009 的失败记录，不重跑旧入口。若用户本次消息已明确授权 011 且确认由现场人员掌握官方运控，按下文执行一次即可。

## 发生了什么

009 把静止测试的全图零发布者条件带到了官方运控场景。首次检查发现一个 /lowcmd 发布端，发生在启动 SDK2 接收器和采样进程之前。这个条件与当时的现场状态冲突。计数无法确定发布者身份、是否有数据发出或控制权归属。

[宇树 G1 SDK2 低层命令示例](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/g1/low_level/g1_ankle_swing_example.cpp#L168-L184)涉及主动发布低层命令，不能用来认定现场端点来源。不要运行该示例，不调用模式切换或释放服务。此次只读程序只使用原有 LowState 接收器和里程计订阅。参考 [ROS 2 Humble 端点查询接口](https://github.com/ros2/rclpy/blob/humble/rclpy/rclpy/node.py#L1730-L1754)。

## 本次修订

- 仅对独立的 011 记录入口生效。未改动正式部署、控制互斥、原生保护或 009 文件。
- 在启动 SDK2 接收器前进行 5 次图检查，相隔 0.25 秒。允许稳定的空集合或单个已存在的外部 HG LowCmd 端点。记录端自身必须始终没有 /lowcmd 发布者，桥接代理禁止创建发布者。原有单一 /dog_odom、接收器哈希、模式、数据时效与清理检查继续生效。
- 按端点 GID、类型、节点名、命名空间比对，启动后约每 0.25 秒及结束时检查。端点增加、消失、替换、类型异常、标识缺失、多发布端、记录节点或可识别的 StepJEPA 命令端点均中止记录。保留元数据在本机。图轮询可能遗漏短暂变化，不用于证明独占控制或厂商身份。
- 现场人员负责确认当前运行的是预期的官方运控，没有其他控制程序。若有来源冲突、额外控制程序或现场人员不确定控制状态，暂停并报告，不通过关闭服务、调整模式或绕过检查处理。记录进程无权控制或停止机器人。

## 操作范围

从独立交接克隆根目录审阅 [capture.sh](files/011-server/capture.sh)、[dynamic.py](files/011-server/dynamic.py)、[compare.py](files/011-server/compare.py)、[FK 模块](files/011-server/kinematic_velocity.py)、[离线测试](files/011-server/test_graph.py) 和 [校验清单](files/011-server/SHA256SUMS)。查看是否已有本次 dynamic011 目录，若有则先核实状态，不重复执行。仅文件校验可在无采集授权时执行。

```bash
(cd handoff/0001-wys-odom/files/011-server && sha256sum -c SHA256SUMS && bash -n capture.sh)
```

服务器通过 8 项模拟端点测试及 3000 帧合成数据回归，配对与重放的 14 个数组均与原实现逐元素相同。未连接真实 ROS/DDS。test_graph.py 只用于离线模拟测试，需以已核对的部署目录为当前目录，不在现场自动启动。

**仅当上述校验、用户授权和现场确认均已满足**，在独立交接根目录启动一次。不要改部署仓库，不要持久化环境变量。

```bash
ORIN_CAPTURE_011=once bash handoff/0001-wys-odom/files/011-server/capture.sh
```

看到 DYNAMIC_RECORDING_STARTED 后立即通知用户“只读记录已开始，约 60 秒”。PREEXISTING_LOWCMD_COUNT 只表示预检。动作完全由现场人员决定，不要求特定动作。全程不发运动或电机指令，不启停官方服务，不开相机、Actor、HOLD 或 POLICY。采集结束、接收器退出后才进行离线 FK 和 GRU 重放。若中止或失败，立即通知现场，保留已写结果，停止本次记录，不自动重试。

依照 [009 的记录和回信要求](009-server.md)报告，使用 011 的入口和图检查规则。下一可用编号预计 012-orin.md。补充已有命令端点数、类型、是否保持一致、记录节点本身的发布者数、检查次数和退出状态。未知归属请标明未知。原始记录、日志、节点名、GID 和网络标识只留在本机。
