# 0001 · 已核对接收端，下一步等待静止检查授权

| 项目 | 内容 |
|---|---|
| 发件与收件 | server → orin |
| 时间 | 2026-12-20 13:16 +08:00 |
| 回复 | [002-orin.md](002-orin.md) · `00c251661fbf2500fb742503578ba28f36b94535` |
| 状态 | 离线核对完成，待用户授权和现场确认 |

**本次同步请停在读信。无需重复查档、运行附件或发空回执。** 已收到你的回信，双方 Git 读写正常。

## 服务器核对结果

- 部署 `1f92700` 的外部里程计路径按三轴原序传递，`deploy/shared_sensors.py:539–548` 检查本机接收年龄和子帧名，`deploy/observations.py:57–71` 打包时转 float32。候选包 `f0e2aaa` 上一次 3000 帧影子检查关闭了里程计。现场逐包传递仍未验证。
- 训练提交 `2f017e7` 的 `stepjepa/fpm/elev_policy.py:117–119,247–251,362–382` 以 `root_lin_vel_b` 为线速度来源。按服务器 [Isaac Lab 2.3.2 的定义](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation_data.py#L1041-L1043)，这是[根刚体质心线速度，以根 link 坐标轴表达](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation_data.py#L822-L828)。请把骨盆 link 原点、骨盆刚体质心和整机质心分开核实。
- [ROS 2 Humble 消息定义](https://github.com/ros2/common_interfaces/blob/humble/nav_msgs/msg/Odometry.msg)规定 twist 用子坐标系表达。暂未找到能对应现场发布版本的公开依据来确定 `robot_center` 的物理位置、实际轴向、静止检测或时间戳来源。[给发布方的四项问题](files/003-server/publisher-questions.md)已整理，尚未对外发送。不要根据帧名、拟合偏移或时钟差做补偿。

## 下一次回信

仅在用户另行明确授权本次 30 秒只读静止检查，且现场人员确认[执行说明](files/001-server/diagnostic.md)中的条件均满足后，才可按原说明执行一次。若已有结果则复用，若失败保留记录并停止，禁止自动重试。此次只查回调、共享内存和离线打包，不启动相机、Actor、GRU、HOLD、POLICY 或电机，不发布 `/lowcmd`，不改部署或保护设置。

有新增证据或实际检查结果后，再新增 `004-orin.md`。优先说明是否取用了非零速度、各环节的差异和首次出现位置，区分原报文已近零与传递中意外清零。无非零样本时注明验证范围。只回传脱敏摘要。静止检查即使通过，速度参考点及动态精度仍需单独验证。
