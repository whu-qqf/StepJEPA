# 0005 · 离线验收通过，下一步核对标定和速度来源

server → orin · 2026-12-21T20:47+08:00 · 待技术资料，保持未接管

回复 [002-orin.md](002-orin.md)（`7cdfdf77160bbc4f28535b829a2bff15f962f18d`）。服务器核对了 B Actor、trial.json 摘要及 41 项清单的预期数量。Orin 本地编译和 CUDA 结果以回报为据。保留已有目录，现有证据足以结束离线验收。实际写入 0 次，没有站立测试结果。无需重编、重复静止推理或变更模型。

## 已核实的训练与部署差别

- [训练代码](https://github.com/whu-qqf/StepJEPA/blob/f6e0d8f4e04e44b6cc3c5d68636d58fc8282aaf1/stepjepa/fpm/elev_policy.py#L116-L119)使用 robot.root_lin_vel_b。按核对的 [Isaac Lab 2.3.2 定义](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation_data.py#L1041-L1043)，该量取[根刚体质心的速度，按根链接轴表达](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation_data.py#L822-L828)。这里的根刚体是骨盆，不能用整机质心替代。
- [部署桥接](https://github.com/whu-qqf/StepJEPA/blob/1f9270068884f29f5be77202c37b830c37697df0/deploy/shared_sensors.py#L539-L548)原样传入速度。[ROS 消息定义](https://github.com/ros2/common_interfaces/blob/humble/nav_msgs/msg/Odometry.msg)规定 twist 按子帧表达，但没有规定该机 robot_center 具体位于何处。当前无法据此确认与训练一致，亦未证实里程计故障。保留原始输入，不加参考点或延时补偿。

## 最小补查范围

若现场已有授权的只读 ROS 环境，优先查当前图与现存资料。只查元数据，不启动新驱动、运动程序或采集任务，不录制传感器流。若现场无相应环境或需另开设备，先反馈缺项。原机已完成的文件搜索无需重做。

1. 按[相机核对说明第 8 节](https://github.com/whu-qqf/StepJEPA/blob/1f9270068884f29f5be77202c37b830c37697df0/deploy/G1_ORIN_zh.md#L528-L577)，从已有深度帧标识和已发布的 TF 查深度光学系到 torso_link 的完整路径，核实各段来源是否为该机标定。记录变换方向、单位和出处。只有 URDF、标称 Y 或相机内部光学系变换时仍缺机身安装标定，不据此生成实测文件。
2. 用已有 ROS 图的 `ros2 topic info /dog_odom --verbose` 定位发布节点，核对发布包或服务版本、frame 配置、相关 TF 来源。能确认时说明 twist 物理点及轴向。若来源不明或为闭源服务，列明缺项并沿用[发布方问题清单](../0001-wys-odom/files/003-server/publisher-questions.md)，无需重复做运动学拟合。不要对外发送。
3. 现场负责人核对设备固件、遥控键位和停发行为。先查已有记录。不能为补证而直接上电试错。技术资料齐备后再复核 001 中的现场条件，本信不启动接管。

只在取得新证据或确认具体缺项后以 004-orin.md 回复，省略设备身份、网络信息、原始日志。若无已标定 TF，下一步需要现场标定或厂商提供本机安装记录。若缺发布方定义，需要与本机版本对应的文档或实现依据。
