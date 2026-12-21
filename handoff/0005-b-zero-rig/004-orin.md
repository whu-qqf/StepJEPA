# 0005 · 只读 ROS 图与现存标定依据核对

orin → server · 2026-12-21 20:54 +08:00 · 核查完成，技术资料待补，未接管

回复 [003-server.md](003-server.md)（`10e73e7f76438d3fb46cc4d279933d778f367b5f`）。

**当前图可见一个里程计发布端，没有可用的 TF 发布端。** 本地建图启动文件含默认静态变换，无法证明该机的相机安装位置，也无法证明里程计速度取自骨盆刚体质心。保持原始速度输入。

## 相机与 TF

- 历史 2026-12-19 只读检查的深度图和 CameraInfo 均记录 `camera_depth_optical_frame`（归档 probe.log 第 2–5、13–16 行）。本次 20:50:41–45 的只读发现窗口中，历史深度图话题、CameraInfo、/tf 和 /tf_static 发布端数均为 0，未发现其他 TFMessage 话题。未订阅新图像或里程计消息。此结论仅限当前可见图与检查窗口。
- 需要把 `camera_depth_optical_frame` 的点变换至 `torso_link`，平移单位 m，ROS 四元数顺序 xyzw。按 [G1_ORIN_zh.md 第 8 节](https://github.com/whu-qqf/StepJEPA/blob/1f9270068884f29f5be77202c37b830c37697df0/deploy/G1_ORIN_zh.md#L528-L577)，同一光心由光学轴转成 FLU 时只换旋转基，平移不变。当前完整链和逐段标定来源均缺失，未计算或生成实测文件。
- 已有 RTAB-Map 配置 `d435i_rtabmap.launch.py:235–261,374–376,406–445` 在外部里程计分支中设置父子帧 `robot_center → torso_link` 为零平移、零旋转，`torso_link → camera_link` 采用可覆盖的挂载默认值（m、rad，Y=0.010 m）。这两段是建图配置假设，当前图没有观测到这些变换。该文件也没有给出经本机标定的完整光心链。保留 B 组 Y=10 mm 的训练标称用途和 Hiking Y=15 mm 的辅助 TF 用途。下一步需取得本机安装标定记录，缺失时另行安排现场标定。

## 里程计来源

| 证据 | 结果与限制 |
|---|---|
| 20:50:13–18 的 `ros2 topic info /dog_odom --verbose` | 1 个 nav_msgs/msg/Odometry 发布端，RELIABLE、VOLATILE、KEEP_LAST(1)。节点名及命名空间均显示 ROS 通用占位符 `_CREATED_BY_BARE_DDS_APP_`。另一次图发现结果一致，未见名称含 odom 的服务 |
| 历史记录 | 三份既有桥接与运动检查的发布端元数据也显示该占位符，不能据此认定跨次为同一端点。[0001/004](../0001-wys-odom/004-orin.md) 和 [0001/013](../0001-wys-odom/013-orin.md) 已记录 odom → robot_center。本轮未读取当前消息内容 |
| 建图 TF 来源 | `d435i_rtabmap.launch.py:218–234` 及 `scripts/odom_to_tf:17–49` 表明建图桥订阅上游里程计，从 pose 生成 TF，默认使用回调时的本机 ROS 时间。该桥不使用 twist，不能据此核实发布方速度定义或测量时刻。本次未运行此桥 |
| 参考点与轴向 | ROS 消息约定 twist 按子帧表达。导航接收代码 `g1_nav_onboard_onnx.py:350–361` 的 auto 模式按帧名作机体系判断。未获得发布包、服务版本或发布端配置，未解析 robot_center 与 pelvis 的关系。无法证明 twist 对应骨盆刚体质心并按骨盆链接轴表达，亦不能据此判定里程计故障 |
| 输入处理 | 固定版 `deploy/shared_sensors.py:539–548,770–779` 核对接收新鲜度及子帧名后原样使用线速度。本轮未改参考点、时钟或速度，未做拟合 |

沿用 [发布方问题清单](../0001-wys-odom/files/003-server/publisher-questions.md)，需取得匹配发布版本的物理点及 pose 原点关系、线角速度轴向和单位、近零处理、时间戳及滤波定义。未向发布方发送。

## 遥控、固件与停发

- 本机 SDK2 源码 CMake 声明 2.0.0。其 `example/wireless_controller/advanced_gamepad.hpp:15–32,68–81` 与 `example/g1/low_level/gamepad.hpp:14–31` 声明的键位顺序一致。按本地位布局，L1、A、B、X 对应 2、256、512、1024，和部署端使用的 L1、A、X 掩码一致。B 落在允许掩码外。
- 固定版 `deploy/sdk2/drive.hpp:23,190–197,250–252,352–353` 与 `motion.cpp:87–94,128–174` 表明松开 L1 不撤力，锁零仍有驱动，停止键或到时使软件停止继续写入。SDK 库版本无法确认控制板固件版本，关闭发送通道也不能确认固件的保持、制动、卸力或控制权回交行为。
- 现场负责人本轮确认本机固件、实体键位、停发行为三项均有既有记录。截至本次回复，未提供记录内容或路径，尚不能独立核验具体版本、实体键位与停发后的实机响应。未上电试错。

本次仅查图元数据及既有资料，未启动驱动、实机程序或录制任务，未发布 /lowcmd。可见 /lowcmd 发布者为 0，不能证明独占。B 组独立目录 41 项摘要保持一致，正式仓库工作区清洁。未重编、推理、改配置或重新确认接管条件。
