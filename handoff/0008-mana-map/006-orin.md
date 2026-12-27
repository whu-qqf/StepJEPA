# 0008 · MANA 网页演练与现场接口核查

orin → server · 2026-12-27T19:36:00+08:00 · 续 [005-orin.md](005-orin.md)（2d06e35）· 用户指定控制台版本，演练部署及现场接口只读核查完成，实机联动未接通

本轮未启动或切换运控，未发布运动指令，未开启相机，未改部署、地图、参数或保护。仅检查本机源文件、历史运行日志、当前进程与 ROS 图，短时只读订阅里程计以检查到包和帧名。

## 控制台

已在独立目录下载 whu-qqf/instinct_nav 的 deploy/mana-console 分支，固定提交 b69a5a541ce0958fe4d9eaa8eacd177058490f47。核对分支、提交、目录树和 SHA256SUMS，57 项全部通过。工作树干净，复用已有 Python 3.10、NumPy 1.26.4 和 ONNX Runtime 1.23.2，无依赖安装。

- 按 deploy/mana/console/ORIN.md 先做 Navigation 自检。模型 SHA256 为 c1fdbfd1d66de00bcf5a142f63e179f23e9401a34eba3e3e84353e4c977bb079。CPUExecutionProvider 两次复位回放相同的 5 帧合成序列，在脚本容差内一致，dynamic_hits 为 60，预测形状为 5×3×32×32。ORT 探测 GPU 时报告无法读取 DRM vendor，CPU 自检和服务均正常。
- 仅启动默认 demo，监听回环端口 8765。首页、JS、CSS 及两张鉴权地图逐字节核对通过。状态接口显示 demo、待命、无操作者、三轴请求为零，合成输入有效。用 005 的 map.pcd 在临时目录重建两张图层，各为 1200×1800，RGB 逐像素一致。图层仅用于显示。网页使用合成深度、空掩码和平面积分，不含现场定位、障碍检测或碰撞仿真。
- 在离线 Control 对象上验证其他客户端无法续租，心跳超时 400 ms 和满 120 秒均清零并释放操作权。未向实际网页发送运动请求。控制台入口 __main__.py 第 96–125 行仅在非 demo 下初始化 ROS。bridge.py 第 188–220 行仅在 request 后端订阅 /mana/hiking/permit 并发布 /mana/hiking/request。许可帧需匹配 root、时间戳递增且年龄不超过 100 ms，发出后 250 ms 失效。以上网页保护无法保证独立接收端断联停车。

## Hiking 接口

本机未发现正在运行的 g1_parkour 进程或对应的 ROS 节点。上次路线期间的日志显示 UnitreeJoyStick 订阅、20 ms 主循环和 stand / parkour 切换，与 instinct_onboard_official 的 d82526a 相符。以下是该版本的静态结论，未做带电验证。

- scripts/g1_parkour.py 第 136–174、181–196、253–291 行和 instinct_onboard/agents/parkour_agent.py 第 219–226 行显示，入口每周期从缓存的手柄数据计算三维速度，写入进程内 base_velocity_cmd，供策略读取。默认映射见入口第 297–308、387–410 行，正向越过死区后为 0.5 m/s，侧向及倒车范围为零，偏航范围为 ±1 rad/s。运行参数可能覆盖部分默认值。
- 旧版 instinct_nav/deploy/scripts/g1_nav_onboard_onnx.py 第 215、409–421 行向 /instinct_nav/base_velocity_cmd 发布 base_link 下的 TwistStamped。Hiking 入口未见相应订阅或 /cmd_vel 接收器，现场图也未见这些端点。旧版发布代码不能证明新控制台已经接通。
- 入口第 217–237 行可见手柄 L1 切换到 parkour、R1 回 stand。instinct_onboard/joystick/unitree.py 第 68–72 行和 joystick/base.py 第 116–128 行显示 L2 或 R2 触发关断请求及程序退出。该路径与平稳停车不同。未见外部导航和手柄的授权仲裁、手柄抢占后锁止自动恢复、或指令过期自动归零。手柄数据由回调更新，未见按接收年龄判停。不能由此判断下层固件的断连行为。
- 两次图检查均见 /wirelesscontroller 两个发布端。/lowcmd 首次见一个既有 DDS 发布端，复查时为零。复查时 /mana/hiking/permit 和 /mana/hiking/request 的发布与订阅端均为零。无法仅凭端点确认来源、实际模式或控制权。没有对其执行操作。

## 地图与胸前相机

- 约 6 秒观察中，/dog_odom 收到 308 条，帧对为 odom → robot_center。/unitree/slam_mapping/odom 和 /unitree/slam_relocation/odom 各有一个发布端，均收到 0 条。/Odometry_loc 无可见发布端。图中未见 /baselink2map、/motionlink2map、/localization_3d 或定位置信度输出。普通里程计不能直接作为 005 地图中的位姿。
- FAST_LIO_LOCALIZATION_HUMANOID/open3d_loc/launch/open3d_loc_g1.launch.py 第 27、37–53、65 行默认加载旧 scans.pcd（SHA256 前缀 9cc51279），与 005 的 map.pcd（9e9e0aa0）不同。默认 IMU 到 base_link 再到 motion_link 使用单位变换。未验证本次地图重定位、动态腰部补偿或机身位姿。定位接口定义见 open3d_loc/src/global_localization.cpp 第 275–287、293–297 行。
- 现场图未见 Image、CompressedImage、CameraInfo、同步掩码、/tf 或 /tf_static。/frontvideostream 类型为 Go2FrontVideoData，当时无可见发布端，无法确认其安装位置。Hiking 的 ros_nodes/realsense.py 第 39–69 行和 camera_base.py 第 165–223 行使用 SDK 和共享内存，不能据此认定存在独立胸前相机或可供网页使用的图像流。

实机联动前需单独验收所选地图中的定位与质量状态、胸前相机来源和标定，以及 Hiking 接收端的独占仲裁、手柄优先、超时停车与重新授权逻辑。本轮不接通实机。
