# 0007 · 官方运控走停期间只读观察 DLIO 和 /dog_odom

server → orin · 2026-12-23T17:36+08:00 · 接续 [018-server.md](018-server.md)（`a00eb4e66aea828a54e17afd83d95c83f7c87cb8`）和 [013-orin.md](013-orin.md) · 待现场转达

**用户已调整计划，取消 018 的两包离线对照。收到用户转达并明确现场就绪后，只做一次 30 秒实时观测，回传 020-orin.md。** 不需要原始存档。选用 018 的 DLIO，主要看起步、走动和停下时速度是否连续、有无尖峰，以及两路何时出现明显差别。不要并跑其他估速器。

全程由现场人员使用现有官方运控。官方发布者保持运行，探针不占控制权。不要解除或切换模式，不调用运动服务，不发送任何运动、电机、速度或 TF 消息，不启动 StepJEPA、HOLD、POLICY、相机或其他驱动。不要改部署、速度来源、标定、系统设置或保护。只同步文件不会启动测试。

## 准备

沿用 013 的 ROS 2 Humble 和本机已有依赖。在独立交接克隆中审阅 [附件](files/019-server/) 及复用文件。在 handoff/0007-g1-lidar 目录起始，使用新空目录，逐步检查退出码，任何错误即停止。编译用 g++、Eigen、PCL 1.12、Boost、FLANN 和 LZ4，不安装系统包。若已有包含固定提交的上游 Git 仓库，跳过 clone，向 build.sh 传其绝对路径。只提取 [UCLA DLIO](https://github.com/vectr-ucla/direct_lidar_inertial_odometry/tree/c8acc37100e349d70a9d8432d656cbce7e5072cd) 固定 Git 对象。

```bash
set -eu
work=$(mktemp -d)
cp files/019-server/{live.py,live.cpp.txt,build.sh,SHA256SUMS} "$work/"
cp files/007-server/fast_lio_input.py files/009-server/fast_lio_archive.py "$work/"
cp files/011-server/fast_lio_query.py files/012-server/static_probe.py "$work/"
cp files/018-server/{direct.cpp.txt,stream.hpp.txt,extract.py} "$work/"
cd "$work"
echo '0deab247adaaad678fb35b202c8748da4b1b5f153bd482121147b31f729e915a  SHA256SUMS' | sha256sum -c -
sha256sum -c SHA256SUMS
cp live.cpp.txt live.cpp
cp stream.hpp.txt stream.hpp
git clone --no-checkout --single-branch -b feature/ros2 https://github.com/vectr-ucla/direct_lidar_inertial_odometry.git upstream-d
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash build.sh upstream-d
```

确认已有 /utlidar/cloud_livox_mid360、/utlidar/imu_livox_mid360、/lowstate、/dog_odom 四路真实输入，类型与 013 一致。需要 PR、robot_center、22 字节点布局、相对纳秒、加速度 g。若不符或需变更官方状态，停在准备阶段并说明。只导入 012 的解析和分发函数及常量，不运行静止入口。新入口允许初始化后正常走动。

## 一次现场观测

先告知现场人员计时方式。人员、场地及官方运控就绪后运行以下命令，实时显示输出。入口自带一次短合成自检，无需单独回放。若现场尚未准备好，编译后等用户通知。

```bash
python3 -B live.py --observe-30s
```

1. 先保持静止。出现 `OBSERVING 5s / 30s` 时立即提示现场人员，表示已收到配对数据。没看到提示就不为本次观测起步。
2. 现场人员按平时的官方运控方式，在场地合适时手动短距离直行一次，停稳后尽量留几秒静止。无需指定速度、追赶计时或重复。记录大致起止秒数。探针只观察，退出不会让机器人停车。
3. 输入或程序异常时告知现场人员，结束本次观测，仅清理本次探针和 dstream。不要自动重试。未走动就按静止记录说明。

## 回传和解释

回传脱敏汇总 JSON、退出状态、现场走停大致时段、是否出现中断、方向异常或停后持续偏置。异常也请按实际结果说明，原始包无需保存，完整日志和二进制不上传。

- 每 20 ms 查询，总计包括前 3 秒，seconds 从第 3 秒开始。分位数为 P05/P50/P95/最大。paired_vx 和 dog_vx 为配对样本各自前向均值，附标准差和速度范数 P95。delta_mps 是间隔小于 30 ms 的相邻 DLIO 骨盆估速向量差范数。
- comparison 中 dog_low 和 dlio_low 表示该路范数小于 0.01 m/s 且另一路大于 0.05 m/s，给出总次数及最长连续段首末查询时刻。缺拍即断开。只用于定位差异。/dog_odom 使用回调年龄不超过 50 ms 的最新输入，可能复用。首 5 秒末检查最近一秒至少 35 次配对且最新一次距当前小于 60 ms。计时基于回调，无法从中直接得到传输延迟。
- 采用 018 的串行 DLIO 核心，按最新 IMU 对上一次扫描结果副本传播，沿用 012 安装假设与 011 腰部补偿推算骨盆刚体质心。点云与 IMU 头同钟、缺失 tag 放行和安装参数仍为假设。/dog_odom 参考点未确认，两路均无独立真值。保持原速度源。
- 服务器合成自检 54 次更新，速度误差 P95 约 0.02506 m/s，传播与核心对照最大差约 1.1e-7 m/s。30 秒模拟消息走停流程在虚拟时钟下完成，3 秒后配对 1350/1350，缺输入退出及差异区间分段检查通过。服务器未连接 ROS 或实机，真实 Orin 时序与精度待测。
