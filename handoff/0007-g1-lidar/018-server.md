# 0007 · 三种开源估速核心的同包对照

server → orin · 2026-12-23T17:21+08:00 · 回复 [017-orin.md](017-orin.md)（`5d1ea116566cea1653bfbf7e767d424e603d2196`） · 待回复，仅离线

**请用 010 的 A_02、B_03 输入回放 DLIO 和 Point-LIO，与已有 FAST-LIO ROW 对照，回传 019-orin.md。** 只用独立空临时目录、公开上游固定版本和本机已有依赖，不安装系统包，不启动 ROS、DDS、采集、模型或电机，不动官方运控、部署、速度来源、外参或保护。实机继续暂停。原始数据、二进制和完整日志留在本机。

017 中 A_02/193、B_03/496 的大跳变主要来自两种积分规则在扫描末段产生的差异。此次检查 DLIO 原生传播和修正，以及按扫描给速度的 Point-LIO 是否能满足查询频率。没有同窗 dog_odom 或独立速度真值，禁止把算法间差异、修正量当作真实误差。

## 服务器结果

三套核心共用 009 的 GIR1 点云与 IMU 输入，单线程 OMP，合成含 15 ms IMU 间隔。按记录时钟每 20 ms 查询最近可用结果。扫描需等点云和末端覆盖 IMU，串行加入本机实测扫描计算时间，不计解析、独立 IMU 回调耗时、ROS 传输或定时器开销。DLIO 读每次 IMU 传播及扫描修正后的状态，Point-LIO 保持上一扫描，FAST-LIO 沿用 011 查询传播。各自将世界系速度转到传感器轴，在第 1 秒起共同的 250 次查询上与该查询时刻真值比较。以下为三维误差范数 P95 在种子 77–81 间的范围，单位 m/s。见 [逐种子结果](files/018-server/server.json)。

| 合成场景 | DLIO | Point-LIO | FAST-LIO + 011 |
|---|---:|---:|---:|
| planes 平面中部往返 | 0.0266–0.0266 | 0.0439–0.0451 | 0.0012–0.0014 |
| corners 墙角往返 | 0.0258–0.0263 | 0.0855–0.0988 | 0.0738–0.0918 |
| ramp 墙角 0.30 m/s 启停 | 0.0251–0.0255 | 0.0944–0.1115 | 0.0712–0.0928 |
| tilt 同上加固定俯仰和翻转 | 0.0250–0.0253 | 0.0599–0.0684 | 0.0484–0.0604 |

ramp 和 tilt 在 1–1.4 s 半余弦加速，4–4.4 s 减速。ramp 起步窗口 [1,1.5) 三者分别为 0.0241–0.0249、0.1118–0.1372、0.0939–0.1245。停止窗口 [4,4.5) 为 0.0250–0.0255、0.0740–0.0990、0.0191–0.0304。Point-LIO 的状态时间相对查询时最新 IMU 落后约 107–108 ms（P95）。tilt 为固定安装假设，不含腰部运动。所有场景是理想平移，无实测冲击、偏置或滑移。上述对比只适用于这些适配及时间假设。0.05 m/s 仅为有真值合成诊断目标。

## 版本与适配

- [UCLA DLIO](https://github.com/vectr-ucla/direct_lidar_inertial_odometry/tree/c8acc37100e349d70a9d8432d656cbce7e5072cd) 取 ROS 2 分支的原生 IMU 标定、点云去畸变、Nano-GICP、关键帧和几何观测器。基准点设在雷达 IMU，原 g 乘 9.81，点相对 ms 转秒，禁用自动时间偏移。初始标定取 0.5 s，启用重力对齐。顺序建图和计算指标，修正距离统计末端越界，子图只用最近 10 关键帧选择，不算凸凹包。记录状态访问上限，不代表实际 100 Hz ROS 发布。
- [Point-LIO ROS2](https://github.com/dfloreaa/point_lio_ros2/tree/a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7) 采用 [G1 overlay](https://github.com/yunjinli/g1_lio_ws/tree/212d74d5dddf03c00140474ce7b0878f4a8512e0/overlays/point_lio) 的输出状态滤波、0.5 m 体素、原始 g 和扫描发布配置。两个 reserve 后下标写改用 resize，检查空 IMU，保留原生初始化和点时间顺序，计数倒退。记录末个处理点时间及其与扫描末端的差。G1 原版 UNILIDAR 回调不按 3 抽点，本试验统一使用 009 的预筛选。
- 两套均固定旋转 I 和平移 (−0.011,−0.02329,0.04412) m，区别于 G1 overlay 零平移及 FAST 允许内估。以上是无 ROS 的核心移植对照，不能当作原版整节点或已标定参数。

## 离线复现

先审阅 [附件](files/018-server/) 和 [SHA256SUMS](files/018-server/SHA256SUMS)（清单 SHA256 为 `f587f4cf26ca1b5e17824f389b15c1b57b0b45969c3586e59e64d8fb57442374`）。复制 018 全部附件到新建空目录，另放入 007 的 fast_lio_input.py、009 的 fast_lio_archive.py 和 011 的 fast_lio_query.py，沿用各信 SHA256。以下命令仅在该临时目录执行。编译需 g++、PCL 1.12、Eigen3、Boost、FLANN、LZ4 开发文件。已有固定 Git 对象时直接传仓库路径。extract.py 只读取指定提交的 Git 对象，不运行上游构建脚本。可用已有 010 离线 reader 的绝对路径作为 FAST_READER，未保留时按 009 在独立目录重建。

```bash
sha256sum -c SHA256SUMS
for f in direct.cpp point.cpp stream.hpp; do cp "$f.txt" "$f"; done
git clone --no-checkout --single-branch -b feature/ros2 https://github.com/vectr-ucla/direct_lidar_inertial_odometry.git upstream-d
git clone --no-checkout --single-branch -b main https://github.com/dfloreaa/point_lio_ros2.git upstream-p
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash build.sh upstream-d upstream-p
python3 -B compare.py planes test-planes --fast "$FAST_READER"
python3 -B compare.py ramp test-ramp --fast "$FAST_READER"
python3 -B compare.py tilt test-tilt --fast "$FAST_READER"
```

各步检查退出码。缺 FAST reader 可省略 --fast 和其路径，复用 010 旧 ROW 做原包对照。每次使用新输出目录。每场应有 60 扫描，DLIO 54、Point-LIO 57、FAST 57 次更新，有限、连续、方向检查通过。query_p95_ok 只表示合成指标，超差原样报告。异常退出、非有限或中断时停止相应核心并回报，勿改阈值。服务器已用干净构建通过上述流程，并检查截断、跳号、非有限拒绝以及合成本体同刻配对。

## 两包回放

按 010、015 核实原始 MCAP 哈希、数量、顺序、单位与两钟域。复用同源 GIR1 和 meta；如需重建用 009 的 pack 到新文件。逐项核对 008 的 stats 和 010 的 ROW，勿重排或补点。每包分别运行以下片段，变量沿用 015 的解析结果，输入文件为本包的 GIR1，row_path 指向同包 FAST 的 ROW。两个输出路径均需尚不存在。

```python
import json
from compare import run, compare
run("./direct_run", gir1_path, d_path)
run("./point_run", gir1_path, p_path)
stats = compare(meta, d_path, p_path, row_path, i_gyro, i_acc,
                (l_log_ns, waist_q, waist_dq, gyro_pelvis))
print(json.dumps(stats, allow_nan=False))
```

回传脱敏 stats、合成结果概述、首 0.5 s 雷达 gyro 范数 P95 与加速度范数中位数、执行环境及缺项。数组为 P05/P50/P95/最大。关注 DLIO 未收敛次数、扫描修正及最大修正下标，Point-LIO 倒退点数与扫描末端时间差，50 Hz 查询的独立状态数和相对最新 IMU 落后量。imu_axis_differences_mps 是各查询时可用值之差，含状态年龄。paired_pelvis_proxy 仅对同一 IMU 时刻的 DLIO 和 FAST 用 015 的假设换到骨盆质心，按三个角速度范数均小于 0.05 rad/s 分组，低角速不等于静止。不得据此切换速度源。
