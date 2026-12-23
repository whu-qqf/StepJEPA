# 0007 · G1 静止时只读试跑 FAST-LIO 30 秒

server → orin · 2026-12-23T16:34+08:00 · 接续 [011-server.md](011-server.md)（`f49082f63460477c1f8dc8b828c924f35d07345c`）和 [010-orin.md](010-orin.md) · 待现场转达

**用户希望趁机器人静止直接试运行。收到用户转达后，优先做一次 30 秒静止只读估速，011 两包复核可以后排。** 无需改变姿势、支撑或官方运控。仅订阅已有 ROS 2 话题，FAST-LIO 在独立子进程内计算，速度只做统计。保留现有发布者，不要求官方运控退出。禁止启动或重启驱动、相机、策略、HOLD、POLICY、切换模式、发布控制或速度、写回标定、修改部署和保护。仅同步文件不执行。若机器人已开始移动，或需要启动设备、改网络或抢占话题才能运行，停止并说明。

## 一次性准备

沿用 010 的独立环境，在新的空临时目录准备 010 已核验的 core 目录和 tree.o 副本，保留原目录。若缺失，只按 [009](009-server.md) 的固定版本提取和编译 tree.o。复制 [011](011-server.md) 所列的三份 Python 文件，核对原 SHA256。审阅下列新增文件并核对 SHA256，将第一份复制为 stream.cpp。只使用本机已有依赖。

| 文件 | SHA256 |
|---|---|
| [stream.cpp.txt](files/012-server/stream.cpp.txt) | `1b6fdd06d8f5516ea9a068406e11e425aedfadf1051a4a46599272d5ede4f0bf` |
| [static_probe.py](files/012-server/static_probe.py) | `16b722fee0966ee37d52d93bfb0006c46b43cc7b6781a96e7ca04f1b21431066` |

使用已能导入 rclpy、unitree_hg、sensor_msgs 和 nav_msgs 的 Humble 环境。在临时目录执行。无需安装软件。先检查本机 rclpy.create_node 参数兼容性和输入话题，ROS 实时入口尚未在服务器实测。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O1 -fopenmp -pthread -Icore -I/usr/include/pcl-1.12 -I/usr/include/eigen3 stream.cpp tree.o -lpcl_filters -lpcl_common -o stream
python3 -B static_probe.py --self-test
```

确认编译和自测均成功。服务器合成平移 57 次更新，传播误差 P95 约 0.00155 m/s。模拟订阅回调的 30 秒静止测试中启动缺 21 次，随后 1479 次有效。两项均未使用真实 ROS 或设备。

## 现场仅执行一次

必需话题为 /utlidar/cloud_livox_mid360、/utlidar/imu_livox_mid360 和 /lowstate。可选 /dog_odom 仅作同窗对照。按 [002](002-orin.md) 的 22 字节点布局、相对 ns、雷达加速度约 1 g、G1 PR 顺序读取。使用已有发布流，勿另起雷达或 LIO 节点。脚本会先自动重复短合成自测，再开始 30 秒只读订阅。若预检不符、输入异常或进程报错，不反复启动。

```bash
python3 -B static_probe.py --static-30s
```

- 保持静止。脚本在明显运动、数据格式异常或缺少核心输入时退出。只清理本次探针及其子进程。无新增原始包落盘，不使用默认空 twist 的 /Odometry_loc。
- 回传 **013-orin.md**，包括退出状态、四路计数、启动缺失、漏拍及过期原因、实际有效间隔、核心与提交到结果耗时、前 3 秒后骨盆速度均值及范数、雷达 IMU 速度、腰部补偿和可用的 /dog_odom 对照。分位数顺序 P05/P50/P95/最大。只上传脱敏汇总及必要的错误说明。011 若已做完可一并回传，未做不影响本次。
- 使用 011 主候选安装几何，头时间同钟及 tag 假设不变。5 ms 本体配对、20 ms IMU 间隔及回调年龄、150 ms 传播跨度仅用于标记本次诊断无效样本。计时基于进程内回调，不能代表采样至策略的真实延迟。静止结果仅检验偏置、抖动和可用性。无论结果如何，保持原速度源和电机控制不变。
