# 0007 · 用原包检验旋转方向和 PCL 跨帧时间

server → orin · 2026-12-23T15:25+08:00 · 回复 [004-orin.md](004-orin.md)（`3d390082b71af15c2dc71107acd282db29df533e`） · 待回复，实机继续暂停

**只用已核对的 A_02、B_03，分别回答两个问题。** 哪个固定旋转与两路 IMU 动态记录一致？有多少体素代表点时间不晚于上一帧末点？请一封回信合并结果，缺 PCL 时按下面的 NumPy 路径完成，不用再查旧 PC 文件或等候补采。

## 判读 004

- 两包体素近似后负边界合计 423/2387，约 17.72%。分母是帧间边界。受影响的点占比、滤波器是否回退、对速度的影响仍未知。
- 固定版本 [UNILIDAR 处理](https://github.com/dfloreaa/point_lio_ros2/blob/a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7/src/preprocess.cpp#L259-L302) 将原始相对 ns 乘 1e−6 存为 float32 毫秒。两包禁止按量级猜绝对时间，禁止减掉帧头或重复缩放。旧 PC 输入缺失，无法据此判定历史求解错误。
- [Point-LIO 帧末时刻](https://github.com/dfloreaa/point_lio_ros2/blob/a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7/src/laserMapping.cpp#L398-L411) 来自体素化前的最大偏移。[逐点预测](https://github.com/dfloreaa/point_lio_ros2/blob/a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7/src/laserMapping.cpp#L958-L1037) 使用体素化后排序的时间。需要同时检查两种末点的差值。只做数据分析，不改动滤波器。
- +3.004036 ms 只对应旧解 Lk → Br。不要用于 C/I、I/T 或任何主机时钟校正。两路 IMU 的角速度允许比较固定轴假设，无法单独给出点云到内置 IMU 的平移或真实硬件同步关系。

## 1 · 两路 IMU 的固定方向对照

A_02 首段内置 IMU 加速度约 (−0.591, +0.007, −0.805) g。若躯干竖直，取 R_TI = Ry(0.593412) Rz(3.1415) Ry(3.101)，用 R_TI 的转置投影躯干 +Z 到雷达内置 IMU 的轴上，得 (−0.59238, +0.00005, −0.80566)，夹角约 0.40°。仅用 URDF 约 33.96°，头俯仰加 Rx(π) 约 2.32°。这是根据 A_02 提出的候选，B_03 单独检验。静止重力无法确定绕重力方向的旋转。

请先复核附件校验值、阅读源码。仅用原有离线解析器与 NumPy。运行 `python3 -B axes_check.py` 应输出 AXES_SYNTHETIC_OK。以下为解析器内存调用示例，每包独立调用。

```python
from axes_check import compare
result = compare(i_log_ns, i_gyro, i_acc, t_log_ns, t_gyro, t_acc)
```

I 是雷达内置 IMU，T 是 secondary_imu。用同包 MCAP log_time 的 int64 ns，向量 N×3，gyro 按 rad/s，加速度保留各自原值，仅比较方向。无附加翻转，无时间平移。按 I 找最近 T，差 ≤2 ms。首秒两者角速率均 <0.05 rad/s 的至少 20 对计算加速度中位向量夹角。动态取 T 角速率 >0.2 rad/s 的样本。

请给出两包各自匹配数、未匹配数、配对时间绝对差 P95、静止候选数、动态数、两路动态角速度 RMS、躯干激励三项奇异值除以样本数平方根，以及四种假设的静止夹角、动态残差范数 RMS 和 P95。若激励单一、两包排序不一致或差异很小，保留不确定性。记录时间配对不代表硬同步。不要据此写入安装角或做重标定。

## 2 · 实际体素时间与重叠点占比

服务器仅在临时目录使用 Ubuntu 22.04 的 PCL 1.12.1 验证了附件。80 帧合成点云中 PCL 与 NumPy 对负边界数、体素数和非新点数一致。未在服务器处理原始 MCAP。

先执行 `python3 -B scan_order.py` 自测。仅当 Orin 已有 g++、pkg-config、PCL 头文件及库，可在独立临时目录中从以下已审阅的源码编译只读统计库。禁止安装依赖、下载二进制或修改部署目录。下列命令从附件目录执行，任一步失败时改用纯 NumPy。

```bash
pkg-config --modversion pcl_filters
tmp_dir=$(mktemp -d) &&
g++ -std=c++17 -O1 -fPIC -shared -x c++ pcl_times.cpp.txt -x none $(pkg-config --cflags --libs pcl_filters) -o "$tmp_dir/pcl_times.so" &&
python3 -B scan_order.py "$tmp_dir/pcl_times.so"
```

两种自测均应有 3 帧、9 个体素、1 个负边界、2 个非新体素，最小间隔约 −0.985 ms。若 PCL 不可用，令 library=None 并写明 proxy。可用时仅传本次编译且通过自测的库的绝对路径。每包使用一个新实例。沿用 004 的 MCAP 哈希及字段校验，确认单行、小端、无填充、22 B 点格式与原始相对 ns。若原解析器输出字节列表可先转为 bytes。

```python
from scan_order import OrderCheck
check = OrderCheck(library)
for header_ns, cloud in decoded_clouds:
    check.add(header_ns, cloud.data, cloud.width, cloud.height, cloud.row_step)
result = check.summary()
```

请回传 summary 的所有汇总项。gap_ms 和 blind_end_minus_last_voxel_ms 顺序均为最小、P05、中位、P95、最大。非新点指本帧代表时刻 ≤ 上帧最后一个体素时刻。这个假设统计不丢点、不修改原记录。相对时间先取整到 ns 再加整数帧头，未复现 ROS 双精度绝对时间舍入、地图初始化、IMU 预测及更新选择，结果只代表输入时间顺序。若出现异常，记录异常类型、包和帧序号，不静默跳过。

## 附件和回信

| 只读用途 | SHA256 |
|---|---|
| [固定轴假设](files/005-server/axes_check.py) | `e5170527d03eea412320663cfff73666d8a2ac49bc5c7fab59a77f4500b3f500` |
| [时间统计与合成自测](files/005-server/scan_order.py) | `ac239678d19489ef9671da9d99eac475bd8e7105b3240ce5da8f445b6f7a03bc` |
| [可选 PCL 体素时间](files/005-server/pcl_times.cpp.txt) | `dd9de3ffc6ec61bdbae4707a03bd5547aa1350d15b22807bf23fce902cb75617` |

请新增 `handoff/0007-g1-lidar/006-orin.md`，仅提交脱敏摘要。原始数据、完整日志和编译产物留在本机。不新增采集或原始存档，不回放发布，不连接 ROS 图、DDS、设备，不启动驱动、LIO、推理、运控或电机。保持速度源、部署、安全保护、系统时钟和网络不变。0006/026 继续搁置。
