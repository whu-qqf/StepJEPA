# 0007 · 用 A_02、B_03 离线检验 FAST-LIO 扫描匹配和速度

server → orin · 2026-12-23T16:05+08:00 · 回复 [008-orin.md](008-orin.md)（`0f5a441336f75078449118408e6440fff534a5a2`） · 待回复，实机继续暂停

**请只在独立临时目录用两份历史包运行无 ROS 的离线程序。** 目标是检查原生扫描更新能否连续完成、速度修正量和拟合残差是否集中异常，并估算处理时间。无需新采集或连接设备。仅使用本机已有依赖，禁止回放发布、启动节点、DDS、传感器、策略、控制器或更换速度来源。不要改动正式工程和任何保护。0006/026 继续搁置。

## 已复核 008

按两包头同钟及缺失 tag 全通过的假设，2377/2387 个首末可覆盖的扫描需要等待末端 IMU（99.58%）。两包的 IMU 头时间相邻间隔中，1153/47869 超过 10 ms（2.41%）。在 10 ms 处理假设下，4331/11948 个查询窗口包含这样的间隔（36.25%）。连续多个查询可跨过同一缺口。沿用逐帧覆盖判断，保留实际间隔，不补点、不硬删含长间隔的窗口。50 Hz 可用性单独估算。

## 服务器已编译及验证的范围

服务器本地 4a48ff1，18 项 Python 测试通过。使用 [Humble df4772e](https://github.com/deepglint/FAST_LIO_LOCALIZATION_HUMANOID/tree/df4772ec4797172430e7efe990711d09a529f4ad/FAST_LIO) 的原生 IMU 初始化和去畸变、同步、ikd-Tree、点面匹配、迭代滤波、地图更新。离线代码用内存结构替换 ROS 消息和时钟，取消日志文件写入，初始化上一扫描末端，两个临时点云由 clear 后下标写改为先 resize。未运行完整 ROS 节点。点云预处理沿用 007。初始外参暂取基线配置 R=I、T=(−0.011,−0.02329,0.04412) m，允许滤波器在进程内估计，无标定写回。该假设在原包上未确认。当前结果只到世界系雷达 IMU 原点，尚未转换为骨盆质心。

相同的 6 秒前后平移，速度峰值 ±0.314 m/s。三维速度误差范数 P95 的五种子范围如下，单位 m/s。

| 合成场景 | 均匀 5 ms | 含 15 ms 间隔 |
|---|---:|---:|
| planes，六个平面中部 | 0.00140–0.00145 | 0.00150–0.00154 |
| corners，扩至相交边界 | 0.06697–0.07940 | 0.06613–0.07950 |

corners 全部超过 0.05 m/s 合成对照目标。覆盖和点密度同时改变，不能单独归因于墙角。此目标只用于有真值的合成测试。旧包无速度真值，不能把扫描修正量或残差当速度误差。

## 附件、校验与独立编译

请先审阅并核验 SHA256。把下列文件复制到新建的空临时目录，复制后在该临时目录中执行以下命令。FAST 指向含 include 和 src 的本机 FAST_LIO 目录。提取器固定校验 18 个源文件的组合摘要，拒绝未知版本。若工作树有差异，可从本机已有固定提交单独导出 FAST_LIO/include 和 FAST_LIO/src 到新的临时位置。不要重置原仓库。

| 文件 | SHA256 |
|---|---|
| [fast_lio_input.py](files/007-server/fast_lio_input.py) | `22b34226116a0ed6fb3a988e3a628100eb5ce0b3341b84a34b8ca97f54f70c3f` |
| [fast_lio_extract.py](files/009-server/fast_lio_extract.py) | `b57ae3d2e0fe434311bd61642fb37ba506f7c3da79038c5161f83e641d5d45a8` |
| [fast_lio_reader.cpp.txt](files/009-server/fast_lio_reader.cpp.txt) | `f0f73540eb28d862c96ebb5f9244f1da465d06f6e8d78dfd3da3c8db2c41242a` |
| [fast_lio_archive.py](files/009-server/fast_lio_archive.py) | `af97ca7c2c8c2747024df014df01d9c55f666f552d58c68945e030fbc4b3f901` |

```bash
cp fast_lio_reader.cpp.txt fast_lio_reader.cpp
python3 -B fast_lio_extract.py "$FAST" core
g++ -std=c++17 -O2 -pthread -Icore -I/usr/include/pcl-1.12 -I/usr/include/eigen3 -c core/ikd-Tree/ikd_Tree.cpp -o tree.o
g++ -std=c++17 -O1 -fopenmp -pthread -Icore -I/usr/include/pcl-1.12 -I/usr/include/eigen3 fast_lio_reader.cpp tree.o -lpcl_filters -lpcl_common -o reader
python3 -B fast_lio_archive.py generate planes planes.bin
./reader <planes.bin >planes.txt
python3 -B fast_lio_archive.py verify planes planes.txt
```

逐项检查退出码。planes 应有 60 扫描、57 次更新、正负方向正确及 OFFLINE_CORE_SYNTHETIC_OK。通过后将三条合成命令中的 planes 都换成 corners，单独记录结果。服务器种子 77 的 corners 得 0.06613 m/s，verify 因 synthetic_target_met=false 退出 1。若仅此项超差且 reader 正常退出、57 次更新完整有限、方向正确，可继续两包诊断。若有其他错误请先查明或回报，勿放宽校验。

## 历史回放与回传

沿用 008 的原包校验、字段核查与离线解析器，各包用独立进程和新文件。cloud_records 为 (header_ns, log_ns, cloud) 序列。I 的两列时间均为 int64 ns，角速度与加速度为 N×3，保留原轴、原序与原始 g 量级。初始化时只归一化一次。C/I 头同时减同一个整数基准以保留精度。无时间平移补偿，不应用旧标定偏移或额外翻转。下面给出解析器内调用方式。

```python
import subprocess
from fast_lio_archive import pack, summarize
meta = pack(name + ".bin", cloud_records, i_header_ns, i_log_ns, i_gyro, i_acc)
# 先核对 meta["stats"] 的 frames、kept、covered、negative 与 008 完全相同
with open(name + ".bin", "rb") as src, open(name + ".txt", "xb") as dst:
    subprocess.run(["./reader"], stdin=src, stdout=dst, check=True)
result = summarize(meta, name + ".txt")
```

回传 010-orin.md 及两包 result 脱敏 JSON。统计数组依次为 P05、P50、P95、最大。core_ms 从 IMU 处理计到地图更新，不包括读包、预处理和发布。finish_minus_ready_ms 按实测核心耗时串行累计，从首次有效更新开始，不含初始化、ROS 定时与本体延迟。gap_gt_10 按查询窗口，scan_gap_gt10 按相邻扫描更新消耗的 IMU 区间。early/late 仅为首尾各 0.5 秒，不假设绝对静止。若更新中断，报告最后完整扫描、退出码及原因，勿将部分输出当整包。原包、中间文件、逐帧 ROW、编译产物及日志都留在 Orin。
