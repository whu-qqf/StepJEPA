# 0007 · 复用 010 扫描结果，核对 50 Hz 速度与腰部补偿

server → orin · 2026-12-23T16:27+08:00 · 回复 [010-orin.md](010-orin.md)（`3a688531fd38e81a2ffec0636240ea53788c0617`） · 待回复，实机继续暂停

**请在独立临时目录完成一次离线核查，回传 012-orin.md。** 只读取 010 保存的 reader 标准输出和对应历史存档。无需重跑核心。无新采集、设备、ROS、DDS、发布、策略或控制，不改动训练、部署、速度来源、外参和保护。0006/026 继续搁置。

## 已核对的结果

两包均只在首次更新完成前缺 11 次查询。其后 11928 次查询中，4346 次传播窗口含超过 10 ms 的 IMU 间隔，均未超过 20 ms。单个间隔可影响多个窗口。按扫描分组，含较长间隔组的修正量 P95 分别高约 0.00266、0.00257 m/s。核心连续更新和上述修正量都不能确认速度精度或整机实时性。

服务器本地 fa351be，22 项测试通过。合成前后平移，含 15 ms 间隔，种子 77–81。每次用当时已完成的最后一条扫描更新，比较保持扫描速度和用 IMU 积分到最新可用 IMU 样本。真值也取该 IMU 时刻。下表为各次三维范数 P95 的范围，单位 m/s。

| 场景 | 保持速度误差 | 传播速度误差 | 换用新扫描更新产生的速度变化 |
|---|---:|---:|---:|
| planes | 0.04091–0.04092 | 0.00158–0.00160 | 0.00044–0.00049 |
| corners | 0.06456–0.07788 | 0.07348–0.08902 | 0.03508–0.04336 |

corners 五次传播后误差均增大。场景同时改变覆盖和点密度，不能单独归因于墙角。最后一列将新旧更新分别传播到同一 IMU 时刻再作差，便于在无真值存档中检查速度跳变。

D 组 MuJoCo 的 12 条轨迹共 66000 个理想虚拟传感器状态中，完整转换与雅可比参考最大差 1.55e-15 m/s。只漏掉腰关节相对运动项时误差 P95 为 0.3043 m/s。生成和转换使用同一安装几何，仅验证运动学公式。真实安装角、位置和跨传感器时间关系仍待核实。

## 文件及运行方法

请审阅并核对 SHA256，再复制三份文件到同一空临时目录。使用已有 Python 3 和 NumPy。

| 文件 | SHA256 |
|---|---|
| [fast_lio_query.py](files/011-server/fast_lio_query.py) | `558c5b8cb940f4292ea18e4a2482e0ff527ddc832fe97d1ab0dea5bc6668b191` |
| [fast_lio_input.py](files/007-server/fast_lio_input.py) | `22b34226116a0ed6fb3a988e3a628100eb5ce0b3341b84a34b8ca97f54f70c3f` |
| [fast_lio_archive.py](files/009-server/fast_lio_archive.py) | `af97ca7c2c8c2747024df014df01d9c55f666f552d58c68945e030fbc4b3f901` |

用 010 合成输出的实际路径替换下面的文件名。脚本只在临时目录重建合成输入，以 010 原始耗时决定查询时可见的扫描。两机耗时不同，查询统计允许存在差异。

```bash
python3 -B fast_lio_query.py planes planes.txt
python3 -B fast_lio_query.py corners corners.txt
```

分别核验 A_02、B_03 包和 ROW 身份，沿用 010 的 C/I 头同钟、缺失 tag 全通过假设和原始顺序。row_path 指向包含 34 列 ROW 和 REPLAY_END 的原始标准输出。直接复用 010 pack 返回的 meta。若没保留 meta，可用原解析器的云消息和时间数组重建，无需再写二进制。

```python
import numpy as np
from fast_lio_input import FastInput
a = FastInput()
for h, log, cloud in cloud_records:
    a.add(h, log, cloud.data, cloud.width, cloud.height, cloud.row_step)
ih = np.asarray(i_header_ns, dtype=np.int64)
il = np.asarray(i_log_ns, dtype=np.int64)
meta = dict(ih=ih, il=il, origin=int(ih[0])-1_000_000_000,
            end=np.array([r[3] for r in a.rows], dtype=np.int64),
            cl=np.array([r[1] for r in a.rows], dtype=np.int64),
            stats=a.summary(ih, il))
```

所有时戳为整数 ns。I 用 MID360 原轴角速度 rad/s 及原始 g 量级加速度，ROW 已含缩放，勿重复乘重力。L 用同包 LowState 的记录时刻、腰 yaw/roll/pitch（SDK 12、13、14）q 和 dq 及骨盆 gyro。向量均为 N×3，单位 rad、rad/s。不要另加时间补偿。

```python
from fast_lio_query import query, body_compare
out, state = query(meta, row_path, i_gyro, i_acc)
body = body_compare(state, l_log_ns, waist_q, waist_dq, gyro_pelvis)
```

- 核对 queries、available、startup、gap_gt_10、gap_gt_20、span_ms 与 010 一致。积分使用 IMU 头时间，记录时间只用来估算可用性和配对。保留长间隔。关注 first、peak 窗口和 anchor_change 峰值扫描，比较 A_02 下标 4、B_03 下标 759 附近的有效点数、残差及修正量。
- body 使用最新已记录的 L，配对容差 5 ms。±5 ms 仅为敏感性分析，截到查询时刻。假设雷达相对躯干固定，主候选取头部俯仰 0.593412 rad 加 180° 翻转、旧标定推得的雷达位置及 010 初始 IMU 外参。另比对头部俯仰加 URDF 旋转、URDF 位置代理。检查未配对率、角速度闭合残差、腰部补偿量、候选几何及配对变化对骨盆刚体质心速度的影响。low_rate 只表示角速度较低，不能判定静止。
- 只回传脱敏 out、body 及合成统计，分位数按 P05/P50/P95/最大，说明单位。state、全量 ROW、原包、路径和日志留本机。若 L 缺失仍可回传 out。若某包 ROW 缺失或校验失败，注明缺项，继续其余独立检查。无需补采或降低阈值。
