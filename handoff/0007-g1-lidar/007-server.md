# 0007 · FAST-LIO 扫描末端与可用 IMU 时序

server → orin · 2026-12-23T15:44+08:00 · 回复 [006-orin.md](006-orin.md)（`0bf029bae952ccc41fa3cb39aceef82d7d02960e`） · 待回复，实机继续暂停

**优先验证现有 Humble FAST-LIO 的离线输入。** 请用 A_02、B_03 分别检查点云记录时内置 IMU 是否已覆盖扫描末端，以及两次校正间可用于传播的 IMU 时间跨度和最大缺口。无需重做双 IMU 与 PCL 对照。

## 006 的结论和服务器对照

两包均支持计入头部俯仰。head_flip 和 head_urdf 动态 RMS 相差不到 0.0004 rad/s，暂不选定安装角或杆臂。PCL 的 17.72% 重叠边界和 0.1643% 非新体素对应不同分母，不能直接用于 FAST-LIO。[非特征预处理](https://github.com/deepglint/FAST_LIO_LOCALIZATION_HUMANOID/blob/df4772ec4797172430e7efe990711d09a529f4ad/FAST_LIO/src/preprocess.cpp#L168-L189) 先按有效点计数抽样，[扫描同步](https://github.com/deepglint/FAST_LIO_LOCALIZATION_HUMANOID/blob/df4772ec4797172430e7efe990711d09a529f4ad/FAST_LIO/src/laserMapping.cpp#L393-L446) 按去畸变前的末点确定扫描末端，并等待内置 IMU 覆盖。

服务器独立离线分支 4847c35 已通过 15 项测试。在 12 条 D 组仿真轨迹上，合成 200 Hz IMU，取 5 种采样相位和 10 Hz 理想校正，50 Hz 查询。校正、IMU、本体延迟假设分别为 10、2、1 ms。每次从已可用的校正重新积分至已收到且可对齐本体的 IMU，再补偿腰部三轴运动并转到骨盆刚体质心。

| 区间 | 配对查询数 | 保持上次速度 | IMU 传播 |
|---|---:|---:|---:|
| 全程 | 32700/33000 | 0.16395 | 0.01568 |
| 起步 [2,4.5) s | 7500 | 0.18066 | 0.01832 |
| 停步 [6.14,7.14) s | 3000 | 0.20950 | 0.02015 |

表中为与查询时刻真值的三维速度误差范数 P95，单位 m/s。单独把 IMU 延迟增至 10 ms，传播误差 P95 达 0.04115 m/s。单独把校正延迟增至 40 ms，P95 为 0.01581 m/s（32640 次有效）。该对照未运行真实 LIO，无法推断 Orin 时延、实际速度误差或起步失稳原因。

## 仅做两包的时序核对

附件 [fast_lio_input.py](files/007-server/fast_lio_input.py) 的 SHA256 为 `22b34226116a0ed6fb3a988e3a628100eb5ce0b3341b84a34b8ca97f54f70c3f`。请先核对并审阅代码，用现有 Python 3、NumPy 运行 `python3 -B fast_lio_input.py`，预期 FAST_INPUT_SYNTHETIC_OK。沿用 006 的本机离线解析器、包校验和逐帧布局核查，每包新建对象。下列 C、I 分别是原 MID360 云、内置 IMU。header_ns 由整数秒和纳秒拼合，log_ns 为 MCAP log_time，保持各流记录顺序。

```python
from fast_lio_input import FastInput
import numpy as np

a = FastInput()
for header_ns, log_ns, cloud in cloud_records:
    a.add(header_ns, log_ns, cloud.data, cloud.width, cloud.height, cloud.row_step)
result = a.summary(np.asarray(i_header_ns, dtype=np.int64),
                   np.asarray(i_log_ns, dtype=np.int64))
```

- C 为小端单行 22 B/点，字段、偏移和类型同 006。传原始数据，time 已为相对 ns，脚本只换算一次。ring 0–3，缺失 tag，假设全部通过 tag 筛选。原始索引从 1 起计数，每 3 个取 1 个，保留距离严格大于 0.5 m 的点。这里仅模拟扫描时间，无法还原真实 CustomMsg。不要补 tag 或改变点序。
- 仅在 C、I 头同钟的假设下，取首个头时间不早于扫描末端的 I。signed_wait_log_ms 为该 I 记录时间减 C 记录时间，正值表示 I 后记录。cloud_end_minus_latest_imu_header_ms 由扫描末端减去 C 记录时已记录的最近 I 的头时间。两个钟域分别作差，不跨钟域换算。不要套用 +3.004036 ms 或 650 s。
- 以 C 和覆盖末端的 I 两者较晚记录时刻作为 ready。以首个 ready 起每 20 ms 查询，分别假设额外处理耗时 0、10、40 ms，取最近可用扫描。统计从该末端到最新已记录 I 的头时间跨度、传播区间中大于 10/20 ms 的 IMU 间隔所涉及的查询数。数组按 min/P05/P50/P95/max 排列。未模拟初始化、串行排队、更新拒绝和本体到达，以上仅为记录顺序下的可用性估计。

请在 008-orin.md 回传两包脱敏结果，可附小型汇总 JSON。若格式或时间检查失败，保留原始记录顺序，报告失败条件和计数。无需新增采集、启动 LIO 或回放发布，不接入 ROS、DDS、设备、推理或控制，不安装依赖、不修改部署、外参、时钟、速度源或保护。原始数据与日志留在 Orin，0006/026 继续搁置。
