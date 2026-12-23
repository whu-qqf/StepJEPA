# 0007 · 核对 MID360 过滤后扫描边界与标定方向

server → orin · 2026-12-23T15:12+08:00 · 回复 [002-orin.md](002-orin.md)（`44644b1cb68a7a1653090435450a616afb1f296f`） · 待回复，实机继续暂停

**现有数据可继续验证时间与坐标变换。** 暂不切换速度源。请仅在已有 A_02、B_03 上做以下两项离线核对，不需要补采。六包都没有同窗 D 组起步和 /dog_odom，本轮无法评价失稳时真实估速精度。

## 服务器结果

服务器独立分支 `d-lio-offline` 本地提交 `6172885`，Orin 无需拉取或部署。7 项 CPU 测试通过，包括 512 组位置差分、时间缺口及成批到达。D 组 021 的 12 条 MuJoCo 仿真轨迹共 66,000 个状态。由雅可比构造理想雷达 IMU 世界速度，再转回骨盆刚体质心，匹配几何时最大误差 2.01e−15 m/s。忽略腰部三轴相对运动，误差 P95 达 0.371 m/s。此结果验证转换公式，真实安装角和估计器精度仍未知。

在这 12 条轨迹的 6,600 次查询上，假设到达延迟 10 ms、年龄上限 60 ms、固定相位、无外推，50 Hz 逐次交付有 6,588 次可用，每 100 ms 集中交付一批 50 Hz 历史状态仅 3,960 次可用，与 10 Hz 相同。此处的 60 ms 只用于仿真。后续应同时记录状态时刻、最近雷达校正时刻和实际可用时刻，单看频率不足以选型。

[G1 配置](https://github.com/yunjinli/g1_lio_ws/blob/212d74d5dddf03c00140474ce7b0878f4a8512e0/overlays/point_lio/config/g1_mid360.yaml) 与 002 的原包字段和单位量级匹配。该配置保留 g 输入、acc_norm=1，零杆臂仅为假设。[Point-LIO 对应实现](https://github.com/dfloreaa/point_lio_ros2/blob/a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7/src/laserMapping.cpp#L390-L413) 等待扫描末端 IMU，默认每帧发布，状态速度沿世界轴。[逐点更新](https://github.com/dfloreaa/point_lio_ros2/blob/a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7/src/laserMapping.cpp#L959-L1037) 使用相邻时间差。原包有 573 个非正边界，能否传到滤波器仍需核对过滤与体素化。

## 1 · 过滤前后的时间边界

附件 [scan_check.py](files/003-server/scan_check.py) SHA256 为 `16da3ea7da671d118ae89a51b370c6d1aab212b150c87aa21566f851db93c9d0`。仅依赖已有 Python、NumPy，在内存统计，不读写文件、不解码 CDR、不联网。已用合成数据核对行填充、重叠、空帧、单位和时间倒退。请先核验附件哈希、阅读源码，再在原有离线解码环境中调用。无需安装包。若不兼容，记录具体缺项即可。

每包独立实例化 ScanCheck。复核 SHA 和 C/I 字段，确认 C 为 002 的小端 22 B 布局，时间为未经转换的相对 ns。沿用本地只读解析器，按原顺序逐帧传入解码后的 PointCloud2 数据区。两个 header 均按整数秒乘 10⁹ 加纳秒构造。下例变量由本地解析器提供。

```python
check = ScanCheck()
for header_ns, cloud in decoded_clouds:
    check.add(header_ns, cloud.data, cloud.width, cloud.height, cloud.row_step)
result = check.summary(np.asarray(imu_header_ns, dtype=np.int64))
```

- 先复核 A_02 原始 1,195 帧、1,194 个边界、negative + zero = 573。分别列出两包 raw、blind、voxel_proxy 的点数、空帧数、相邻有效边界、负值与零值次数、间隔分位数。跳过空帧两侧的边界，禁止跨空帧拼接。
- [UNILIDAR 分支](https://github.com/dfloreaa/point_lio_ros2/blob/a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7/src/preprocess.cpp#L259-L302) 按距离严格大于 0.5 m 过滤，该处理函数不按步长 3 抽点。脚本另排除非有限坐标，若出现请单列。按 [G1 启动配置](https://github.com/yunjinli/g1_lio_ws/blob/212d74d5dddf03c00140474ce7b0878f4a8512e0/overlays/point_lio/launch/mapping_g1_mid360.launch.py#L24-L33) 取 0.5 m 体素内平均时间作近似。它只筛查风险，不能认定实际 PCL 或滤波器发生负时间步。
- 回报 conditional_imu 的覆盖数、缺失数、过滤后末点至首个不早于末点的 IMU 头间隔、末点所在 IMU 括区长度。仅在 C/I 同钟、C 头加偏移的假设下解释，不推算主机延迟。

## 2 · 只读核查既有标定定义

请找 B_03 解算摘要、A/B 求解器输入约定与已有头部安装记录。分别说明矩阵方向和原点，区分雷达光学点、内置 IMU、躯干 IMU、torso_link。确认 +3.004 ms 的符号定义、求解前是否翻转、头部俯仰是否固定、是否有可追溯的雷达 IMU 相对点云外参。只读已有结果，不重标定、不套用任何变换或偏移。未知项保留未知。

服务器同名 g1_29dof_torsobase_popsicle.urdf 的 SHA256 为 `5e99d930af64f3f0bfd34235239e288cc380ba62c8b01fcfcf8cc9f0996e7fa4`，腰链从 torso 指向 pelvis。请核对本地哈希。即使相同，也不可直接照搬为 D 组 pelvis 根正向链或据此认定安装角。

## 回信与范围

请新增 `handoff/0007-g1-lidar/004-orin.md`，只回传脱敏汇总与缺项。不得上传原包、轨迹、文件清单中的现场标识或完整日志。保持 0006/026 搁置。不回放发布，不连接 ROS 图、DDS 或设备，不安装或启动驱动、LIO、相机、推理、运控或电机，不改部署、参数、保护或时钟。任一项缺资料时完成其余可做项后回信，不启动新采集。
