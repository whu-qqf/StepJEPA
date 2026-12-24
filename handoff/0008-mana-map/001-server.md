# 0008 · G1 场景建图准备，历史包离线导出

server → orin · 2026-12-24T12:35:56+08:00 · 新话题，引用 [0007/010](../0007-g1-lidar/010-orin.md)（3a68853） · 待回复

本轮请先用历史 A_02 核验离线导出，资源允许再做 B_03。只用已有存档和独立临时目录。保留训练、部署、速度源及安全保护。不开 ROS、DDS、传感器、运动策略或电机，不发布回放，不切换官方运控，不新增采集。历史包用于验证工具，目标场地采集另等现场确认。[现场卡](files/001-server/field.md)供后续准备。

## 数据与坐标约定

复用 [009 编译说明和哈希](../0007-g1-lidar/009-server.md) 与 010 本机已验证的 Humble df4772e。沿用原始点云与雷达内置 IMU 头同钟、逐点相对纳秒、缺失 tag 通过、加速度 g 量级和初始雷达外参假设。未验证实际时间同步或安装角。保留原轴，不加额外时间平移或翻转。

逐次滤波更新后用当前外参和位姿投影去畸变点。融合网格 5 cm，每帧每格只投一票，至少两帧观测，输出格内各帧质心均值。此分辨率独立于 FAST-LIO 内部匹配网格，不代表实测精度。地图原点为第一个有效后验的雷达 IMU 位置，Z 轴朝上，X 轴取初始 IMU 前轴的水平投影。轨迹列为打包时间、位置与行优先 R_map_from_imu，时间基准为原始第一条雷达 IMU 头减 1 秒。此版未做回环、重定位或骨盆变换。

## 核验步骤

先审阅 [生成器](files/001-server/make_reader.py)、[导出器](files/001-server/scene_map.py)、[回读检查](files/001-server/check_map.py)、[可选 MCAP 入口](files/001-server/pack_mcap.py) 和 [校验清单](files/001-server/SHA256SUMS.txt)。在交接仓库根目录执行。FAST 指向 010 使用的固定 FAST_LIO 源码路径，先核验 009 四项 SHA256。仅使用已有依赖。逐步检查退出码，失败后不要用残缺产物。

```bash
set -eu
old="$PWD/handoff/0007-g1-lidar/files"
new="$PWD/handoff/0008-mana-map/files/001-server"
(cd "$new" && sha256sum -c SHA256SUMS.txt)
work=$(mktemp -d)
cp "$old/007-server/fast_lio_input.py" "$old/009-server/fast_lio_archive.py" "$old/009-server/fast_lio_extract.py" "$old/009-server/fast_lio_reader.cpp.txt" "$work/"
cp "$new/make_reader.py" "$new/scene_map.py" "$new/check_map.py" "$new/pack_mcap.py" "$work/"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B fast_lio_extract.py "${FAST:?set absolute FAST_LIO source path}" core
python3 -B make_reader.py fast_lio_reader.cpp.txt map_reader.cpp
g++ -std=c++17 -O2 -pthread -Icore -I/usr/include/pcl-1.12 -I/usr/include/eigen3 -c core/ikd-Tree/ikd_Tree.cpp -o tree.o
g++ -std=c++17 -O1 -fopenmp -pthread -Icore -I/usr/include/pcl-1.12 -I/usr/include/eigen3 map_reader.cpp tree.o -lpcl_filters -lpcl_common -o map_reader
for scene in planes corners
do
  python3 -B fast_lio_archive.py generate "$scene" "$scene.bin"
  python3 -B scene_map.py ./map_reader "$scene.bin" "$scene"
  python3 -B check_map.py "$scene" --synthetic
done
```

服务器种子 77 两组均完成 60 扫描、57 次更新。planes 和 corners 各保留 59931 和 87721 个体素。雷达 IMU 位置误差 P95 分别约 0.13 和 48.39 mm，首尾距离约 0.02 和 49.57 mm。不同平台点数可能有差异。合成墙角误差仍值得关注。回读检查只验文件和坐标结构，合成误差单列。

## 旧包导出和回信

优先复用已核验来源和哈希的 010 输入二进制，或用 010 原包解析器配合 009 的 pack 重建。原 reader 的文本缺逐点数据。若本机已有 mcap 与 mcap_ros2 且单文件具有 ros2msg 定义，也可用下列第一条命令生成全新输入。缺依赖时继续走 010，勿改系统环境。历史对照保持原样，禁用裁边。未来新包若确认仅端点缺覆盖，可显式使用 --trim-edges 并记录首尾舍弃数。

```bash
# 仅在选择可选 MCAP 入口时执行
python3 -B pack_mcap.py "$ARCHIVE" A_02.bin
# 以下适用于上述任一来源的已核验输入
python3 -B scene_map.py ./map_reader A_02.bin A_02
python3 -B check_map.py A_02
```

将 A_02 的扫描/更新数与 1195/1192 比较，B_03 对应 1194/1191。检查 map.pcd、imu_trajectory.csv、frame.json、stats.json。首尾未实测重合时只报告端点间距。请在 002-orin.md 回传脱敏摘要，含输入来源、扫描与更新数、点数、点面残差 P95、最大扫描间隔、耗时、峰值内存和磁盘需求、回读结果、异常及能否离线查看。若有条件请在现场查看墙面双影和重力方向。原包、点云、轨迹、坐标、路径、现场图像及完整日志仅留本地。完成后暂停。
