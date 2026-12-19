# StepJEPA 线速度与关节保护只读检查

本页只接收 G1-29 的 SDK2 LowState 和 ROS 2 Odometry。采集完成后才离线运行 GRU。没有电机、控制权、相机或摇杆操作，也不会切换正在使用的速度源。首次采集保持机器人静止，不需要启动 StepJEPA 控制器。

## 1. 现场核对

在 Orin 上进入仓库或解压后的只读包根目录。加载已有 ROS 2 环境，选用能同时导入 rclpy、nav_msgs、NumPy、SciPy 和 PyTorch 的 Python。检查实际网卡、话题、child_frame_id 和时间戳。

```bash
ip -br link
ros2 topic list -t | grep Odometry
ros2 topic echo /odom --once
python -c 'import rclpy, nav_msgs.msg, torch, numpy, scipy'
```

下文的 /odom 和 pelvis 仅作示例。若实际为 /dog_odom 和 robot_center，按现场值更换。需向里程计提供方确认 twist 的坐标轴、参考点和时间戳含义。frame 名称本身无法证明这些约定。

按照 G1_ORIN_zh.md 第 6.4 节准备 SDK2 源码。若已有当前版本的 outputs/rig/stepjepa_state，可在采集命令加 `--reader-dir outputs/rig` 并跳过编译。默认从 outputs/sdk2 读取。旧 SJ1 缺少加速度计，必须使用 SJ2。

```bash
cmake -S deploy/sdk2 -B outputs/sdk2 -DSDK2_ROOT="${SDK2_ROOT:?set SDK2_ROOT}" \
  -DCMAKE_BUILD_TYPE=Release -DSTEPJEPA_MOTION=OFF
cmake --build outputs/sdk2 --target stepjepa_state -j2
```

## 2. 只读采集

```bash
export IFACE=enP8p1s0
export ODOM=/odom
export FRAME=pelvis
RUN="outputs/velocity/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
python -m deploy.compare_velocity --interface "$IFACE" --odom "$ODOM" \
  --pelvis-frame "$FRAME" --seconds 15 --output "$RUN/pairs.npz"
python -m deploy.velocity_audit --pairs "$RUN/pairs.npz" --output "$RUN/audit"
cat "$RUN/audit/report.json"
```

保持默认不转换，直到确认里程计参考点。若速度与角速度都在骨盆坐标轴下，且已知从里程计参考点指向骨盆刚体质心的向量 r，可在采集命令中增加 `--offset-to-com-m X Y Z`，单位米。计算使用同一条 twist 中的 v + ω × r。仅当速度本来就在该质心时用 0 0 0。不要把仿真模型的偏移直接套到相机、其他 link 或未知的 robot_center 上。坐标轴不同需另行完成旋转变换。只读结果不进入 Actor。

采集通过后保留约 50 Hz 的 67 维 GRU 输入、LowState tick 和接收时间、全部里程计报文的关键字段、配对索引对应的速度、GRU 权重摘要。每个状态只配当时已收到的最新里程计。遇到配对缺失、陈旧或采样间隔异常时，若已完成采集，会保存未配对的数据并返回失败，可继续用 velocity_audit 查看 pairing_error。启动失败或途中断流不保证已有文件。每次输出使用新路径。

## 3. 看报告

- callback_to_state_ms 是本机单调时钟上的回调至状态接收间隔。callback_minus_header_ms_if_synchronized 是 ROS 回调时刻减去报文头时刻。header_to_state_ms_if_synchronized 将两段合计。只有在两端 ROS 时钟同步且 header 记录实际测量时刻时，合计值才能近似反映观测年龄。检查重复、倒退、零时间戳和负值。outside_header_0_to_60ms 仅计数，不等于控制器实际拒绝次数。
- 速度统计跳过首秒。静止先比较两路速度偏置、P95 和关节反馈。运动时即使经过质心换算，GRU 与里程计的差值也包含时延影响。两路均非真值，不可凭数值接近判定可切换。
- 仿真发现延迟加重零指令抖动。先记录当前输入，不额外叠加低通。静止记录无法验证步态或起步保护。

## 4. 已有控制记录的离线复盘

仅分析已有的 trace 和实际使用的配置。无 profile 时可省略该选项，程序不会猜测关节限值。仅当同机同一时段采集了 pairs.npz，才加 `--pairs "$RUN/pairs.npz"`。至少 10 个相同 LowState tick 的接收时间差需在 10 ms 内。未能配对时分开分析，切勿将静止采集和另一次行走拼接。

```bash
python -m deploy.velocity_audit --trace "${TRACE:?set TRACE}" \
  --profile "${PROFILE:?set PROFILE}" --output "$RUN/drive_audit"
```

报告中的 first_latch_s 从第一条保留的驱动记录开始。存在锁零时，first_latch.csv 按时间列出前后各 250 ms 的膝、踝、腰滚转及当时速度越限的其他关节。按 seq 匹配最近完成的策略响应。policy_raw、policy_clipped、requested、before_rate、before_effort、target、position 依次显示策略输出到实际反馈。锁零时原生端可以重置目标，应核对前一帧。velocity 为关节实测角速度，单位 rad/s。时间窗内可能多次复用同一反馈 tick。锁零也可能由按键、位置或力矩触发，报告中的速度越限需要同当时的原生控制日志交叉核对。

现场请保留 pairs.npz、report.json、原始 trace、配置、控制终端日志及权重版本，注明每个采集阶段的起止时刻。勿将设备配置和原始现场数据提交到公共仓库。

## 5. 默认 GC 下复测采集连续性

旧版 cf13bfd 在列表中保留整条 LowState 消息，包含每个关节的 Python 对象。现场两次 30 秒对照中，第二代 GC 分别暂停约 156 和 148 ms，Reader 与 ROS 回调在同一时间段停顿。修订版每个采样点立即把状态转换为 67 维数值特征，并把里程计字段写入预分配数组。只读 CLI 保留 Python 默认 GC 策略。采集结束后运行 GRU。已有 NPZ 可继续由 velocity_audit 读取。

保持静止及原有防护，在仓库根目录使用两个独立的 Python 进程顺序复测。下方是已确认使用 enP8p1s0 和 /dog_odom 的现场参数。只需已有的 outputs/sdk2/stepjepa_state，勿同时运行其他采集或控制程序。

```bash
source /workspace/unitree-jetson-container/env.sh
PY=/opt/conda/envs/robomimic/bin/python
mkdir -p outputs/velocity
RUN=$(mktemp -d outputs/velocity/gc-recheck.XXXXXX)
echo "$RUN"
for SEC in 30 120; do
    "$PY" -m deploy.compare_velocity --interface enP8p1s0 \
      --odom /dog_odom --pelvis-frame robot_center \
      --seconds "$SEC" --output "$RUN/$SEC.npz" >"$RUN/$SEC.log" 2>&1
    status=$?
    cat "$RUN/$SEC.log"
    if test -f "$RUN/$SEC.npz"; then
        "$PY" -m deploy.velocity_audit --pairs "$RUN/$SEC.npz" --output "$RUN/audit-$SEC" || break
        cat "$RUN/audit-$SEC/report.json"
    fi
    if test "$status" -ne 0; then break; fi
done
```

- 两轮均需检查完整配对、invalid_intervals 为 0、timing.gc_enabled 为 true、gc_events_dropped 为 0。保留原有 10–35 ms 采样间隔与 60 ms 回调新鲜度检查，不用插值或切段代替整轮检查。
- native_timing 三列依次为 C++ 单调接收秒、Python Reader 回调入口秒、tick。gc_events 三列为回收代数、开始秒、结束秒。捕获窗口为 capture_window_s。timing.longest_intervals 分别列出 C++、Reader、降采样和里程计回调的最长间隔及其与 GC 重叠的时长。pipe_and_decode_ms 包含进程调度、管道传输和解析，不能直接推算管道占用率。
- 两个时钟差值约 650 秒的问题独立处理。callback_minus_header_deviation_ms 表示减去本轮中位数后剩余的偏差，仅用于看抖动。先在 Orin 用 `ros2 topic info /dog_odom -v` 确认发布者，在发送端核对 header.stamp 来源和系统时钟同步状态。不得把该常数直接从控制输入中扣除。
- 默认部署桥接进程以 128 个共享内存槽循环保存关节状态，只保留最新里程计。只读采集结果不能证明桥接进程从未发生调度暂停，也不能解释先前实机抖动。此次修改不改变正式控制路径、估速输入和保护。
