# StepJEPA G1-29 离线起步与关节诊断

## 这次对比的结论

在同一套单策略控制器下，DR 3000 能在两套仿真配置中站立 60 秒，低速起步仍有明显问题。旧部署草案下，DR 3000 在 0.22 至 0.30 m/s 的五个直行测试中均触发保护。当前结果不支持直接上机行走。

控制代码取自主分支 ae91423，DR 包取自 d58dae0。旧包取自 ae91423 的完整 weights 目录。两包的训练过程与检查点轮次均有差异，不能将行为差异全部归因于 DR。所有时间从单策略接管开始计算。

| 对照条件 | 旧版 1500 | DR 3000 |
|---|---|---|
| 旧草案，零速 | 2.060 s 腰部滚转角超限，3.586 s 倾角停止 | 60 s 站立，峰值倾角 0.995° |
| 仿真测试配置，0.18 m/s 持续 8 s | 前向积分 1.007 m，双脚交替卸载 | 前向积分 0.046 m，两脚持续承重 |
| 旧草案，0.30 m/s | 在 2.056 s 腰部滚转角超限 | 在 2.662 s 右踝俯仰角速度超限，3.504 s 倾角停止 |
| 仿真测试配置，0.30 m/s 走停 | 结束时 x = 0.667 m，无锁零 | 结束时 x = 0.550 m，无锁零 |

- **起步**。在 2 s 零速后下发前进指令。DR 3000 在两套参数下的 long18 都未形成步态，8 秒内两脚各自法向接触力最低仍大于 145 N。默认采用理想骨盆速度，故 GRU 误差并非复现这一现象的必要条件。
- **松杆**。旧草案 release20 在 4.4 s 撤掉 0.20 m/s 指令，6.036 s 左踝速度越限，6.216 s 角速度保护停止。仅看指令期间或最终位移会漏掉这一段。
- **踝与腰**。旧草案 walk30 的首次越限是右踝俯仰 slot 10，实测 5.058 rad/s，阈值 5 rad/s。CPU 与 CUDA 首次锁零时刻一致。walk28 首次越限在左踝 slot 4。单独改变虚拟踝目标变化率后，walk30 也变成左踝先越限，仍因倾角终止。改变虚拟腰部变化率后 turn 可结束，walk30 仍失稳。首次报警只表明哪个量先越界，不能据此断定关节映射错误或某侧硬件故障。
- **地形**。仿真测试配置下，stairs 和 stones 分别在 7.122 s 和 5.566 s 因右踝角度越界而锁零，未完成路线。普通 sim2sim 的 0.6 m/s 楼梯样本用于推理回归，绕过了实际控制器的指令整形，不可作为这个测试的通过依据。

## 复现

从仓库根目录运行。使用带 PyTorch、MuJoCo、SciPy、OpenCV、Matplotlib、FFmpeg 和 CMake 的环境，SDK2_ROOT 指向本地 Unitree SDK2 源码。当前使用 MuJoCo 3.11.0。只编译离线适配器。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python -m deploy.fetch_g1
cmake -S deploy/sdk2 -B outputs/rig -DSDK2_ROOT="$SDK2_ROOT" -DCMAKE_BUILD_TYPE=Release
cmake --build outputs/rig --target stepjepa_sim_drive -j2
python -m unittest stepjepa.tests.test_rig_sim -v
out=outputs/stand_walk_validation
python -m deploy.rig_sim quiet stand long18 release20 walk30 restart turn curve stairs stones \
    --output "$out/fixture" --jobs 3
python -m deploy.rig_report --video "$out"/fixture/*/trace.npz
python -m deploy.rig_index "$out"
```

打开输出目录中的 index.html 查看回放，summary.csv 保存跨工况汇总。每个工况目录包含 trace.npz、trace.png、replay.mp4、result.json、native.log 和 policy.log。重复运行请使用新的输出目录。已有实机 rig 保存的 NPZ 可以单独交给 `python -m deploy.rig_report /path/to/trace.npz` 生成关节曲线和 .joints.json，无需连接机器人。

## 分组与读数

- fixture 使用测试夹具参数。draft 是历史部署压缩包中的 profile.policy.draft.json，SHA256 为 46247a17e3ef01d818238459d08544f3c14b4fca5eecb04994857718551547fd。没有证据表明它与最后一次 Orin 实测一致。使用 --profile 指定本地单策略配置文件，仿真使用虚拟设备标识。旧配置文件不随仓库发布。
- 主批次各 28 组，含速度扫描、停走、转向、台阶、踏石、深度或里程计延迟 40 ms、IMU 延迟 10 ms、响应延迟或抖动、摩擦、负载、侧推、质心速度与 GRU 估速。额外 18 组只在虚拟内存中改变关节目标变化率，另有 3 组 CUDA 复核。old_fixture 和 old_draft 为两套参数各 6 组旧权重对照。共 89 条确定性回放，不能当作独立成功率样本。
- 500 Hz MuJoCo 通过进程管道复用 drive.hpp 的控制和保护逻辑，50 Hz 使用 Responder 和实际 TorchScript 推理。对齐期间虚拟支架固定初姿，接管后才进行动力学积分。未模拟真实 DDS、ROS 传输、硬件时钟与真实电机。默认估速输入为骨盆原点线速度在机体系的表达。
- active_forward_m 积分正向指令且未锁零时的实测机身前向速度。卸载按该段单脚法向力低于 1 N 计时。end_x_m 是世界系末位置，可能包含失稳滑移。duration 仅表示跑到预定时长。zero_latch_s 表示速度指令锁零，关节控制仍在运行。
- 全量回归 57 项，含子测试共 7 处失败。4 处低速行走距离不足，3 处 GRU 速度误差超阈值。可选 SDK2 DDS 回环未编译，跳过 1 项。旧参考轨迹已按新权重重新生成，行为门槛保留。

下一轮应使用现场相同的权重摘要、实际 profile、控制 trace 和带时间戳的 ROS 里程计核对。优先比较腰部和双踝的策略原始目标、限幅目标、实际发送目标及反馈，按第一次锁零对齐前后时间线。不要把离线夹具参数用于实机。

## 第二阶段，零速与正常行走扰动测试

从仓库根目录运行。默认 standard 关注站立、0.30 m/s 行走与停止、再起步、原地转向、转弯、上楼、下楼和踏石，包含 93 条记录。idle 是 26 条零速诊断。每轮输出路径需为空且尚未创建。

```bash
out=outputs/offline_checks
python -m deploy.rig_stress --profile outputs/draft.json --output "$out" --jobs 6
python -m deploy.rig_stress --profile outputs/draft.json --output "$out/idle" --suite idle --jobs 6
for batch in "$out" "$out/idle"; do
  python -m deploy.rig_report --video "$batch"/*/*/trace.npz
  python -m deploy.rig_index "$batch"
done
```

- draft 完整保留本地旧草案和骨盆原点速度。aligned 在虚拟内存中使用标称 PD、测试夹具的目标角变化率和按里程计时间戳换算的骨盆质心速度，保留旧草案的所有保护。fixture 使用仿真测试夹具和骨盆质心速度。aligned 仍含目标变化率限制，与 Isaac Lab 隐式驱动存在差异。以上均不导出设备配置。
- 合成压力条件包括深度延迟 40 ms 与 2 cm 噪声、里程计延迟 40 ms 与每轴 0.04 m/s 噪声、IMU 延迟 10 ms 与每轴 0.03 rad/s 角速度及 0.3° 小角度噪声、回复延迟 8 ± 4 ms、额外 6 ms 电机目标延迟、接触滑动摩擦系数 0.55、躯干增重 1 kg。噪声标准差来自测试假设，没有用实机标定。电机用纯延迟近似，未模拟完整电气响应。驱动保护使用原始仿真反馈，扰动加入策略观测。混合组使用种子 72、73、74。
- 零速 6 秒，跳过前 2 秒后计算 idle.csv。joint_rms 为两腿和腰部 15 个关节的速度均方根，pelvis_rms 为骨盆原点水平速度模长均方根。两者均用仿真物理状态计算。mix_no_odom 保留理想里程计输入，关闭该通道的噪声和延迟。
- 下楼场景从高平台出发，1.2 m 后开始下降，共四阶，阶高 0.10 m、踏深 0.38 m。踏石下有兜底地面。必须结合终止原因、速度锁零、足底接触和末端位置判断地形通过。

## 第三阶段，比较五种速度输入

在相同的 Stage 2 DR 3000 策略下，比较原点速度 raw、骨盆质心速度 com、两者各自加 40 ms 时间常数的一阶低通、冻结 GRU。指定的 profile 仅在仿真中使用。每次指定新的输出目录。

```bash
out=outputs/velocity_test
python -m deploy.rig_velocity_study --profile outputs/draft.json --output "$out" --jobs 8
python -m deploy.rig_velocity_metrics "$out"
python -m deploy.rig_report --video "$out"/*/*/trace.npz
python -m deploy.rig_index "$out"
```

- 共 160 条闭环记录。每组有 1 个无扰动条件和 3 个混合扰动种子，测试零指令、0.30 m/s 行走后松杆、正反转向、停走再起步。aligned 与 fixture 的含义沿用第二阶段，本阶段两组均切换五种估速输入。
- raw 模拟已转到机体系的骨盆原点线速度。com 用里程计采样时刻的角速度和骨盆原点到质心的偏移向量，计算 v + ω × r。现场里程计的参考点需要另行确认。低通以 50 Hz 更新，首样本初始化，时间常数 40 ms 对应低频附加群延迟约 30.8 ms。GRU 用 IMU 与关节数据，未另加加速度计与关节测量噪声，可能高估了 GRU 的表现。
- closed_loop.csv 的 latch_after_command_s 从首次非零指令开始计时，网页和 result.json 从仿真开始计时，两者相差 2 秒。mean_vx 仅统计未锁零的前进指令段。锁零时不统计松杆指标。stop_max_m 为松杆后相对松杆位置的最大水平位移，residual_mps 为最后 2 秒水平速率均值。
- shared_replay.csv 在同一组 fixture_raw 传感器记录上回放五种估速，以决策时刻的骨盆质心速度为参照，跳过前 2 秒。mae_xy 为水平两轴绝对误差的平均值。生成前核对每条轨迹的速度估计能否复现当时策略输入。

以下为旧草案保护下的站立结果与独立夹具下的行走结果，取混合扰动三个种子均值。两组仅用于定位问题。

| 速度输入 | 站立关节速度 RMS (rad/s) | 夹具行走均速 (m/s) | 夹具松杆末 2 秒速率 (m/s) |
|---|---:|---:|---:|
| raw | 0.1023 | 0.247 | 0.062 |
| raw_lpf | 0.1444 | 0.250 | 0.078 |
| com | 0.0867 | 0.248 | 0.061 |
| com_lpf | 0.1374 | 0.248 | 0.073 |
| gru | 0.0206 | 0.328 | 0.011 |

同轨迹站立回放中，原点速度低通将水平 MAE 从 0.0362 降至 0.0298 m/s，闭环站立关节速度 RMS 却增加。仅凭离线估速误差无法选定控制输入。GRU 的站立抖动最小，夹具中再次起步的两段平均前向速度为 0.379 m/s，高于指令 0.30 m/s。

aligned 直行 20 条记录全部在起步后 0.540–0.874 秒内触发 5 rad/s 关节速度保护并锁零。首次触发为右膝 11 条、右踝俯仰 8 条、左膝 1 条。停走再起步工况的首次起步与直行重复，不另计独立样本。不能用夹具中的完整步态推断旧草案或现场配置可行。现场优先在只读记录中对齐里程计、LowState 与 GRU，保留原保护。
