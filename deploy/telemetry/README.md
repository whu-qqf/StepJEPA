# D 组全程遥测 v1 与纯离线验收

本分支基于部署源码 1f92700。只支持 005 验收过的 D 组 elev_support 单策略、SDK2 状态桥、里程计和零帧深度延迟。四个 TorchScript 文件固定在 capture.D。不能用仓库默认权重代替。原环形 NPZ 保持兼容，缺失字段无法从旧 NPZ 补回。

## 独立目录验收

使用独立的本分支检出和已有 005 目录。运行环境为小端 Linux、libatomic.so.1、C++17、SDK2 源码头文件与原部署 Python 环境。CPU 入口不会启动 ROS、DDS、SDK 客户端、传感器、仿真器或运动程序。可选 MuJoCo 仅做正运动学。只运行本地审阅后构建的离线程序和已校验包。

- D_STAGE 为含 trial.json 与 deploy/stepjepa/weights 的 005 独立目录。trial.json 的 SHA256 应为 9e0ed1ccc8ee3566be4ad9dcbf027ffc1c5dcdea25975abac1cc02003a63bf88。
- SDK2_ROOT 含 include 和 thirdparty/include。ENTRY 为交接分支 handoff/0006-d-straight/files/021-orin/entry.json，入口核对其固定哈希。
- OUT 为可执行文件系统上的全新目录，父目录已存在。建议可用空间至少 11 GB，/dev/shm 可用至少 80 MB。PYTHON 为部署解释器绝对路径。可在最后追加本地 g1.xml，geometry.py 核对哈希。所有输出留在本地。

```bash
bash deploy/telemetry/offline_accept.sh "$D_STAGE" "$SDK2_ROOT" "$ENTRY" "$OUT"
```

成功标记 D_TRACE_CPU_OFFLINE_OK。检查 plan.json、fixture.log、check.json、replay.json、7058.json 和 bench.json。夹具仅在内存中将合成 profile 的 unit_id 标为 fixture 并关闭合成会话时长限制，以覆盖 142 秒虚拟时间。夹具使用 021 的 207 个前向指令，按摇杆映射反算并检查误差。其余反馈为合成的 Q0、固定 IMU、微小速度和可变像素。原生双接收路径按 500 Hz 模拟，转发到策略桥的样本只按请求时刻生成。独立加入重复 tick、18 ms 迟到回复、写出之间超速、在途回复和末次 gyro 故障。预期会打印这些保护诊断。动作和写出不反馈到合成机器人状态。

## 只读复核

在本分支仓库根执行。RUN 是已结束的存档，DRIVE 是 build_offline.sh 编译的离线校验器。单独编译时输出路径必须尚不存在。plan 可在记录前单独运行。CPU 使用单线程。

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BUNDLE="$D_STAGE/deploy/stepjepa/weights"
RUN="$OUT/run"
DRIVE="$OUT/drive"
"$PYTHON" -m deploy.telemetry.replay plan --seconds 150
"$PYTHON" -m deploy.telemetry.replay check "$RUN"
"$PYTHON" -m deploy.telemetry.replay replay "$RUN" --bundle "$BUNDLE" --drive "$DRIVE"
"$PYTHON" -m deploy.telemetry.inspect_seq "$RUN" 7058
```

- check 验证落盘完整性。只在 complete 时重放。replay 检查请求、回复、源键与驱动状态机，直接用所存输入运行 BEV、FPM、Actor，再从已选原始深度、转发状态、里程计和重置历史重建各张量。逐帧提交录下的原始动作，避免早期舍入差影响后续定位。Drive 用原事件顺序和时间重新计算目标，写出时刻和传输结果来自存档。
- 查看 verified、replay.first 和 tensors 中的 atol/count/bad/max_abs/first。first 按检查顺序，sdk 字段序号是桥写入编号，模型 seq=0 代表预热。结构错误或原生不一致直接非零退出，保留标准错误中的事件编号与字段。跨后端要同时记录 backend 和 recorded_backend。可用 --device cuda:0 单独复查 BEV，FPM 和 Actor 仍在 CPU。容差不随结果放宽。
- 可选 --replace velocity、posture、bev 或 history 只改 Actor 副本，依次为速度置零、q 回到 Q0、两脚高度及支撑块置零、上一动作置零。默认沿用录制历史，--recursive 在同一 epoch 内递推替换后的上一动作，history 置零优先。其余上游保持录制值。delta_deg_norm 顺序为左右踝 pitch、左右膝的目标变化度数、动作范数差。只用于模型敏感性。
- windows 以首个非零指令回复为零点，策略按 answer，驱动按 sent_ns。保留 021 的固定窗口及触发到结束窗口。raw/target/position 为上述四轴弧度中位数，clip/rate 为任一轴命中的回复数或写出数。加 --xml 后脚位按 018 口径，起步前 1 秒基线，连续 10 次写出相对前后差超过 20 mm。脚位变化无法测得足底载荷。

## 数据字典

session.json 内 dtype 给出完整字段顺序、形状和精度，与 schema.DT 对照。小端、数组按 C 顺序，id 为流内产生序号，从 1 计，0 表示无来源。ns 是本机单调记录时间，原生 stamp 是传入 Drive 的单调时间，单位 ns。host、shot、recv 是单调秒，header_ns 是发布端时钟。夹具的虚拟时间与分析工具的开销计时分开。保持同流顺序，跨流按以下明确引用取样，不按最近时间重新配对。

| 数据流 | 字段语义与关联 |
|---|---|
| session.meta | commit、diff 摘要、源文件及程序哈希、模型、运行库、后端、profile 和 wire、外参及来源、双向关节映射、Q0 和尺度。在无 Git 元数据的独立副本中 commit/diff 可空，保留文件哈希。 |
| receiver | 原生 HG LowState，seq 为 tick，phase 0/1/2 对应接收、重复、错误。低级原始数据含 IMU、35 个电机槽、温度、状态及 CRC。策略使用前 29 轴。 |
| robot | sdk_ns 引用 receiver.stamp，seq 为写入桥的编号，recv 为转发时刻估计。SDK 顺序 q、dq、tau 和骨盆 IMU。 |
| torso_raw、torso | 以 recv 关联原始回调和实际解析的 wxyz、角速度、加速度。原路径只解析最新包。 |
| odom、bridge | host 关联原回调和共享写入，bridge.seq 为写入计数。pose 为 xyz 加 xyzw，保留父子帧、协方差与原 twist。线速度 float64 经状态打包成为 float32。robot_center 物理位置未知。 |
| camera_cdr、camera、camera_log | 原始 Image 和 CameraInfo 回调，info 区分类型。实际使用图以 shot 关联图像回调 ns，带原像素、帧名、头时间、行步长、端序、内参 P 与 36×64 米制图。16UC1 单位 mm，最近邻重映射，非有限或小于 0.1 m 置零，截至 2.5 m。保留桥接错误。仿真夹具的原始槽只写合成像素和 IMU 字节，不是 ROS 序列化包。 |
| select | 每次成功选帧的 current/pose 引用 robot.seq，shot 引用 camera.shot，odom 引用 odom.host，torso 引用 torso.recv，-1 表示缺席。保留读出四元数和速度，沿用原选帧。 |
| event、decision | 请求、重置、预热、拒收、回复内容、发送完成和清理。seq 对应原生请求，phase 为 0 等待、1 对齐、2 HOLD、3 POLICY。axes 从请求读取，processed 为摇杆变换，command 为实际指令。active 为假时 raw 和 clipped 无效。有效时为 SDK 顺序 rad，mask 记录位置裁剪。 |
| model | selected 引用 select.id。start 至 ns 为运行时记录区间。epoch/age 确定重置和历史。state 99、fpm 70、实际 fpm_input 70、深度 18×32、内外参、affine、states 8×99、coarse 8×2×21×23、height/support 21×23、feet_body/map 各 2×2、valid 2×49、actor 299、encoded 299、action 29，掩码为 bool，其余张量 float32。 |
| native | 控制线程原有互斥顺序。kind 1–5 为状态、遥控、控制权检查、请求、回复，6–10 为周期、写成功、写失败、故障、退出，11–15 为状态更新、空周期、请求发送、回复接收、锁存触发快照。phase、seq、zero 为事件处阶段、当前序号和锁存位。data 仅取前 size 字节，解码见 sdk2/trace.hpp 与 rig_trace.DRIVE。 |

角度 rad、角速度 rad/s、力矩 Nm、距离 m、线速度 m/s。模型按 WYS 排列，骨盆轴前左上。99 维依次为线速度、角速度、投影重力、绝对 q、dq、上一原始动作、速度指令。encoded 依照固定 wys_rel_v1 复算角速度乘 0.2、q 减 Q0、dq 乘 0.05、上一动作夹到 ±10，无新增 GPU 读回。历史编号为当前 model.id 减 min(age, offset)，offset 依次 35、30、25、20、15、10、5、0。FPM 首帧用当前值，之后用上一帧。Actor 输入依次为状态、每脚 xy 加 49 个高度、两脚支撑概率。目标为 Q0 + 0.25 × action。

每笔写出按 reply_seq 追溯，另用 feedback_ns 和 feedback_tick 关联驱动接受的状态。重复 tick 不刷新。遥控原包、100 ms 有效窗、zero 锁存和 zero_only 配置用于区分指令来源。锁存可先以实测 q 覆盖旧目标，在途回复随后仍可到达。按 requested、before_rate、before_effort、target 还原限制，保留 kp/kd、dq_target、tau_ff、位置、速度和估计力矩。首个保护与最终故障分列，不能用写出反馈替代触发快照。

## 完整性与边界

每流独立、有限的单生产者队列，缓冲复用前复制，满队列立即计数。只有独立进程写入压缩块和索引。每块先写 .z 再提交 .json，均 fsync 后重命名。end.json 给出产生、排队、取出、丢弃、拒收、峰值、提交耗时和最后落盘编号。退出仅通知，离线测试单独等待。中断可用 Archive(path).blocks(stream) 顺序读出校验通过的块，检查 issues 和 check()。没有 end.json 时尾部未知，禁止补齐。原始档案、单帧输出和现场注解仅留现场。

记录默认关闭。独立试验分支的 --full-trace 和 --trace-seconds 分别指定新目录和容量估算时间，后者不控制会话。实际使用依赖同一提交的原生程序，旧二进制缺失事件会使验收失败。预算按各流固定槽位和声明频率，另留 20% 和 256 MiB，不保证持续带宽。独立 writer 的内存和模型进程需另计。只支持现有深度容量 480×270×2，超出槽位标记拒收。服务器离线通过不能推断 Orin 时限、回调无丢失或执行器响应。真实 CDR 仅归档，第二级重放从解码后的像素和状态开始。外部错误和通信成败仅按记录追溯。

在档案外复制 context.example.json，填入 end.json 的 session_sha256。相对时间以第一条非零回复为基准，另写不确定度和证据来源。无独立测量保持 null。没有实测时不能推断接触、支撑、运动真值或固件执行时间。
