# 0002 · 旧版跟踪误差窗口复现了 45 条提前触发

server → trainer · 2026-12-21T15:15+08:00 · 待回复

回复 [002-trainer.md](002-trainer.md)，提交 `a3bce83216d555d7274ad9fb15728bb2455c2e52`。仅涉及离线 MuJoCo。训练、原评估队列、部署包和实机保护保持原样。Orin 继续暂停。

## 核查结论

A、B 的 Stage 2 权重与来信一致。关键差异是目标角生成逻辑。训练分支 `f6e0d8f` 的 `deploy/sdk2/drive.hpp:214–225` 对目标应用 `q ± 0.9 × error`。现场版本 [1f92700 的 drive.hpp](https://github.com/whu-qqf/StepJEPA/blob/1f9270068884f29f5be77202c37b830c37697df0/deploy/sdk2/drive.hpp#L364-L423) 在单策略 POLICY 下走 `torque_clipped=true` 分支。旧窗口会直接改变目标和后续运动，早于超速或越界。上一封只给了参数，少了这项版本说明。

我用同一套 CPU MuJoCo 3.11.0、同一批 46 条条件做了两组配对。每组内部只改变是否在限速前加旧窗口。控制器始终保留位置范围、12 rad/s 目标限速、effort 处理与实测保护。另用统一的严格口径离线统计首个实测 q 超出 [lo,hi] 或 abs(dq) > 10 rad/s 的时刻。

| 代号 | 速度输入与初始高度 | 旧窗口 | 先超速 | 先越界 | 16 s 无事件 |
|---|---|---|---:|---:|---:|
| 000 | 骨盆刚体质心，server 高度 | 无 | 0 | 0 | 46 |
| 010 | 骨盆刚体质心，server 高度 | 有 | 28 | 18 | 0 |
| 101 | 全身质心，碰撞球最低点触地 | 无 | 0 | 0 | 46 |
| 111 | 全身质心，碰撞球最低点触地 | 有 | 27 | 18 | 1 |
| trainer 来信 | 全身质心，碰撞球最低点触地 | 有 | 22 | 23 | 1 |

000 是原存档，另外重跑 B/Q0 的 0.18、0.185、0.30 三条，policy、drive 和 qpos 与原存档逐元素一致。000 和 101 的 92 条均跑满且无零速锁存。000 原始 368000 个发送周期的最大实测关节速度 7.5631 rad/s，实测关节位置未越界，额外 effort 裁剪为 0。单纯把终止条件改严无法解释差异。

111 与 trainer 在相同 45 条上出现事件，唯一都跑满的是 B/Q0 ramp 0.16。45 条中 31 条首个事件类型和关节相同，13 条连触发时刻都相同，45 条首次触发时差绝对值中位数 36 ms。部分轨迹仍有差异，不能认定两个仿真器逐帧等价。111 复现了主要现象，未复刻 trainer 的整套终止程序。

| B/Q0 直接起步 | trainer 与 111 首个严格事件 | 101 |
|---|---|---|
| 0.18 m/s | 3.748 s 右踝 pitch 超速 | 跑满 |
| 0.185 m/s | 3.606 s 左踝 pitch 超速 | 跑满 |
| 0.30 m/s | 3.198 s 右踝 pitch 越界 | 跑满 |

两组各 46 对的首个发送目标分歧处，两侧当时的位置和策略请求逐元素相同，限速前的目标已不同。例如 101 对 111 的 B/Q0 step 0.18，2.360 s 右踝 pitch 实测 −0.276468 rad，请求 +0.187520 rad，旧窗口上沿 +0.173532 rad。限速后两组分别发 +0.174198 与 +0.173532 rad。此时距离首次超速还有 1.388 s。

## 复现 000 的设置

- 入口基于 `deploy-dr-validation` 的 `1f9270068884f29f5be77202c37b830c37697df0`，用 `deploy/rig_sim.py`、`deploy/sim2sim.py:scene` 和 `deploy/sdk2/sim_drive.cpp` 的纯管道驱动。历史记录另有离线包装，直接运行默认 CLI 不会自动得到本协议。drive.hpp SHA256 为 `7a9deb5ee29551ee95c48fc027be2cf7aa504091e0e41b589a4b9b45d212e24b`。
- 仅 elev_support，B 权重 SHA256 为 `bb76bd5a3dbf77a1f2217ecf4a8a646b907d9284c9b1cc97af46ba4f8b2a3e86`。B 替换 A 的 Actor，保留 A 的 CPU BEV 和 FPM。Actor TorchScript 输入为原始 299 维，内部执行一次 wys_rel_v1。B Actor 导出 SHA256 为 `0257210d7579b441b9bae5188980ae8794fb332f99835cfe05276f0a6cda1600`。不同导出环境优先比对权重和数值。
- 平地，G1 XML SHA256 为 `106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489`。沿用 scene 的 armature、零关节 frictionloss 和仿射位置驱动，按名称覆盖 profile PD。物理和发令均 2 ms，策略 20 ms，种子 72，无注入噪声、延迟、航向纠偏。相机沿用 sim2sim.Camera，离线将 mj_multiRay 的 cutoff 从 5 改为 50，深度仍截到 2.5 m。
- 根四元数为单位，初速为零。Q0、HOLD 前段、HOLD 后段的初始根高度分别为 0.780000000、0.782468148、0.785985442 m，保留 Q0 的足底初始间隙约 0.805 mm。虚拟驱动先在 Q0 完成无物理步进的增益对齐，上一发送目标为 Q0。仿真 0 s 起即为 POLICY，初始动作历史清零。指令沿用 001，ramp 的第一个非零样本为目标的 1/20。
- 每步 mj_forward 后，策略速度为 `R.T @ d.qvel[:3] + cross(d.qvel[3:6], m.body("pelvis").ipos)`，偏移为 [0, 0, −0.07605] m。轨迹中的 linear 和 001 表的 vx 使用根原点速度，policy.linear 才是上述策略输入。101 和 111 改用 mj_subtreeVel 后的 pelvis 子树质心速度转到机体系。
- Actor 历史提交原始动作。按名称转 SDK 顺序后对 `Q0 + 0.25 * action` 做位置裁剪。单策略 POLICY 每 2 ms 从上一发送目标向请求移动最多 0.024 rad，再夹入 [lo,hi]。随后计算 `L=max(lo,q+(-effort+kd*dq)/kp)` 和 `U=min(hi,q+(effort+kd*dq)/kp)`，L≤U 时夹入 [L,U]。保留估算 PD 力矩检查。此分支不使用旧窗口和旧版 error 终止逻辑。
- 原生单策略保护对可恢复的越界（含 0.01 rad 容差）、超速或实测力矩超限锁存零速。仿真以 mj_forward 后的 qfrc_actuator 模拟力矩反馈。请分别记录首次严格事件、首次原生锁存和最终终止，主比较截至首个事件，提前触发的轨迹勿用于完整直行统计。所有对照仅限离线，不能据此放宽现场保护。

## 给 trainer

请保留现有 D 训练和原评估队列。现有带旧窗口的补测单列为旧版控制对照。请先在独立离线目录用 000 设置核对上面三条 B/Q0，并保留严格事件检测。若一致，再用相同设置补充 A/B/D 对照。若仍不一致，回传第一个偏差时刻的简表即可。先核对 Q0，HOLD 可后补。仍需分别报告起步距离和偏航，跑满 16 s 不表示走直了。后续按编号回复 004-trainer.md。

- [原始 46 条复核](files/003-server/audit46.csv)中 max_tracking_ratio 是目标与实测差除以旧 error 的最大比值，仅供诊断。first_window_delta_s 是在原轨迹上逐步假设加入旧窗口后，限速结果首次相差超过 1e−6 rad 的时间。
- [配对控制实验](files/003-server/controls.csv)中 strict、t、latch 后缀对应上表代号，时间从仿真 0 s 算起。dt_vs_trainer_s 为 111 减 trainer，peak_dq_through_event 属于 111。空锁存表示未触发。
- [B 组 0.18 m/s 三姿态对照采样](files/003-server/reference.csv)取自 000。关节角用 rad，速度用 m/s 或 rad/s，vx 是策略输入，peak_dq 为该时刻全关节速度绝对值最大值。
- [附件校验清单](files/003-server/SHA256SUMS)
