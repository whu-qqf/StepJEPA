# F 组控制链审计

本轮只做离线单策略 POLICY。E0 取自 experiment-ev-r2 的 e12d9742c835a3b7e94fea227ebf7c49432a9ef1，工作区与仓库内两份 stage2_final.pt 的 SHA256 均为 ab460d5a82f85aeefb7d1f243d3490f9e7ea95546c4cb3332c77b85fbf62f347。部署控制以 orin-e-flat 的 380b5f8855163aaae41219b8f3e0dc184889818b 为参考。e12d974 自带的驱动早于这版保护逻辑。

已同步 g1-handoff 的 5e44bac5520559c3e7ce0448ed0aefc724f293bb，读取 handoff/0011-f-control-alignment/001-server.md 与 verification.json。0002-straight 的 eval-inputs.json 哈希为 02a047ab9a572f9cb33bd86ccdc365c0c3f4092564a6195aa9a9e0f96ba8c15d。保持键顺序、两空格缩进、末尾换行，得到 b083e06c68ad2db6cb619562a5aa305ed7552bb9e1324df9c43de8835b5ef47d。服务器对原件 a5139ad53b8c7cc2b74512f7150743f93839a39dff0af2875c30f76c09966e08 的比对确认仅删 unit_id，232 个数值及类型一致。训练端独立核验了附件与脱敏件字节、顺序和映射，未接触原件。没有向本分支复制 profile。

## 逐项对照

| 项目 | 判断 | 证据与实测 |
|---|---|---|
| 动作、映射、Q0 | 已一致，训练 DR 有例外 | stepjepa/fpm/env_cfg.py、guidewalk_policy.py、deploy/g1.py、rig.py 均以 29 轴 PR 角度执行 Q0 + 0.25a。elev_support 输入 299 维。实际关节名、动作项、附件 WYS 顺序相同，逐轴零位误差小于 1e-7 rad。mapping.csv 标明 0 起算的 WYS 与 SDK 索引。训练启动事件可扰动 default_joint_pos ±0.01 rad，动作偏置在启动事件前克隆，故不能假设重置目标永远等于零动作目标。冻结对照禁用该扰动并断言两者相等。|
| 位置 | 硬界一致，处理未对齐 | profile lo/hi 与实读 PhysX 硬界逐轴差小于 1e-5 rad。原训练的 dof_pos_limits 和 action_target_pos_limits 针对 90% 软范围，分别按实际角越界量和原始请求目标越界平方惩罚，不负责限位。现场 Python 在转 SDK 顺序后夹到硬界。|
| PD 和执行器 | 未对齐，硬件无法直接复刻 | assets/__init__.py 的 ImplicitActuatorCfg 由 PhysX 隐式求解。实读 kp 同现场，双髋 roll 和双膝 kd 为 6.308802，现场为 5，其余匹配。E 组回读了现场 kp/kd。未模拟减速器间隙、驱动固件及电机热状态。|
| 跟踪包络与速率 | 未对齐 | e12d974 的 deploy/sdk2/drive.hpp 217–234 行检查旧目标跟踪误差，套 0.9×error，再限速并复检。380b5f8 的 388–448 行在单策略 POLICY 跳过两次跟踪检查及包络，保留 12 rad/s 目标变化率与硬界。训练没有该速率限制，膝关节物理速度上限 20 rad/s 属于另一参数。可选 field-envelope 只作包络反事实，不代表旧驱动全状态机。|
| effort | 未对齐 | rig.py 的 target 只做位置裁剪。现场 C++ 在限速后按 q + (kd·dq ± effort)/kp 与硬界取交集，可行才投影，末尾检查 abs(kp·e − kd·dq) ≤ effort + 0.001。此投影可能改变限速后的目标。双髋 roll 隐式力矩上限 139，现场预算 88 N·m，其他轴相同。模拟仅调整位置目标，保留原物理力矩上限，没有二次施加直接力矩。|
| 反馈保护 | 未对齐，力矩为代理 | 现场 380b5f8 的 drive.hpp 80–190、299–340、453–469 行。实测角超出硬界 0.01 rad、速度绝对值大于 10 rad/s 或估计力矩越限触发带电锁零。绝对角大于 6 rad、倾斜超过 0.6 rad、角速度模长超过 5 rad/s 或发送 PD 检查失败属于硬故障。Isaac 用投影关节力代替电机 tau_est，IMU 用根状态代替。原训练没有这种保护。|
| 延迟和相位 | 未对齐 | substep_delay.py 以 5 ms 为一格，动作在积分前出队，序号单调。原 E0 主档 0/5/10/15/20 ms 概率 5/55/30/7/3%，另有 10% 对称一格抖动。现场收包、读反馈、写电机异步，单个未完成请求，55 ms 看门狗。固定延迟另测 20 ms 边界，同步队列不能代表真实传输拥塞。|
| 上一动作 | 正常一致，拒绝需回滚 | elev_policy.py 和 env_cfg.py 使用请求动作，观测裁至 ±10，PPO 存原采样与对数概率。现场 rig.py 262–325 行提交原请求，收到 DROP 后恢复上次接受的原动作，不回滚感知。模拟在保护切换时清除待发序列，存在未生效请求才回滚动作历史，不以 sent 替代。|
| 离散时间 | 无法直接复刻 | Isaac 每 20 ms 决策、4 次 5 ms 积分。现场 nominal 2 ms，单步增量 0.024 rad。模拟用 0.060 rad，直接套 2 ms 上界会变成 4.8 rad/s。下表给出独立重放误差。|
| Teacher 和 Student | 训练共用通道 | train_bev_sru_guidewalk.py 的 rollout 在 Stage 1 选出接管动作后共用 env.step，Stage 2 只执行学生采样，Teacher 提供监督。冻结评估仅执行 E0 确定性均值，不接管、不更新参数。|
| 碰撞几何 | 无法直接复刻 | Isaac USD 每脚 7 条沿 x 的胶囊，局部 x 覆盖 −64 至 +142 mm，长 206 mm。最长胶囊前端球心为 (132,0,−25) mm，半径 10 mm。世界坐标为 ankle_roll_link 的平移加旋转后的局部点。本机 Menagerie g1.xml 每脚 4 球，半径 5 mm，覆盖 −55 至 +125 mm，长 180 mm。该 XML 的 SHA256 为 106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489，服务器实际碰撞体版本待核。|
| 奖励 | 未对齐 | 训练的 6 轴软惩罚不等于现场全轴保护。undesired_contacts 排除所有 ankle，无法专门惩罚鞋尖撞击立面。下表给出历史 E0 实测值。|

deploy/control.py 的 MockBus 和 SimControl 只覆盖模拟总线流程。deploy/sim_drive.py 对比 MuJoCo 仿射位置伺服、限位目标与补偿力矩，不含现场完整的限速、保护与锁零。两者均未作为现场真值。现场滤波器、温度、设备状态、CRC、DDS、所有权检查、对齐上电和手动重启不在本次离线仿真范围。

## E0 原训练奖励

原始 E0/joint_speed_diagnostics.jsonl 第 300 轮记录窗口。reward_means 为已加权的每秒尺度，各项乘 0.02 后进入每步奖励。动作一阶差分先逐轴限制在 ±5 再平方求和，二阶项为逐轴平方均值且重置前两步掩码为零。速度项先对左右膝、踝 pitch、踝 roll 六轴的软阈值超量平方求和，再对四子步平均，阈值依次为 9、8.5、8.5 rad/s。完整 21 项见 rewards.csv。

| 项目 | 权重 | 窗口均值 |
|---|---:|---:|
| track_lin_vel_xy_exp | 1 | 0.871793 |
| action_rate_l2 | −0.01 | −0.044868 |
| action_acc_l2 | 0 | 0 |
| joint_speed_limit_penalty | −0.03 | −0.047497 |
| undesired_contacts | −1 | −0.046826 |
| dof_pos_limits | −2 | −0.013772 |
| action_target_pos_limits | −5 | −0.599394 |

## 离散验证与 Smoke

| 验证 | 结果 |
|---|---|
| 2 与 5 ms | 同一连续 q、dq 轨迹与 50 Hz 分段目标，独立浮点重放 4 秒，每 10 ms 比较 29 轴，共 11600 值。绝对误差均值 0.000365、P99 0.006482、最大 0.006581 rad。这是目标离散误差，不包含接触动力学和异步通信。|
| 1024 环境对照 | 原始 e12d974、关闭、开启各做 5 次一次性 Stage 2 Smoke 更新。基线与关闭时去除耗时和显存后逐项一致，17 个模型张量逐元素相同。三组探针 MSE 及重置错误均零，未见非有限值。|
| 开关开销 | 相同 1 个 PPO epoch 的前 4 轮，原版 3.125、关闭 3.208、开启 3.100 秒/轮。开启比关闭低约 3.4%，短样本无法证明提速。Torch 峰值分配 2.935178 → 2.935295 GiB，增约 0.12 MiB，不含整卡其他进程。第 5 轮关闭跑 2 个 epoch、开启仅 1 个。开启首轮 KL 0.1141、关闭 0.1520，均触发提前结束，不能由此推断长训稳定性。|
| 物理目标 | field_probe.py 以独立 CPU float64 计算三次已知请求的生效时刻和目标，在 scene.write_data_to_sim 后、积分前直接读 PhysX。1024 × 12 × 29 个值覆盖 0 至 30 ms 七档，最大误差 2.504e−8 rad 以内，请求历史不变。Smoke 的开启项对应 D 的目标处理，E 的物理增益另在冻结评估核验。|
