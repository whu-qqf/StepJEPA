# StepJEPA G 组技术方案与源码审计报告：时序残差运控与空间特征蒸馏（Temporal Residual Locomotion with Spatial-Feature Distillation）

- **日期**：2026-12-29
- **实验分支**：`experiment-g-temporal-residual`（基于 `experiment-bev-full-r2-stair` @ `2e0c385`，完整兼容 `experiment-bev-full-no-fpm` @ `7be1949` 与 E/F/R2 控制链基础设施）
- **独立实验目录**：`/workspace/superlocomotion/migrated_workspace/g_temporal_residual/`
- **基线运控权重（BEV Full Stage 2）**：`stepjepa/weights/bev_full_no_fpm_3000_3000/stage2_final.pt`（SHA256: `1c4e49c63f0cb4dff0d952dd22d780e884e021c8466ca8f1cdd9e94800e406af`）
- **基线高程重建器（SF3 / SF_OrthoWiener）**：
  - 主基线 `SF3`：`stepjepa/weights/sf_jepa_full_ep50/SF3/best.pt`（SHA256: `35b29ff738eb36d7d7278a101e3561b0846eedeb6c85d9bd4591fb4d0c5db4b9`，ONNX SHA256: `91c811f7ebcb623599df5412394a72fe69552a7baa8b31484da407adf389c316`）
  - 低振铃对照 `SF_OrthoWiener`：`stepjepa/weights/sf_jepa_full_ep50/SF_OrthoWiener/best.pt`（SHA256: `5bb3fa8f615f892ddff65b4187fe51d5e44cddc6a052351f9cf48f282e91faee`）
- **当前阶段边界**：仅完成三方源码审计、架构方案论证、奖励与蒸馏数学定义、实验控制变量与实现计划；**未启动任何训练，未修改任何正式部署代码或实机保护参数**。

---

## 一、研究背景与现有瓶颈的定量诊断

服务器端 512 次新增 MuJoCo 闭环实验（累计 880 回合）已经把感知与运控的责任边界切分得非常干净：

| 高程输入 / 重建器 | `BF-B-BC0_400` 学生上楼完成 | 项目内 `WYS Teacher` 上楼完成 | 强扰动（各组） |
|---|---:|---:|---:|
| 原版 `BEV-SRU` | `8/72` (11.1%) | `31/72` (43.1%) | `0/24` |
| **`SF3`（双域联合 JEPA）** | **`19/72` (26.4%)** | **`35/72` (48.6%)** | `0/24` |
| `SF_OrthoWiener` | `17/72` (23.6%) | `33/72` (45.8%) | `0/24` |
| `SF_OrthoWiener_NoJEPA` | `19/72` (26.4%) | `30/72` (41.7%) | `0/24` |
| **真值高程（Oracle GT）** | `9/72` (12.5%) | **`32/72` (44.4%)** | `0/24` |

这组数据揭示了三个必须正视的事实：
1. **感知侧阶段目标已达成**：将原版 `BEV-SRU` 替换为 `SF3` 后，学生闭环上楼完成率提升 **2.38 倍**（`8/72 → 19/72`），Teacher 也提升至 `35/72`。继续微调重建器的边际收益已显著低于运控瓶颈。
2. **Teacher 自身动态稳定性上限偏低（P0）**：即便喂入**零误差真值高程**，现有 `WYS Teacher` 仅完成 `32/72`（44.4%），且此前上楼测试呈现 `9/9` 首阶立面碰撞；强扰动下直接跌落至 `0/24`。
3. **Teacher → Student 能力传递与状态表征存在断层（P0）**：学生最佳仅 `19/72`（约为 Teacher 的 54%），且直接把 `BF-B-BC0_400` 的输入替换为真值高程反而掉到 `9/72`（说明学生在脱离重建器分布或失去平滑过渡后鲁棒性极脆弱）。

---

## 二、三方源码级深度审计（StepJEPA vs. Hiking-in-the-Wild vs. Perceptive SONIC）

### 2.1 StepJEPA 现有训练与部署体系审计（五个结构性根因）

逐文件核查 `stepjepa/fpm/elev_policy.py`、`guidewalk_policy.py`、`env_cfg.py`、`mdp/actions.py`、`field_drive.py`、`r2_stair.py`、`scripts/train_bev_sru_guidewalk.py` 及 `deploy/g1.py`、`deploy/velocity.py`、`deploy/stepjepa/runtime.py` 后，定位出五个代码级根因：

1. **单帧无记忆 Actor + 强依赖显式线速度 `base_lin_vel`（强扰动 `0/24` 的核心根因）**
   - 在 `stepjepa/fpm/guidewalk_policy.py:31-44` 与 `env_cfg.py:61-86` 中，不论 `WYS Teacher` 还是 `BEV Full` 学生，Actor 本体输入均只有**当前单拍 `t` 的 99 维状态**：
     $$s_t^{\text{actor}} = \big[v_{\text{lin},t}(3),\; 0.2\,\omega_t(3),\; g_t(3),\; (q_t - Q_0)(29),\; 0.05\,\dot{q}_t(29),\; \operatorname{clip}(a_{t-1},-10,10)(29),\; c_t(3)\big].$$
   - **不可观测性**：单拍 MLP 没有历史窗口，无法从 `(a_{t-k}, q_{t-k}, dq_{t-k})` 的相位差中在线辨识 `5–15 ms` Orin 子步延迟、`FieldDrive` 力矩饱和、质心偏移或脚尖受阻（台阶立面顶住脚尖的最初 `20–40 ms`）。
   - **估速器噪声失配**：训练期（`env_cfg.py:62-64`、`elev_policy.py:420`）对 `base_lin_vel` 仅注入**逐帧独立零均值白噪声** `U(-0.15, 0.15)`（偶发尖峰 `1e-4`）；而实机/MuJoCo 部署期（`deploy/velocity.py:25-76`、`deploy/rig.py:35-91`）使用的是 67 维 GRU 估速器 `velocity.pt`，其误差是**时间强相关的相位滞后、触地冲击漂移以及启停段非零偏置**。单帧 MLP 把带偏置的 $\hat{v}_{\text{lin}}$ 当作真值反馈，强扰动下产生正反馈失稳。

2. **训练侧 `BEV-SRU / SF3` 使用干净真值状态做 Ego-Warp，部署侧使用带噪传感器状态（`elev_policy.py:130, 198, 411` 隐藏失配）**
   - `elev_policy.py:411-415` 明确写道：
     > `The clean state retained in self.states is the input to BEV-SRU and Ego-Warp. This copy is used only by the student actor.`
   - 训练时送入重建器 `warp_hidden`（跨度 `35` 拍 = `700 ms`）的 `state_history` 是 **100% 干净的 PhysX `root_lin_vel_b` 和 `root_ang_vel_b`**；而部署时 `deploy/g1.py:155` → `runtime.py:130` 送入重建器的是 **`velocity.pt` 估计线速度 + 带噪陀螺仪**。在高动态踏阶或强扰动下，`0.20 m/s` 的估速偏置经 `700 ms` 时序积分会导致高程图台阶边缘沿前进方向漂移约 `5–7 cm`（逾 1 个栅格）。

3. **WYS Teacher 从未在部署控制链与子步延迟下训练，且 Stage 2 强 BC 锚定锁死了错误步态**
   - `WYS Teacher` 在理想 `ImplicitActuator`、零子步延迟、无现场力矩反推裁剪、无防撞阶几何约束下训练，自身在 B 链下即存在 `9/9` 首阶撞击。
   - `train_bev_sru_guidewalk.py:352-377` 在 Stage 2 中叠加 `BC_WEIGHT = 2.0` 的全动作 MSE。由于 Teacher 自身在台阶前不提前抬脚，BC 梯度与清障奖励梯度直接对抗；而在 R1 中全局撤掉复杂地形 BC（`BC=0`）又导致跨沟与多地形先验退化。

4. **R2 清障奖励为什么仍出现 `100%` 首阶撞击（`r2_stair.py` + 单头 GAE 稀释效应）**
   - 核查 `stepjepa/fpm/r2_stair.py:63-75`：
     - `clearance` 仅在 `found & (0 <= d <= 0.23) & ~touch & (vx > 0.05) & (forward > 0.10)` 时激活。若摆动脚起跨偏晚、在立面前方已减速或斜向接近，门控直接置零，缺少**整个摆动期沿未来扫掠轨迹的提前抬脚梯度**。
     - 单头 Critic 全局优势归一化稀释：1024 环境中仅 140 个上楼环境（13.7%），且脚尖跨越立面的有效帧仅占全批样本约 `1.2%–1.8%`。单头 Critic 的全局 `advantages.std()` 被平地/斜坡密集的速度与姿态项主导，稀疏立面防撞优势被压低一个数量级（在 R1 中撞阶项仅占总奖励 `0.24%`）。

5. **控制链口径核实（`FieldDrive` A 链 vs. B 链，`field_drive.py:57-80` & `mdp/actions.py:72-86`）**
   - 物理步 `physics_dt = 0.005 s`（200 Hz），策略步 `decimation = 4`（50 Hz，`20 ms`）。
   - E 组 `DelayedTargetQueue` 以 `5 ms` 子步为单位按 `ORIN_V1 = (0.05, 0.55, 0.30, 0.07, 0.03, 0, 0)`（均值约 `7.5 ms` + `10%` 概率 `±5 ms` 抖动）延迟目标角 `Q0 + 0.25 * raw_action`。
   - `FieldDrive` 顺序：位置限幅 `[lo, hi]` →（可选 `12 rad/s` 速率限幅：A 链开启，**B 链关闭 `field_rate=False`**）→ 力矩预算反推位置窗口 `[q + (kd*dq - effort)/kp, q + (kd*dq + effort)/kp]` 裁剪 → 送入现场 `kp, kd` 的 PhysX 隐式 PD 执行器。
   - 先前 756 工况对照已证实：**B 链（取消 `12 rad/s` 目标速率限幅，保留位置限幅、力矩预算裁剪与现场 `kp/kd`）** 让 `BEV Full` 影子完成率从 `72.2%` 跃升至 `94.4%` 且位置越界远低于 C 链，应作为 G 组训练的默认执行器模型，同时在评估期完整保留 A/B 链与 `10 rad/s` 严格锁零统计。

---

### 2.2 Hiking-in-the-Wild（`InstinctLab`）关键机制提炼

审计 `/workspace/superlocomotion/external/InstinctLab/source/instinctlab/instinctlab/tasks/parkour/config/parkour_env_cfg.py` 与 `/workspace/watch_your_step/scripts/hiking_onnx.py`：

1. **Actor 完全剔除显式 `base_lin_vel`，改用连续 8 帧（50 Hz，跨度 140 ms）本体历史**（`parkour_env_cfg.py:394-451`）：
   - Policy 观测仅含 6 项 × 8 帧：`base_ang_vel (scale=0.25)`、`projected_gravity`、`velocity_commands`、`joint_pos_rel`、`joint_vel_rel (scale=0.05)`、`last_action`（共 `96 × 8 = 768` 维）；**`base_lin_vel` 仅放入特权 `CriticCfg`**。
   - 物理意义：连续 8 帧关节角、关节角速度、历史指令与重力投影足以通过隐式动力学观测器恢复真实质心速度、地面反作用力冲量与执行器相位滞后，从根源上免疫 `velocity.pt` 估速器漂移。
2. **三维鞋体体积点云 + 台阶边缘 `5 cm` 虚拟圆柱防穿透**（`parkour_env_cfg.py:307-312, 336-349, 588-594`）：
   - 在双脚 `ankle_roll_link` 上布置 `10 × 5 × 2 = 100` 个三维采样点（`x ∈ [-0.025, +0.12] m`, `y ∈ [-0.03, +0.03] m`, `z ∈ [-0.04, 0.0] m`），并在地形所有台阶棱线上生成半径 `5 cm` 的虚拟包络圆柱（`volume_points_penetration, weight = -4.0`），迫使整只鞋底与鞋尖在接近棱线前提前沿圆弧抬升（解释了 Hiking 在 B/C 链上 `0/18` 首阶碰撞的原因）。
3. **温和的速度/力矩正则**：`action_rate_l2 = -0.005`、`dof_vel_l2 = -1e-4`、`dof_vel_limits` 从仿真上限的 `90%`（膝 `18 rad/s`、踝 `33.3 rad/s`）才开始软罚，绝不使用压制快速摆腿救姿的低阈值硬速度墙。

---

### 2.3 Perceptive SONIC 开源实现（`perceptive-sonic/Perceptive-SONIC`）关键机制提炼

审计已拉取源码 `rsl_rl/modules/perceptive_sonic_teacher/{teacher_module.py, adaptor.py, losses.py}`、`perceptive_sonic_student/student_module.py`、`algorithms/perceptive_sonic_student/behavioral_cloning.py`、`algorithms/perceptive_sonic_teacher/grouped_gae_ppo.py` 与 `tasks/perceptive_sonic/mdp/rewards.py`：

1. **冻结基础策略 + 零初始化残差 + 平地恒等门控（Flat-Identity Regularization）**：
   - `a_total = a_base + residual_scale * Δa`，`out_proj` 权重与偏置严格零初始化（`adaptor.py:13-20`），保证第 0 拍确定性动作与冻结基础策略逐位一致。
   - `losses.py:249-290` 基于机器人局部窗口 `x ∈ [-0.15, +0.45] m, |y| ≤ 0.25 m` 的高差 $\Delta h$ 计算平滑门控 $u \in [0, 1]$（$\Delta h < 5\text{ cm} \Rightarrow u=0$，$\Delta h \ge 20\text{ cm} \Rightarrow u=1$），在局部平地施加 `flat_identity_coef * (1 - u) * ||Δa||^2`（`0.03`），并在低指令速度（`||v_ref|| < 0.10–0.18 m/s`）下对残差变化率施加 `weight = -3.0` 的强阻尼（`rewards.py:1098-1122`），同时施加 `upper_waist_residual_magnitude_coef = 0.01` 抑制上肢与腰部多余摆动。
   - **同样不在 Actor 中输入 `base_lin_vel`**（`perceptive_sonic_env_cfg.py:382-406`：10 帧 `93D` 本体仅含 `ω, q_rel, dq_rel, last_action, gravity_dir`）。
2. **双足专属空间查询与门控交叉注意力（Dual-Foot Queries + Gated Cross-Attention，`adaptor.py:173-209`）**：
   - 地形编码器将局部高程图编码为 `4 × 4 × 64` 空间 token（附带机器人坐标系精确 `(x, y)` 位置编码 `height_token_robot_xy`）。
   - 左右脚分别以各自在机器人偏航系下的 `(x, y)` 轨迹构造查询向量 $Q_L, Q_R$，对空间 token 做多头交叉注意力并通过 `Softmax` 门控融合，再与 `[e_base_action, e_proprio_seq]` 拼接输出 `Δa`。
   - **我们可以直接改进的一点**：Perceptive SONIC 的 Teacher 从仿真器读取脚部世界坐标构造 `FootQ`，导致 Student 被迫退化为 `ProprioQ` 并额外引入投影层 `query_align_proj`。而在刚体 G1 上，**双脚踝、脚尖、脚跟在机器人偏航局部地图系下的三维坐标可由 12 轴腿部关节角 + 3 轴腰部关节角 + IMU 重力投影通过解析正运动学（Analytic Leg FK）零误差闭式算出**！因此 StepJEPA G 组的 **Teacher 与 Student 可完全共享同一套可部署、左右严格等变的解析正运动学双足查询（`Analytic FK-FootQ`）**，无需独立 FPM 网络，也消除 Teacher/Student 查询模态差异。
3. **分组优势估计（Grouped GAE，`grouped_gae_ppo.py:19-120`）**：
   - Critic 拆分为 `V_task`（基础速度、姿态、动作正则）与 `V_terrain`（摆动净空、撞阶冲量、足底支撑、防滑移）两个独立价值头，分别计算 GAE 后合并归一化。这直接解决了 StepJEPA R1/R2 中稀疏台阶防撞梯度被全局平地奖励方差淹没的问题。
4. **扫掠路径净空（Swept Clearance）与去尾软接触支撑度（`rewards.py:34-55, 900-1035, 1345-1415`）**：
   - 摆动期（`|F_z| < 15 N`）沿脚部未来前向扫掠路径采样最大地形高度 $z_{\max}^{\text{sweep}}$，对净空 $c = z_{\text{sole}} - z_{\max}^{\text{sweep}}$ 施加单边高斯奖励 $\exp(-(\operatorname{ReLU}(h_{\text{target}} - c)/\sigma_c)^2)$。
   - 足底密集采样点支撑度采用 `remove_zero_force_sigmoid_tail` 将腾空零力时的软接触置信度严格归零，防止策略通过持续腾空骗取支撑奖励。
5. **学生在线蒸馏 + 轨迹质量过滤器（`behavioral_cloning.py` + `student_rollout_filter.py`）**：
   - 在学生自身访问的状态分布上在线采集样本（`collection_mode = "student"`），剔除卡死（`stall > 1.0 s`）或严重偏航失稳的垃圾尾段，联合蒸馏残差均值 $\Delta a_T$ 与地形注意力上下文特征 $c_T$。

---

## 三、最核心的架构抉择：基础策略三路线深度论证

围绕**“基础策略究竟选择 (A) 冻结 BEV Full、(B) 冻结 Hiking，还是 (C) 重新训练具备时序记忆的基础运控策略”**，我们给出基于源码契约与历史实验数据的严格对比：

### 3.1 路线对比总表

| 评估维度 | **方案 A：冻结 `BEV Full` (`7be1949`) + `SF3` + 时序空间残差** | **方案 B：冻结 `Hiking` (`parkour_stair`) + 残差** | **方案 C1（推荐备选）：重训盲态时序基础策略（8帧本体、零 `lin_vel`、零相机） + 地形残差** | **方案 C2：从头重训端到端时序感知大策略** |
|---|---|---|---|---|
| **坐标系与 URDF 契约** | ✅ **100% 一致**（`pelvis` 基座、`WYS_FROM_SDK` 29 轴、`Q0`、缩放 `0.25`） | ❌ **严重冲突**（`torso_link` 基座、交错关节序、异构 `beyondmimic_action_scale`、专属鞋体 URDF） | ✅ **100% 一致**（完全沿用部署契约） | ✅ 一致 |
| **现场控制链兼容性 (`FieldDrive` B 链)** | ✅ 已验证（B 链障碍影子完成率 **`94.4%`**，14 类地形 `94.59%`） | ❌ **水土不服**（放入 StepJEPA B/C 链仅 `47.2% / 38.9%`） | ✅ 原生在 `FieldDrive` B 链 + `orin_v1` 子步延迟下训练 | ✅ 原生支持，但极难冷启动收敛 |
| **左右镜像严格等变 (`sym_loss ≡ 0`)** | ✅ **严格保持**（`ActorMirror` 精确等变，`0.0` 镜像误差） | ❌ **彻底破坏**（Hiking MLP 非等变，叠加后整体失去等变性） | ✅ **严格保持**（8 帧时序 + 动作均严格 $C_2$ 等变） | ✅ 可保持 |
| **对 `velocity.pt` 估速漂移的免疫力** | ⚠️ **存在隐患**：基础策略仍吃单帧 `base_lin_vel`，强漂移时 `a_base` 会被污染 | ✅ Hiking 不吃 `base_lin_vel` | ✅ **根源免疫**：基础策略与残差均剔除 `base_lin_vel` | ✅ 根源免疫 |
| **第 0 轮冷启动安全性** | ✅ 零初始化即拥有 `94%+` 多地形行走能力，绝不原地站死 | ❌ 需先补偿 PD/`Q0` 失配 | ✅ 可用 `BEV Full` 在平地/缓坡做 300 轮快速行为克隆热启动（~8 分钟），再无相机 PPO 强化（~35 分钟） | ❌ **高风险**（`v2` Pilot-1/2 从零训练 300 轮 `0/640` 迈步） |
| **算力与验证周期** | **最快**（300 轮探针仅需 `~22 分钟`） | 不推荐 | **快且彻底**（无相机 4096 环境重训盲态时序底座仅需 `~45–60 分钟`） | **慢**（带相机 + 重建器从头训需 `8–12 小时`） |

### 3.2 独立结论与特别风险审查：冻结 `BEV Full` 会不会限制残差的恢复能力？

1. **首先明确排除方案 B（冻结 Hiking）与方案 C2（从零冷启动端到端大网络）**：
   - 方案 B 与现有部署栈在浮动基坐标系（`torso` vs `pelvis`）、关节序、默认姿态 `Q0`、动作缩放、PD 增益、感知输入（原始深度 CNN vs `SF3` BEV）和左右等变性上存在 **6 项硬冲突**，且实测放入 StepJEPA B 链后完成率掉至 `47.2%`。
   - 方案 C2 从零冷启动已在 `v2_deploy_safe_teacher` Pilot-1/2 中被证伪（同时学步态 + 感知 + 现场控制链极易陷入双脚粘地局部最优）。

2. **重点审查方案 A（冻结 `BEV Full`）的三个潜在限制机制及破解设计**：
   冻结 `BEV Full` 作为第一轮（`G0 / G1 / G8`）探针完全合理，但如果直接朴素拼接，确实存在**三个会限制残差恢复能力的结构性陷阱**，必须在 G 组架构中提前解除：
   - **陷阱 1（`last_action` 反馈拉锯战 / Base–Residual Tug-of-War）**：
     `BEV Full` 的 `student[67:96]` 输入是上一拍动作。如果残差 $\Delta a_{t-1}$ 在台阶前给出了大幅抬腿修正（例如髋/膝附加 `+0.35 rad`），下一拍若把合成动作 $a_{t-1}^{\text{final}} = a_{t-1}^{\text{base}} + \Delta a_{t-1}$ 回灌给冻结的 `BEV Full`，`BEV Full` 会看到偏离自身训练流形的“异常上拍动作”，从而在 $a_t^{\text{base}}$ 中输出反向恢复力与残差对抗！
     - **架构解法**：**状态反馈解耦**——冻结 `BEV Full` 的 `student[67:96]` 槽位固定回灌其**自身上一拍基础动作 $a_{t-1}^{\text{base}}$**（维持其闭合标称步态流形），而 **8 帧时序残差网络**同时接收真实下发总动作历史 $a_{t-7:t-1}^{\text{final}}$ 与当前基础动作 $a_t^{\text{base}}$！这在部署侧仅需多缓存一个 29 维向量，零额外耗时，且彻底消除内部拉锯。
   - **陷阱 2（`base_lin_vel` 估速崩溃穿透 `a_base`）**：
     `BEV Full` 的 `student[0:3]` 依赖显式线速度。当强扰动或触阶冲击导致估速器出现瞬时偏差时，$a_t^{\text{base}}$ 会产生错误前倾或锁腿；若残差幅度被过强的 L2 正则压死在 `±0.1 rad`，残差将无力救姿。
     - **架构解法**：① **时序残差编码器完全剔除 `base_lin_vel`**（仅用连续 8 帧 `ω, g, q-Q0, dq, a_final` + `cmd`，共 `96 × 8` 维），使其具备独立于估速器的真实动量估计能力；② **残差权限分层释放**：平地且低扰动时通过 `Flat-Identity Gate` 压紧 $\|\Delta a\|^2$，而在非平地（局部高差 $\Delta h \ge 3\text{ cm}$）或姿态/角速度受扰（$\|\omega_{xy}\| > 0.4\text{ rad/s}$ 或 $\|g_{xy}\| > 0.12$）时**自动松开残差幅度惩罚**，允许腿部 12 轴残差拥有充足的救姿权限（`±1.5` 动作单位 = `±0.375 rad`），仅对上肢/腰部 17 轴维持强抑制。
   - **陷阱 3（离散步态相位锁死 / Phase Lock-in —— 方案 A 唯一无法靠残差彻底根除的理论上限）**：
     加性关节目标残差 $\Delta a$ 极擅长调整**摆腿高度、落脚前后伸展与触地柔顺度**，但如果 `BEV Full` 因为单帧无记忆在强推扰或急启停时**选错了支撑脚/切换相位**，加性残差很难在冻结底座上强行反转左右支撑相位。

3. **可证伪的双阶段路线图（先跑 300 轮方案 A 探针，设硬门槛决定是否升级方案 C1）**：
   - **第一阶段（即本方案第六节 `G0 / G1 / G8` 300 轮严格对照，单组仅需 ~22 分钟）**：在冻结 `BEV Full` + 冻结 `SF3` 上验证上述解耦时序残差架构。
   - **升级触发判据（可证伪替代方案 C1：`Blind Temporal Base + Perceptive Residual`）**：
     若 `G8` 在 300–600 轮内能将上楼首阶撞击率从 `100%` 压至 `≤ 35%` 且 B 链完成率显著提升，但在**强推扰 / 估速偏置专项**中仍因 `BEV Full` 内部的 `base_lin_vel` 穿透而低于 `50%`，则立即启用**方案 C1**：
     - 用 `BEV Full` 在平地/微糙地形上花 300 轮（无相机、4096 环境，约 8 分钟）蒸馏出一个**纯本体 8 帧时序等变基础策略 $\pi_{\text{base}}^{\text{blind}}(h_{t-7:t}^{\text{no-linvel}}, c_t)$**（彻底去掉 `base_lin_vel` 和相机输入），再在 `FieldDrive` B 链 + `orin_v1` 延迟 + 强推扰下做 1200 轮纯本体 PPO 强化（约 30 分钟），随后直接复用 G 组的同一套双足空间查询地形残差架构！这样既像 `Perceptive SONIC` 一样实现**“盲态抗扰动底座 + 纯地形残差”的正交解耦**，又彻底规避从零冷启动不迈步的风险。

---

## 四、G 组总体网络架构设计（严格保持左右等变与零初始化等价）

### 4.1 双时间尺度历史缓冲（严格区分 140 ms 本体动力学历史与 700 ms 视觉地图历史）

环境与部署运行时独立维护两条环形队列：
1. **高程重建历史（`SF3` 专用，保持不变）**：
   - 采样偏移 `HISTORY_OFFSETS = (35, 30, 25, 20, 15, 10, 5, 0)`（间隔 5 帧 = `100 ms`，共 8 帧，首末跨度 **`700 ms`**），输入 `coarse_bev [B, 8, 2, 21, 23]` 与 `state_bev [B, 8, 99]`，输出当前时刻重建高程 $\hat{H}_t \in [-1.5, 0.5]^{21\times 23}$ 与支撑概率 $\hat{S}_t \in [0, 1]^{21\times 23}$。
2. **连续本体运动历史（`Temporal Residual Actor` 专用，新增）**：
   - 采样偏移 `PROPRIO_OFFSETS = (7, 6, 5, 4, 3, 2, 1, 0)`（50 Hz 连续 8 帧，首末跨度 **`140 ms`**；回合 `reset` 首拍以当前帧复制填充，与部署冷启动严格一致）。
   - **单帧特征构造（96 维，显式剔除 `base_lin_vel`）**：
     $$p_k = \big[0.2\,\omega_k(3),\; g_k(3),\; (q_k - Q_0)(29),\; 0.05\,\dot{q}_k(29),\; \operatorname{clip}(a_{k-1}^{\text{final}}, -10, 10)(29),\; c_k(3)\big] \in \mathbb{R}^{96}, \quad k \in \{t-7,\dots,t\}.$$
   - **G1 vs. G8 的唯一输入差异**：
     - `G8`：$P_t^{(8)} = [p_{t-7}, p_{t-6}, \dots, p_t] \in \mathbb{R}^{8 \times 96}$；
     - `G1`：$P_t^{(1)} = [p_t, p_t, \dots, p_t] \in \mathbb{R}^{8 \times 96}$（将当前帧重复 8 次送入完全相同的网络结构，保证参数量、层数、初始化与激活尺度 100% 一致）。

### 4.2 数据流与模块拓扑图

```
                        ┌──────────────────────────────────────────────┐
8-Frame Sparse BEV ───► │ Frozen SF3 Reconstructor (0.417M, no_grad)   │
(0..700 ms, skip=5)     └──────────────────────┬───────────────────────┘
                                               │ (H_sf3, S_sf3) [B, 2, 21, 23]
                   ┌───────────────────────────┴───────────────────────────┐
                   ▼                                                       ▼
┌─────────────────────────────────────────┐             ┌──────────────────────────────────────┐
│ Frozen BEV Full Actor (7be1949, no_grad)│             │ Terrain Input Switch                 │
│ Input: [s_t(with a_base,t-1), BEV_sf3]  │             │ • Teacher: (H_gt, S_gt, Valid_gt)    │
└──────────────────┬──────────────────────┘             │ • Student: (H_sf3, S_sf3, ones)      │
                   │ a_base,t (29D)                     └──────────────────┬───────────────────┘
                   ├───────────────────────────┐                           │
                   │                           ▼                           ▼
                   │     ┌────────────────────────────────────────────────────────┐
8-Frame Dense      │     │ Equivariant Temporal & Dual-Foot Spatial Residual Net  │
Proprio History ───┼────►│ 1. Temporal Conv1D/MLP Encoder -> z_temp (128D)        │
(0..140 ms, 8×96D, │     │ 2. Spatial Token CNN (21×23 -> 7×8×64 tokens + XY PE)  │
 NO base_lin_vel)  │     │ 3. Analytic Leg-FK Dual-Foot Swept Queries (Q_L, Q_R)  │
                   │     │    + Multi-Head Cross-Attention -> z_foot_L, z_foot_R  │
                   │     │ 4. Fusion MLP([z_temp, z_spatial, a_base, cmd])        │
                   │     │    + Zero-Init Linear -> C2 Mirror Symmetrizer         │
                   │     └───────────────────────────┬────────────────────────────┘
                   │                                 │ Δa_t (29D, Δa ≡ 0 at iter 0)
                   ▼                                 ▼
              a_final,t = a_base,t + Δa_t  ───► DelayedTargetQueue (orin_v1) ───► FieldDrive (B-chain)
```

### 4.3 模块精确维度与参数设计（轻量、可导出静态 ONNX/TorchScript）

1. **时序本体编码器 `TemporalProprioEncoder`（输入 `[B, 8, 96]` → 输出 `z_temp [B, 128]`）**：
   - 将 `[B, 8, 96]` 转置为 `[B, 96, 8]`，通过两层因果/时序一维卷积 + 全局帧拼接线性投影：
     - `Conv1d(96, 128, kernel_size=3, padding=1) + LayerNorm + SiLU`
     - `Conv1d(128, 128, kernel_size=3, stride=2, padding=1) + LayerNorm + SiLU`（输出 `[B, 128, 4]`）
     - 拼接最新帧直连特征 `Linear(96, 64)` 与展平时序特征 `Linear(512, 128)` → `LayerNorm + SiLU` → `z_temp [B, 128]`。
   - 兼顾高频一阶/二阶差分（`20–40 ms` 触地冲击与延迟相位）及 `140 ms` 摆腿趋势，且纯 `Conv1d/Linear` 在 Orin CPU ORT / TensorRT 上耗时 `< 0.08 ms`。

2. **地形空间编码与解析正运动学双足扫掠查询（`Analytic FK-FootQ` + `SpatialTokenEncoder`）**：
   - **空间 Token 编码器**：输入地形图 $M_t = [\operatorname{clip}(-H_t - 0.5, -1, 1),\; S_t,\; x_{\text{grid}},\; y_{\text{grid}}] \in \mathbb{R}^{B \times 4 \times 21 \times 23}$，经 3 层轻量 `Conv2d`（`4 → 32 → 64 → 64`，步长 `1, 2, 1`）得到空间特征图 $F_{\text{sp}} \in \mathbb{R}^{B \times 64 \times 11 \times 12}$（保留约 `10 cm` 空间粒度，优于 SONIC 的 `4×4` 粗池化）。
   - **解析正运动学双足扫掠查询（零 FPM 网络、Teacher/Student 完全同构）**：
     利用 G1 固定连杆参数、当前关节角 $q_t$ 与重力方向 $g_t$，闭式解算左右脚踝中心 $p_{L/R}^{\text{ankle}}$、鞋尖 $p_{L/R}^{\text{toe}}$（`+14.2 cm`）及沿指令方向前向扫掠点 $p_{L/R}^{\text{sweep}}(\tau) = p_{L/R}^{\text{toe}} + \tau\,\hat{d}_{\text{cmd}}$（$\tau \in \{0, 0.10, 0.22\}\text{ m}$）在局部地图系（$x \in [-0.30, 0.80], y \in [-0.50, 0.50]$）中的精确坐标：
     - **局部双线性精确采样（Local Swept Patch）**：直接用 `grid_sample` 在 $(H_t, S_t)$ 上提取每只脚后跟到前方 `25 cm` 扫掠走廊的 `7 × 5 × 2 = 70` 维高程-支撑切片 $\psi_L, \psi_R$；
     - **双足门控交叉注意力（Dual-Foot Cross-Attention）**：以 `[FK_coords_{L/R}, z_temp]` 生成左右脚查询 $Q_L, Q_R \in \mathbb{R}^{B \times 64}$，对空间 Token $F_{\text{sp}}$ 做 4 头交叉注意力得到上下文 $c_L, c_R \in \mathbb{R}^{B \times 64}$。
     - 拼接局部扫掠切片编码与注意力上下文，得到双足感知特征 $z_{\text{terrain}} = [z_L, z_R, z_{\text{global}}] \in \mathbb{R}^{B \times 192}$（此张量也是后续 Student 空间特征蒸馏的精确对齐靶标！）。

3. **严格左右等变与零初始化残差头 `EquivariantResidualHead`**：
   - 主干 MLP：`Linear(128 [z_temp] + 192 [z_terrain] + 29 [a_base] + 3 [cmd] = 352, 256) → SiLU → Linear(256, 128) → SiLU → out_proj: Linear(128, 29)`。
   - **零初始化**：`nn.init.zeros_(out_proj.weight)`，`nn.init.zeros_(out_proj.bias)`。
   - **$C_2$ 左右镜像严格对称化（复用 `student_symmetry.py` 签名表）**：
     定义历史镜像算子 $\mathcal{M}_P(P_t) = [\mathcal{M}_{96}(p_{t-7}), \dots, \mathcal{M}_{96}(p_t)]$、地图镜像算子 $\mathcal{M}_{\text{map}}(H, S) = \operatorname{flip}_y(H, S)$（左右脚 FK 查询在镜像态下自动互换 $L \leftrightarrow R$ 且 $y \mapsto -y$）：
     $$\Delta a_t(P_t, M_t, a_{\text{base},t}, c_t) = \frac{1}{2}\Big(f_\theta(P_t, M_t, a_{\text{base},t}, c_t) + \mathcal{M}_a\,f_\theta\big(\mathcal{M}_P P_t, \mathcal{M}_{\text{map}} M_t, \mathcal{M}_a a_{\text{base},t}, \mathcal{M}_c c_t\big)\Big).$$
   - **数学不变量验证（单元测试强制断言）**：
     1. **初始化等价性**：当 `out_proj` 权重与偏置为 0 时，$\forall x,\; \Delta a_t(x) \equiv \mathbf{0} \implies a_{\text{final},t}(x) \equiv a_{\text{base},t}(x)$（最大绝对误差 `== 0.0`）；
     2. **任意训练步严格等变性**：因冻结 `BEV Full` 满足 $a_{\text{base}}(\mathcal{M}x) = \mathcal{M}_a a_{\text{base}}(x)$，且 $\Delta a(\mathcal{M}x) = \mathcal{M}_a \Delta a(x)$，故和动作 $a_{\text{final}} = a_{\text{base}} + \Delta a$ 在整个训练与 ONNX 导出后恒满足 `sym_probe_mse == 0.0`。
   - **总新增在线参数量**：约 **`0.21M`**（冻结 `BEV Full` Actor `0.29M` + 残差模块 `0.21M` = 在线策略侧共 `0.50M`，Orin CPU 推理增量 `< 0.35 ms`）。

---

## 五、Teacher 与 Student 两阶段训练与非退化蒸馏设计

### 5.1 为什么“共享 `a_base` 时的残差蒸馏”需要特别校验非退化性？

当 Teacher 与 Student 在同一状态访问点共享完全相同的冻结基础动作 $a_{\text{base},t} = \pi_{\text{base}}(s_t^{\text{base}}, \hat{H}_t^{\text{SF3}}, \hat{S}_t^{\text{SF3}})$ 时：
$$\|a_S - a_T\|_2^2 = \|(a_{\text{base}} + \Delta a_S) - (a_{\text{base}} + \Delta a_T)\|_2^2 \equiv \|\Delta a_S - \Delta a_T\|_2^2.$$
**结论**：如果在蒸馏阶段仅最小化 $\|\Delta a_S - \Delta a_T\|_2^2$，它与全动作 BC 在梯度上恒等，**真正产生实质增益的是以下三项结构机制**（后续第二轮学生蒸馏必须做独立消融验证）：
1. **搜索空间与先验锚定**：冻结 `a_base` 在平地与常规步态下已给出高信噪比基线动作，$\Delta a_T$ 仅在台阶/沟沿/受扰窗口非零（稀疏、低幅值、高信噪比），避免了全动作网络在蒸馏时遗忘平地直行与多地形平衡能力；
2. **中间空间表征对齐（Spatial Context & Swept-Patch Token Distillation）**：直接监督 Student 从 `SF3` 提取的双足注意力上下文与扫掠特征对齐 Teacher 从真值地形提取的 $z_{\text{terrain}}^T$；
3. **足部几何辅助头监督（Foot Clearance & Contact Auxiliary Distillation）**：迫使 Student 隐空间显式编码摆动脚距前方障碍顶面的净空余量与预期支撑质量。

### 5.2 两阶段完整训练流水线

#### 第一阶段：Privileged Residual Teacher 训练（纯 ऑन-policy 分组 GAE PPO，彻底脱离旧 WYS Teacher BC！）
- **关键原则**：**严禁再引入旧 WYS Teacher 的 BC 损失**（旧 Teacher 自身 `9/9` 撞阶且真值仅 `32/72`）。冻结 `BEV Full` 已经提供了安全的第 0 轮行走起点，Teacher 残差完全由新几何奖励 + 部署控制链（`FieldDrive` B 链 + `orin_v1` 子步延迟）下的 **Grouped-GAE PPO** 驱动学习。
- **双价值头 Grouped GAE（借鉴 Perceptive SONIC）**：
  - $V_{\text{task}}(s_t^{\text{critic}})$：拟合基础运动与动作平滑奖励回报 $R_{\text{task}}$；
  - $V_{\text{terrain}}(s_t^{\text{critic}})$：拟合足部清障、防撞阶、有效支撑与防滑移奖励回报 $R_{\text{terrain}}$；
  - 合并优势：$\hat{A}_t = \operatorname{Norm}\big(w_{\text{task}}\operatorname{Norm}(\hat{A}_t^{\text{task}}) + w_{\text{terr}}\operatorname{Norm}(\hat{A}_t^{\text{terrain}})\big)$（默认 $w_{\text{task}}=0.65, w_{\text{terr}}=0.35$，保证稀疏台阶交互梯度不被全局平地方差淹没）。
- **初始探索标准差**：因输出是残差 $\Delta a$，初始 `action_std` 设为 **`0.06`（上下限 `[0.03, 0.12]`）**（对应关节角探索标准差 `0.015 rad ≈ 0.86°`），防止第 1 轮大噪声冲垮冻结底座并导致 KL 早停。

#### 第二阶段：Student 在线蒸馏 + 低权重锚定 PPO 微调（待 Teacher 达标后启动）
1. **Stage 2A — 学生在线轨迹蒸馏（On-Policy Student Rollout Distillation with Quality Filter）**：
   - 使用 Student 自身策略在 `FieldDrive` B 链 + `orin_v1` 延迟 + `velocity.pt` 估速噪声模拟下交互采样，启用 `RolloutFilter`（过滤跌倒前 `200 ms` 不可逆失稳帧与卡死逾 `1.5 s` 的垃圾帧）。
   - 损失函数：
     $$\mathcal{L}_{\text{distill}} = \lambda_a\,\mathcal{L}_{\text{Huber}}(\Delta a_S, \Delta a_T;\,\delta=0.25) + \lambda_z\,\mathcal{L}_{\text{Huber}}(z_{\text{terrain}}^S, \operatorname{sg}(z_{\text{terrain}}^T);\,\delta=0.5) + \lambda_f\,\mathcal{L}_{\text{foot}}(y_{\text{foot}}^S, y_{\text{foot}}^{\text{GT}}),$$
     其中 $y_{\text{foot}}^{\text{GT}} = [\text{clearance}_{L/R},\; \text{contact}_{L/R},\; \text{sole\_support}_{L/R}] \in \mathbb{R}^6$ 由一个仅训练期挂载在 $z_{\text{terrain}}^S$ 后的轻量线性辅助头 `Linear(192, 6)` 预测（推理导出时剥离，零部署开销），推荐权重 $\lambda_a = 1.0,\; \lambda_z = 0.5,\; \lambda_f = 0.25$。
2. **Stage 2B — 以新 Teacher 为锚点的短周期闭环 PPO 微调（300–500 轮）**：
   - 让 Student 直接适应 `SF3` 自身在高速运动下的残余边缘平滑与盲区不确定性，此时锚定对象是**已学会高抬脚清障的新 G-Teacher $\Delta a_T$**（$\lambda_{\text{BC}} = 0.3$），不再重蹈旧 WYS Teacher 拉低抬脚高度的覆辙。

---

## 六、奖励函数体系、数学公式、漏洞防范与标定方法

彻底废弃 R1 低阈值关节速度墙，所有奖励划分为 **`Task` 组**与 **`Terrain/Foot` 组**（供双头 Grouped GAE 使用），物理步 `200 Hz` 采集接触力与几何净空，策略步 `50 Hz` 聚合。

### 6.1 基础运动组（`Task` Critic Head）

| 序号 | 奖励项 | 数学公式（单步未加权值） | 物理意义 | 潜在漏洞（Reward Hacking）与防呆设计 | 建议权重与标定目标 |
|---:|---|---|---|---|---|
| B1 | **线速度跟踪** `track_lin_vel_xy` | $\exp\!\left(-\frac{\|v_{xy} - v_{xy}^{\text{cmd}}\|_2^2}{\sigma_v^2(v^{\text{cmd}})}\right)$，$\sigma_v = \operatorname{lerp}(0.18, 0.45, \operatorname{clip}(\frac{\|v^{\text{cmd}}\|-0.15}{0.45},0,1))$ | 精确跟踪低速（`0.18 m/s`）与常速（`0.50 m/s`），上楼忽略 $v_z$ 免罚爬升竖直速度 | **漏洞**：固定 $\sigma_v=0.5$ 在 `0.18 m/s` 低速档梯度过平导致原地蹭步。**防呆**：随指令速度自适应收紧 $\sigma_v$ | `+1.5`（占正向总奖励 `~30%`） |
| B2 | **偏航角速度跟踪** `track_ang_vel_z` | $\exp\!\left(-\frac{(\omega_z - \omega_z^{\text{cmd}})^2}{0.35^2}\right)$ | 转向响应与抗偏航角速度扰动 | 推扰后瞬时角速度大，指数核自然饱和至 0 不会产生爆炸负梯度 | `+0.8` |
| B3 | **固定指令直线保持** `straight_heading_hold` | $\mathbb{I}(\|\omega_z^{\text{cmd}}\|<0.02 \land \|v_x^{\text{cmd}}\|>0.1)\,\exp\!\left(-\frac{\Delta\psi_{\text{ref}}^2}{0.08^2} - \frac{e_{\text{lat}}^2}{0.10^2}\right)$ | 抑制 EV/R1 曾出现的 `5.5°` 慢速偏航漂移 | **漏洞**：外部推扰后强行拉回旧世界航向会诱发急转摔倒。**防呆**：沿用 D/E 组机制，推扰事件后冷却 `1.0 s` 并重锁参考航向 $\psi_{\text{ref}}$ | `+0.5` |
| B4 | **躯干姿态与角速度阻尼** `posture_and_wobble` | $-\|g_{xy}^{\text{pelvis}}\|_2^2 - 0.5\,\|g_{xy}^{\text{torso}}\|_2^2 - 0.05\,\|\omega_{xy}\|_2^2$ | 同时约束骨盆与胸腔直立，抑制踏阶前后俯仰振荡 | 上下坡时地面有倾角但重力方向 $g_{xy}$ 仍应保持竖直（人形躯干不随坡面倾斜），无冲突 | `-1.5`（姿态）/ `-0.05`（角速度） |
| B5 | **零速站立稳定** `zero_cmd_stand_still` | $\mathbb{I}(\|c_t\| < 0.05)\Big[\exp\!\big(-\frac{\|v_{xy}\|^2}{0.05^2}\big)\exp\!\big(-\frac{\|q - Q_0\|_2^2}{0.35^2}\big) - 0.5\,\|\dot{q}\|_2^2\Big]$ | 零指令下完全静止站立、消除残速与踏步抖动 | **漏洞**：机器人为了拿站立分在有速度指令时拒不迈步。**防呆**：严格仅在 $\|c_t\| < 0.05$ 门控内激活 | `+1.5` |
| B6 | **启停瞬态响应** `start_stop_transient` | $-\mathbb{I}(t_{\text{cmd\_change}} < 0.6\text{ s})\,\operatorname{ReLU}\!\big(\|v_{xy} - v_{xy}^{\text{cmd}}(t)\|_2 - e_{\text{allow}}(t)\big)^2$ | 约束指令突变后 `0.6 s` 内的起步迟滞与停步滑行距离 | 允许指数过渡包络 $e_{\text{allow}}(t) = \| \Delta v^{\text{cmd}} \| e^{-t/0.20}$，避免要求无穷大加速度引起踝超速 | `-0.8` |

### 6.2 足部几何与接触组（`Terrain/Foot` Critic Head）

| 序号 | 奖励项 | 数学公式（基于 200 Hz 子步采样与 1 cm 网格射线） | 物理意义 | 潜在漏洞与防呆设计 | 建议权重与标定目标 |
|---:|---|---|---|---|---|
| F1 | **摆动扫掠路径净空** `swept_clearance` | $\sum_{i\in\{L,R\}} s_{\text{swing},i}\cdot g_{\text{nonflat}}\cdot \exp\!\left(-\frac{\operatorname{ReLU}(h_{\text{target}} - (z_{\text{sole},i}^{\min} - z_{\text{terr},i}^{\max}))^2}{\sigma_c^2}\right)$，其中 $z_{\text{terr},i}^{\max} = \max_{u\in[-0.03, 0.24]\text{ m}} H_{\text{GT}}(p_{\text{foot},i}^{xy} + u\,\hat{d}_{\text{travel}})$，$h_{\text{target}}=0.045\text{ m}, \sigma_c=0.04\text{ m}$ | 借鉴 Perceptive SONIC + Hiking 鞋体包络：考察整只鞋底最低点相对前方 `24 cm` 扫掠走廊最高障碍面的净空 | **漏洞 1**：平地高抬腿刷分 → 乘局部非平地门控 $g_{\text{nonflat}} = \operatorname{clip}(\frac{\Delta h_{\text{local}}-0.02}{0.04}, 0, 1)$；**漏洞 2**：单脚永远悬空刷分 → 额外叠加上限罚项 $-0.2\operatorname{ReLU}(c_i - 0.16)^2$ 并配合步态交替/速度跟踪 | `+2.0`（非平地摆动期贡献占比 `8%–12%`） |
| F2 | **立面前提前抬脚速率** `anticipatory_lift` | $\sum_{i} s_{\text{swing},i}\,\mathbb{I}(0.06 \le d_{\text{riser},i} \le 0.26 \land z_{\text{toe},i} < z_{\text{top},i} + 0.03)\,\operatorname{clip}\!\big(\frac{\dot{z}_{\text{toe},i}}{0.40}, -1, 1\big)$ | 当鞋尖距前方立面 `6–26 cm` 且高度尚未越过台阶顶面时，直接奖励向上的抬脚速度 $\dot{z}_{\text{toe}}$，治愈起跨过晚 | 达到 $z_{\text{toe}} \ge z_{\text{top}} + 3\text{ cm}$ 后自动关断，防止无限向上踢腿 | `+0.8` |
| F3 | **立面水平碰撞冲量惩罚** `riser_impact_impulse` | $\sum_{i}\frac{1}{4}\sum_{m=1}^{4} \frac{\operatorname{ReLU}(F_{\text{face},i}^{(m)} - 15\text{ N})}{150\text{ N}}$，$F_{\text{face}}$ 由 `PhysX RigidContactView` 筛选法向逆前进方向 $n_x < -0.65, |n_z| < 0.5$ 的真实立面接触力 | 200 Hz 精确捕捉鞋尖/鞋侧撞击台阶或箱体立面的水平法向冲量（区分正常水平摩擦蹬地） | 仅统计法向指向水平后方的接触点（`r2_stair.py:76` 已验证），绝不误罚支撑脚正常切向蹬地摩擦力 | `-2.5` |
| F4 | **持续受阻与重复撞击惩罚** `persistent_block_and_rehit` | $\sum_i \Big[\operatorname{clip}\!\big(\frac{N_{\text{blocked},i}}{12}, 0, 2.5\big) + 1.5\,\mathbb{I}(\text{rehit\_within\_swing}_i)\Big]$ | 严惩脚尖顶住立面停滞（`F_face > 20 N` 且 $\dot{x}_{\text{toe}} < 0.05\text{ m/s}$）或同一摆动期二次磕碰 | 回合 reset 时严格清零计数器 | `-2.0` |
| F5 | **去尾软接触足底有效支撑面积** `sole_support_area` | $\sum_i c_{\text{stance},i}^{\text{debiased}} \cdot \Big(\frac{1}{K}\sum_{k=1}^{K} \mathbb{I}\big(|z_{\text{sole},i,k} - H_{\text{GT}}(x_{i,k},y_{i,k})| \le 0.02\text{ m}\big) - 0.8\,\mathbb{I}(\text{bridge}_i)\Big)$ | 鞋底 $K=15$ 点（`5×3` 覆盖 `[-5, +14] × [-3, +3] cm`）实测贴合台面比例，直接治理 E 组跨沟/踏阶 `85.8%` 踩边借力与单脚架两岸（`bridge`） | 使用 Perceptive SONIC `remove_zero_force_sigmoid_tail`（$|F_z|=0 \Rightarrow c_{\text{stance}}\equiv 0$），杜绝腾空刷分 | `+1.8`（对 `<50%` 悬空踩边附加 `-2.0` 触地罚项） |
| F6 | **支撑期足底滑移惩罚** `stance_foot_slip` | $\sum_i c_{\text{stance},i}^{\text{debiased}}\,\min\!\left(\frac{\|v_{xy,\text{foot},i}\|_2^2 + 0.02\,\omega_{z,\text{foot},i}^2}{0.15^2},\; 1.5\right)$ | 抑制踩沿滑脱与原地扭脚偏航 | 软门控 $c_{\text{stance}}^{\text{debiased}}$ 避免摆动脚刚擦地瞬间产生梯度尖峰 | `-1.0` |
| F7 | **触地后姿态与动量平稳恢复** `post_touchdown_recovery` | $\mathbb{I}(0 < t - t_{\text{td}} \le 0.20\text{ s})\,\exp\!\left(-\frac{\|\omega_{xy}\|_2^2}{0.8^2} - \frac{\|g_{xy}\|_2^2}{0.15^2}\right)$ | 针对下楼/跨沟落地后 `200 ms` 窗口内的膝部缓冲与上身稳定，防止触地失稳引发次生超速救姿 | 仅在真实单脚由摆动转支撑的上升沿触发 `200 ms` 窗口 | `+0.6` |

### 6.3 动作质量与残差约束组（`Task` Critic Head）

| 序号 | 奖励项 | 数学公式 | 物理意义与防呆机制 | 建议权重 |
|---:|---|---|---|---:|
| A1 | **温和一阶总动作差分** `action_rate_l2` | $\|a_t^{\text{final}} - a_{t-1}^{\text{final}}\|_2^2 / 29$（reset 首拍置 0） | 抑制 50 Hz 高频抖振，权重保持温和不压制快速抬腿 | `-0.015` |
| A2 | **二阶总动作差分** `action_acc_l2` | $\|a_t^{\text{final}} - 2a_{t-1}^{\text{final}} + a_{t-2}^{\text{final}}\|_2^2 / 29$（reset 前两拍置 0，地形难度衰减 $(1 - 0.5 u_{\text{terr}})$） | 借鉴 EV2 与 Perceptive SONIC：平地强平滑，高阶地形适度放宽以允许快速折返摆腿 | `-0.06` |
| A3 | **受扰豁免的残差幅度正则** `gated_residual_l2` | $(1 - g_{\text{active}})\,\|\Delta a_t\|_2^2 / 29 + 0.10\,g_{\text{active}}\,\|\Delta a_t\|_2^2 / 29$，其中 $g_{\text{active}} = \max(g_{\text{nonflat}},\, g_{\text{disturb}})$ | 复杂地形或受推扰时仅保留微弱 L2 防发散，充分释放残差救姿与高抬腿权限 | `-0.04` |
| A4 | **平地与低速基础策略保持** `flat_identity_and_lowvel_rate` | $(1 - g_{\text{active}})\,\|\Delta a_t\|_2^2 + 2.0\,\mathbb{I}(\|c_t\|<0.12)\,\|\Delta a_t - \Delta a_{t-1}\|_2^2$ | 局部平地且无扰动时严格退化回冻结 `BEV Full`；站立/微速时彻底消灭残差高频颤动 | `-0.08` |
| A5 | **上肢及腰部残差抑制 + 温和物理上限软保护** `upper_waist_and_soft_limits` | $\frac{1}{17}\|\Delta a_t^{\text{upper+waist}}\|_2^2 + \mathcal{L}_{\text{pos\_lim}}(q, q_{\text{target}}) + \mathcal{L}_{\text{vel\_high}}(\dot{q}_{200\text{Hz}}; \text{knee } 13.5, \text{ankle } 15.0\text{ rad/s})$ | 防止残差靠甩臂扭腰投机；仅在 `13.5 / 15.0 rad/s` 以上抑制仿真非物理尖峰（`30+ rad/s`），绝不设 `8.5 rad/s` 低速墙 | 上肢 `-0.15`，位置限位 `-2.0`，高速软保护 `-0.015` |

---

## 七、训练环境与部署一致性逐项核查表（Section 八 全部 8 项闭环）

| 审计项 | 现状源码核查结论 | G 组统一规范与修复措施 |
|---|---|---|
| **1. `orin_v1` 物理子步延迟** | `stepjepa/fpm/substep_delay.py:4` + `mdp/actions.py:59-67` 已实现 200 Hz（`5 ms` 子步）环形队列，`ORIN_V1 = (0.05, 0.55, 0.30, 0.07, 0.03, 0, 0)` + `10%` `±5 ms` 抖动，`reset_queue_errors == 0` 已通过 7 档物理序列测试 | **直接原样复用**，训练全程开启 `--substep-action-delay --action-delay-profile orin_v1` |
| **2. F 组现场控制链模拟** | `stepjepa/fpm/field_drive.py` 已按脱敏 profile `b083e06c...` 实现 29 轴 `lo/hi, kp, kd, rate, effort` 与影子保护 `Protection` | 训练默认采用 **B 链**（`field_position=True, field_effort=True, field_plant_pd=True, field_rate=False, field_envelope=False`），评估同时跑 **B 链 + A 链（`12 rad/s`）+ `10 rad/s` 严格锁零** |
| **3. 目标处理顺序与 `5 ms` vs `2 ms` 等效性** | 顺序：`raw_action` → `Q0 + 0.25 * action` → `DelayedTargetQueue` → `[lo, hi]` 裁剪 →（A 链 `rate * dt`）→ 力矩预算反推位置裁剪 → PD。`FieldDrive` 使用 `increment = self.rate * dt`（`5 ms` 下每子步 `0.06 rad`，与 `2 ms` 下 `2.5` 个周期的 `12 rad/s` 斜率完全等效） | 保持现有精确顺序，严禁在 `ElevPolicyEnv.step` 再叠一层整数帧 `action_delay_steps` 造成双重延迟 |
| **4. 上一帧动作 `previous_action` 语义** | 部署侧 `deploy/g1.py:130, 150` 中 `self.previous` 是**上一拍策略输出的原始请求动作**（未裁剪、未延迟）；训练侧 `DelayedJointPositionAction.requested_action` 与 `env.action_manager.action` 一致 | ① 残差 8 帧历史中的 `a_{k-1}` 统一记录策略输出的**总请求动作 $a_{k-1}^{\text{final}} = a_{k-1}^{\text{base}} + \Delta a_{k-1}$**；② 冻结 `BEV Full` 内部 99D 观测的 `67:96` 槽位回灌 $a_{t-1}^{\text{base}}$（并在单元测试与 ONNX 运行时封装内统一固化，外部接口仍保持单步输入输出不变） |
| **5. 重建器干净状态 vs 部署实测状态失配** | **已查出漏洞**：`elev_policy.py:130, 198, 411` 训练时给 `BEV-SRU/SF3` 喂的是无噪真值 `self.states`，而部署 `deploy/g1.py:155` 给 `SF3` 喂的是 `velocity.pt` 估速 + 实测 IMU/编码器 | **G 组必须修正**：在训练环境中构造与部署同分布的传感器观测流 `s_sensor_t`（含带延迟/偏置的模拟估速 $\tilde{v}_{\text{lin},t}$ + 带噪 IMU/编码器），令 **冻结 `SF3` 的 `state_history` 与冻结 `BEV Full` 均读取 `s_sensor`**，仅特权 Critic 与真值奖励读取干净真值！ |
| **6. 坐标系、关节顺序、缩放与时间配对** | `deploy/g1.py`：`WYS_FROM_SDK` 29 轴 PR 坐标、pelvis 基座、torso 偏航对齐局部地图（`x ∈ [-0.30, 0.80], y ∈ [-0.50, 0.50]`, 分辨率 `5 cm`）、相机曝光时刻位姿配对 `camera_state.geometry` | 完全沿用，新增的解析正运动学 `Analytic FK-FootQ` 直接使用 `deploy/g1.py:79-93` 同一套 `pelvis → torso → map_yaw` 刚体变换矩阵，写死双端对齐单测（误差 `< 1e-6 m`） |
| **7. 估速噪声、延迟、持续近零反馈独立消融** | 现有训练仅对 `lin_vel` 加独立均匀白噪声 `U(-0.15, 0.15)`，完全未覆盖 `velocity.pt` 的一阶滞后、冲击偏置与近零死区锁死 | 在训练环境实现可开关的三因子估速故障模型 $\tilde{v}_t$：① **一阶低通滞后**（$\tau_v \sim U(20, 60)\text{ ms}$）；② **慢变随机游走偏置 + 触地冲击偏置**（$\|b_v\| \le 0.18\text{ m/s}$）；③ **持续近零反馈故障**（以 `10%` 概率在回合段内将 $\tilde{v}_t \leftarrow 0.02\,\epsilon_t$），并在评估中对三因子分别做单变量消融 |
| **8. On-Policy PPO 与数值稳定性保护** | `train_bev_sru_guidewalk.py:258-380` 已有 `log_ratio.clamp(-2, 2)`、`approx_kl > 0.03` 早停、`grad_norm <= 1.0`、`FiniteRslRlVecEnvWrapper` | 完整保留全部数值保护，且对双头 Grouped GAE 各自做有限值与方差下界 `1e-6` 保护 |

---

## 八、第一轮严格对照实验表（仅训练 Teacher 探针，隔离时序记忆贡献）

第一轮严格控制变量，只对比 `G0`、`G1`、`G8` 三组（均不启动 Student 蒸馏）：

| 控制变量项 | **`G0`（冻结基线对照）** | **`G1`（单帧重复残差对照）** | **`G8`（连续 8 帧时序残差主实验）** |
|---|---|---|---|
| **冻结基础策略** | `BEV Full` (`1c4e49c6...`) | `BEV Full` (`1c4e49c6...`) | `BEV Full` (`1c4e49c6...`) |
| **冻结高程重建器** | `SF3` (`35b29ff7...`) | `SF3` (`35b29ff7...`) | `SF3` (`35b29ff7...`) |
| **基础策略输入** | 传感器态 `s_t` + `SF3` 高程/支撑 | 传感器态 `s_t` + `SF3` 高程/支撑 | 传感器态 `s_t` + `SF3` 高程/支撑 |
| **残差网络结构与参数量** | 无（`0` 参数） | `TemporalSpatialResidual`（`~0.21M` 参数） | **与 `G1` 逐层完全相同**（`~0.21M` 参数） |
| **残差本体时序输入 `[B, 8, 96]`** | — | **当前帧复制 8 次** `[p_t, p_t, ..., p_t]`（`0 ms` 跨度） | **50 Hz 连续 8 帧** `[p_{t-7}, ..., p_t]`（**`140 ms` 跨度**） |
| **残差地形输入** | — | 真值高程 `H_gt` + 真值支撑 `S_gt` + 解析 `FK-FootQ` | **与 `G1` 完全相同** |
| **残差输出层初始化** | — | 严格零初始化（第 0 轮输出 `≡ G0`） | 严格零初始化（第 0 轮输出 `≡ G0`） |
| **左右镜像严格等变** | 开启（`sym_probe_mse = 0`） | 开启（`sym_probe_mse = 0`） | 开启（`sym_probe_mse = 0`） |
| **执行控制链与延迟** | B 链 + `orin_v1` 子步延迟 | B 链 + `orin_v1` 子步延迟 | B 链 + `orin_v1` 子步延迟 |
| **奖励函数、Grouped GAE、随机种子** | 仅评估 | 全套新奖励 + 双头 GAE，`seed=411` | **与 `G1` 100% 一致**，`seed=411` |
| **环境规模与训练预算** | 冻结评估 | `1024` 环境，`5` 轮 Smoke + `300` 轮 PPO（每 100 轮保存评估） | `1024` 环境，`5` 轮 Smoke + `300` 轮 PPO（每 100 轮保存评估） |

### 第一轮专项验收指标（在 `100 / 200 / 300` 轮配对测试）
1. **上楼清障与防撞（`up120` / `up150`）**：首阶及全程立面碰撞率、立面水平冲量中位数（目标从 `>14 N·s` 压至 `≤ 5 N·s`）、跨越立面最小鞋底净空、B 链与 A 链（`10 rad/s` 严格保护）完整登顶率。
2. **时序抗扰与估速故障鲁棒性（`G8` vs `G1` 核心区分项）**：
   - 强推扰（`±0.6 m/s` 线速度脉冲）恢复成功率；
   - 估速器三类故障消融（`40 ms` 相位滞后、`+0.15 m/s` 偏置、持续近零反馈）下的存活率与速度跟踪误差；
   - `0 ms` vs `14 ms` 动作回复延迟下的性能保持率；
   - 平地四档启停（`0 → 0.18 / 0.30 / 0.60 → 0 m/s`）起步响应时间、停步残速与偏航漂移。
3. **跨沟与窄跳石落脚质量**：WYS 缩小 `5 cm` 跳石协议通过率、20 cm 跨沟足底有效支撑面积中位数（目标 `≥ 70%`）与沟沿冲量占比。

---

## 九、训练资源与耗时估计、实现计划及风险矩阵

### 9.1 训练算力与耗时估计（严格避开 GPU 5 `GPU-9601a4b8-9c13-cea8-f208-f5898c43c76b`）

基于本机此前 `experiment-bev-full-r2-stair`（1024 环境 + 深度相机 + 在线 BEV 重建 + 200 Hz `RigidContactView` 射线采样）的实测吞吐：
- **显存占用**：单任务 `1024` 环境峰值显存约 **`9.5–11.5 GiB`**（`SF3` 推理比原版 `BEV-SRU` 仅多 `~9 MiB` 激活显存）。单张 RTX 4090（24 GiB）或 RTX PRO 6000 Blackwell 均可轻松承载，`G1` 与 `G8` 可分配在两张独立空闲卡上**并行运行**。
- **单轮耗时与总墙钟时间**：
  - `5` 轮 Smoke + 零初始化等价单测 + 等变单测：**约 `4–6 分钟`**；
  - `300` 轮 PPO 探针（约 `4.3–5.0 秒/轮`）：**单组约 `22–25 分钟`**（双卡并行 `25 分钟` 内全部训完）；
  - `G0` + `G1_{100,200,300}` + `G8_{100,200,300}` 共 7 个检查点的配对 Isaac 专项评估（平地启停、上楼、跨沟、窄跳石、估速故障消融）：**约 `30–40 分钟`**；
  - **第一轮总计端到端耗时**：**约 `1.0–1.2 小时`**即可拿到决定架构走向的完整量化证据。

### 9.2 分步实现计划（评审通过后执行）

1. **Step G-Impl-1（纯 CPU 数学与契约单测，`~20 分钟`）**：
   - 在 `stepjepa/fpm/g_residual/` 下新建独立模块：`fk_foot_query.py`（G1 双腿解析正运动学与 `deploy/g1.py` 坐标变换一致性测试）、`temporal_residual_policy.py`（`G1/G8` 时序残差网络、第 0 轮 `Δa ≡ 0` 测试、$C_2$ 左右镜像误差 `== 0.0` 测试、`a_base` 上拍动作解耦测试）、`grouped_gae.py`（双头 GAE 数值稳定性与归一化单测）。
2. **Step G-Impl-2（环境传感器流对齐与新奖励接入，`~25 分钟`）**：
   - 修复 `ElevPolicyEnv` 中 `SF3` 干净状态泄漏，加入可配置三因子估速故障模拟器；接入 `swept_clearance`、`anticipatory_lift`、去尾软接触 `sole_support_area`、`flat_identity` 与门控残差正则。
3. **Step G-Impl-3（1024 环境 5 轮 Smoke 与梯度审计，`~10 分钟`）**：
   - 核实第 0 轮 `G1 == G8 == G0` 确定性动作误差为 `0.0`，核实 `Task` 与 `Terrain` 两路 GAE 优势方差均衡、各奖励项量级在预设区间且无 `NaN/Inf`。
4. **Step G-Impl-4（双卡并行 300 轮 `G1 / G8` 探针与全套配对评估，`~65 分钟`）**：
   - 输出完整对比报告与冻结权重，按第三节判据裁定：若 `G8` 全面突破则扩训 Teacher 至 `1500–2000` 轮并进入 Student 空间特征蒸馏；若 `Frozen BEV Full` 的 `lin_vel` 穿透在极端估速故障下仍构成硬天花板，则切换到 **方案 C1（盲态 8 帧时序抗扰底座 + 同一套双足空间残差）**。

### 9.3 关键风险与预案矩阵

| 风险点 | 触发机理 | 前置工程预案 |
|---|---|---|
| **残差早期探索破坏冻结底座步态** | 初始 `action_std` 过大导致第 1 轮动作跳变、触发 KL 早停或高频摔倒 | 残差 `init_action_std = 0.06`（比从头训练小 `2.5–4×`），配合 `out_proj` 零初始化与前 15 轮 Critic 单独预热（`actor_warmup_iters = 10`：前 10 轮只更新双头 Critic 拟合 `G0` 价值基线，第 11 轮起更新残差 Actor！） |
| **冻结底座与残差的 `last_action` 内部对抗** | 总动作回灌给 `BEV Full` 引起反向恢复力 | 冻结 `BEV Full` 内部固定回灌 $a_{t-1}^{\text{base}}$，残差时序编码器读取真实 $a_{t-7:t-1}^{\text{final}}$ |
| **摆动净空奖励诱发“原地高抬腿不前进”或“单脚悬空刷分”** | 无前进耦合或腾空未截断的净空分可被刷取 | ① 净空奖励乘局部非平地门控 $g_{\text{nonflat}}$ 且加 `16 cm` 超高封顶；② 支撑度采用 `remove_zero_force_sigmoid_tail` 彻底截断腾空零力尾巴；③ 双头 GAE 中 `Task` 头保持 `0.65` 主导权重 |
| **训练中开启 `SF3` 导致吞吐过慢** | 每拍全批量跑 `SF3` | 开启已验证误差 `< 0.05 cm` 的 `BF16` 推理（`elev_policy.py:213` 已内置 FP32 对齐断言），1024 环境单轮稳定在 `~4.5 秒` |
