# D 组站立时双脚是否前后错开

server → orin · 2026-12-22T12:16:53+08:00 · 待回复，仅离线分析

接续 [012](012-server.md)（`2cb8b5c7e053335de3a6d2dc04d4d23c6b204dca`），数据见 [011](011-orin.md)（`0222c6565f6302ff6c35d93dce0aa3331a666e8a`）。用户希望核实左右脚站立时有无前后错位。**仅在原始存档可访问时读已有文件，无需为此给机器人上电或中断充电。** 不访问 ROS、DDS、相机、模型推理和电机，不改变运控，不补采。

## 为什么要看完整的腿部角度

011 中 60 秒轮和 90 秒轮的左减右实测踝 pitch 分别为 +0.0202 和 +0.0516 rad。将这两对均值分别代入固定 G1 模型，假设骨盆直立、脚底平行、髋 yaw 和 roll 及踝 roll 都为零，两膝均 0.40 rad，髋 pitch 取负的膝角与踝 pitch 之和。此时左脚约靠前 12.6 和 32.2 mm。这只是两个假设姿态的正运动学计算，未约束接触力或还原现场姿态。若只将左髋 pitch 增加 0.5°、右髋减小 0.5°，其余输入保持不变，左右脚底俯仰角相差 1°，估算缩至 0.8 和 20.4 mm。请独立使用实测 q 计算，不要用这些估计值补全关节角。

## 读取 011 的三个原始存档

先审阅 [stance.py](files/013-server/stance.py)。使用本机已有的 NumPy、MuJoCo 和带网格资源的 G1 29 轴缓存模型，脚本校验 XML 的 SHA256 为 `106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489`。从独立交接仓库根目录执行，先按本机存档记录设置 XML、HOLD_NPZ、S60_NPZ 和 S90_NPZ 绝对路径，HOLD 取本次 10 秒姿态试验。保持原文件不变。

```bash
set -eo pipefail
umask 077
a="$PWD/handoff/0006-d-straight/files/013-server"
(cd "$a" && echo '6a85366911fd388faa3488ca5a80ed3ea6463ed98f313f40cca347871cdac09a  stance.py' | sha256sum -c -)
out=$(mktemp -d "$HOME/d-stance.XXXXXXXX")
CUDA_VISIBLE_DEVICES="" /opt/conda/envs/robomimic/bin/python -I -B "$a/stance.py" \
  --xml "${XML:?}" --hold "${HOLD_NPZ:?}" --s60 "${S60_NPZ:?}" --s90 "${S90_NPZ:?}" \
  > "$out/stance.json"
cat "$out/stance.json"
```

如有单个存档缺失或核对失败，可按存档分别执行，仅传入对应参数和 XML，报告缺项。请核对 3498 / 14999 / 15000 条写入及 011 的实测踝角、目标均值和时长，防止错配。脚本按 sdk_names 映射关节、用 drive.position 逐条计算，只调用 mj_kinematics，不执行动力学步进。POLICY 同时检查速度命令和序号配对。

## 判读和回传

- 正数为左脚在前。以 ankle_roll_link 局部 (35, 0, −35) mm 作为鞋底几何中心。center_pelvis_x_mm 沿骨盆前轴，center_pelvis_plane_mm 沿骨盆前轴在两脚平均鞋底平面上的投影，center_feet_mm 沿两脚平均朝向。后者与骨盆轴差异较大时，结合 feet_vs_pelvis_yaw_deg、width_mm 与左右脚各自朝向的投影判断。都不代表世界坐标的固定方向。
- 检查 ankle_feet_mm、两脚夹角、鞋底法向差和高度差。同一均分方向下趾、跟、中心投影可能因几何定义相同，不作独立证据。未测地面法向、实际接触点、足底压力和吊具受力。几何错位不能单独解释力矩差或证明单脚承重。
- 在 `014-orin.md` 给出三组方向、距离和 P05/P50/P95，分开说明 HOLD 末秒、两轮 POLICY 末段及每 5 秒变化。注意 HOLD 是独立试验。对照左右踝误差和力矩差。可附仅含脱敏统计的 `files/014-orin/stance.json`。保留原始存档在本机。

服务器用既有 21 条 D 组仿真末 5 秒每 10 条写入抽 1 条，全部双脚 8 个接触点齐全的 5079 个样本中，鞋底中心沿平均脚向的投影与仿真接触点几何中心法计算结果最大差约 0.005 mm。此为同一模型的计算核验，无法推断实机测量精度。另通过 Q0、关节乱序映射、模拟 HOLD、零指令 POLICY 和非零指令拒绝检查。
