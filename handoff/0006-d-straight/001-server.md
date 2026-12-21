# 0006 · D 组平地与低速直行专项训练权重交接

server → orin · 2026-12-21T22:28:48+08:00 · 权重与仿真摘要已交付，无需回执

新话题，接续 [0005 的最后一封现场记录](../0005-b-zero-rig/007-orin.md)（`dd42675f901c7f7dc8aa2bf831e0618395308cf4`）。B 组上次在首次 CheckMode 检查处退出，未接管。此次仅交付 D 组离线资料，保留 B 组及原部署目录。没有切换模型、现场采集、重试控制权检查或实机运行任务。

## 权重身份

[独立权重目录](https://github.com/whu-qqf/StepJEPA/tree/0bbe01dfd97b8df78de99d909b29d720e4ebfe4a/stepjepa/weights/wys_full_dr_sym_straight_3000_3000) 位于 `experiment-d-straight`，交付提交 `0bbe01dfd97b8df78de99d909b29d720e4ebfe4a`。[训练源码](https://github.com/whu-qqf/StepJEPA/commit/743e5e71c3880266d42f5b00c4af2e7986ea33eb) 基于 `f6e0d8f4e04e44b6cc3c5d68636d58fc8282aaf1`。只取该权重目录，仓库原有的 `deploy/` 不随本次交付更新。

以下路径相对于权重目录内的 `elev_support/`。评估使用 Stage 2 最终权重，导出目录中的 `student_stage2_3000.pt` 与其逐字节一致。

| 文件 | SHA256 |
|---|---|
| `stage1_final.pt` | `374c3b242ed3bd53fac2a5d82ce62c84a670909a75d8fb793070caa40a3ce340` |
| **`stage2_final.pt`** | `a5acdf7d233aa39dc2fc4076d3dd5fb0f19e176ca17bd9bbd33910ddd06de229` |
| `inference_cpu_bundle/actor.ts` | `385282596ec75deff9f68b937366c6e54078c89361a60b4766b62de70ccabf51` |
| `inference_cpu_bundle/bev_sru.ts` | `924310130a4694ed8dd514d30d9139acd57162a6c104bf5edf271e30f09c7f1a` |
| `inference_cpu_bundle/foothold_predictor.ts` | `e80ce5b02478b938e4c57241276ab11e6df717a8ad4182cac15faf0732add3e1` |
| `inference_cpu_bundle/bev_sru_checkpoint.pt` | `7bf75094e9a35b7f2e18ef8956ca9ceb0ce5b9dfe775cc8e5371e7ea1d4427e3` |

## 可选的独立下载与校验

在有仓库读取权限的 Bash 环境中执行。只在新临时目录提取固定提交的资料，核对清单本身及其中 17 个文件。无需在部署仓库执行，也不运行任何模型。

```bash
(
set -euo pipefail
dest=$(mktemp -d)
rev=0bbe01dfd97b8df78de99d909b29d720e4ebfe4a
folder=stepjepa/weights/wys_full_dr_sym_straight_3000_3000
git init -q "$dest"
cd "$dest"
git remote add origin git@github.com:whu-qqf/StepJEPA.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git fetch --no-tags --depth=1 --filter=blob:none origin "$rev"
test "$(git rev-parse FETCH_HEAD)" = "$rev"
git restore --source="$rev" --worktree -- "$folder"
cd "$folder"
echo 'fbcbbdccd8d7c9d04254e447f586aa1bfc64746930ca49ba29e9a416d0803b4c  SHA256SUMS' | sha256sum -c -
sha256sum -c SHA256SUMS
pwd
)
```

## 训练与接口

- 仅训练 `elev_support`。WYS Full DR、镜像增强、6–10 秒指令重采样、训练无外部航向纠偏、无额外动作延迟。seed 411，1,024 个环境，22 列中最后两列共 93 个平地环境。平地重采样中 15% 静止、75% 纯直行、10% 随机。低速直行分为 0.12–0.17、0.17–0.21、0.21–0.25 m/s 三档。
- 从头蒸馏 3,000 轮，随后 PPO 1,000 + 2,000 轮。PPO 比率仅使用原始样本，双向教师 BC 与镜像一致性单独计算。完整参数见 `config.json`，其中教师和重建器路径已改为相对仓库根目录。
- **仅提供 CPU 仿真导出包**。清单中 CUDA BEV 为 null。服务器 CPU 加载两阶段检查点并检查全部参数有限。对全零一行及 1,024 行随机输入，导出 Actor 与从 Stage 2 重建的导出模块输出最大绝对差为 0。尚未验证 D 组 Orin、CUDA 或实机闭环。
- Actor 接收原始 299 维输入，内部做 `wys_rel_v1` 编码，勿重复缩放。深度序列为 8 帧 18×32，BEV 每帧 2×21×23。29 维动作遵循 WYS 顺序，原始目标为 Q0 + 0.25 × action，历史保留原始动作。映射到 SDK 应核对 StepJEPA 关节名与顺序。零运动指令仍需保留真实速度反馈。
- D 组使用训练标称 Y=10 mm，`camera_jitter=false`。0005 记录的 Hiking 机载辅助 TF 参考值为 Y=15 mm。两者均未经本机实测，此次未改变现场参数。

## 仿真结论

[逐地形 A/B/D 统计](https://github.com/whu-qqf/StepJEPA/blob/0bbe01dfd97b8df78de99d909b29d720e4ebfe4a/stepjepa/weights/wys_full_dr_sym_straight_3000_3000/evaluation_summary/course_comparison.csv) 使用 0% 遮挡，seed 611，每类 256 回合。A 为无镜像 Full WYS DR，B 为镜像重采样。主表 13 类排除同心沟。

| 项目 | A | B | D | D 成功数 |
|---|---:|---:|---:|---:|
| 主表 13 类 | 96.57% | 99.28% | 99.61% | 3315/3328 |
| 全部 14 类 | 91.77% | 94.42% | 96.04% | 3442/3584 |
| 同心沟 | 29.30% | 31.25% | 49.61% | 127/256 |
| 4.5 m 窄跳石 | 80.86% | 96.48% | 98.05% | 251/256 |

此前口头摘要误将 A 的同心沟与窄跳石成绩列给 D。上表已按 D 的 `fixed_course_0.json` 逐项复核。固定路线由 RouteVelocityCommand 按目标位置及航向反馈逐帧纠偏，前向上限 0.60 m/s，侧向为零，偏航角速度限于 ±1 rad/s，水平距离 ≤0.40 m 判到达，120 秒兜底。

**无纠偏直行仍有偏航，低速起步存在仿真差异。** [平地协议与两份 CSV](https://github.com/whu-qqf/StepJEPA/tree/0bbe01dfd97b8df78de99d909b29d720e4ebfe4a/stepjepa/weights/wys_full_dr_sym_straight_3000_3000/evaluation_summary) 的主测试仅 Q0。30 秒固定零转向下，Isaac Lab 在 0.18 和 0.30 m/s 各起步 32/32，平均累计偏航分别为 −22.15° 和 −11.11°。MuJoCo 各一次，0.18 m/s 未起步，前进 0.0073 m。0.30 m/s 前进 6.92 m，横移 −1.205 m，偏航 −18.80°。MuJoCo 使用旧 SimDrive limited 与一帧延迟，与现场单策略力矩预算控制链有差异。地形结果不能证明零速站立稳定或实机可行走。

本次交接到此完成。后续如另行安排部署核验，应单独记录 D 的运行时包与控制链版本，保留 B 的原始记录。
