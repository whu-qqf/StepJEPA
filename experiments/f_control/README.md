# F 组离线控制链实验

[结论与下一步建议](results/report.md) · [源码审计](results/audit.md) · [完整对照表](results/tables.md)

本分支基于 e12d974。冻结评估固定使用仓库中的 E0 stage2_final.pt，独立于任何 Smoke 产生的临时权重。适用于训练机已安装的 Isaac Lab、Isaac Sim 5.1 和 watch_your_step 虚拟环境。实验根目录为工作树的父目录，原始张量、日志和经授权的输入都在 Git 之外。请使用新的实验根目录复跑，避免覆盖前次产物。脚本拒绝复用已有原始回放或 Smoke 输出目录。

## 重放

从独立工作树根目录运行。先检查卡的可用性。env.sh 仅允许指定的两张 GPU 的单卡 UUID。prepare.py 固定从已核验的 handoff Git 对象提取输入，不连接机器人。

```bash
set -euo pipefail
S=$PWD
D=$(dirname "$S")
F=$S/experiments/f_control
P=/workspace/watch_your_step/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$S/stepjepa:$S/stepjepa/scripts:$S"
mkdir -p "$D/logs" "$D/evaluation"
git fetch origin g1-handoff
"$P" "$F/prepare.py"
"$P" -m pytest -q -p no:cacheprovider "$F/test_field.py" stepjepa/tests/{test_ev_r2,test_substep_delay,test_student_symmetry,test_final_equivariant,test_f2,test_f3}.py
g1=GPU-cd52fc40-d183-57e0-34ae-ae2589be3469
g3=GPU-4a07b79d-f75c-968f-702d-3d33678668bb
CUDA_VISIBLE_DEVICES=$g1 bash "$F/run.sh" flat 4 >"$D/logs/flat.log" 2>&1
CUDA_VISIBLE_DEVICES=$g3 bash "$F/run.sh" stairs 8 >"$D/logs/stairs.log" 2>&1
CUDA_VISIBLE_DEVICES=$g3 bash "$F/run.sh" sparse 8 >"$D/logs/sparse.log" 2>&1
"$P" "$F/compare.py"
"$P" "$F/summarize.py"
"$P" "$F/tables.py"
```

仅复查已发布材料时，在 results 内运行 sha256sum -c SHA256SUMS。verify.py 在原实验目录核验本次原始回放、固定结论与交付物，包含本次数据的精确计数。GPU 接触求解的重复试验可能有差异。原始 trace、dq 和 rate 三个 NPY 文件按回合、子步、通道存储。行索引与通道名参考各批次的 meta.json，逐行先按 valid 掩码筛选。

## 短 Smoke

只有本节会执行短时间的优化器更新。均为 1024 环境的独立 5 轮检查。基线用 git archive 恢复 e12d974 的源码，并在其临时目录仅复制两个外层启动脚本，保持同一解释器与启动参数。

```bash
mkdir "$D/baseline"
git archive e12d974 | tar -x -C "$D/baseline"
base="$D/baseline/experiments/f_control"
mkdir -p "$base"
cp "$F/env.sh" "$base/"
sed 's|out="$D/smoke/$1"|out="$D/smoke/base"|' "$F/smoke.sh" > "$base/smoke.sh"
CUDA_VISIBLE_DEVICES=$g3 bash "$base/smoke.sh" off >"$D/logs/smoke_base.log" 2>&1
for mode in off on; do
    CUDA_VISIBLE_DEVICES=$g3 bash "$F/smoke.sh" "$mode" >"$D/logs/smoke_$mode.log" 2>&1
done
"$P" "$F/check_smoke.py"
```

训练入口的 --deployment-actuator-emulation 默认关闭。启用后要求 elev_support 和 --field-profile，默认对应 D 组目标处理。--no-field-position、--no-field-rate、--no-field-effort 可逐级消融。--field-envelope 是旧版包络假设，现场单策略路径关闭。现场增益切换与锁零状态机只在冻结评估中启用。所有新增逻辑都在离线训练和评估代码内。
