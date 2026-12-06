"""Summarize the fixed JEPA comparison and region metrics without retraining."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(directory):
    result = json.loads((directory/'results.json').read_text())
    config = json.loads((directory/'config.json').read_text())
    groups = ['all', 'current', 'historical', 'unseen', 'boundary']
    rows = [('训练集平均地图', result['prior']),
            ('理想位姿几何融合 + 平均图填充', result['oracle_pose_fusion_plus_prior']),
            ('时序监督控制组', result['control']['test']), ('时序监督 + JEPA', result['jepa']['test'])]
    lines = ['# 首轮 JEPA 训练分支对照', '',
        f"训练/验证/测试窗口：{config['windows']['train']}/{config['windows']['val']}/{config['windows']['test']}。",
        f"固定 seed={config['seed']}，{config['epochs']} epochs，JEPA 权重 {config['weight']}，EMA={config['ema_momentum']}。",
        f"设备：`{config.get('device', 'cpu')}`，{config.get('device_name', 'CPU')}；总运行时间 {result['elapsed_s']:.1f} s。",
        '控制组与 JEPA 组结构、初始化、数据终点和更新次数相同；各自按验证集全图 MAE 选择检查点。', '',
        '测试高程 MAE，cm：', '', '| 方法 | 全图 | 当前观测 | 历史观测、当前未观测 | 窗口内未观测 | 边界 |',
        '|---|---:|---:|---:|---:|---:|']
    for name, metrics in rows:
        values = [metrics[g]['mae_m'] for g in groups]
        lines.append('| '+name+' | '+' | '.join(f'{v*100:.3f}' if v is not None else '无有效单元' for v in values)+' |')
    control, jepa = result['control']['test'], result['jepa']['test']
    lines += ['', 'JEPA 相对控制组的 MAE 差（负数表示改善），cm：', '']
    for group in groups:
        if control[group]['mae_m'] is not None:
            lines.append(f"- `{group}`：{100*(jepa[group]['mae_m']-control[group]['mae_m']):+.3f}")
    total = control['all']['cells']
    lines += ['', '区域评估规模：', '']
    for group in ['current', 'historical', 'unseen']:
        cells = control[group]['cells']
        lines.append(f'- `{group}`：{cells} 个格点评估，{100*cells/total:.2f}%。')
    lines += ['', '| 测试场景 | 控制组全图 MAE (cm) | JEPA 全图 MAE (cm) | 控制组历史区 (cm) | JEPA 历史区 (cm) |',
              '|---|---:|---:|---:|---:|']
    for name, control_run in result['control']['test_per_run'].items():
        jepa_run = result['jepa']['test_per_run'][name]
        vals = [control_run['all']['mae_m'], jepa_run['all']['mae_m'],
                control_run['historical']['mae_m'], jepa_run['historical']['mae_m']]
        lines.append('| '+name+' | '+' | '.join(f'{v*100:.3f}' if v is not None else '无有效单元' for v in vals)+' |')
    lines += ['', '选中检查点的表示诊断（验证集原始 EMA 目标特征）：', '',
              '| 模型 | epoch | 平均特征标准差 | 协方差谱有效秩 / 128 |', '|---|---:|---:|---:|']
    for key in ['control', 'jepa']:
        d = result[key]
        lines.append(f"| {key} | {d['selected_epoch']} | {d['val_latent']['raw_teacher_mean_feature_std']:.5f} | "
                     f"{d['val_latent']['raw_teacher_effective_rank']:.3f} |")
    diagnostic_path = directory/'latent_diagnostics.json'
    if diagnostic_path.exists():
        diagnostic = json.loads(diagnostic_path.read_text())['jepa']['validation_mse']
        lines += ['', '选中 JEPA 教师空间内的验证集归一化潜预测 MSE：', '',
                  f"- 预测器：{diagnostic['predictor']:.6f}",
                  f"- 保持当前帧特征：{diagnostic['current_frame_persistence']:.6f}",
                  f"- 训练集平均特征：{diagnostic['train_mean_constant']:.6f}",
                  '', '以上参照在同一选中教师空间内比较，平均特征只用训练集拟合；不同教师空间的数值不能直接比较。']
    lines += ['', '解释边界：', '',
        '- 这是训练期潜预测辅助监督；部署前向不使用目标分支、未来帧或预测器，尚无在线推演实验。',
        '- 覆盖标签只针对同一 0.7 秒窗口，采用特权位姿及 5 cm 表面一致性容差，属于近似观测覆盖。当前未观测不一定是物理遮挡。',
        '- 几何参照使用学习模型没有直接输入的真值位姿。预测融合不以真值高度筛点；只有评估标签使用高度一致性判断。',
        '- 非零特征方差不代表不会退化；低有效秩需要结合数据规模和任务误差分析，不能只凭潜损失下降声称表示有效。',
        '- 只有两种地形族、一次训练 seed。没有显著性检验，也没有按测试结果搜索 JEPA 权重。',
        '- 未来标签使本轮有效终点与 baseline_v1 略有不同，应优先比较本报告内重新训练的控制组。', '']
    (directory/'REPORT.md').write_text('\n'.join(lines))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for key in ['control', 'jepa']:
        history = json.loads((directory/f'{key}_history.json').read_text())
        epochs = [r['epoch'] for r in history]
        axes[0, 0].plot(epochs, [r['val']['all']['mae_m']*100 for r in history], label=key)
        axes[0, 1].plot(epochs, [r['val']['historical']['mae_m']*100 for r in history], label=key)
        axes[1, 0].plot(epochs, [r['train_predictive_loss'] for r in history], label=key)
        axes[1, 1].plot(epochs, [r['latent']['raw_teacher_effective_rank'] for r in history], label=key)
    for ax, title in zip(axes.flat, ['Validation all-region MAE (cm)', 'Validation historical-region MAE (cm)',
                                   'Training normalized prediction MSE', 'Validation teacher effective rank / 128']):
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory/'jepa_curves.png', dpi=150)
    fig.savefig(directory/'jepa_curves.pdf')
    plt.close(fig)
    print(directory/'REPORT.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
