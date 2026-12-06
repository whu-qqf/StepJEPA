"""Generate a reviewable report and validation curves from completed training."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(directory):
    results = json.loads((directory/'results.json').read_text())
    config = json.loads((directory/'config.json').read_text())
    names = ['constant_train_map', 'single', 'temporal']
    labels = ['训练集平均地图', '单帧监督重建', '八帧时序监督重建']
    metrics = [results[n].get('test', results[n]) for n in names]
    lines = ['# 首轮重建基线结果', '',
        f"训练、验证、测试窗口数分别为 {config['windows']['train']}、{config['windows']['val']}、{config['windows']['test']}。",
        f"模型参数量 {config['parameters']:,}，训练 seed={config['seed']}，{config['epochs']} epochs，运行设备 `{config['device']}`。",
        '单帧与时序模型采用相同初始化、相同窗口终点及更新次数；验证集全图 MAE 选择检查点。', '',
        '测试 MAE，单位 cm，越低越好：', '',
        '| 方法 | 全图 | 当前投影占据 | 当前未占据 | 边界 |',
        '|---|---:|---:|---:|---:|']
    for label, m in zip(labels, metrics):
        values = [m[k]['mae_m'] for k in ['all', 'current_occupied', 'current_unoccupied', 'boundary']]
        lines.append('| '+label+' | '+' | '.join(f'{v*100:.3f}' if v is not None else '无有效单元' for v in values)+' |')
    lines += ['', '| 测试场景 | 平均地图 MAE (cm) | 单帧 MAE (cm) | 时序 MAE (cm) |', '|---|---:|---:|---:|']
    for name in results['single']['test_per_run']:
        values = [results['constant_train_map_per_run'][name]['all']['mae_m'],
                  results['single']['test_per_run'][name]['all']['mae_m'],
                  results['temporal']['test_per_run'][name]['all']['mae_m']]
        lines.append('| '+name+' | '+' | '.join(f'{v*100:.3f}' for v in values)+' |')
    repeat = results['temporal']['test_repeated_current']['all']['mae_m']
    lines += ['', f"时序模型把全部历史替换为重复当前观测时，全图 MAE 为 {repeat*100:.3f} cm。",
              f"验证集选择的 epoch：single={results['single']['best_epoch']}，temporal={results['temporal']['best_epoch']}。", '',
              f"实验边界：{results['interpretation']}。当前未占据格并不等于历史可见后遮挡格。",
              '仅一次训练 seed、小规模干净仿真深度，结果不能支持显著性或跨地形类别泛化结论。没有训练 JEPA。', '',
              '检查点、原始指标和训练曲线分别保存在本目录 `.pt`、`results.json`、`*_history.json`。']
    (directory/'REPORT.md').write_text('\n'.join(lines)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in ['single', 'temporal']:
        history = json.loads((directory/f'{name}_history.json').read_text())
        axes[0].plot([r['epoch'] for r in history], [r['train_mse_m2'] for r in history], label=name)
        axes[1].plot([r['epoch'] for r in history], [r['val']['all']['mae_m']*100 for r in history], label=name)
    axes[0].set_ylabel('Training MSE (m²)')
    axes[1].set_ylabel('Validation MAE (cm)')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(directory/'learning_curves.png', dpi=160)
    fig.savefig(directory/'learning_curves.pdf')
    plt.close(fig)
    print(directory/'REPORT.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    summarize(parser.parse_args().directory)
