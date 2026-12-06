"""Report DPL-style task baseline against fixed existing JEPA checkpoints."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from jepa_elevation.data import SequenceDataset
from jepa_elevation.dpl_baseline import DPLStyleReconstructor
from jepa_elevation.official_vjepa import OfficialDepthJEPA


def report(directory, reference, device):
    config = json.loads((directory/'config.json').read_text())
    result = json.loads((directory/'results.json').read_text())
    ref_config = json.loads((reference/'config.json').read_text())
    ref_result = json.loads((reference/'results.json').read_text())
    if result['smoke_only'] or not result['test_evaluated']:
        raise ValueError('Only completed full-training results may be reported')
    for key in ['fingerprints', 'windows', 'seed', 'batch_size', 'epochs']:
        if config[key] != ref_config[key]:
            raise ValueError(f'Comparison protocol mismatch: {key}')
    metrics = result['test']
    groups = ['all', 'current', 'historical', 'unseen', 'boundary']
    reference_models = ref_result['models']
    lines = ['# 同数据 DPL 式基线结果', '',
        '这是按论文结构建立的本地基线，不是官方 DPL 代码或发表精度复现。', '',
        f"完成 {config['epochs']} epochs、{result['updates']} 次更新，seed={config['seed']}，"
        f"batch size={config['batch_size']}，参数量 {config['trainable_parameters']:,}，设备 {config['device']}。",
        f"按细图验证集全图 MAE 选择第 {result['selected_epoch']} 轮，最佳验证 MAE {result['best_validation_mae_m']*100:.3f} cm。",
        '数据指纹、划分、epoch数、batch size和seed与既有JEPA对照核验一致；参数量和损失不同，结果是任务基线比较，不隔离单一模块贡献。', '',
        '测试高程 MAE（cm）：', '',
        '| 方法 | 全图 | 当前观测 | 历史观测、当前未观测 | 窗口内未观测 | 边界 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, m in [('官方模块时序监督控制组', reference_models['control']['test']),
                     ('官方模块 JEPA 适配组', reference_models['official_jepa']['test']),
                     ('DPL式本地基线：细图', metrics),
                     ('同一联合训练模型：粗图诊断', result['test_rough_jointly_trained'])]:
        lines.append('| '+label+' | '+' | '.join(f"{m[k]['mae_m']*100:.3f}" if m[k]['mae_m'] is not None else '无有效单元' for k in groups)+' |')
    lines += ['', '粗图来自细图验证最优的同一 checkpoint，并非独立训练的无 U-Net 模型，不能将粗/细差异当作严格的 U-Net 增量。', '',
              '| 留出地形 | 细图 MAE (cm) | 边界 MAE (cm) |', '|---|---:|---:|']
    for name, m in result['test_per_run'].items():
        edge = m['boundary']['mae_m']
        lines.append(f"| {name} | {m['all']['mae_m']*100:.3f} | "+(f'{edge*100:.3f}' if edge is not None else '无符合阈值的单元')+' |')
    lines += ['', '局限：本地尺寸、FiLM条件、有限窗口、低分辨率干净深度及小数据与论文不同；只有一个训练seed，每类一个留出场景种子。不能将该基线的结果等同于原论文DPL的上限，也不能据此宣称JEPA优于原论文。', '',
              '实现与论文的逐项对应见 [基线协议](../../docs/dpl_baseline.md)。全部原始指标保存在 results.json。']
    (directory/'REPORT.md').write_text('\n'.join(lines)+'\n')
    history = json.loads((directory/'history.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = [h['epoch'] for h in history]
    for group in ['all', 'historical', 'boundary']:
        axes[0].plot(epochs, [h['validation'][group]['mae_m']*100 for h in history], label=group)
    axes[0].set(xlabel='Epoch', ylabel='Validation MAE (cm)', title='DPL-style baseline')
    axes[0].legend();axes[0].grid(alpha=.25)
    for label, m in [('ViT supervised', reference_models['control']['test']),
                     ('ViT + JEPA', reference_models['official_jepa']['test']), ('DPL-style local', metrics)]:
        axes[1].plot(range(3), [m[k]['mae_m']*100 for k in ['all', 'historical', 'boundary']], 'o-', label=label)
    axes[1].set_xticks(range(3), ['All', 'Historical', 'Boundary'])
    axes[1].set(ylabel='Held-out test MAE (cm)', title='Same data; different task architectures')
    axes[1].legend();axes[1].grid(alpha=.25);fig.tight_layout()
    fig.savefig(directory/'comparison_curves.png', dpi=150);fig.savefig(directory/'comparison_curves.pdf');plt.close(fig)

    # Select one challenging frame by GT variation, not by model error.
    torch.set_num_threads(4)
    data = SequenceDataset(config['splits'], 'test', coverage_dir=config['coverage'])
    index = max(range(len(data.index)), key=lambda i: float(data.runs[data.index[i][0]]['height'][data.index[i][1], data.index[i][2]].std()))
    sample = data[index]
    checkpoint = torch.load(directory/'best.pt', map_location='cpu', weights_only=False)
    s = checkpoint['model']
    model = DPLStyleReconstructor(s['state_mean'], s['state_std'], s['prior']).to(device)
    model.load_state_dict(s);model.eval()
    previous = torch.load(reference/'official_jepa.pt', map_location='cpu', weights_only=False)
    s2 = previous['model']
    jepa = OfficialDepthJEPA(s2['state_mean'], s2['state_std'], s2['prior'], width=ref_config['width']).to(device)
    jepa.load_state_dict(s2);jepa.eval()
    with torch.inference_mode():
        depth, state = sample['depth'][None].to(device), sample['state'][None].to(device)
        rough, refined = model.training_outputs(depth, state)
        previous_pred = jepa(depth, state)[0].cpu().numpy()
    target = np.where(sample['valid'].numpy(), sample['height'].numpy(), np.nan)
    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    values = [target, previous_pred, rough[0].cpu().numpy(), refined[0].cpu().numpy(), refined[0].cpu().numpy()-target]
    titles = ['GT (m)', 'ViT + JEPA (m)', 'DPL-style rough (m)', 'DPL-style refined (m)', 'Refined - GT (m)']
    for i, (ax, title, value) in enumerate(zip(axes, titles, values)):
        options = dict(vmin=np.nanmin(target), vmax=np.nanmax(target)) if i < 4 else {}
        image = ax.imshow(value, origin='lower', **options)
        ax.set_title(title, fontsize=10);fig.colorbar(image, ax=ax, shrink=.7)
    rid, t, env = data.index[index]
    fig.suptitle(f'{data.runs[rid]["name"]}, env={env}, t={t}; example selected by GT variation')
    fig.tight_layout();fig.savefig(directory/'terrain_comparison.png', dpi=150);plt.close(fig)
    print(directory/'REPORT.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--reference', type=Path, default=Path('experiments/official_depth_full_v1'))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    report(args.directory, args.reference, args.device)
