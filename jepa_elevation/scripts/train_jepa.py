"""Matched future-target eligible control and JEPA training, with region evaluation."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from jepa_elevation.data import SequenceDataset, load_split_spec
from jepa_elevation.jepa import PredictiveReconstructor
from jepa_elevation.model import Reconstructor
from train_baselines import boundary_mask


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.inference_mode()
def evaluate(model, loader, prior, source='model'):
    device = next(model.parameters()).device if model is not None else prior.device
    prior = prior.to(device)
    if model is not None:
        model.eval()
    sums = {k: [0., 0., 0] for k in ['all', 'current', 'historical', 'unseen', 'boundary', 'fusion_supported']}
    for batch in loader:
        batch = to_device(batch, device)
        target, valid = batch['height'], batch['valid']
        if source == 'model':
            prediction = model(batch['depth'], batch['state'])
        elif source == 'prior':
            prediction = prior[None].expand_as(target)
        elif source == 'fusion_prior':
            prediction = torch.where(batch['fusion_valid'], batch['fusion_height'], prior[None])
        else:
            raise ValueError(source)
        if not torch.isfinite(prediction).all():
            raise RuntimeError('Nonfinite prediction')
        if not torch.equal(batch['current'].int()+batch['historical'].int()+batch['unseen'].int(), valid.int()):
            raise RuntimeError('Coverage regions must partition valid GT')
        masks = {'all': valid, 'current': batch['current'], 'historical': batch['historical'],
                 'unseen': batch['unseen'], 'boundary': boundary_mask(target, valid),
                 'fusion_supported': valid & batch['fusion_valid']}
        for key, mask in masks.items():
            errors = (prediction-target)[mask]
            sums[key][0] += errors.abs().sum().item()
            sums[key][1] += errors.square().sum().item()
            sums[key][2] += errors.numel()
    return {k: {'mae_m': a/n if n else None, 'rmse_m': (s/n)**.5 if n else None, 'cells': n}
            for k, (a, s, n) in sums.items()}


@torch.inference_mode()
def latent_statistics(model, loader):
    model.eval()
    device = next(model.parameters()).device
    targets = torch.cat([model.target_encoder(batch['future_depth'].to(device)).cpu() for batch in loader])
    center = targets-targets.mean(0)
    covariance = center.T@center/max(len(targets)-1, 1)
    eig = torch.linalg.eigvalsh(covariance).clamp(min=0)
    distribution = eig/eig.sum().clamp(min=1e-12)
    entropy = -(distribution*distribution.clamp(min=1e-12).log()).sum()
    return {'raw_teacher_mean_feature_std': float(targets.std(0).mean()),
            'raw_teacher_effective_rank': float(entropy.exp()), 'samples': len(targets)}


def visualize(model, dataset, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    index = max(range(len(dataset)), key=lambda i: int(dataset[i]['historical'].sum()))
    sample = dataset[index]
    device = next(model.parameters()).device
    with torch.inference_mode():
        prediction = model(sample['depth'][None].to(device), sample['state'][None].to(device))[0].cpu().numpy()
    gt = np.where(sample['valid'], sample['height'], np.nan)
    region = np.where(sample['current'], 1, np.where(sample['historical'], 2, 3))
    region = np.where(sample['valid'], region, np.nan)
    fusion = np.where(sample['fusion_valid'], sample['fusion_height'], np.nan)
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for i, (ax, title, value) in enumerate(zip(axes,
        ['Regions: 1 current / 2 history / 3 unseen', 'GT height (m)', 'Oracle pose fusion (m)',
         'JEPA reconstruction (m)', 'Reconstruction - GT (m)'], [region, gt, fusion, prediction, prediction-gt])):
        options = {'vmin': np.nanmin(gt), 'vmax': np.nanmax(gt)} if i in (1, 2, 3) else {}
        if i == 0:
            options.update(vmin=1, vmax=3, cmap='viridis')
        im = ax.imshow(value, origin='lower', **options)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=.65)
    fig.suptitle(f'Max historical coverage example: {dataset.runs[int(sample["run_id"])]["name"]}, '
                 f'env={sample["env"]}, t={sample["time"]}; history scope=0.7s, oracle poses')
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--coverage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--weight', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', default='auto', help='auto selects CUDA when available; accepts cpu or cuda:N')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.weight <= 0:
        parser.error('epochs, batch size and JEPA weight must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; select --device cpu explicitly for CPU training')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    checked = load_split_spec(args.splits)
    data = {s: SequenceDataset(args.splits, s, checked=checked, future_steps=5, coverage_dir=args.coverage)
            for s in ['train', 'val', 'test']}
    mean, std, prior = data['train'].training_statistics()
    initial = PredictiveReconstructor(mean, std, prior)
    state = copy.deepcopy(initial.state_dict())
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(windows={s: len(d) for s, d in data.items()}, ema_momentum=.99,
        future_horizon_s=.1, context_span_s=.7, device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        torch_version=torch.__version__, deterministic=True, tf32=False,
        reconstruction_parameters=sum(p.numel() for p in initial.reconstructor.parameters()),
        trainable_parameters=sum(p.numel() for p in initial.parameters() if p.requires_grad),
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__), *sorted((Path(__file__).resolve().parents[1]/'jepa_elevation').glob('*.py')),
                        Path(__file__).with_name('train_baselines.py')]},
        data_fingerprints=checked[2],
        coverage_manifest_sha256=hashlib.sha256((args.coverage/'manifest.json').read_bytes()).hexdigest(),
        inference='depth and past/current state only; target encoder and predictor not used',
        selection='validation all-region MAE only; fixed weight chosen before test; no hyperparameter sweep')
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    (args.output/'splits.json').write_bytes(args.splits.read_bytes())
    loaders = {s: DataLoader(data[s], batch_size=args.batch_size) for s in ['val', 'test']}
    report = {'prior': evaluate(None, loaders['test'], prior, 'prior'),
              'oracle_pose_fusion_plus_prior': evaluate(None, loaders['test'], prior, 'fusion_prior')}
    test_per_run = {run['name']: DataLoader(Subset(data['test'],
        [i for i, (rid, _, _) in enumerate(data['test'].index) if rid == run_id]), batch_size=args.batch_size)
        for run_id, run in enumerate(data['test'].runs)}
    started = time.monotonic()
    for mode, weight in [('control', 0.), ('jepa', args.weight)]:
        torch.manual_seed(args.seed)
        model = PredictiveReconstructor(mean, std, prior).to(device)
        print(f'{mode} training on {next(model.parameters()).device}', flush=True)
        model.load_state_dict(state)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
        loader = DataLoader(data['train'], batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))
        best = float('inf')
        history = []
        for epoch in range(args.epochs):
            model.train()
            mse_total, latent_total, count = 0., 0., 0
            for batch in loader:
                batch = to_device(batch, device)
                predicted, latent_loss, _ = model.training_outputs(batch['depth'], batch['state'], batch['future_depth'])
                mse = (predicted-batch['height'])[batch['valid']].square().mean()
                loss = mse+weight*latent_loss
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Clip only active parameters: zero-loss predictor gradients in control are zero.
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                model.update_teacher(.99)
                mse_total += float(mse.detach())
                latent_total += float(latent_loss.detach())
                count += 1
            val = evaluate(model, loaders['val'], prior)
            diagnostic = latent_statistics(model, loaders['val'])
            history.append({'epoch': epoch+1, 'train_mse': mse_total/count,
                            'train_predictive_loss': latent_total/count, 'val': val, 'latent': diagnostic})
            if val['all']['mae_m'] < best:
                best = val['all']['mae_m']
                torch.save({'model': model.state_dict(), 'epoch': epoch+1, 'config': config, 'mode': mode}, args.output/f'{mode}.pt')
            print(f'{mode} epoch={epoch+1} mse={mse_total/count:.6f} predictive={latent_total/count:.4f} '
                  f'val_mae={val["all"]["mae_m"]:.5f} std={diagnostic["raw_teacher_mean_feature_std"]:.4f} '
                  f'rank={diagnostic["raw_teacher_effective_rank"]:.2f}', flush=True)
        (args.output/f'{mode}_history.json').write_text(json.dumps(history, indent=2))
        checkpoint = torch.load(args.output/f'{mode}.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        report[mode] = {'selected_epoch': checkpoint['epoch'], 'test': evaluate(model, loaders['test'], prior),
                        'test_per_run': {name: evaluate(model, loader, prior) for name, loader in test_per_run.items()},
                        'val_latent': latent_statistics(model, loaders['val'])}
        if mode == 'jepa':
            visualize(model, data['test'], args.output/'jepa_example.png')
    report['elapsed_s'] = time.monotonic()-started
    if device.type == 'cuda':
        report['peak_gpu_memory_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    report['note'] = 'Same future-eligible endpoints for both models. Geometry uses privileged poses. Coverage is approximate, window-limited.'
    (args.output/'results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
