"""Train supervised single-frame and causal history baselines; no JEPA yet."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from jepa_elevation.data import SequenceDataset, load_split_spec
from jepa_elevation.model import Reconstructor


def boundary_mask(target, valid, threshold=.05):
    edge = torch.zeros_like(valid)
    dx = (target[:, :, 1:]-target[:, :, :-1]).abs() > threshold
    dx &= valid[:, :, 1:] & valid[:, :, :-1]
    dy = (target[:, 1:]-target[:, :-1]).abs() > threshold
    dy &= valid[:, 1:] & valid[:, :-1]
    edge[:, :, 1:] |= dx
    edge[:, :, :-1] |= dx
    edge[:, 1:] |= dy
    edge[:, :-1] |= dy
    return edge


@torch.inference_mode()
def evaluate(model, loader, device, mode, prior=None):
    if model is not None:
        model.eval()
    sums = {key: [0., 0., 0] for key in ['all', 'current_occupied', 'current_unoccupied', 'boundary', 'interior']}
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        target, valid = batch['height'], batch['valid']
        pred = prior[None].expand_as(target) if prior is not None else model(batch['depth'], batch['state'], mode)
        if not torch.isfinite(pred).all():
            raise RuntimeError('Nonfinite prediction')
        edge = boundary_mask(target, valid)
        masks = {'all': valid, 'current_occupied': valid & batch['occupied'],
                 'current_unoccupied': valid & ~batch['occupied'], 'boundary': valid & edge, 'interior': valid & ~edge}
        error = pred-target
        for key, mask in masks.items():
            values = error[mask]
            sums[key][0] += values.abs().sum().item()
            sums[key][1] += values.square().sum().item()
            sums[key][2] += values.numel()
    return {key: {'mae_m': a/n if n else None, 'rmse_m': (s/n)**.5 if n else None, 'cells': n}
            for key, (a, s, n) in sums.items()}


def example(model, dataset, device, mode, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Select an example by GT terrain variation, never by model error.
    index = max(range(len(dataset)), key=lambda i: float(dataset[i]['height'].std()))
    sample = dataset[index]
    with torch.inference_mode():
        pred = model(sample['depth'][None].to(device), sample['state'][None].to(device), mode)[0].cpu().numpy()
    gt = sample['height'].numpy()
    gt = np.where(sample['valid'].numpy(), gt, np.nan)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for i, (ax, title, values) in enumerate(zip(axes,
            ['Current depth (normalized)', 'GT height (m)', f'{mode} prediction (m)', 'Prediction - GT (m)'],
            [sample['depth'][-1, 0].numpy(), gt, pred, pred-gt])):
        limits = {'vmin': np.nanmin(gt), 'vmax': np.nanmax(gt)} if i in (1, 2) else {}
        im = ax.imshow(values, origin='upper' if i == 0 else 'lower', **limits)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=.65)
    fig.suptitle(f'{dataset.runs[int(sample["run_id"])]["name"]}, env index={sample["env"]}, step={sample["time"]}')
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--length', type=int, default=8)
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--diagnostic_shared_scenes', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error('epochs, batch size and threads must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    checked = load_split_spec(args.splits, allow_diagnostic=args.diagnostic_shared_scenes)
    datasets = {s: SequenceDataset(args.splits, s, args.length, args.stride, checked=checked)
                for s in ['train', 'val', 'test']}
    mean, std, prior = datasets['train'].training_statistics()
    model_initial = Reconstructor(mean, std, prior)
    initial_state = copy.deepcopy(model_initial.state_dict())
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(windows={s: len(d) for s, d in datasets.items()},
                  parameters=sum(p.numel() for p in model_initial.parameters()),
                  torch_version=torch.__version__, state_dim=len(mean),
                  prediction_time='t; inputs <=t only; current action t excluded',
                  history_span_s=(args.length-1)*args.stride*.02,
                  split_sha256=hashlib.sha256(args.splits.read_bytes()).hexdigest(),
                  data_fingerprints=checked[2],
                  source_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])):
                      hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__).resolve(), *sorted((Path(__file__).resolve().parents[1]/'jepa_elevation').glob('*.py'))]},
                  note='Diagnostic same-scene held-out-env result only' if args.diagnostic_shared_scenes
                       else 'Held-out terrain generation seeds within same terrain families')
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    (args.output/'splits.json').write_bytes(args.splits.read_bytes())
    eval_loaders = {s: DataLoader(d, batch_size=args.batch_size) for s, d in datasets.items() if s != 'train'}
    results = {'constant_train_map': evaluate(None, eval_loaders['test'], device, 'single', prior.to(device))}
    per_run_loaders = {run['name']: DataLoader(Subset(datasets['test'],
        [i for i, (rid, _, _) in enumerate(datasets['test'].index) if rid == run_id]), batch_size=args.batch_size)
        for run_id, run in enumerate(datasets['test'].runs)}
    results['constant_train_map_per_run'] = {name: evaluate(None, loader, device, 'single', prior.to(device))
                                           for name, loader in per_run_loaders.items()}
    t0 = time.monotonic()
    for mode in ['single', 'temporal']:
        torch.manual_seed(args.seed)
        model = Reconstructor(mean, std, prior).to(device)
        model.load_state_dict(initial_state)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(datasets['train'], batch_size=args.batch_size, shuffle=True, generator=generator)
        best, best_epoch = float('inf'), None
        history = []
        for epoch in range(args.epochs):
            model.train()
            loss_sum, batches = 0., 0
            for batch in train_loader:
                depth, state = batch['depth'].to(device), batch['state'].to(device)
                target, mask = batch['height'].to(device), batch['valid'].to(device)
                prediction = model(depth, state, mode)
                loss = (prediction-target)[mask].square().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                loss_sum += loss.item()
                batches += 1
            validation = evaluate(model, eval_loaders['val'], device, mode)
            val_mae = validation['all']['mae_m']
            history.append({'epoch': epoch+1, 'train_mse_m2': loss_sum/batches, 'val': validation})
            if val_mae < best:
                best, best_epoch = val_mae, epoch+1
                torch.save({'model': model.state_dict(), 'mode': mode, 'config': config, 'epoch': best_epoch},
                           args.output/f'{mode}.pt')
            print(f'{mode} epoch={epoch+1} train_mse={loss_sum/batches:.6f} val_mae_m={val_mae:.5f}', flush=True)
        (args.output/f'{mode}_history.json').write_text(json.dumps(history, indent=2))
        checkpoint = torch.load(args.output/f'{mode}.pt', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        results[mode] = {'best_epoch': best_epoch, 'val_mae_m': best,
                         'test': evaluate(model, eval_loaders['test'], device, mode),
                         'test_per_run': {name: evaluate(model, loader, device, mode)
                                          for name, loader in per_run_loaders.items()}}
        if mode == 'temporal':
            results[mode]['test_repeated_current'] = evaluate(model, eval_loaders['test'], device, 'repeat')
        example(model, datasets['test'], device, mode, args.output/f'{mode}_example.png')
    results['elapsed_s'] = time.monotonic()-t0
    results['interpretation'] = config['note']
    results['metric_note'] = 'Occupied/unoccupied refer to current depth raster, not exact visibility or historical coverage'
    (args.output/'results.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
