"""Train a paper-informed DPL-style baseline on the fixed WYS dataset."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from jepa_elevation.data import SequenceDataset, load_split_spec
from jepa_elevation.dpl_baseline import DPLStyleReconstructor
from train_jepa import evaluate, to_device


class JointRoughOutput(nn.Module):
    """Diagnostic rough output from the same jointly trained checkpoint."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, depth, state):
        return self.model.components(depth, state)[0]


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    started = time.monotonic()

    def status(**fields):
        path = args.output/'status.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'elapsed_s': time.monotonic()-started, 'device': str(device), **fields}, indent=2))
        temporary.replace(path)

    status(status='running', phase='loading')
    checked = load_split_spec(args.splits)
    split_names = ['train', 'val'] if args.smoke_steps else ['train', 'val', 'test']
    datasets = {s: SequenceDataset(args.splits, s, checked=checked, coverage_dir=args.coverage) for s in split_names}
    mean, std, prior = datasets['train'].training_statistics()
    model = DPLStyleReconstructor(mean, std, prior).to(device)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model='DPLStyleReconstructor', official_reproduction=False,
        reference='https://arxiv.org/html/2510.07152v3#S4.SS1',
        windows={s: len(d) for s, d in datasets.items()}, context_span_s=.7,
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        input='same eight depth/state frames and 99 state channels as JEPA; no absolute pose or GT input',
        loss='masked rough MSE + masked refined L1, coefficients 1 and 1',
        selection='validation refined full-map MAE only', fingerprints=checked[2],
        smoke_only=bool(args.smoke_steps), torch_version=torch.__version__,
        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        paper_sha256=hashlib.sha256((ROOT/'sources/accuracy/dpl.html').read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__).resolve(), ROOT/'jepa_elevation/dpl_baseline.py', ROOT/'jepa_elevation/data.py',
                        ROOT/'scripts/train_jepa.py', ROOT/'scripts/train_baselines.py']})
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    (args.output/'splits.json').write_bytes(args.splits.read_bytes())
    for relative in config['source_sha256']:
        target = args.output/'source_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    loader = DataLoader(datasets['train'], batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(datasets['val'], batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.04)
    history, best, updates = [], float('inf'), 0
    for epoch in range(1 if args.smoke_steps else args.epochs):
        model.train()
        sums = [0., 0., 0]
        batches = 0
        iterable = itertools.islice(loader, args.smoke_steps) if args.smoke_steps else loader
        for batch in iterable:
            batch = to_device(batch, device)
            rough, refined = model.training_outputs(batch['depth'], batch['state'])
            loss, mse, l1 = model.supervised_loss(rough, refined, batch['height'], batch['valid'])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise RuntimeError('Nonfinite gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            for i, value in enumerate([loss, mse, l1]):
                sums[i] += float(value.detach())
            batches += 1
            updates += 1
            if batches == 1 or batches % 50 == 0:
                status(status='running', phase='training', epoch=epoch+1, epochs=args.epochs,
                       epoch_batch=batches, epoch_batches=len(loader), updates=updates,
                       rough_mse=sums[1]/batches, refined_l1_m=sums[2]/batches)
                print(f'[PROGRESS] epoch={epoch+1} batch={batches}/{len(loader)} '
                      f'rough_mse={sums[1]/batches:.6f} refined_l1={sums[2]/batches:.5f}', flush=True)
        status(status='running', phase='validation', epoch=epoch+1, epochs=args.epochs, updates=updates)
        val_loader = itertools.islice(validation, 2) if args.smoke_steps else validation
        metrics = evaluate(model, val_loader, prior)
        history.append({'epoch': epoch+1, 'updates': updates, 'total_loss': sums[0]/batches,
                        'rough_mse_m2': sums[1]/batches, 'refined_l1_m': sums[2]/batches, 'validation': metrics})
        (args.output/'history.json').write_text(json.dumps(history, indent=2))
        if metrics['all']['mae_m'] < best:
            best = metrics['all']['mae_m']
            torch.save({'model': model.state_dict(), 'config': config, 'epoch': epoch+1}, args.output/'best.pt')
        # Save latest model and optimizer for inspection/recovery, separately from the selected checkpoint.
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'config': config, 'epoch': epoch+1, 'updates': updates}, args.output/'last.pt')
        print(f'[EPOCH] {epoch+1} validation_mae_cm={metrics["all"]["mae_m"]*100:.4f} '
              f'best_cm={best*100:.4f}', flush=True)
    checkpoint = torch.load(args.output/'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    result = {'smoke_only': bool(args.smoke_steps), 'selected_epoch': checkpoint['epoch'], 'updates': updates,
              'best_validation_mae_m': best, 'parameters_finite': all(bool(torch.isfinite(p).all()) for p in model.parameters()),
              'test_evaluated': False}
    if not args.smoke_steps:
        status(status='running', phase='testing', updates=updates)
        test_loader = DataLoader(datasets['test'], batch_size=args.batch_size)
        result['test'] = evaluate(model, test_loader, prior)
        result['test_rough_jointly_trained'] = evaluate(JointRoughOutput(model), test_loader, prior)
        result['test_per_run'] = {}
        for run_id, run in enumerate(datasets['test'].runs):
            indices = [i for i, (rid, _, _) in enumerate(datasets['test'].index) if rid == run_id]
            per_run = DataLoader(Subset(datasets['test'], indices), batch_size=args.batch_size)
            result['test_per_run'][run['name']] = evaluate(model, per_run, prior)
        result['test_evaluated'] = True
        result['rough_note'] = 'Rough output from the same co-trained checkpoint; NOT a separate no-U-Net ablation'
    result.update(elapsed_s=time.monotonic()-started, interpretation='Local DPL-style task baseline; no official implementation or published accuracy reproduced')
    if device.type == 'cuda':
        result['peak_gpu_memory_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    (args.output/'results.json').write_text(json.dumps(result, indent=2))
    status(status='complete', results='results.json', selected_epoch=checkpoint['epoch'], updates=updates)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--coverage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--smoke_steps', type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0 or args.smoke_steps < 0:
        parser.error('Invalid epochs, batch size, learning rate or smoke step count')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        train(args)
    except BaseException as error:
        (args.output/'status.json').write_text(json.dumps({'status': 'failed', 'error': str(error),
                                                       'traceback': traceback.format_exc()}, indent=2))
        raise


if __name__ == '__main__':
    main()
