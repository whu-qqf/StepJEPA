"""Train the official V-JEPA 2.1 depth adapter against its matched control.

--smoke_steps limits both models to engineering checks and never evaluates test.
"""
import argparse
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepa_elevation.data import SequenceDataset, load_split_spec
from jepa_elevation.official_vjepa import OfficialDepthJEPA, DepthBlockMasks, verify_upstream
from train_jepa import evaluate, to_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--coverage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--weight', type=float, default=.01)
    parser.add_argument('--width', type=int, default=96)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--smoke_steps', type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.weight <= 0 or args.smoke_steps < 0:
        parser.error('Invalid epochs, batch size, weight or smoke step count')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    checked = load_split_spec(args.splits)
    splits = ['train', 'val'] if args.smoke_steps else ['train', 'val', 'test']
    data = {s: SequenceDataset(args.splits, s, checked=checked, coverage_dir=args.coverage) for s in splits}
    mean, std, prior = data['train'].training_statistics()
    initial = OfficialDepthJEPA(mean, std, prior, args.width)
    initial_state = copy.deepcopy(initial.state_dict())
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(upstream_commit=verify_upstream(), windows={s: len(d) for s, d in data.items()},
        trainable_parameters=sum(p.numel() for p in initial.parameters() if p.requires_grad),
        encoder_class=type(initial.encoder).__module__+'.'+type(initial.encoder).__name__,
        predictor_class=type(initial.predictor).__module__+'.'+type(initial.predictor).__name__,
        full_official_reproduction=False, weights='random initialization, depth training; no RGB checkpoint',
        input='eight historical/current depth+validity frames, state history; no future supervision frames',
        objective='official multi-level masked L1 + 0.5 distance-weighted visible L1 + task height MSE',
        ema=.99925, context_span_s=.7, checkpoint_selection='validation all-region MAE',
        smoke_only=bool(args.smoke_steps), torch_version=torch.__version__,
        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__).resolve(), ROOT/'jepa_elevation/official_vjepa.py',
                                 ROOT/'jepa_elevation/data.py', ROOT/'scripts/train_jepa.py']},
        fingerprints=checked[2])
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    (args.output/'splits.json').write_bytes(args.splits.read_bytes())
    validation = DataLoader(data['val'], batch_size=args.batch_size)
    report = {'smoke_only': bool(args.smoke_steps), 'test_evaluated': False, 'models': {}}
    started = time.monotonic()
    status_path = args.output/'status.json'

    def write_status(**fields):
        status = {'elapsed_s': time.monotonic()-started, 'device': str(device), **fields}
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(status_path)

    write_status(status='running', phase='initializing')
    for name, weight in [('control', 0.), ('official_jepa', args.weight)]:
        torch.manual_seed(args.seed)
        model = OfficialDepthJEPA(mean, std, prior, args.width).to(device)
        model.load_state_dict(initial_state)
        masks = DepthBlockMasks()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.04)
        loader = DataLoader(data['train'], batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))
        history, steps, best = [], 0, float('inf')
        for epoch in range(1 if args.smoke_steps else args.epochs):
            model.train()
            mse_sum, masked_sum, visible_sum, batches = 0., 0., 0., 0
            batches_iterator = itertools.islice(loader, args.smoke_steps) if args.smoke_steps else loader
            for batch in batches_iterator:
                batch = to_device(batch, device)
                block_masks = masks(len(batch['depth']), device)
                height, dense_loss, detail = model.training_outputs(batch['depth'], batch['state'], block_masks)
                mse = (height-batch['height'])[batch['valid']].square().mean()
                loss = mse+weight*dense_loss
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not all(torch.isfinite(g).all() for g in gradients):
                    raise RuntimeError('Nonfinite gradient')
                if any(p.grad is not None for p in model.target_encoder.parameters()):
                    raise RuntimeError('Teacher must remain gradient-free')
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                model.update_teacher(.99925)
                mse_sum += float(mse.detach())
                masked_sum += float(detail['masked_loss'])
                visible_sum += float(detail['context_loss'])
                batches += 1
                steps += 1
                if batches == 1 or batches % 50 == 0:
                    write_status(status='running', model=name, epoch=epoch+1,
                                 epochs=1 if args.smoke_steps else args.epochs,
                                 epoch_batches=batches, epoch_total_batches=len(loader), updates=steps,
                                 train_height_mse_m2=mse_sum/batches,
                                 train_masked_l1=masked_sum/batches)
                    print(f'[PROGRESS] {name} epoch={epoch+1} batch={batches}/{len(loader)} '
                          f'updates={steps} height_mse={mse_sum/batches:.6f}', flush=True)
            val_iterator = itertools.islice(validation, 2) if args.smoke_steps else validation
            metrics = evaluate(model, val_iterator, prior)
            item = {'epoch': epoch+1, 'updates': steps, 'height_mse_m2': mse_sum/batches,
                    'masked_l1': masked_sum/batches, 'distance_weighted_context_l1': visible_sum/batches,
                    'validation': metrics}
            history.append(item)
            (args.output/f'{name}_history.json').write_text(json.dumps(history, indent=2))
            if metrics['all']['mae_m'] < best:
                best = metrics['all']['mae_m']
                torch.save({'model': model.state_dict(), 'config': config, 'epoch': epoch+1, 'name': name},
                           args.output/f'{name}.pt')
            print(name, 'device', next(model.parameters()).device, 'epoch', epoch+1, 'updates', steps,
                  'height_mse', mse_sum/batches, 'masked_l1', masked_sum/batches,
                  'visible_l1', visible_sum/batches, 'validation_mae_m', metrics['all']['mae_m'], flush=True)
        (args.output/f'{name}_history.json').write_text(json.dumps(history, indent=2))
        checkpoint = torch.load(args.output/f'{name}.pt', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        report['models'][name] = {'updates': steps, 'selected_epoch': checkpoint['epoch'], 'best_validation_mae_m': best,
                                  'parameters_finite': all(bool(torch.isfinite(p).all()) for p in model.parameters())}
        if not args.smoke_steps:
            report['models'][name]['test'] = evaluate(model, DataLoader(data['test'], batch_size=args.batch_size), prior)
            report['test_evaluated'] = True
        (args.output/'partial_results.json').write_text(json.dumps(report, indent=2))
    report['elapsed_s'] = time.monotonic()-started
    if device.type == 'cuda':
        report['peak_gpu_memory_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    report['interpretation'] = ('Engineering smoke check only; validation subset is not a performance estimate; test untouched'
                                if args.smoke_steps else 'Matched source-based depth adaptation; not the official RGB pretraining protocol')
    (args.output/'results.json').write_text(json.dumps(report, indent=2))
    write_status(status='complete', models=list(report['models']), results='results.json')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
