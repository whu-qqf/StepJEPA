"""Test whether a low prediction loss beats constant/persistent latent references."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from jepa_elevation.data import SequenceDataset, load_split_spec
from jepa_elevation.jepa import PredictiveReconstructor


@torch.inference_mode()
def diagnose(directory):
    torch.set_num_threads(4)
    config = json.loads((directory/'config.json').read_text())
    checked = load_split_spec(config['splits'])
    datasets = {s: SequenceDataset(config['splits'], s, checked=checked, future_steps=5,
                                  coverage_dir=config['coverage']) for s in ['train', 'val']}
    loaders = {s: DataLoader(data, batch_size=64) for s, data in datasets.items()}
    report = {}
    for mode in ['control', 'jepa']:
        checkpoint = torch.load(directory/f'{mode}.pt', map_location='cpu', weights_only=False)
        state = checkpoint['model']
        model = PredictiveReconstructor(state['reconstructor.state_mean'], state['reconstructor.state_std'],
                                        state['reconstructor.prior'])
        model.load_state_dict(state)
        model.eval()
        training_sum, n_train = torch.zeros(128), 0
        for batch in loaders['train']:
            target = F.layer_norm(model.target_encoder(batch['future_depth']), (128,))
            training_sum += target.sum(0)
            n_train += len(target)
        constant = F.layer_norm(training_sum/n_train, (128,))
        sums = dict(predictor=0., current_frame_persistence=0., train_mean_constant=0.)
        targets, count = [], 0
        for batch in loaders['val']:
            target = F.layer_norm(model.target_encoder(batch['future_depth']), (128,))
            latent = model.reconstructor.encode_context(batch['depth'], batch['state'])
            prediction = F.layer_norm(model.predictor(latent), (128,))
            persistence = F.layer_norm(model.target_encoder(batch['depth'][:, -1]), (128,))
            sums['predictor'] += (prediction-target).square().sum().item()
            sums['current_frame_persistence'] += (persistence-target).square().sum().item()
            sums['train_mean_constant'] += (constant[None]-target).square().sum().item()
            targets.append(target)
            count += target.numel()
        targets = torch.cat(targets)
        center = targets-targets.mean(0)
        eig = torch.linalg.eigvalsh(center.T@center/max(len(targets)-1, 1)).clamp(min=0)
        probabilities = eig/eig.sum().clamp(min=1e-12)
        report[mode] = {'epoch': checkpoint['epoch'], 'validation_mse': {k: v/count for k, v in sums.items()},
                        'normalized_teacher_mean_feature_std': float(targets.std(0).mean()),
                        'normalized_teacher_effective_rank': float((-(probabilities*probabilities.clamp(min=1e-12).log()).sum()).exp()),
                        'validation_samples': len(targets)}
    report['note'] = ('References are within each selected teacher feature space; constant fitted on train only. '
                      'Loss values across teacher spaces are not directly comparable. Diagnostics use validation only.')
    (directory/'latent_diagnostics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    diagnose(parser.parse_args().directory)
