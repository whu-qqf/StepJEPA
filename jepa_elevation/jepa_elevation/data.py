"""Run-separated, episode-safe depth sequence loading without simulator imports."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

STATE_KEYS = ['base_lin_vel_b', 'base_ang_vel_b', 'projected_gravity_b',
              'joint_pos', 'joint_vel', 'previous_action', 'velocity_command']


def window_endpoints(episode, valid, step, length, stride):
    """Require *all intervening rows* valid, even unsampled rows."""
    if length < 1 or stride < 1:
        raise ValueError('length and stride must be positive')
    span = (length-1)*stride+1
    output = []
    for env in range(episode.shape[1]):
        streak = 0
        for t in range(len(episode)):
            continuous = t > 0 and episode[t, env] == episode[t-1, env] and step[t, env] == step[t-1, env]+1
            streak = (streak+1 if continuous else 1) if valid[t, env] else 0
            if streak >= span:
                output.append((t, env))
    return output


def prediction_endpoints(episode, valid, step, length, stride, future_steps):
    if length < 1 or stride < 1 or future_steps < 0:
        raise ValueError('Invalid context or future horizon')
    span = (length-1)*stride+1+future_steps
    return [(end-future_steps, env) for end, env in window_endpoints(episode, valid, step, span, 1)]


def load_split_spec(path, allow_diagnostic=False):
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    if spec['status'] != 'complete':
        raise ValueError('Collection incomplete')
    runs = spec['runs']
    diagnostic = spec.get('diagnostic_shared_scenes', False)
    if diagnostic and not allow_diagnostic:
        raise ValueError('Diagnostic split shares terrain scenes; explicit opt-in required')
    seen_paths, seen_scenes = set(), {}
    fingerprints = {}
    for split in ['train', 'val', 'test']:
        for entry in runs[split]:
            name = entry['name'] if isinstance(entry, dict) else entry
            directory = (path.parent / name).resolve()
            ids = entry['env_ids'] if isinstance(entry, dict) else [None]
            if isinstance(entry, dict) and (not ids or len(set(ids)) != len(ids) or min(ids) < 0):
                raise ValueError('env_ids must be a nonempty unique list of nonnegative IDs')
            for env_id in ids:
                identity = (directory, env_id)
                if (identity in seen_paths or (directory, None) in seen_paths
                        or (env_id is None and any(p == directory for p, _ in seen_paths))):
                    raise ValueError('Run/environment appears in multiple splits')
                seen_paths.add(identity)
            manifest = json.loads((directory / 'manifest.json').read_text())
            if manifest['status'] != 'complete':
                raise ValueError(f'Incomplete run {directory}')
            if not diagnostic and ('terrain_mesh_sha256' not in manifest or 'terrain_generator_seed' not in manifest):
                raise ValueError('Strict split requires recorded terrain seed and mesh fingerprint')
            mesh_hash = manifest.get('terrain_mesh_sha256', f'legacy-unverified-scene:{name}')
            seed = manifest.get('terrain_generator_seed', manifest['args']['seed'])
            for scene in [('seed', seed), ('mesh', mesh_hash)]:
                if scene in seen_scenes and seen_scenes[scene] != split and not diagnostic:
                    raise ValueError(f'Scene leakage across splits: {scene}')
                seen_scenes[scene] = split
            audit = json.loads((directory / 'dataset_audit.json').read_text())
            if not audit['pass']:
                raise ValueError(f'Audit failed {name}')
            for shard in manifest['shards']:
                filename = shard['file']
                digest = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                if digest != audit['sha256'][filename]:
                    raise ValueError(f'Shard changed: {name}/{filename}')
            fingerprints[name] = {'mesh': mesh_hash, 'seed': seed, 'shards': audit['sha256']}
    return path, runs, fingerprints


class SequenceDataset(Dataset):
    def __init__(self, split_path, split, length=8, stride=5, checked=None, future_steps=0, coverage_dir=None):
        path, runs, fingerprints = checked or load_split_spec(split_path)
        self.fingerprints = fingerprints
        self.length, self.stride, self.split = length, stride, split
        self.future_steps = future_steps
        coverage_config = None
        if coverage_dir is not None:
            coverage_dir = Path(coverage_dir)
            coverage_config = json.loads((coverage_dir/'manifest.json').read_text())
            if (coverage_config['status'] != 'complete' or coverage_config['length'] != length
                    or coverage_config['stride'] != stride or coverage_config['fingerprints'] != fingerprints):
                raise ValueError('Coverage cache does not match data/protocol')
        self.runs, self.index = [], []
        needed = ['depth_m', 'depth_valid', 'height_m', 'height_valid', 'projected_valid',
                  'episode_id', 'sample_valid', 'step'] + STATE_KEYS
        for entry in runs[split]:
            name = entry['name'] if isinstance(entry, dict) else entry
            directory = path.parent / name
            manifest = json.loads((directory / 'manifest.json').read_text())
            chunks = {key: [] for key in needed}
            for shard in manifest['shards']:
                with np.load(directory / shard['file'], allow_pickle=False) as data:
                    for key in needed:
                        chunks[key].append(data[key])
            arrays = {key: np.concatenate(values) for key, values in chunks.items()}
            if isinstance(entry, dict):
                arrays = {key: value[:, entry['env_ids']] for key, value in arrays.items()}
            endpoints = prediction_endpoints(arrays['episode_id'], arrays['sample_valid'], arrays['step'],
                                             length, stride, future_steps)
            run_id = len(self.runs)
            self.index.extend((run_id, t, env) for t, env in endpoints)
            valid = arrays['depth_valid'] & np.isfinite(arrays['depth_m'])
            # Preserve validity separately: depth clipping is not a valid mask.
            depth = np.where(valid, np.clip(arrays['depth_m'], 0, 2.5)/2.5, 0).astype(np.float32)
            state = np.concatenate([arrays[key] for key in STATE_KEYS], axis=-1).astype(np.float32)
            if not np.isfinite(state).all():
                raise ValueError(f'Nonfinite state in {name}')
            run = {'depth': depth, 'depth_valid': valid, 'state': state,
                   'height': np.nan_to_num(arrays['height_m'], nan=0.).astype(np.float32),
                   'height_valid': arrays['height_valid'], 'occupied': arrays['projected_valid'],
                   'sample_valid': arrays['sample_valid'],
                   'name': name}
            if coverage_config is not None:
                cache_path = coverage_dir/f'{name}.npz'
                if hashlib.sha256(cache_path.read_bytes()).hexdigest() != coverage_config['files'][name]['sha256']:
                    raise ValueError('Coverage cache changed')
                with np.load(cache_path, allow_pickle=False) as cache:
                    for key in cache.files:
                        value = cache[key]
                        if isinstance(entry, dict):
                            value = value[:, entry['env_ids']]
                        run[key] = value.copy()
            self.runs.append(run)
        if not self.index:
            raise ValueError(f'No valid windows for {split}')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        run_id, t, env = self.index[i]
        run = self.runs[run_id]
        times = t - np.arange(self.length-1, -1, -1)*self.stride
        depth = np.stack([run['depth'][times, env], run['depth_valid'][times, env]], axis=1)
        sample = {'depth': torch.from_numpy(depth), 'state': torch.from_numpy(run['state'][times, env]),
                'height': torch.from_numpy(run['height'][t, env].copy()),
                'valid': torch.from_numpy(run['height_valid'][t, env].copy()),
                'occupied': torch.from_numpy(run['occupied'][t, env].copy()),
                'run_id': run_id, 'time': t, 'env': env}
        if self.future_steps:
            future = t+self.future_steps
            sample['future_depth'] = torch.from_numpy(np.stack(
                [run['depth'][future, env], run['depth_valid'][future, env]], axis=0))
        for key in ['current', 'historical', 'unseen', 'fusion_height', 'fusion_valid']:
            if key in run:
                sample[key] = torch.from_numpy(run[key][t, env].copy())
        return sample

    def training_statistics(self):
        """Only call on training split: stats of input state and a constant-map baseline."""
        if self.split != 'train':
            raise ValueError('Normalization/prior statistics must be fitted on training data only')
        states = np.concatenate([r['state'][r['sample_valid']] for r in self.runs])
        mean, std = states.mean(0), states.std(0).clip(.01)
        total = np.zeros((21, 33), np.float64)
        count = np.zeros((21, 33), np.int64)
        for run_id, t, env in self.index:
            run = self.runs[run_id]
            mask = run['height_valid'][t, env]
            total += np.where(mask, run['height'][t, env], 0)
            count += mask
        prior = (total / np.maximum(count, 1)).astype(np.float32)
        return torch.from_numpy(mean), torch.from_numpy(std), torch.from_numpy(prior)
