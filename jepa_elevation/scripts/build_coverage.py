"""Cache motion-compensated current/history/unseen evaluation regions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from jepa_elevation.coverage import backproject, rotate, project_history
from jepa_elevation.data import load_split_spec, window_endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    _, splits, fingerprints = load_split_spec(args.splits)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {'length': 8, 'stride': 5, 'max_depth_m': 2.5, 'surface_tolerance_m': .05,
              'frame_scope': 'the same eight observations as model; not lifetime visibility',
              'poses': 'privileged simulator poses; evaluation only',
              'fingerprints': fingerprints, 'files': {}, 'status': 'building'}
    for names in splits.values():
        for name in names:
            directory = args.splits.resolve().parent/name
            manifest = json.loads((directory/'manifest.json').read_text())
            keys = ['depth_m', 'depth_valid', 'intrinsics', 'camera_pos_w', 'camera_quat_wxyz',
                    'map_pos_w', 'map_quat_wxyz', 'height_m', 'height_valid', 'episode_id', 'sample_valid', 'step']
            chunks = {k: [] for k in keys}
            for shard in manifest['shards']:
                with np.load(directory/shard['file']) as data:
                    for key in keys:
                        chunks[key].append(data[key])
            a = {k: torch.from_numpy(np.concatenate(v)) for k, v in chunks.items()}
            nt, ne, h, w = a['depth_m'].shape
            depth = a['depth_m'].reshape(-1, h, w)
            valid = a['depth_valid'].reshape(-1, h*w) & (depth.flatten(1) > 0) & (depth.flatten(1) <= 2.5)
            with torch.inference_mode():
                points = backproject(depth, a['intrinsics'].reshape(-1, 3, 3))
                world = rotate(a['camera_quat_wxyz'].reshape(-1, 1, 4), points)
                world += a['camera_pos_w'].reshape(-1, 1, 3)
                world = world.reshape(nt, ne, h*w, 3)
                valid = valid.reshape(nt, ne, h*w)
                ends = window_endpoints(a['episode_id'].numpy(), a['sample_valid'].numpy(), a['step'].numpy(), 8, 5)
                shape = (nt, ne, 21, 33)
                cache = {k: np.zeros(shape, dtype=bool) for k in ['current', 'historical', 'unseen', 'fusion_valid']}
                cache['fusion_height'] = np.full(shape, np.nan, dtype=np.float32)
                counts = {k: 0 for k in ['current', 'historical', 'unseen']}
                for start in range(0, len(ends), 32):
                    pairs = ends[start:start+32]
                    time = torch.tensor([t for t, _ in pairs])
                    env = torch.tensor([e for _, e in pairs])
                    history = time[:, None] - torch.arange(7, -1, -1)[None]*5
                    result = project_history(world[history, env[:, None]], valid[history, env[:, None]],
                        a['map_pos_w'][time, env], a['map_quat_wxyz'][time, env],
                        a['height_m'][time, env], a['height_valid'][time, env])
                    for key, value in zip(['current', 'historical', 'unseen', 'fusion_height', 'fusion_valid'], result):
                        cache[key][time.numpy(), env.numpy()] = value.numpy()
                    for key in counts:
                        counts[key] += int(cache[key][time.numpy(), env.numpy()].sum())
                dest = args.output/f'{name}.npz'
                np.savez_compressed(dest, **cache)
                config['files'][name] = {'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
                                         'windows': len(ends), 'cells': counts}
                print(name, counts, flush=True)
    config['status'] = 'complete'
    config['source_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [Path(__file__), Path(__file__).resolve().parents[1]/'jepa_elevation/coverage.py',
                                        Path('/workspace/watch_your_step/fpm/depth_geometry.py')]}
    (args.output/'manifest.json').write_text(json.dumps(config, indent=2))


if __name__ == '__main__':
    main()
