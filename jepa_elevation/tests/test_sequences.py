import unittest
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import torch

from jepa_elevation.data import window_endpoints, load_split_spec
from jepa_elevation.model import Reconstructor, DeterministicAdaptivePool


class SequenceTests(unittest.TestCase):
    def test_deterministic_pool_matches_native_values_and_gradients(self):
        for shape in [(2, 3, 5, 8), (1, 2, 7, 9)]:
            x = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            y = x.detach().clone().requires_grad_(True)
            a = DeterministicAdaptivePool((3, 4))(x)
            b = torch.nn.AdaptiveAvgPool2d((3, 4))(y)
            torch.testing.assert_close(a, b)
            weight = torch.randn_like(a)
            (a*weight).sum().backward()
            (b*weight).sum().backward()
            torch.testing.assert_close(x.grad, y.grad)

    def test_invalid_intermediate_rows_and_reset_break_windows(self):
        episode = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])[:, None]
        valid = np.ones_like(episode, bool)
        valid[3] = False
        valid[6] = False
        step = np.arange(12)[:, None]
        # Three sampled frames at spacing 2 require all five rows valid.
        self.assertEqual(window_endpoints(episode, valid, step, 3, 2), [(11, 0)])
        step[10] += 5
        self.assertEqual(window_endpoints(episode, valid, step, 3, 2), [])

    def test_single_model_cannot_read_history(self):
        torch.manual_seed(4)
        model = Reconstructor(torch.zeros(99), torch.ones(99), torch.zeros(21, 33)).eval()
        torch.nn.init.normal_(model.decoder[-1].weight, std=.01)
        depth, state = torch.randn(2, 8, 2, 36, 64), torch.randn(2, 8, 99)
        with torch.inference_mode():
            expected = model(depth, state, 'single')
            temporal = model(depth, state, 'temporal')
            depth[:, :-1] = 900.
            state[:, :-1] = -900.
            torch.testing.assert_close(model(depth, state, 'single'), expected, rtol=0, atol=0)
            self.assertEqual(model(depth, state).shape, (2, 21, 33))
            self.assertGreater((model(depth, state)-temporal).abs().max().item(), 1e-4)

    def test_invalid_lengths_fail(self):
        with self.assertRaises(ValueError):
            window_endpoints(np.ones((5, 1)), np.ones((5, 1)), np.ones((5, 1)), 0, 1)

    def test_scene_leakage_and_modified_shards_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {'status': 'complete', 'runs': {s: [s] for s in ['train', 'val', 'test']}}
            for seed, name in enumerate(['train', 'val', 'test']):
                directory = root/name
                directory.mkdir()
                data = b'checked shard bytes'
                (directory/'shard.npz').write_bytes(data)
                (directory/'manifest.json').write_text(json.dumps({'status': 'complete', 'args': {'seed': seed},
                    'terrain_generator_seed': seed, 'terrain_mesh_sha256': name, 'shards': [{'file': 'shard.npz'}]}))
                (directory/'dataset_audit.json').write_text(json.dumps({'pass': True,
                    'sha256': {'shard.npz': hashlib.sha256(data).hexdigest()}}))
            path = root/'splits.json'
            path.write_text(json.dumps(spec))
            load_split_spec(path)
            manifest = json.loads((root/'val/manifest.json').read_text())
            manifest['terrain_mesh_sha256'] = 'train'
            (root/'val/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Scene leakage'):
                load_split_spec(path)
            manifest['terrain_mesh_sha256'] = 'val'
            (root/'val/manifest.json').write_text(json.dumps(manifest))
            (root/'test/shard.npz').write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError, 'Shard changed'):
                load_split_spec(path)

    def test_shared_scene_diagnostics_need_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'splits.json'
            path.write_text(json.dumps({'status': 'complete', 'runs': {}, 'diagnostic_shared_scenes': True}))
            with self.assertRaisesRegex(ValueError, 'explicit opt-in'):
                load_split_spec(path)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
