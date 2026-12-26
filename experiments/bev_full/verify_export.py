"""Check simulation bundle against its checkpoint and export separate ONNX models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from deploy.stepjepa.export_bundle import Actor, BEVInference, verify_actor
from fpm.bev_sru import load_frozen_bev
from fpm.student_symmetry import mirror_actions, mirror_student_observation


def check_onnx(name, eager, script, inputs, outputs, folder):
    path = folder / (name + '.onnx')
    shapes = list(inputs.values())
    samples = tuple(torch.randn(s) for s in shapes)
    torch.onnx.export(eager, samples, str(path), input_names=list(inputs), output_names=outputs,
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    errors, mirrors = [], []
    for _ in range(32):
        batch = {key: torch.randn(shape) for key, shape in inputs.items()}
        if name == 'actor':
            batch['obs'][:, 99:582].clamp_(-1, 1)
            batch['obs'][:, 582:].sigmoid_()
        result = session.run(None, {k: v.numpy() for k, v in batch.items()})
        ref = script(*batch.values())
        for actual, expected in zip(result, ref if isinstance(ref, tuple) else (ref,), strict=True):
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-5, atol=1e-5)
            errors.append(float(np.abs(actual - expected.numpy()).max()))
        if name == 'actor':
            flipped = mirror_student_observation(batch['obs'], 'bev_full')
            other = session.run(None, {'obs': flipped.numpy()})[0]
            mirror = mirror_actions(torch.from_numpy(result[0])).numpy()
            np.testing.assert_array_equal(other, mirror)
            mirrors.append(float(np.abs(other - mirror).max()))
    return dict(samples=32, max_ort_error=max(errors), max_mirror_error=max(mirrors, default=None))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for arg in ('bundle', 'student', 'reconstructor'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(611)
    meta = json.loads((args.bundle / 'manifest.json').read_text())
    assert meta['mode'] == 'bev_full' and meta['equivariant_actor'] and not meta['equivariant_fpm']
    assert set(meta['weights']) == {p.name for p in args.bundle.glob('*.ts')} == {'actor.ts', 'bev_sru.ts'}
    for key in ('student', 'reconstructor'):
        assert hashlib.sha256(getattr(args, key).read_bytes()).hexdigest() == meta[key + '_sha256']
    for name, info in meta['weights'].items():
        assert hashlib.sha256((args.bundle / name).read_bytes()).hexdigest() == info['sha256']
    saved = torch.load(args.student, map_location='cpu', weights_only=True)
    actor = Actor(saved['actor_encoding'], True, 'bev_full').eval()
    actor.load_state_dict({k: v for k, v in saved['model'].items() if k.startswith(('actor.', 'bev_encoder.'))})
    checks = {'torchscript': verify_actor(args.bundle / 'actor.ts', actor, saved)}
    bev = BEVInference(load_frozen_bev(args.reconstructor, 'cpu')).eval()
    folder = args.bundle.parent / 'onnx_cpu'
    folder.mkdir(exist_ok=True)
    for key, model, inputs, outputs in [
        ('actor', actor, {'obs': (1, 1065)}, ['action']),
        ('bev_sru', bev, {'coarse': (1, 8, 2, 21, 23), 'history': (1, 8, 99)}, ['height', 'support'])
    ]:
        script = torch.jit.load(str(args.bundle / (key + '.ts')), map_location='cpu').eval()
        checks[key] = check_onnx(key, model, script, inputs, outputs, folder)
    print(checks)
    (folder / 'checks.json').write_text(json.dumps(checks, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
