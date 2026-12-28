import json
from pathlib import Path
import sys

import pytest
import torch

from experiments.bf_b import export_bundle
from experiments.bf_b.runtime import StepJEPARuntime
from fpm.guidewalk_policy import GuideWalkActorCritic
from fpm.student_symmetry import (ActorMirror, mirror_actions, mirror_critic_observation,
                                  mirror_student_observation, symmetric_flat_probe)


def test_bev_geometry():
    x = torch.randn(9, 1065)
    critic = torch.randn(9, 894)
    for channel in x[:, 99:].view(-1, 2, 21, 23).unbind(1):
        critic[:, 99:792].view(-1, 21, 33)[:, :, -23:] = channel
        reflected = mirror_critic_observation(critic)[:, 99:792].reshape(-1, 21, 33)
        assert torch.equal(reflected[:, :, -23:], channel.flip(1))
    mx = mirror_student_observation(x, 'bev_full')
    assert torch.equal(mx[:, 99:], x[:, 99:].reshape(-1, 2, 21, 23).flip(2).flatten(1))
    assert torch.equal(mirror_student_observation(mx, 'bev_full'), x)
    assert torch.equal(ActorMirror('bev_full', 1065).student(x), mx)


def test_bev_actor():
    model = GuideWalkActorCritic('bev_full', 1065, 894, 29, equivariant_actor=True)
    x = torch.randn(17, 1065)
    assert model.actor_features({'student': x}).shape == (17, 227)
    y = model.mean({'student': x})
    assert torch.equal(model.mean({'student': model.mirror.student(x)}), mirror_actions(y))
    y.square().mean().backward()
    for p in model.bev_encoder.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert symmetric_flat_probe(lambda z: model.mean({'student': z}), 'cpu', 'bev_full')['sym_probe_mse'] == 0


@pytest.mark.parametrize('mode,width', [('elev_support', 299), ('elev_only', 201), ('depth8_only', 4707)])
def test_legacy_features(mode, width):
    m = GuideWalkActorCritic(mode, width, 894, 29)
    x = torch.randn(7, width)
    expected = x
    if mode == 'depth8_only':
        expected = torch.cat((x[:, :99], m.depth_encoder(x[:, 99:].reshape(-1, 8, 18, 32))), 1)
    assert torch.equal(m.mean({'student': x}), m.actor(expected))
    assert not hasattr(m, 'bev_encoder')


def test_full_bundle(tmp_path, monkeypatch):
    model = GuideWalkActorCritic('bev_full', 1065, 894, 29, equivariant_actor=True)
    path = tmp_path / 'student.pt'
    torch.save(dict(model=model.state_dict(), mode='bev_full', actor_encoding='wys_rel_v1',
                    stage=2, iteration=5, critic_dim=894, equivariant_actor=True), path)
    root = tmp_path / 'bundle'
    bev = Path(__file__).resolve().parents[2] / 'deploy/stepjepa/weights/bev_sru_checkpoint.pt'
    monkeypatch.setattr(sys, 'argv', ['export', '--student', str(path), '--reconstructor', str(bev),
                                      '--output', str(root)])
    export_bundle.main()
    meta = json.loads((root / 'manifest.json').read_text())
    assert set(meta['weights']) == {'actor.ts', 'bev_sru.ts'}
    assert meta['actor_verification']['max_python_error'] < 1e-6
    assert meta['actor_verification']['max_mirror_error'] == 0
    runtime = StepJEPARuntime(root, depth_delay_frames=1)
    assert not hasattr(runtime, 'foothold') and not hasattr(runtime, '_previous_fpm_state')
    state = torch.randn(99)
    out = runtime.step(torch.rand(18, 32), state, intrinsic=torch.eye(3),
                       camera_to_map_quaternion=[1, 0, 0, 0], camera_to_map_translation=[0, 0, 0])
    assert torch.equal(out['actor_observation'], torch.cat((state, (-out['height'] - .5).clamp(-1, 1).flatten(),
                                                          out['support_probability'].flatten())))
    assert torch.isfinite(out['action']).all() and out['action'].shape == (29,)
