"""Deployment parity checks for the external StepJEPA review copy."""

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "deploy/stepjepa/weights"
sys.path.insert(0, str(ROOT / "stepjepa"))
sys.path.insert(0, str(ROOT))

from deploy.stepjepa.runtime import StepJEPARuntime
from fpm.bev_sru import load_frozen_bev, project_bev


class RecordingFPM(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, state):
        self.inputs.append(state.detach().cpu().clone())
        return state[:, :4]


def check_projection_parity(device):
    generator = torch.Generator(device="cpu").manual_seed(411)
    depth = torch.rand((1, 1, 18, 32), generator=generator) * .35 + .1
    intrinsic = torch.tensor([[[30., 0., 16.], [0., 30., 9.], [0., 0., 1.]]])
    camera_q = torch.tensor([[1., 0., 0., 0.]])
    map_q = torch.tensor([[1., 0., 0., 0.]])
    shift = torch.tensor([[0., 0., -.8]])
    reference = project_bev(depth, intrinsic, camera_q, map_q, shift)[0, 0]

    runtime = StepJEPARuntime(BUNDLE, device=device)
    actual = runtime._project(depth[0, 0].to(runtime.device), intrinsic[0].to(runtime.device),
                              camera_q[0].to(runtime.device), shift[0].to(runtime.device))
    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=1e-6)
    occupied = reference[1].bool()
    assert occupied.any()
    expected = ((reference[0] - .5).abs()[occupied]).mean()
    wrong = (reference[0].abs()[occupied]).mean()
    assert (wrong - expected).abs() > .49
    print(f"{device}: coarse-BEV parity passed, expected offset is present")


def check_fpm_lag(device):
    runtime = StepJEPARuntime(BUNDLE, device=device)
    recording = RecordingFPM().to(runtime.device)
    runtime.foothold = recording
    base = dict(
        depth=torch.full((18, 32), .2),
        state=torch.zeros(99),
        intrinsic=torch.tensor([[30., 0., 16.], [0., 30., 9.], [0., 0., 1.]]),
        camera_to_map_quaternion=torch.tensor([1., 0., 0., 0.]),
        camera_to_map_translation=torch.tensor([0., 0., -.8]),
        body_to_map=torch.tensor([[1., 0., 0.], [0., 1., 0.]]),
    )
    first = torch.arange(70, dtype=torch.float32)
    second = first + 100
    third = first + 200
    for fpm_state in (first, second, third):
        runtime.step(fpm_state=fpm_state, **base)
    torch.testing.assert_close(recording.inputs[0][0], first)
    torch.testing.assert_close(recording.inputs[1][0], first)
    torch.testing.assert_close(recording.inputs[2][0], second)
    print(f"{device}: FPM uses the preceding 20 ms state")


def check_torchscript_parity(device):
    checkpoint = ROOT / "deploy/stepjepa/weights/bev_sru_checkpoint.pt"
    eager = load_frozen_bev(checkpoint, device).eval()
    filename = "bev_sru_cuda.ts" if torch.device(device).type == "cuda" else "bev_sru.ts"
    scripted = torch.jit.load(str(BUNDLE / filename), map_location=device).eval()
    generator = torch.Generator(device="cpu").manual_seed(611)
    bev = torch.rand((1, 8, 2, 21, 23), generator=generator).to(device)
    state = torch.rand((1, 8, 99), generator=generator).to(device)
    with torch.inference_mode():
        expected_height, expected_support = eager(bev, state, last_only=True)
        actual_height, actual_support = scripted(bev, state)
    torch.testing.assert_close(actual_height, expected_height[:, -1].clamp(-1.5, .5), rtol=0, atol=1e-6)
    torch.testing.assert_close(actual_support, expected_support[:, -1].sigmoid(), rtol=0, atol=1e-6)
    print(f"{device}: TorchScript reconstruction parity passed")


class DeploymentRegressionTests(unittest.TestCase):
    def test_cpu_deployment(self):
        self._check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_deployment(self):
        self._check_device("cuda:0")

    def _check_device(self, device):
        check_projection_parity(device)
        check_torchscript_parity(device)
        check_fpm_lag(device)
