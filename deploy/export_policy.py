"""Export the evaluated local-patch policy using the training environment."""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fpm", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        export(args)
    finally:
        app.close()


def export(args):
    import torch
    from torch import nn

    from fpm.foothold_policy import WYSPatchStudent
    from jepa_elevation.sadl_height import SADLHeight
    from jepa_elevation.wys_map_input import foothold_observation

    def load(name):
        return torch.load(args.run / name, map_location="cpu", weights_only=True)

    saved = load("reconstructor_2000.pt")
    cfg = saved["config"]
    weights = saved["model"]
    reconstructor = SADLHeight(
        weights["state_mean"], weights["state_std"], weights["prior_map"],
        float(weights["height_scale"]), cfg["sadl_weight"], recurrent=cfg["recurrent"],
        align_height=cfg["align_height"], height_encoder=cfg["height_encoder"],
        unet_refine=cfg["unet_refine"], depth_edges=cfg.get("depth_edges", False),
    )
    reconstructor.load_state_dict(weights)
    weights = load("student_2000.pt")["model"]
    student = WYSPatchStudent(
        {"student": torch.zeros(1, 777), "critic": torch.zeros(1, weights["critic.0.weight"].shape[1])},
        {"policy": ["student"], "critic": ["critic"]},
        29, actor_hidden_dims=[512, 256, 128],
    )
    student.load_state_dict(weights)
    fpm = torch.jit.load(str(args.fpm), map_location="cpu")

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.reconstructor = reconstructor
            self.student = student
            self.fpm = fpm

        def forward(self, depth, state, fpm_state, body_to_scan, direct_depth):
            height = self.reconstructor(depth, state)["height"]
            feet = self.fpm(fpm_state).reshape(-1, 2, 2)
            xy1 = torch.cat((feet, torch.ones_like(feet[..., :1])), dim=-1)
            scanner_feet = xy1 @ body_to_scan.transpose(-1, -2)
            patches = foothold_observation(height, feet, scanner_feet, mask_outside=True)
            patches = torch.where(patches.isfinite(), patches.clamp(-1, 1), patches)
            obs = torch.cat((direct_depth.flatten(1), state[:, -1], patches), dim=-1)
            return self.student.act_inference({"student": obs}), height, feet

    policy = Policy().eval()
    depth = torch.rand(1, 8, 1, 18, 32)
    inputs = (
        depth, torch.zeros(1, 8, 99), torch.zeros(1, 70),
        torch.eye(3)[:2].unsqueeze(0), depth[:, -1],
    )
    masked = depth.clone()
    masked[..., :16] = 0
    checks = [
        inputs,
        (masked, *inputs[1:4], masked[:, -1]),
        (depth, *inputs[1:4], torch.zeros_like(inputs[-1])),
        (*inputs[:3], inputs[3] + 10, inputs[-1]),
    ]
    with torch.no_grad():
        compiled = torch.jit.freeze(torch.jit.trace(policy, inputs).eval())
        for sample in checks:
            eager = policy(*sample)
            actual = compiled(*sample)
            torch.testing.assert_close(actual, eager)
            assert [tuple(x.shape) for x in actual] == [(1, 29), (1, 21, 23), (1, 2, 2)]
            assert all(x.isfinite().all() for x in actual)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        compiled.save(str(args.output))
    print(f"Exported {args.output} and checked four input conditions.", flush=True)


if __name__ == "__main__":
    main()
