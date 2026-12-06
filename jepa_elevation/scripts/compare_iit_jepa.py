"""Compare author-protocol IIT and JEPA on shared held-out Hiking endpoints."""
import argparse
import json
from pathlib import Path

from train_wmp_height import DataLoader, WMPHikingDataset, evaluate, mask_depth, torch
from train_iit_author_protocol import IITAuthorSequence, iit
from jepa_elevation.sadl_height import SADLHeight

ROOT = Path("experiments")


class AlignedIIT(torch.nn.Module):
    def __init__(self, model, mean, scale):
        super().__init__()
        self.model, self.mean, self.scale = model, mean, scale

    def forward(self, depth, state, actions):
        return {"height": self.model(depth, state).refined_heightmap[:, -1, 0] * self.scale + self.mean}


def batches(windows, sequence, percent):
    for batch, (depth, state, target, _) in zip(windows, sequence, strict=True):
        torch.testing.assert_close(target[:, -1, 0], batch["height"][..., -target.shape[-1]:], rtol=0, atol=0)
        torch.testing.assert_close(depth[:, -11::5], batch["depth"][:, -3:], rtol=0, atol=0)
        if percent:
            depth[:, -11::5] = mask_depth(depth[:, -11::5], percent)
        yield {**batch, "depth": depth, "state": state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iit-checkpoint", type=Path, default=ROOT / "iit_author_protocol/verified_formal/best.pt")
    parser.add_argument("--ready", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    path = args.iit_checkpoint
    checkpoint = torch.load(path, weights_only=True)
    config = checkpoint["config"]
    ready = args.ready or Path(config["ready"])
    sequence = IITAuthorSequence(ready, "test", config["segment_length"], config["model"]["heightmap_size"][-1])
    sequence.set_default_joint_pos(config["default_joint_pos_rad"])
    windows = WMPHikingDataset(ready, "test", include_action_blocks=False)
    assert [r["name"] for r in sequence.runs] == [r["name"] for r in windows.runs]
    lookup = {key: index for index, key in enumerate(windows.index)}
    indices = [lookup[r, start + sequence.length - 1, env] for r, start, env in sequence.index]
    assert indices and len(indices) == len(set(indices))
    aligned = DataLoader(torch.utils.data.Subset(windows, indices), batch_size=32)
    iit_model = iit.build_terrain_reconstructor(config["model"])
    iit_model.load_state_dict(checkpoint["model"])
    model = AlignedIIT(iit_model, config["target_mean"], config["target_std"]).to(args.device)
    output = {"windows": len(indices), "scenes": [r["name"] for r in windows.runs],
              "map_width": 23, "masked_control_offsets": [-10, -5, 0],
              "checkpoints": {"iit": str(path)}, "scores": {}}
    for percent in (0, 50):
        scores = evaluate(model, batches(aligned, DataLoader(sequence, batch_size=32), percent),
                          torch.full((21, 33), config["target_mean"]), map_width=23)
        output["scores"][f"iit_{percent}"] = scores
        print("IIT", percent, scores["model"]["all"], flush=True)
    checkpoints = {
        "official_control": ROOT / "sadl_height/official_control/best.pt",
        "official_sadl": ROOT / "sadl_height/official_sadl/best.pt",
        "height_alignment": ROOT / "height_alignment/formal/best.pt",
        "unet": ROOT / "height_alignment/unet/best.pt",
    }
    for arm, path in checkpoints.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg, state = saved["config"], saved["model"]
        prior = state["prior_map"]
        model = SADLHeight(state["state_mean"], state["state_std"], prior,
                           float(state["height_scale"]), cfg["sadl_weight"],
                           recurrent=cfg.get("recurrent", "gru"),
                           align_height=cfg.get("align_height", False), height_encoder=cfg.get("height_encoder", "mlp"), unet_refine=cfg.get("unet_refine", False), depth_edges=cfg.get("depth_edges", False)).to(args.device)
        model.load_state_dict(state)
        output["checkpoints"][arm] = str(path)
        for percent in (0, 50):
            loader = ({**batch, "depth": mask_depth(batch["depth"], percent)} for batch in aligned) if percent else aligned
            scores = evaluate(model, loader, prior, zero_action_block=False, map_width=23)
            for region, metrics in scores.items():
                assert all(v["cells"] == output["scores"][f"iit_{percent}"][region][k]["cells"]
                           for k, v in metrics.items())
            output["scores"][f"{arm}_{percent}"] = scores
            print(arm, percent, scores["model"]["all"], flush=True)
    with args.output.open("x") as file:
        json.dump(output, file, indent=2)


if __name__ == "__main__":
    main()
