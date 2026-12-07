"""Score reconstruction checkpoints on common endpoints and EMC's saved strip masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepa_elevation.dpl_baseline import HikingDPL
from jepa_elevation.iit_baseline import verify_upstream
from jepa_elevation.sadl_height import SADLHeight
from jepa_elevation.wmp_data import WMPHikingDataset, mask_random_half


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--height-only", type=Path)
    parser.add_argument("--emc-cache", type=Path)
    parser.add_argument("--skip-emc", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.runs
    device = torch.device(args.device)
    verify_upstream()
    from terrain_reconstruction_mlp import ConditionalUNetRefiner, build_terrain_reconstructor
    from train_wmp_height import predict

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    dataset = WMPHikingDataset(args.ready, "test", include_action_blocks=False)
    from train_iit_author_protocol import IITAuthorSequence
    iit_data = IITAuthorSequence(args.ready, "test", map_width=23, match_hiking=True)
    iit_checkpoint = load(root / "iit_mixed50_repeat/best.pt")
    iit_cfg = iit_checkpoint["config"]
    iit_data.set_default_joint_pos(np.array(iit_cfg["default_joint_pos_rad"], dtype=np.float32))
    lookup = {key: idx for idx, key in enumerate(dataset.index)}
    indices = [lookup[key] for key in iit_data.index]
    assert len(indices) == len(set(indices))
    assert indices, "No shared evaluation windows"

    def model_from_checkpoint(path, dpl=False):
        saved = load(path)
        state, config = saved["model"], saved["config"]
        inputs = (state["state_mean"], state["state_std"], state["prior" if dpl else "prior_map"])
        model = HikingDPL(*inputs) if dpl else SADLHeight(
            *inputs, config["height_scale_m"], config["sadl_weight"],
            align_height=True, height_encoder="cnn", unet_refine=True,
        )
        model.load_state_dict(state)
        return model.to(device).eval()

    models = {"Elev-JEPA": model_from_checkpoint(root / "elev_jepa_gru8_mixed50_sequence_jepa/best.pt"),
              "DPL-style": model_from_checkpoint(root / "dpl_mixed50/best.pt", dpl=True)}
    if args.height_only:
        models["Height-only"] = model_from_checkpoint(args.height_only)
    iit = build_terrain_reconstructor(iit_cfg["model"]).to(device).eval()
    iit.load_state_dict(iit_checkpoint["model"])
    if not args.skip_emc:
        emc = ConditionalUNetRefiner(2, 16).to(device).eval()
        emc.load_state_dict(load(root / "emc_unet_mixed50/best.pt")["model"])
        prior = load(root.parent / "wys_six_gap/elev_jepa/best.pt")["model"]["prior_map"].to(device)
    rng = torch.Generator().manual_seed(611)
    strips = torch.cat([
        mask_random_half(torch.ones((min(16, len(dataset) - offset), 1, 1, 18, 32), dtype=torch.bool), generator=rng)
        for offset in range(0, len(dataset), 16)
    ])
    sums = {}
    counts = {}
    maps = {}
    if not args.skip_emc:
        for mask in (0, 50):
            slots = np.empty((len(dataset), 21, 23), dtype=np.float32)
            written = set()
            for rid, run in enumerate(dataset.runs):
                with np.load((args.emc_cache or root / "emc_unet_mixed50") / str(mask) / (run["name"] + ".npz")) as cached:
                    for position, value in zip(cached["index"], cached["maps"], strict=True):
                        idx = lookup[rid, *position]
                        slots[idx] = value
                        written.add(idx)
            assert len(written) == len(dataset)
            maps[mask] = torch.from_numpy(slots)

    batches = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=32)
    iit_batches = DataLoader(iit_data, batch_size=32)
    offset = 0
    for batch, (depth, state, iit_target, _) in zip(batches, iit_batches, strict=True):
        target = batch["height"][..., -23:].to(device)
        assert torch.equal(target.cpu(), iit_target[:, -1, 0])
        valid = batch["valid"][..., -23:].to(device)
        visual = batch["depth"].to(device)
        assert torch.equal(visual.cpu(), depth)
        size = len(depth)
        ids = indices[offset:offset + size]
        terrain = torch.tensor([dataset.index[idx][0] for idx in ids])
        strip = strips[ids].to(device)
        batch["state"] = batch["state"].to(device)
        for mask in (0, 50):
            image = visual.masked_fill(~strip, 0) if mask else visual
            predictions = {key: predict(model, batch, False, depth_input=image)["height"] for key, model in models.items()}
            predictions["IIT"] = iit(image, state.to(device)).refined_heightmap[:, -1, 0] * iit_cfg["target_std"] + iit_cfg["target_mean"]
            if not args.skip_emc:
                cached = maps[mask][ids].to(device)
                observed = cached.isfinite()
                centered = torch.where(observed, cached - prior, 0)
                correction = emc(torch.stack((centered, observed.to(cached.dtype)), dim=1))[:, 0]
                predictions["EMC"] = torch.where(observed, cached, prior)
                predictions["EMC + U-Net"] = torch.where(observed, cached, prior + correction)
            for rid in terrain.unique().tolist():
                selected = valid & (terrain.to(device) == rid)[:, None, None]
                counts[mask, rid] = counts.get((mask, rid), 0) + int(selected.sum())
                for name, value in predictions.items():
                    error = (value - target)[selected]
                    assert error.isfinite().all()
                    key = mask, rid, name
                    sums[key] = sums.get(key, 0.) + float(error.abs().sum())
        offset += size
    assert offset == len(indices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("occlusion_percent", "terrain", "method", "cells", "mae_cm"))
        for (mask, rid, name), value in sorted(sums.items()):
            count = counts[mask, rid]
            writer.writerow((mask, dataset.runs[rid]["name"], name, count, 100 * value / count))
        for mask in (0, 50):
            count = sum(n for (m, _), n in counts.items() if m == mask)
            for name in predictions:
                value = sum(n for (m, _, model), n in sums.items() if m == mask and model == name)
                writer.writerow((mask, "overall", name, count, 100 * value / count))


if __name__ == "__main__":
    main()
