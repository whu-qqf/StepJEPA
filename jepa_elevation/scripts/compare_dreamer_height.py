"""Train RSSM variants and score the six-terrain reconstruction endpoints."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from external.sadl_source.module import SIGReg
from torch.utils.data import DataLoader, Subset

from jepa_elevation.dreamer_data import DreamerHikingDataset
from jepa_elevation.dreamer_model import DreamerHeightModel, COMMIT
from jepa_elevation.hiking_data import HikingDataset
from jepa_elevation.wmp_data import mask_depth
from train_iit_author_protocol import IITAuthorSequence


class SpatialHeightAlignment(nn.Module):
    """Predict the reference embedding at each corresponding map location."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.projector = nn.Linear(32, 64)
        self.predictor = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64))
        self.regularizer = SIGReg(num_proj=128)

    def forward(self, prediction, target, valid, scale):
        def embed(height):
            height = torch.where(valid, height / scale, 0)
            inputs = torch.stack((height, valid), dim=2).flatten(0, 1)
            spatial = self.encoder(inputs).permute(0, 2, 3, 1)
            return self.projector(spatial)

        reference = embed(target)
        predicted = self.predictor(embed(prediction))
        # Two stride-two convolutions have a seven-cell receptive field.
        valid_tokens = F.max_pool2d(valid.flatten(0, 1)[:, None].float(), 7, stride=4, padding=3)
        weights = valid_tokens.squeeze(1).unsqueeze(-1)
        alignment = ((predicted - reference.detach()).square() * weights).sum()
        alignment = alignment / (weights.sum().clamp_min(1) * reference.shape[-1])
        tokens = reference[valid_tokens.squeeze(1).bool()]
        if tokens.numel():
            sample = torch.randperm(len(tokens), device=tokens.device)[:256]
            regularization = self.regularizer(tokens[sample])
        else:
            regularization = reference.new_zeros(())
        return alignment, regularization


@torch.inference_mode()
def score(model, loader, mask, names):
    model.eval()
    sums = torch.zeros(len(names), 2, dtype=torch.float64, device="cuda")
    for batch in loader:
        depth = batch["depth"].cuda()
        if mask:
            depth = mask_depth(depth, mask, slots=8)
        prediction = model.reconstruct(depth, batch["state"].cuda())[..., -23:]
        if not torch.isfinite(prediction).all():
            raise RuntimeError("Nonfinite reconstruction")
        valid = batch["valid"].cuda()[..., -23:]
        error = (prediction - batch["height"].cuda()[..., -23:]).abs()
        ids = batch["run_id"].cuda()
        sums[:, 0].index_add_(0, ids, torch.where(valid, error, 0).flatten(1).sum(1).double())
        sums[:, 1].index_add_(0, ids, valid.flatten(1).sum(1).double())

    def row(pair):
        error, count = pair.tolist()
        return {"mae_cm": 100 * error / count, "cells": int(count)}

    return {"overall": row(sums.sum(0)), **{name: row(value) for name, value in zip(names, sums)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask", type=int, choices=(0, 50), required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--spatial-jepa", action="store_true", help="Add same-time spatial height embedding prediction.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(7)
    torch.set_num_threads(2)
    train = DreamerHikingDataset(args.ready, "train", length=4, require_reward=False)
    train_windows = HikingDataset(args.ready, "train")
    mean, std, prior = train_windows.training_statistics()
    del train_windows
    val = HikingDataset(args.ready, "val")
    test = IITAuthorSequence(args.ready, "test", map_width=23, match_hiking=True)
    lookup = {key: index for index, key in enumerate(test.base.index)}
    indices = [lookup[key] for key in test.index]
    assert len(indices) == len(set(indices)) == 11040
    train_loader = DataLoader(Subset(train, range(0, len(train), 2)), batch_size=64, shuffle=True)
    val_loader = DataLoader(val, batch_size=128)
    test_loader = DataLoader(Subset(test.base, indices), batch_size=128)
    model = DreamerHeightModel(mean, std, prior, height_scale=.1, device="cuda").cuda()
    spatial = SpatialHeightAlignment().cuda() if args.spatial_jepa else None
    parameters = list(model.parameters())
    if spatial is not None:
        parameters += list(spatial.parameters())
    optimizer = torch.optim.Adam(parameters, lr=1e-4, eps=1e-8)
    config = dict(mask=args.mask, epochs=args.epochs, seed=7, upstream_commit=COMMIT,
                  sequence_length=4, map_width=23, batch_size=64, training_sequences=len(train_loader.dataset),
                  reward_targets="reward" in train.runs[0], test_windows=len(indices), device=torch.cuda.get_device_name())
    if spatial is not None:
        config["spatial_jepa"] = dict(alignment_weight=0.1, sigreg_weight=0.015,
                                      sigreg_projections=128, sigreg_max_tokens=256)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        auxiliary_totals = torch.zeros(2, device="cuda")
        for step, batch in enumerate(train_loader):
            batch = {key: value.cuda() for key, value in batch.items()}
            if step % 2 == 0:
                batch["clean_depth"] = batch["depth"]
                depth = batch["depth"].flatten(0, 1)
                batch["depth"] = mask_depth(depth, 50, slots=8 if args.mask else 3).reshape_as(batch["depth"])
            output = model(batch["depth"], batch["state"], batch["action"], batch["done"])
            loss, _ = model.loss(output, batch, map_width=23)
            if spatial is not None:
                alignment, regularization = spatial(output["height"][..., -23:],
                    batch["height"][..., -23:], batch["valid"][..., -23:], model.height_scale)
                loss = loss + 0.1 * alignment + 0.015 * regularization
                auxiliary_totals += torch.stack((alignment.detach(), regularization.detach()))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 100., error_if_nonfinite=True)
            optimizer.step()
        metrics = score(model, val_loader, args.mask, [run["name"] for run in val.runs])
        mae = metrics["overall"]["mae_cm"]
        print(f"epoch={epoch} validation_mae_cm={mae:.4f}", flush=True)
        if spatial is not None:
            alignment, regularization = (auxiliary_totals / len(train_loader)).tolist()
            print(f"epoch={epoch} spatial_alignment={alignment:.5f} sigreg={regularization:.5f}", flush=True)
        if mae < best:
            best = mae
            checkpoint = dict(model=model.state_dict(), epoch=epoch, config=config)
            if spatial is not None:
                checkpoint["spatial_alignment"] = spatial.state_dict()
            torch.save(checkpoint, args.output / "best.pt")
    saved = torch.load(args.output / "best.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    result = dict(config=config, selected_epoch=saved["epoch"], validation_mae_cm=best,
                  test=score(model, test_loader, args.mask, [run["name"] for run in test.runs]))
    assert result["test"]["overall"]["cells"] == 11040 * 21 * 23
    (args.output / "results.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
