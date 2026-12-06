"""Train and evaluate elevation RSSMs with 48 single-frame updates at 10 Hz."""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from compare_dreamer_height import SpatialHeightAlignment
from train_dreamer_hiking import write_json
from jepa_elevation.cap_height import CAPHeightModel
from jepa_elevation.sadl_height import SADLHeight
from jepa_elevation.hiking_data import HikingDataset
from jepa_elevation.wmp_data import mask_depth


class Sequences(Dataset):
    def __init__(self, base, length=48, *, include_actions=True):
        self.base, self.length = base, length
        self.include_actions = include_actions
        self.index = []
        span = 5 * (length - 1)
        for rid, run in enumerate(base.runs):
            good = run["sample_valid"] & run["hiking_history_valid"]
            for env in range(good.shape[1]):
                valid = good[:, env]
                for start in range(0, len(valid) - span, 5):
                    end = start + span
                    if valid[start:end+1].all() and not run["done"][start:end, env].any():
                        self.index.append((rid, start, env))
        if not self.index:
            raise RuntimeError(f"No valid {length}-update sequences for {base.split}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        rid, start, env = self.index[index]
        run = self.base.runs[rid]
        time = start + 5 * np.arange(self.length)
        result = dict(depth=run["depth"][time, env, -1:, :, :], state=run["state"][time, env],
                      height=run["height"][time, env, :, -23:],
                      valid=run["height_valid"][time, env, :, -23:], run_id=rid)
        if not self.include_actions:
            return result
        actions = np.zeros((self.length, 145), dtype=np.float32)
        indices = time[1:, None] + np.arange(-5, 0)
        actions[1:] = run["action"][indices, env].reshape(-1, 145)
        return dict(result, actions=actions)


@torch.inference_mode()
def score(model, loader, mask, names):
    model.eval()
    sums = np.zeros((len(names), 2))
    for batch in loader:
        batch = {key: value.cuda() for key, value in batch.items()}
        depth = mask_depth(batch["depth"].flatten(0, 1)[:, None], mask, slots=1).reshape_as(batch["depth"]) if mask else batch["depth"]
        height = (model(depth, batch["state"], all_heights=True)["height_sequence"]
                  if isinstance(model, SADLHeight) else model(depth, batch["state"], batch["actions"])[0])
        error = torch.where(batch["valid"], (height - batch["height"]).abs(), 0)
        counts = batch["valid"].flatten(2).sum(-1)
        error = error.flatten(2).sum(-1)
        for rid, last, count in zip(batch["run_id"].tolist(), error[:, -1].tolist(), counts[:, -1].tolist()):
            sums[rid] += (last, count)
    def row(values):
        last, cells = values
        return {"last_mae_cm": 100 * last / cells, "cells": int(cells)} if cells else None
    return {"overall": row(sums.sum(0)), **{name: row(values) for name, values in zip(names, sums)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--spatial-jepa", action="store_true")
    parser.add_argument("--gru-clean", action="store_true", help="Train single-frame GRU on original depth only.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        train(args)
    except Exception as error:
        write_json(args.output / "status.json", dict(status="failed", error=str(error), traceback=traceback.format_exc()))
        raise


def train(args):
    started = time.monotonic()

    def status(phase, **fields):
        write_json(args.output / "status.json", dict(phase=phase, elapsed_s=time.monotonic()-started, **fields))

    status("loading", status="running")
    torch.manual_seed(7)
    torch.set_num_threads(2)
    datasets = {role: Sequences(HikingDataset(args.ready, role), include_actions=not args.gru_clean) for role in ("train", "val", "test")}
    print({role: len(data) for role, data in datasets.items()}, flush=True)
    mean, std, prior = datasets["train"].base.training_statistics()
    if args.gru_clean:
        model = SADLHeight(mean, std, prior[..., -23:], .1, .0,
                           align_height=True, height_encoder="cnn", unet_refine=True).cuda()
    else:
        model = CAPHeightModel(mean, std, prior[..., -23:], "cuda").cuda()
    masks = (0,) if args.gru_clean else (0, 50)
    spatial = SpatialHeightAlignment().cuda() if args.spatial_jepa else None
    parameters = list(model.parameters()) + (list(spatial.parameters()) if spatial is not None else [])
    optimizer = torch.optim.Adam(parameters, lr=1e-4)
    loaders = {role: DataLoader(data, batch_size=16, shuffle=role=="train",
                               generator=torch.Generator().manual_seed(7)) for role, data in datasets.items()}
    best = float("inf")
    history = []
    num_batches = len(loaders["train"])
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device="cuda")
        for step, batch in enumerate(loaders["train"]):
            batch = {key: value.cuda() for key, value in batch.items()}
            clean = batch["depth"]
            depth = mask_depth(clean.flatten(0, 1)[:, None], 50, slots=1).reshape_as(clean) if not args.gru_clean and step % 2 == 0 else clean
            if args.gru_clean:
                height = model(depth, batch["state"], all_heights=True)["height_sequence"]
                valid = batch["valid"]
                loss = ((height[valid] - batch["height"][valid]) / model.height_scale).square().mean()
            else:
                output = model(depth, batch["state"], batch["actions"])
                height = output[0]
                loss = model.loss(output, batch, clean)
            if spatial is not None:
                alignment, reg = spatial(height, batch["height"], batch["valid"], .1)
                loss = loss + .1 * alignment + .015 * reg
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 100., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            batches = step + 1
            if batches == 1 or batches % 50 == 0 or batches == num_batches:
                mean_loss = float(total / batches)
                status("training", status="running", epoch=epoch, epochs=args.epochs,
                       epoch_batch=batches, epoch_batches=num_batches, loss=mean_loss)
                print(f"[PROGRESS] epoch={epoch}/{args.epochs} batch={batches}/{num_batches} loss={mean_loss:.5f}", flush=True)
        status("validation", status="running", epoch=epoch, epochs=args.epochs)
        names = [run["name"] for run in datasets["val"].base.runs]
        validation = [score(model, loaders["val"], mask, names)["overall"]["last_mae_cm"] for mask in masks]
        metrics = dict(epoch=epoch, train_loss=float(total / num_batches),
                       clean_mae_cm=validation[0], occluded_mae_cm=validation[1] if len(validation) > 1 else None)
        history.append(metrics)
        write_json(args.output / "history.json", history)
        if np.mean(validation) < best:
            best = np.mean(validation)
            torch.save(dict(model=model.state_dict(), epoch=epoch, spatial_jepa=args.spatial_jepa,
                            spatial=spatial.state_dict() if spatial is not None else None), args.output / "best.pt")
        print(f"[EPOCH] {epoch}/{args.epochs} clean_mae_cm={validation[0]:.4f} "
              f"best_mean_cm={best:.4f}", flush=True)
    status("testing", status="running")
    saved = torch.load(args.output / "best.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    names = [run["name"] for run in datasets["test"].base.runs]
    results = dict(selected_epoch=saved["epoch"], spatial_jepa=args.spatial_jepa,
                   architecture="gru" if args.gru_clean else "rssm", sequence_length=48, update_hz=10, test_sequences=len(datasets["test"]),
                   scores={mask: score(model, loaders["test"], mask, names) for mask in masks})
    write_json(args.output / "results.json", results)
    status("testing", status="complete", selected_epoch=saved["epoch"], results="results.json")


if __name__ == "__main__":
    main()
