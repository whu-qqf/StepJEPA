"""Train map completion on causal EMC outputs and score common WYS windows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa_elevation.iit_baseline import verify_upstream


def load_run(output, ready, mask, run):
    with np.load(output / str(mask) / f"{run}.npz") as cache, np.load(ready / f"{run}.npz") as data:
        t, env = cache["index"].T
        return tuple(torch.from_numpy(value) for value in
                     (cache["maps"], data["height"][t, env, :, -23:], data["height_valid"][t, env, :, -23:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jepa", action="store_true")
    parser.add_argument("--hiking-depth", action="store_true")
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(2)
    verify_upstream()
    from terrain_reconstruction_mlp import ConditionalUNetRefiner

    root = Path("experiments/wys_six_gap")
    output = args.output or root / ("emc_unet_hiking" if args.hiking_depth else "emc_unet")
    ready = args.ready or Path("/dev/shm/wys_six_gap/ready")
    splits = json.loads((ready / "manifest.json").read_text())["runs"]
    prior = torch.load(root / "elev_jepa/best.pt", map_location="cpu", weights_only=True)["model"]["prior_map"].cuda()
    model = ConditionalUNetRefiner(2, 16).cuda()
    run_dir = output / "jepa" if args.jepa else output
    run_dir.mkdir(exist_ok=True)
    parameters = list(model.parameters())
    loader_rng = torch.get_rng_state()
    if args.jepa:
        from external.sadl_source.module import SIGReg
        from torch import nn

        encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
        ).cuda()
        projector = nn.Sequential(nn.Linear(32, 64), nn.BatchNorm1d(64)).cuda()
        predictor = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64)).cuda()
        sigreg = SIGReg(num_proj=128).cuda()
        parameters += list(encoder.parameters()) + list(projector.parameters()) + list(predictor.parameters())

        def alignment(prediction, target, valid):
            normalized = (torch.cat((prediction, target)) - prior) / height_scale
            mask = torch.cat((valid, valid))
            features = encoder(torch.stack((torch.where(mask, normalized, 0), mask), dim=1))
            tokens = features.flatten(2).transpose(1, 2)
            projected = projector(tokens.flatten(0, 1)).reshape(*tokens.shape[:2], -1)
            predicted, reference = projected.chunk(2)
            return (0.1 * torch.nn.functional.mse_loss(predictor(predicted), reference.detach())
                    + 0.015 * sigreg(reference.transpose(0, 1)))

    optimizer = torch.optim.Adam(parameters, lr=1e-3)

    def predict(maps):
        observed = torch.isfinite(maps)
        centered = torch.where(observed, maps - prior, 0)
        correction = model(torch.stack((centered, observed.to(maps.dtype)), dim=1))[:, 0]
        return torch.where(observed, maps, prior + correction)

    @torch.inference_mode()
    def score(loader):
        model.eval()
        error = baseline = count = 0
        for maps, target, valid in loader:
            maps, target, valid = maps.cuda(), target.cuda(), valid.cuda()
            error += (predict(maps) - target)[valid].abs().sum().item()
            baseline += (torch.where(torch.isfinite(maps), maps, prior) - target)[valid].abs().sum().item()
            count += valid.sum().item()
        return dict(cells=count, unet_mae_cm=100*error/count, emc_mae_cm=100*baseline/count)

    def loader(split, shuffle=False):
        runs = [load_run(output, ready, mask, run) for mask in (0, 50) for run in splits[split]]
        return DataLoader(TensorDataset(*(torch.cat(field) for field in zip(*runs))), batch_size=128, shuffle=shuffle)

    torch.set_rng_state(loader_rng)
    train, val = loader("train", True), loader("val")
    if args.jepa:
        _, target, valid = train.dataset.tensors
        height_scale = (target - prior.cpu())[valid].std().clamp_min(.01).item()
    best = float("inf")
    for epoch in range(1, 9):
        model.train()
        for maps, target, valid in train:
            maps, target, valid = maps.cuda(), target.cuda(), valid.cuda()
            missing = valid & ~torch.isfinite(maps)
            prediction = predict(maps)
            if not missing.any():
                continue
            loss = (prediction - target)[missing].abs().mean()
            if args.jepa:
                loss = loss + alignment(prediction, target, valid)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite completion loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        metrics = score(val)
        print(epoch, metrics, flush=True)
        if metrics["unet_mae_cm"] < best:
            best = metrics["unet_mae_cm"]
            torch.save(dict(model=model.state_dict(), epoch=epoch, hiking_depth=args.hiking_depth, jepa=args.jepa), run_dir / "best.pt")
    checkpoint = torch.load(run_dir / "best.pt", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    results = {}
    for mask in (0, 50):
        runs = {run: score(DataLoader(TensorDataset(*load_run(output, ready, mask, run)), batch_size=128))
                for run in splits["test"]}
        count = sum(v["cells"] for v in runs.values())
        overall = {key: sum(v[key]*v["cells"] for v in runs.values())/count
                   for key in ("unet_mae_cm", "emc_mae_cm")}
        if args.ready is None:
            reference = json.loads((root / f"emc_matched_{mask}.json").read_text())["overall"]["full"]
            assert count == reference["valid_cells"]
            if not args.hiking_depth:
                assert abs(overall["emc_mae_cm"] - reference["mae_cm"]) < .01
        results[mask] = dict(overall=overall, per_run=runs, cells=count)
        print(mask, overall, flush=True)
    (run_dir / "results.json").write_text(json.dumps(dict(windows=sum(len(load_run(output, ready, 0, run)[0]) for run in splits["test"]), selected_epoch=checkpoint["epoch"],
                                                         scores=results, jepa=args.jepa, hiking_depth=args.hiking_depth,
                                                         alignment_weights={"mse": .1, "sigreg": .015} if args.jepa else None), indent=2) + "\n")


if __name__ == "__main__":
    main()
