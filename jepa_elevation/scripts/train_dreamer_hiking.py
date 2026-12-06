"""Train a source-backed DreamerV3 world model and evaluate matched cold starts."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from jepa_elevation.dreamer_data import DreamerHikingDataset
from jepa_elevation.dreamer_model import DreamerHeightModel, COMMIT, upstream_modules
from jepa_elevation.hiking_data import HikingDataset
from train_jepa import evaluate as region_evaluate, to_device


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class ColdStart(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, depth, state):
        return self.model.reconstruct(depth, state)


@torch.inference_mode()
def sequence_score(model, loader, device):
    model.eval()
    absolute, squared, count = 0., 0., 0
    for batch in loader:
        batch = to_device(batch, device)
        output = model(batch["depth"], batch["state"], batch["action"], batch["done"])
        error = (output["height"][:, -1] - batch["height"][:, -1])[batch["valid"][:, -1]]
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
    return dict(mae_m=absolute / count, rmse_m=(squared / count) ** .5, cells=count,
                scope="last step after sequence context; longer information window than IIT cold-start reference")


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    start = time.monotonic()

    def status(**fields):
        write_json(args.output / "status.json", dict(pid=os.getpid(), device=str(device), elapsed_s=time.monotonic() - start, **fields))

    status(status="running", phase="loading")
    roles = ("train", "val") if args.smoke_steps else ("train", "val", "test")
    sequences = {role: DreamerHikingDataset(args.ready, role, args.sequence_length) for role in roles}
    windows = {role: HikingDataset(args.ready, role) for role in roles}
    mean, std, prior = windows["train"].training_statistics()
    actions = np.concatenate([run["action"][run["sample_valid"]] for run in sequences["train"].runs])
    action_scale = torch.from_numpy(np.maximum(np.abs(actions).max(0), 1.).astype(np.float32))
    residuals = np.concatenate([(run["height"][run["sample_valid"]] - prior.numpy()).reshape(-1)
                                for run in windows["train"].runs])
    height_scale = max(float(residuals.std()), .01)
    model = DreamerHeightModel(mean, std, prior, action_scale, height_scale, device=str(device)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-8)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    source_paths = [Path(__file__).resolve(), ROOT / "jepa_elevation/dreamer_model.py", ROOT / "jepa_elevation/dreamer_data.py",
                    ROOT / "scripts/prepare_hiking_data.py", ROOT / "scripts/train_jepa.py", ROOT / "jepa_elevation/hiking_data.py"]
    config.update(upstream_repo="NM512/dreamerv3-torch", upstream_commit=COMMIT,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
                  ready_manifest_sha256=hashlib.sha256((args.ready / "manifest.json").read_bytes()).hexdigest(),
                  upstream_manifest=json.loads((ROOT / "external/dreamerv3_torch_source/manifest.json").read_text()),
                  sequence_windows={key: len(data) for key, data in sequences.items()},
                  cold_start_windows={key: len(data) for key, data in windows.items()},
                  training="offline 50Hz sequences; 8-frame Hiking observation at every step; outgoing action shifted before RSSM observation",
                  selection="cold-start validation full-map MAE; same eight-frame information as IIT at inference",
                  evaluation="cold-start region metrics primary; warm sequence last-step metrics reported separately",
                  architecture=dict(stoch=32, discrete=32, deter=256, hidden=256, unimix=.01),
                  kl=dict(free_nats=1., dynamics_scale=.5, representation_scale=.1),
                  losses="normalized height MSE + image/state reconstruction + .5 next image/state prediction + balanced KL + symlog two-hot reward NLL + continuation NLL",
                  continuation="1-terminated; truncated resets RSSM but is not environment termination",
                  optimizer=dict(name="Adam", lr=1e-4, eps=1e-8, gradient_clip=100., weight_decay=0),
                  trainable_parameters=sum(p.numel() for p in model.parameters()), height_scale_m=height_scale,
                  torch_version=str(torch.__version__), smoke_only=bool(args.smoke_steps),
                  limitations="offline world model only, no Dreamer actor/critic; sequence training has more temporal supervision than IIT")
    write_json(args.output / "config.json", config)
    for path in source_paths:
        destination = args.output / "source_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    loader = DataLoader(sequences["train"], batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(windows["val"], batch_size=args.batch_size)
    history, best, updates = [], float("inf"), 0
    for epoch in range(1 if args.smoke_steps else args.epochs):
        model.train()
        totals, batches = {}, 0
        iterator = itertools.islice(loader, args.smoke_steps) if args.smoke_steps else loader
        for batch in iterator:
            batch = to_device(batch, device)
            output = model(batch["depth"], batch["state"], batch["action"], batch["done"])
            loss, metrics = model.loss(output, batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite world-model loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 100., error_if_nonfinite=True)
            optimizer.step()
            for key, value in dict(loss=loss.detach(), **metrics).items():
                totals[key] = totals.get(key, 0.) + float(value)
            updates += 1
            batches += 1
            if batches == 1 or batches % 50 == 0:
                status(status="running", phase="training", epoch=epoch + 1, epochs=args.epochs,
                       epoch_batch=batches, epoch_batches=len(loader), updates=updates,
                       train={key: value / batches for key, value in totals.items()})
                print(f"[PROGRESS] epoch={epoch + 1} batch={batches}/{len(loader)} loss={totals['loss'] / batches:.5f} height_mse={totals['height_mse_m2'] / batches:.6f}", flush=True)
        status(status="running", phase="validation", epoch=epoch + 1, epochs=args.epochs, updates=updates)
        val_loader = itertools.islice(validation, 2) if args.smoke_steps else validation
        val = region_evaluate(ColdStart(model), val_loader, prior)
        entry = dict(epoch=epoch + 1, updates=updates, train={key: value / batches for key, value in totals.items()}, validation=val)
        history.append(entry)
        write_json(args.output / "history.json", history)
        if val["all"]["mae_m"] < best:
            best = val["all"]["mae_m"]
            torch.save(dict(model=model.state_dict(), epoch=epoch + 1, config=config), args.output / "best.pt")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1, updates=updates,
                        config=config, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), args.output / "last.pt")
        print(f"[EPOCH] {epoch + 1}/{args.epochs} cold_validation_mae_cm={val['all']['mae_m'] * 100:.4f} best_cm={best * 100:.4f}", flush=True)
    chosen = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(chosen["model"])
    result = dict(smoke_only=bool(args.smoke_steps), selected_epoch=chosen["epoch"], best_validation_mae_m=best,
                  updates=updates, test_evaluated=False, scope="source-backed offline DreamerV3 world model, not a full Dreamer RL reproduction")
    if not args.smoke_steps:
        status(status="running", phase="testing", updates=updates)
        result["test"] = region_evaluate(ColdStart(model), DataLoader(windows["test"], batch_size=args.batch_size), prior)
        result["test_sequence_last"] = sequence_score(model, DataLoader(sequences["test"], batch_size=args.batch_size), device)
        result["test_per_run"] = {}
        for rid, run in enumerate(windows["test"].runs):
            ids = [i for i, (index, _, _) in enumerate(windows["test"].index) if index == rid]
            result["test_per_run"][run["name"]] = region_evaluate(ColdStart(model), DataLoader(Subset(windows["test"], ids), batch_size=args.batch_size), prior)
        result["test_evaluated"] = True
    result["elapsed_s"] = time.monotonic() - start
    write_json(args.output / "results.json", result)
    status(status="complete", selected_epoch=chosen["epoch"], updates=updates, results="results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--sequence_length", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--smoke_steps", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        train(args)
    except BaseException as error:
        write_json(args.output / "status.json", dict(status="failed", error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
