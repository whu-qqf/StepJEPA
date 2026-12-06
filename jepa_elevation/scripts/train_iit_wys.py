"""Train IIT's source network under the frozen WYS JEPA task protocol."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from jepa_elevation.data import SequenceDataset, load_split_spec
from jepa_elevation.iit_baseline import IITWYSReconstructor, verify_upstream
from train_jepa import evaluate, to_device


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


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
    started = time.monotonic()

    def status(**fields):
        save_json(args.output / "status.json", {"pid": os.getpid(), "device": str(device),
                  "elapsed_s": time.monotonic() - started, **fields})

    status(status="running", phase="data_verification")
    reference = json.loads((args.reference / "config.json").read_text())
    for name in ("epochs", "batch_size", "seed"):
        if getattr(args, name) != reference[name]:
            raise ValueError(f"Protocol differs from JEPA reference: {name}")
    # Existing JEPA results can be reused only with unchanged data and evaluation code.
    for name in ("jepa_elevation/data.py", "scripts/train_jepa.py", "jepa_elevation/official_vjepa.py"):
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != reference["source_sha256"][name]:
            raise ValueError(f"Reference code has changed: {name}")
    checked = load_split_spec(args.splits)
    if checked[2] != reference["fingerprints"]:
        raise ValueError("Data fingerprints differ from the existing JEPA experiment")
    names = ("train", "val") if args.smoke_steps else ("train", "val", "test")
    datasets = {name: SequenceDataset(args.splits, name, checked=checked, coverage_dir=args.coverage) for name in names}
    for name, dataset in datasets.items():
        if len(dataset) != reference["windows"][name]:
            raise ValueError(f"Window count mismatch in {name}")
    mean, std, prior = datasets["train"].training_statistics()
    old = torch.load(args.reference / "official_jepa.pt", map_location="cpu", weights_only=False)["model"]
    for name, value in (("state_mean", mean), ("state_std", std), ("prior", prior)):
        if not torch.equal(value, old[name]):
            raise ValueError(f"Training-only normalization/prior differs from JEPA: {name}")
    model = IITWYSReconstructor(mean, std, prior).to(device)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    source_paths = [Path(__file__).resolve(), ROOT / "scripts/report_iit_wys.py", ROOT / "jepa_elevation/iit_baseline.py", ROOT / "jepa_elevation/data.py",
                    ROOT / "scripts/train_jepa.py", ROOT / "scripts/train_baselines.py",
                    ROOT / "external/sensors2heightmap-isaaclab_source/train/terrain_reconstruction_mlp.py"]
    config.update(upstream_commit=verify_upstream(), model_config=model.model_config,
        model_class=type(model.model).__module__ + "." + type(model.model).__name__,
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
        fingerprints=checked[2], windows={name: len(dataset) for name, dataset in datasets.items()},
        input="same eight depth+validity frames and 99 state channels as archived JEPA; no absolute pose/GT input",
        output_convention="positive relative ground elevation [m], [B,Y=21,X=33], 5cm cells, fixed training-map prior",
        history="0.7s; GRU hidden state starts from zero on every eight-frame window",
        loss="valid-cell final refined height MSE; same task loss as JEPA, no native rough/relief auxiliary loss",
        optimizer={"name": "AdamW", "lr": 3e-4, "weight_decay": .04, "gradient_clip": 1., "schedule": "constant"},
        checkpoint_selection="validation all-region MAE only", torch_version=str(torch.__version__),
        device_name=torch.cuda.get_device_name(device), deterministic=True, tf32=False,
        weights="random initialization; no Go2 pretrained checkpoint", adapted_baseline=True,
        deterministic_pool="original adaptive-average pool on CPU; encoded features copied with autograd; all trainable modules on CUDA",
        full_native_reproduction=False, smoke_only=bool(args.smoke_steps),
        coverage_sha256=hashlib.sha256((args.coverage / "manifest.json").read_bytes()).hexdigest(),
        reference_config_sha256=hashlib.sha256((args.reference / "config.json").read_bytes()).hexdigest())
    save_json(args.output / "config.json", config)
    shutil.copy2(args.splits, args.output / "splits.json")
    for path in source_paths:
        target = args.output / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.04)
    loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(datasets["val"], batch_size=args.batch_size)
    history, best, updates = [], float("inf"), 0
    for epoch in range(1 if args.smoke_steps else args.epochs):
        model.train()
        squared_error, cells, batches = 0., 0, 0
        iterator = itertools.islice(loader, args.smoke_steps) if args.smoke_steps else loader
        for batch in iterator:
            batch = to_device(batch, device)
            prediction = model(batch["depth"], batch["state"])
            error = (prediction - batch["height"])[batch["valid"]]
            loss = error.square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                raise RuntimeError("Nonfinite training gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            squared_error += float(error.detach().square().sum())
            cells += error.numel()
            updates += 1
            batches += 1
            if batches == 1 or batches % 50 == 0:
                status(status="running", phase="training", epoch=epoch + 1, epochs=args.epochs,
                       epoch_batch=batches, epoch_batches=len(loader), updates=updates,
                       train_mse_m2=squared_error / cells)
                print(f"[PROGRESS] epoch={epoch + 1} batch={batches}/{len(loader)} mse={squared_error / cells:.6f}", flush=True)
        status(status="running", phase="validation", epoch=epoch + 1, epochs=args.epochs, updates=updates)
        val_iterator = itertools.islice(validation, 2) if args.smoke_steps else validation
        metrics = evaluate(model, val_iterator, prior)
        history.append({"epoch": epoch + 1, "updates": updates, "train_mse_m2": squared_error / cells, "validation": metrics})
        save_json(args.output / "history.json", history)
        if metrics["all"]["mae_m"] < best:
            best = metrics["all"]["mae_m"]
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "config": config}, args.output / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1,
                    "updates": updates, "config": config}, args.output / "last.pt")
        print(f"[EPOCH] {epoch + 1}/{args.epochs} validation_mae_cm={metrics['all']['mae_m'] * 100:.4f} best_cm={best * 100:.4f}", flush=True)
    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    result = {"smoke_only": bool(args.smoke_steps), "selected_epoch": checkpoint["epoch"],
              "updates": updates, "best_validation_mae_m": best, "test_evaluated": False,
              "parameters_finite": all(bool(torch.isfinite(p).all()) for p in model.parameters())}
    if not args.smoke_steps:
        status(status="running", phase="testing", updates=updates)
        result["test"] = evaluate(model, DataLoader(datasets["test"], batch_size=args.batch_size), prior)
        result["test_per_run"] = {}
        for rid, run in enumerate(datasets["test"].runs):
            indices = [i for i, (run_id, _, _) in enumerate(datasets["test"].index) if run_id == rid]
            result["test_per_run"][run["name"]] = evaluate(model, DataLoader(Subset(datasets["test"], indices), batch_size=args.batch_size), prior)
        reference_result = json.loads((args.reference / "results.json").read_text())
        for name, reference_model in reference_result["models"].items():
            if reference_model["updates"] != updates:
                raise ValueError(f"Update budget mismatch: {name}")
            for region, metric in reference_model["test"].items():
                if metric["cells"] != result["test"][region]["cells"]:
                    raise ValueError(f"Test cell mismatch: {name}/{region}")
        result["test_evaluated"] = True
    result.update(elapsed_s=time.monotonic() - started,
                  interpretation="IIT source architecture adapted to matched WYS task; one-seed task comparison, not an isolated JEPA-loss ablation")
    if device.type == "cuda":
        result["peak_gpu_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    save_json(args.output / "results.json", result)
    if not args.smoke_steps:
        status(status="running", phase="reporting", updates=updates)
        from report_iit_wys import report
        report(args.output, args.reference, str(device))
    status(status="complete", selected_epoch=checkpoint["epoch"], updates=updates, results="results.json")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=ROOT / "artifacts/baseline_v1/splits.json")
    parser.add_argument("--coverage", type=Path, default=ROOT / "artifacts/coverage_v1")
    parser.add_argument("--reference", type=Path, default=ROOT / "experiments/official_depth_full_v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--smoke_steps", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.smoke_steps < 0:
        parser.error("Invalid training budget")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        train(args)
    except BaseException as error:
        save_json(args.output / "status.json", {"status": "failed", "pid": os.getpid(),
                  "error": str(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
