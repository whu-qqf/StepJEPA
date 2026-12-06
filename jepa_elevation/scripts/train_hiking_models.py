"""Train matched source ViT control, JEPA and IIT baselines on Hiking images."""

import argparse
import copy
import hashlib
import itertools
import json
import os
import re
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from jepa_elevation.hiking_data import HikingDataset, OFFSETS
from jepa_elevation.wmp_data import WMPHikingDataset
from jepa_elevation.hiking_models import HikingBlockMasks, HikingIIT, HikingJEPA
from train_jepa import evaluate, to_device


class ActionMatchedDataset(WMPHikingDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["state"] = torch.cat((sample["state"], sample["incoming_actions"].flatten(1)), dim=-1)
        return sample

    def training_statistics(self):
        mean, std, prior = super().training_statistics()
        actions = np.concatenate([run["action"][run["sample_valid"]] for run in self.runs])
        scale = torch.from_numpy(np.abs(actions).max(0).clip(1.).astype(np.float32))
        return torch.cat((mean, torch.zeros(145))), torch.cat((std, scale.repeat(5))), prior


class IITProprioDataset(HikingDataset):
    """Five control-rate readings per camera slot, in the upstream field order."""

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        rid, t, env = self.index[index]
        run = self.runs[rid]
        slots = t - OFFSETS
        indices = slots[:, None] - np.arange(4, -1, -1)
        safe = indices.clip(min=0)
        valid = ((indices >= 0) & run["sample_valid"][safe, env]
                 & (run["episode_id"][safe, env] == run["episode_id"][slots, env, None]))
        state = run["state"][safe, env, 3:67].copy()
        state[..., 6:35] -= self.default_joint_pos
        state[~valid] = 0
        sample["state"] = torch.from_numpy(state.reshape(len(slots), -1))
        return sample

    def __init__(self, ready, split, default_joint_pos):
        super().__init__(ready, split)
        self.default_joint_pos = default_joint_pos


def iit_default_joint_pos(ready):
    raw = ready.parent / ready.name.replace("_ready", "_raw")
    manifest = json.loads((raw / "slope_s411/manifest.json").read_text())
    names = manifest["joint_names"]
    offsets = {".*_hip_pitch_joint": -.18, ".*_knee_joint": .40,
               ".*_ankle_pitch_joint": -.22, ".*_elbow_joint": .6,
               "left_shoulder_roll_joint": .2, "right_shoulder_roll_joint": -.2,
               ".*_shoulder_pitch_joint": .2}
    if len(names) != 29:
        raise ValueError("Expected 29 G1 joints")
    return np.array([next((v for pattern, v in offsets.items() if re.fullmatch(pattern, n)), 0.)
                     for n in names], dtype=np.float32)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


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
        write_json(args.output / "status.json", dict(pid=os.getpid(), device=str(device), elapsed_s=time.monotonic() - started, **fields))

    status(status="running", phase="loading")
    splits = ("train", "val") if args.smoke_steps else ("train", "val", "test")
    dataset = ActionMatchedDataset if args.match_actions else HikingDataset
    if args.iit_author_inputs:
        defaults = iit_default_joint_pos(args.ready)
        datasets = {split: IITProprioDataset(args.ready, split, defaults) for split in splits}
        # The source proprio encoder applies its own LayerNorm.
        mean, std, prior = torch.zeros(320), torch.ones(320), torch.zeros(21, 33)
    else:
        datasets = {split: dataset(args.ready, split) for split in splits}
        mean, std, prior = datasets["train"].training_statistics()
    if any(name != "iit" for name in args.models):
        initial = HikingJEPA(mean, std, prior)
        initial_state = copy.deepcopy(initial.state_dict())
    source = [Path(__file__).resolve(), ROOT / "scripts/report_hiking_experiment.py", ROOT / "jepa_elevation/hiking_models.py",
              ROOT / "jepa_elevation/hiking_data.py", ROOT / "jepa_elevation/official_vjepa.py", ROOT / "jepa_elevation/iit_baseline.py",
              ROOT / "scripts/train_jepa.py", ROOT / "scripts/train_baselines.py"]
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(input_shape=[8, 1, 18, 32], state_shape=[8, len(mean)], map_shape=[21, 33], map_resolution_m=.05,
                  windows={split: len(data) for split, data in datasets.items()}, fingerprints=datasets["train"].fingerprints,
                  input="Recorded Hiking crop/blur/normalization/delay; one channel, no repeat processing or privileged camera poses",
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source},
                  ready_manifest_sha256=hashlib.sha256((args.ready / "manifest.json").read_bytes()).hexdigest(),
                  optimizer=dict(name="AdamW", lr=3e-4, weight_decay=.04, gradient_clip=1., schedule="constant"),
                  objective="valid-cell final height MSE; JEPA adds .01*(masked L1+.5*distance-weighted visible L1)",
                  selection="validation all-region MAE only", torch_version=str(torch.__version__), deterministic=True,
                  source_jepa_commit="204698b45b3712590f06245fbfba32d3be539812",
                  source_iit_commit="496830427454b224619d41795559043c610c036c", smoke_only=bool(args.smoke_steps))
    if args.iit_author_inputs:
        config.update(proprio_history=5, proprio_stride_control_steps=1,
                      proprio_fields=["angular_velocity", "projected_gravity", "relative_joint_position", "joint_velocity"],
                      default_joint_pos_rad=defaults.tolist(),
                      objective="rough and refined normalized height L1 with upstream relief weighting",
                      optimizer=dict(name="AdamW", lr=3e-4, weight_decay=1e-4, gradient_clip=1., schedule="cosine"))
        targets = np.concatenate([run["height"][run["height_valid"] & run["sample_valid"][..., None, None]]
                                  for run in datasets["train"].runs])
        config["target_std_m"] = float(targets.std())
        config["target_mean_m"] = float(targets.mean())
    write_json(args.output / "config.json", config)
    for path in source:
        destination = args.output / "source_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    validation = DataLoader(datasets["val"], batch_size=args.batch_size)
    results = dict(smoke_only=bool(args.smoke_steps), test_evaluated=False, models={})
    for name in args.models:
        torch.manual_seed(args.seed)
        model = (HikingIIT(mean, std, prior) if name == "iit" else HikingJEPA(mean, std, prior)).to(device)
        if args.iit_author_inputs:
            model.prior.fill_(config["target_mean_m"])
            model.output_scale = config["target_std_m"]
        if name != "iit":
            model.load_state_dict(initial_state)
        masks = HikingBlockMasks()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4 if args.iit_author_inputs else .04)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=3e-6)
                     if args.iit_author_inputs else None)
        loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))
        history, best, updates = [], float("inf"), 0
        weight = .01 if name == "jepa" else 0.
        for epoch in range(1 if args.smoke_steps else args.epochs):
            model.train()
            totals = dict(mse=0., masked=0., visible=0.)
            batches = 0
            iterator = itertools.islice(loader, args.smoke_steps) if args.smoke_steps else loader
            for batch in iterator:
                batch = to_device(batch, device)
                if name == "iit":
                    rough, prediction = model.training_outputs(batch["depth"], batch["state"])
                    auxiliary = prediction.new_zeros(())
                    detail = dict(masked_loss=auxiliary, context_loss=auxiliary)
                else:
                    prediction, auxiliary, detail = model.training_outputs(batch["depth"], batch["state"], masks(len(batch["depth"]), device))
                mse = (prediction - batch["height"])[batch["valid"]].square().mean()
                loss = mse + weight * auxiliary
                if args.iit_author_inputs:
                    target, valid = batch["height"], batch["valid"]
                    # The source footprint is 3×5 cells centered on an 11×11 map.
                    # Use the corresponding center on the 21×33 Hiking grid.
                    floor = target[:, 9:12, 14:19].detach().cpu().flatten(1).median(dim=1).values.to(device)
                    weights = (1 + 2 * ((target - floor[:, None, None]).abs() > .04))[valid]
                    residual = ((rough - target).abs() + (prediction - target).abs())[valid]
                    loss = (residual * weights).sum() / (weights.sum() * model.output_scale)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                    raise RuntimeError("Nonfinite gradients")
                if name != "iit" and any(p.grad is not None for p in model.target_encoder.parameters()):
                    raise RuntimeError("Teacher has gradients")
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                if name != "iit":
                    model.update_teacher(.99925)
                totals["mse"] += float(mse.detach())
                totals["masked"] += float(detail["masked_loss"].detach())
                totals["visible"] += float(detail["context_loss"].detach())
                updates += 1
                batches += 1
                if batches == 1 or batches % 50 == 0:
                    status(status="running", phase="training", model=name, epoch=epoch + 1, epochs=args.epochs,
                           epoch_batch=batches, epoch_batches=len(loader), updates=updates,
                           train_height_mse_m2=totals["mse"] / batches)
                    print(f"[PROGRESS] {name} epoch={epoch + 1} batch={batches}/{len(loader)} mse={totals['mse'] / batches:.6f}", flush=True)
            if scheduler is not None:
                scheduler.step()
            status(status="running", phase="validation", model=name, epoch=epoch + 1, epochs=args.epochs, updates=updates)
            iterator = itertools.islice(validation, 2) if args.smoke_steps else validation
            metrics = evaluate(model, iterator, prior)
            history.append(dict(epoch=epoch + 1, updates=updates, train_height_mse_m2=totals["mse"] / batches,
                                masked_l1=totals["masked"] / batches, visible_l1=totals["visible"] / batches, validation=metrics))
            write_json(args.output / f"{name}_history.json", history)
            if metrics["all"]["mae_m"] < best:
                best = metrics["all"]["mae_m"]
                torch.save(dict(model=model.state_dict(), epoch=epoch + 1, config=config, name=name), args.output / f"{name}.pt")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1, updates=updates,
                            config=config, name=name), args.output / f"{name}_last.pt")
            print(f"[EPOCH] {name} {epoch + 1}/{args.epochs} validation_mae_cm={metrics['all']['mae_m'] * 100:.4f} best_cm={best * 100:.4f}", flush=True)
        selected = torch.load(args.output / f"{name}.pt", map_location=device, weights_only=False)
        model.load_state_dict(selected["model"])
        result = dict(updates=updates, selected_epoch=selected["epoch"], best_validation_mae_m=best,
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      parameters_finite=all(bool(torch.isfinite(p).all()) for p in model.parameters()))
        if not args.smoke_steps:
            status(status="running", phase="testing", model=name, updates=updates)
            result["test"] = evaluate(model, DataLoader(datasets["test"], batch_size=args.batch_size), prior)
            result["test_per_run"] = {}
            for rid, run in enumerate(datasets["test"].runs):
                ids = [i for i, (run_id, _, _) in enumerate(datasets["test"].index) if run_id == rid]
                result["test_per_run"][run["name"]] = evaluate(model, DataLoader(Subset(datasets["test"], ids), batch_size=args.batch_size), prior)
            results["test_evaluated"] = True
        results["models"][name] = result
        write_json(args.output / "partial_results.json", results)
    results.update(elapsed_s=time.monotonic() - started, interpretation="New Hiking camera data; same task and update budget across models; one training seed")
    write_json(args.output / "results.json", results)
    if not args.smoke_steps:
        from report_hiking_experiment import report
        status(status="running", phase="reporting")
        report(args.output)
    status(status="complete", models=list(results["models"]), results="results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--models", nargs="+", choices=("control", "jepa", "iit"), default=["control", "jepa", "iit"])
    parser.add_argument("--smoke_steps", type=int, default=0)
    parser.add_argument("--match-actions", action="store_true")
    parser.add_argument("--iit-author-inputs", action="store_true")
    args = parser.parse_args()
    if args.iit_author_inputs and (args.models != ["iit"] or args.match_actions):
        parser.error("--iit-author-inputs requires --models iit without --match-actions")
    if args.match_actions and args.models != ["iit"]:
        parser.error("--match-actions requires --models iit")
    if min(args.epochs, args.batch_size) < 1 or args.smoke_steps < 0:
        parser.error("Invalid training budget")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        train(args)
    except BaseException as error:
        write_json(args.output / "status.json", dict(status="failed", error=str(error), traceback=traceback.format_exc(), pid=os.getpid()))
        raise


if __name__ == "__main__":
    main()
