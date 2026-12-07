"""Train WMP-source height adaptation with identical sequence semantics at evaluation."""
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
from torch.utils.data import DataLoader
from jepa_elevation.wmp_data import WMPHikingDataset, WMPHikingSequenceDataset, mask_depth, mask_random_half
from jepa_elevation.wmp_height import WMPHeight, COMMIT
from train_jepa import to_device
from train_baselines import boundary_mask


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def predict(model, batch, zero_action_block, latest_only=False, depth_input=None, *, all_heights=False):
    depth = batch["depth"] if depth_input is None else depth_input
    state = batch["state"]
    if not getattr(model, "uses_action_blocks", True):
        if latest_only:
            depth, state = depth[:, -1:], state[:, -1:]
        return model(depth, state, all_heights=all_heights)
    actions = batch.get("incoming_actions")
    if zero_action_block and actions is not None:
        actions = torch.zeros_like(actions)
    if latest_only:
        depth, state = depth[:, -1:], state[:, -1:]
        if actions is not None:
            actions = actions[:, -1:]
    if all_heights:
        return model(depth, state, actions, all_heights=True)
    return model(depth, state, actions)


@torch.inference_mode()
def evaluate(model, loader, prior, zero_action_block=False, latest_only=False, map_width=None, *, report_coarse=False):
    model.eval()
    device = next(model.parameters()).device
    sums = {}

    def add(group, prediction, batch, select=None):
        masks = dict(all=batch["valid"], current=batch["current"], historical=batch["historical"],
                     unseen=batch["unseen"], boundary=boundary_mask(batch["height"], batch["valid"]),
                     fusion_supported=batch["valid"] & batch["fusion_valid"])
        if not torch.equal(batch["current"].int() + batch["historical"].int() + batch["unseen"].int(), batch["valid"].int()):
            raise RuntimeError("Coverage must partition valid target")
        if prediction.shape[-1] == 23:
            masks["rear"] = batch["valid"] & (torch.arange(batch["valid"].shape[-1], device=device) < 16)
        accum = sums.setdefault(group, {key: [0., 0., 0] for key in masks})
        width = prediction.shape[-1]
        for key, mask in masks.items():
            mask = mask[..., -width:]
            if select is not None:
                mask = mask & select[:, None, None]
            errors = (prediction - batch["height"][..., -width:])[mask]
            accum[key][0] += float(errors.abs().sum())
            accum[key][1] += float(errors.square().sum())
            accum[key][2] += errors.numel()

    for batch in loader:
        batch = to_device(batch, device)
        output = predict(model, batch, zero_action_block, latest_only)
        if not torch.isfinite(output["height"]).all():
            raise RuntimeError("Nonfinite prediction")
        width = map_width or prior.shape[-1]
        height = output["height"][..., -width:]
        add("model", height, batch)
        if report_coarse:
            add("coarse", output["coarse_height"][..., -width:], batch)
        add("prior", prior.to(device)[None, ..., -width:].expand_as(height), batch)
        for rid in batch["run_id"].unique():
            add(f"run_{int(rid)}", height, batch, batch["run_id"] == rid)
    return {group: {key: dict(mae_m=a / n if n else None, rmse_m=(s / n) ** .5 if n else None, cells=n)
                     for key, (a, s, n) in regions.items()} for group, regions in sums.items()}


def masked_batches(loader, percent, *, random_strip=False):
    generator = torch.Generator().manual_seed(611)
    for batch in loader:
        depth = batch["depth"]
        masked = (mask_random_half(depth, generator=generator, percent=percent) if random_strip or percent == 50
                  else mask_depth(depth, percent, slots=depth.shape[1]))
        yield {**batch, "depth": masked}


def train(args):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    def status(**fields):
        write_json(args.output / "status.json", dict(pid=os.getpid(), elapsed_s=time.monotonic() - started,
                                                    device=str(device), **fields))

    status(status="running", phase="loading")
    # Keep test precision unseen until after selection; smoke never loads test.
    dataset_type = WMPHikingSequenceDataset if args.sequence_length else WMPHikingDataset
    datasets = {role: dataset_type(args.ready, role, length=args.sequence_length, supervise_all_steps=args.supervise_all_steps and role == "train", include_action_blocks=not args.latent_jepa) if args.sequence_length else dataset_type(args.ready, role, supervise_all_steps=args.supervise_all_steps and role == "train", include_action_blocks=not args.latent_jepa) for role in ("train", "val")}
    mean, std, prior = datasets["train"].training_statistics()
    residuals = np.concatenate([(r["height"] - prior.numpy())[r["height_valid"] & r["sample_valid"][..., None, None]]
                                for r in datasets["train"].runs])
    height_scale = max(float(residuals.std()), .01)
    prior = prior[..., -args.map_width:].contiguous()
    if args.dpl:
        from jepa_elevation.dpl_baseline import HikingDPL
        model = HikingDPL(mean, std, prior).to(device)
    elif args.latent_jepa:
        from jepa_elevation.sadl_height import SADLHeight
        model = SADLHeight(mean, std, prior, height_scale, args.sadl_weight,
                           recurrent=args.recurrent, demand_weight=args.sigreg_weight,
                           predictive_weight=args.predictive_weight, align_height=args.align_height,
                           height_encoder=args.height_encoder, unet_refine=args.unet_refine,
                           depth_edges=args.depth_edges).to(device)
    else:
        actions = np.concatenate([r["action"][r["sample_valid"]] for r in datasets["train"].runs])
        action_scale = torch.from_numpy(np.abs(actions).max(0).clip(1.).astype(np.float32))
        model = WMPHeight(mean, std, prior, action_scale, height_scale, device=str(device),
                          edge_head=bool(args.edge_weight), rear_from_prior=args.rear_from_prior).to(device)
    prior = model.prior_map.detach().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-8)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    paths = [Path(__file__).resolve(), ROOT / "jepa_elevation/wmp_height.py", ROOT / "jepa_elevation/wmp_data.py",
             ROOT / "jepa_elevation/hiking_data.py", ROOT / "scripts/train_baselines.py",
             ROOT / "scripts/train_jepa.py", ROOT / "tests/test_wmp_height.py"]
    if args.latent_jepa:
        paths.extend([ROOT / "jepa_elevation/sadl_height.py",
                      *sorted(p for p in (ROOT / "external/sadl_source").iterdir() if p.is_file())])
    if args.recurrent == "convlstm":
        paths.extend(ROOT / "external/convlstm_source" / name for name in ("convlstm.py", "LICENSE", "COMMIT"))
    if args.unet_refine:
        from jepa_elevation.iit_baseline import UPSTREAM, UPSTREAM_COMMIT
        paths.append(UPSTREAM / "train/terrain_reconstruction_mlp.py")
        config["refiner_source_commit"] = UPSTREAM_COMMIT
    if args.dpl:
        paths.append(ROOT / "jepa_elevation/dpl_baseline.py")
    config.update(upstream_repo="bytedance/WMP", upstream_commit=COMMIT,
                  upstream_manifest=json.loads((ROOT / "external/wmp_source/manifest.json").read_text()),
                  ready_manifest_sha256=hashlib.sha256((args.ready / "manifest.json").read_bytes()).hexdigest(),
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  input=("latest Hiking image and state with fresh RSSM state" if args.latest_only else
                         "eight Hiking images and state vectors, with state reset at window start"),
                  extra_input=("previous action in body state only" if args.latent_jepa or args.zero_action_block or args.latest_only else
                               "all 35 intervening 50Hz actions (5x29 per transition)"),
                  height_supervision=("eight causally aligned height targets" if args.supervise_all_steps else "last observation only"),
                  auxiliary="source image MSE and symlog proprioception MSE per element, balanced KL free=1,dyn=.5,rep=.1; no reward/continuation or next-history objective",
                  train_occlusion=(
                      "alternating batches, one random half-image strip per window, shared across frames"
                      if args.joint_visibility and args.train_occlude_percent == 50 else
                      f"alternating batches, centered {args.train_occlude_percent}% mask "
                      f"on {'all frames' if args.occlude_all_slots else 'the final three frames'}"
                      if args.train_occlude_percent else "none"),
                  selection=("mean original and occluded validation MAE" if args.joint_visibility else "original-depth validation MAE"),
                  windows={role: len(ds) for role, ds in datasets.items()}, height_scale_m=height_scale,
                  optimizer=dict(lr=1e-4, eps=1e-8, grad_clip=1000),
                  architecture=dict(deter=512, hidden=512, discrete=32, stoch=32, state_mlp_layers=5, state_mlp_units=1024),
                  trainable_parameters=sum(p.numel() for p in model.parameters()),
                  limitations="offline finite-history WMP-source adaptation; no policy/RL; added height decoder and per-element auxiliary normalization; one seed",
                  smoke_only=bool(args.smoke_steps), torch_version=str(torch.__version__))
    if args.latent_jepa:
        config.update(architecture=f"CNN + {args.recurrent.upper()} + linear height readout",
                      auxiliary=("disabled" if args.objective == "height_only" else
                                 "same-timestep predicted-to-true height latent MSE + SIGReg + optional SADL"
                                 if args.align_height else "clean next-frame latent MSE + SIGReg + optional official SADL supply"),
                      sadl_commit=(ROOT / "external/sadl_source/COMMIT").read_text().strip())
    if args.dpl:
        config.update(architecture="DPL-style cross-attention + GRU + conditional U-Net",
                      auxiliary="rough height MSE + refined height L1",
                      extra_input="proprioception with previous action; explicit action blocks unused",
                      limitations="local DPL adaptation; one training seed")
    if args.visibility_curriculum:
        config["train_occlusion"] = "alternating clean and random-strip windows, 25 to 50 percent curriculum"
        config["promotion_relative_mae_gain"] = 0.02
    write_json(args.output / "config.json", config)
    for path in paths:
        destination = args.output / "source_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(datasets["val"], batch_size=args.batch_size)
    updates, best, history = 0, float("inf"), []
    severity = 25 if args.visibility_curriculum else args.train_occlude_percent
    stage_reference = None
    first_epoch = 0
    if args.resume:
        saved = torch.load(args.resume / "last.pt", map_location="cpu", weights_only=False)
        history = json.loads((args.resume / "history.json").read_text())[:saved["epoch"]]
        for key in ("objective", "epochs", "batch_size", "seed", "ready_manifest_sha256", "supervise_all_steps",
                    "align_all_steps", "latent_jepa", "align_height", "unet_refine", "map_width",
                    "train_occlude_percent", "joint_visibility", "occlude_all_slots"):
            if saved["config"].get(key) != config.get(key):
                raise ValueError(f"Resume configuration mismatch: {key}")
        first_epoch, updates = saved["epoch"], saved["updates"]
        if len(history) != first_epoch or args.smoke_steps or args.visibility_curriculum:
            raise ValueError("Resume requires complete epoch history and a fixed training protocol")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        from shutil import copy2
        best = min((row["validation"]["all"]["mae_m"] +
                    row.get("validation_occluded", row["validation"])["all"]["mae_m"]) / 2 for row in history)
        copy2(args.resume / "best.pt", args.output / "best.pt")
        write_json(args.output / "history.json", history)
        # Advance the loader and sampler RNG without loading dataset samples.
        for _ in range(first_epoch):
            torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
            for _ in loader.batch_sampler:
                pass
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"][0], device)
        print(f"[RESUME] epoch={first_epoch} updates={updates}", flush=True)
    for epoch in range(first_epoch, 1 if args.smoke_steps else args.epochs):
        model.train()
        totals, batches = {}, 0
        for batch in (itertools.islice(loader, args.smoke_steps) if args.smoke_steps else loader):
            batch = to_device(batch, device)
            depth_input = None
            if args.visibility_curriculum and updates % 2 == 0:
                depth_input = mask_random_half(batch["depth"], percent=severity)
            elif args.train_occlude_percent and updates % 2 == 0:
                if args.joint_visibility and args.train_occlude_percent == 50:
                    depth_input = mask_random_half(batch["depth"])
                else:
                    depth_input = mask_depth(batch["depth"], args.train_occlude_percent,
                                             slots=(args.sequence_length or 8) if args.occlude_all_slots else 3)
            output = predict(model, batch, args.zero_action_block, args.latest_only, depth_input,
                             all_heights=args.supervise_all_steps)
            loss_options = {"align_all_steps": True} if args.align_all_steps else {}
            loss, detail = model.loss(output, batch, args.objective, **loss_options)
            if args.coarse_mse_weight:
                coarse = output["coarse_height"]
                width = coarse.shape[-1]
                valid = batch["valid"][..., -width:]
                error = (coarse - batch["height"][..., -width:])[valid] / model.height_scale
                coarse_mse = error.square().mean()
                loss = loss + args.coarse_mse_weight * coarse_mse
                detail["coarse_mse_normalized"] = coarse_mse.detach()
            if args.edge_weight:
                valid = batch["valid"]
                labels = boundary_mask(batch["height"], valid)[valid].float()
                logits = model.edge_decoder(output["features"][:, -1:])[:, 0, ..., 0][valid]
                bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
                prob = logits.sigmoid()
                dice_loss = 1 - (2 * (prob * labels).sum() + 1) / (prob.sum() + labels.sum() + 1)
                edge_loss = bce + dice_loss
                loss = loss + args.edge_weight * edge_loss
                detail["edge_loss"] = edge_loss.detach()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1000., error_if_nonfinite=True)
            optimizer.step()
            batches += 1
            updates += 1
            for key, value in dict(loss=loss.detach(), grad_norm=norm.detach(), **detail).items():
                totals[key] = totals.get(key, 0.) + float(value)
            if batches == 1 or batches % 50 == 0:
                status(status="running", phase="training", epoch=epoch + 1, epochs=args.epochs,
                       epoch_batch=batches, epoch_batches=len(loader), updates=updates,
                       train={k: v / batches for k, v in totals.items()})
                print(f"[PROGRESS] {args.objective} epoch={epoch + 1} batch={batches}/{len(loader)} loss={totals['loss']/batches:.5f}", flush=True)
        status(status="running", phase="validation", epoch=epoch + 1, epochs=args.epochs, updates=updates)
        scores = evaluate(model, itertools.islice(validation, 2) if args.smoke_steps else validation, prior,
                          args.zero_action_block, args.latest_only)
        val = scores["model"]
        history.append(dict(epoch=epoch + 1, updates=updates, train={k: v / batches for k, v in totals.items()}, validation=val))
        write_json(args.output / "history.json", history)
        selection_mae = val["all"]["mae_m"]
        if args.joint_visibility:
            batches_masked = masked_batches(validation, args.train_occlude_percent)
            if args.smoke_steps:
                batches_masked = itertools.islice(batches_masked, 2)
            masked = evaluate(model, batches_masked, prior, args.zero_action_block, args.latest_only)["model"]
            history[-1]["validation_occluded"] = masked
            write_json(args.output / "history.json", history)
            selection_mae = (selection_mae + masked["all"]["mae_m"]) / 2
            print(f"[VALIDATION] occluded_mae_cm={100 * masked['all']['mae_m']:.4f}", flush=True)
        if args.visibility_curriculum:
            stage_metrics = masked if severity == 50 else evaluate(
                model, itertools.islice(masked_batches(validation, severity, random_strip=True), 2)
                if args.smoke_steps else masked_batches(validation, severity, random_strip=True),
                prior, args.zero_action_block, args.latest_only,
            )["model"]
            stage_mae = stage_metrics["all"]["mae_m"]
            history[-1].update(train_occlusion_percent=severity, curriculum_mae_m=stage_mae)
            if stage_reference is None:
                stage_reference = stage_mae
            elif severity == 25 and stage_mae <= 0.98 * stage_reference:
                severity = 50
            history[-1]["next_occlusion_percent"] = severity
            write_json(args.output / "history.json", history)
        if selection_mae < best:
            best = selection_mae
            torch.save(dict(model=model.state_dict(), config=config, epoch=epoch + 1), args.output / "best.pt")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                        epoch=epoch + 1, updates=updates, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), args.output / "last.pt")
        print(f"[EPOCH] {epoch + 1}/{args.epochs} validation_mae_cm={100*val['all']['mae_m']:.4f} best_cm={100*best:.4f}", flush=True)
    chosen = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(chosen["model"])
    result = dict(selected_epoch=chosen["epoch"], updates=updates, best_validation_mae_m=best,
                  smoke_only=bool(args.smoke_steps), test_evaluated=False)
    if not args.smoke_steps:
        status(status="running", phase="testing", updates=updates)
        test = (WMPHikingSequenceDataset(args.ready, "test", length=args.sequence_length, include_action_blocks=not args.latent_jepa) if args.sequence_length else WMPHikingDataset(args.ready, "test", include_action_blocks=not args.latent_jepa))
        scores = evaluate(model, DataLoader(test, batch_size=args.batch_size), prior, args.zero_action_block, args.latest_only,
                          report_coarse=bool(args.coarse_mse_weight))
        if args.coarse_mse_weight:
            result["test_coarse"] = scores["coarse"]
        result.update(test=scores["model"], test_prior=scores["prior"], test_evaluated=True, test_windows=len(test),
                      test_per_run={run["name"]: scores[f"run_{rid}"] for rid, run in enumerate(test.runs)})
        if args.joint_visibility:
            masked = evaluate(model, masked_batches(DataLoader(test, batch_size=args.batch_size),
                              args.train_occlude_percent), prior, args.zero_action_block, args.latest_only)
            result["test_occluded"] = masked["model"]
            result["test_occluded_per_run"] = {run["name"]: masked[f"run_{rid}"] for rid, run in enumerate(test.runs)}
    result["elapsed_s"] = time.monotonic() - started
    write_json(args.output / "results.json", result)
    status(status="complete", selected_epoch=chosen["epoch"], updates=updates, results="results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objective", choices=("world_model", "height_only"), default="world_model")
    parser.add_argument("--resume", type=Path, help="Resume from a run directory into a new output directory.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke_steps", type=int, default=0)
    parser.add_argument("--zero-action-block", action="store_true")
    parser.add_argument("--latest-only", action="store_true", help="Read only the latest observation with fresh RSSM state.")
    parser.add_argument("--sequence-length", type=int, default=0)
    parser.add_argument("--visibility-curriculum", action="store_true", help="Advance from 25 to 50 percent after a 2 percent validation MAE improvement.")
    parser.add_argument("--joint-visibility", action="store_true", help="Select one checkpoint by mean original and occluded validation MAE.")
    parser.add_argument("--occlude-all-slots", action="store_true")
    parser.add_argument("--coarse-mse-weight", type=float, default=0.)
    parser.add_argument("--edge-weight", type=float, default=0.)
    parser.add_argument("--train-occlude-percent", type=int, choices=(0, 25, 50, 100), default=0)
    parser.add_argument("--map-width", type=int, choices=(23, 33), default=33)
    parser.add_argument("--supervise-all-steps", action="store_true")
    parser.add_argument("--rear-from-prior", action="store_true")
    parser.add_argument("--latent-jepa", action="store_true")
    parser.add_argument("--sigreg-weight", type=float, default=.01)
    parser.add_argument("--predictive-weight", type=float, default=.1)
    parser.add_argument("--sadl-weight", type=float, default=0.)
    parser.add_argument("--recurrent", choices=("gru", "lstm", "convlstm"), default="gru")
    parser.add_argument("--align-all-steps", action="store_true")
    parser.add_argument("--align-height", action="store_true")
    parser.add_argument("--height-encoder", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--unet-refine", action="store_true")
    parser.add_argument("--dpl", action="store_true")
    parser.add_argument("--depth-edges", action="store_true")
    args = parser.parse_args()
    if args.visibility_curriculum and not (args.joint_visibility and args.train_occlude_percent == 50):
        parser.error("--visibility-curriculum requires --joint-visibility and --train-occlude-percent 50")
    if args.joint_visibility and not (args.occlude_all_slots and args.train_occlude_percent):
        parser.error("--joint-visibility requires full-window occlusion during training")
    if args.occlude_all_slots and not args.train_occlude_percent:
        parser.error("--occlude-all-slots requires --train-occlude-percent")
    if not np.isfinite(args.coarse_mse_weight) or args.coarse_mse_weight < 0:
        parser.error("--coarse-mse-weight must be finite and nonnegative")
    if args.coarse_mse_weight and not args.unet_refine:
        parser.error("--coarse-mse-weight requires --unet-refine")
    if args.depth_edges and not args.unet_refine:
        parser.error("--depth-edges requires --unet-refine")
    if args.dpl and (args.latent_jepa or args.supervise_all_steps or args.latest_only or args.edge_weight or args.rear_from_prior):
        parser.error("--dpl requires the standard eight-frame input and final-height supervision")
    if args.unet_refine and not args.align_height:
        parser.error("--unet-refine requires --align-height")
    if args.height_encoder == "cnn" and not args.align_height:
        parser.error("--height-encoder cnn requires --align-height")
    if args.align_all_steps and not (args.align_height and args.supervise_all_steps and args.objective == "world_model"):
        parser.error("--align-all-steps requires --align-height and --supervise-all-steps with world_model")
    if args.align_height and (not args.latent_jepa or args.latest_only):
        parser.error("--align-height requires --latent-jepa and the full depth window")
    if args.recurrent != "gru" and not args.latent_jepa:
        parser.error("--recurrent lstm/convlstm requires --latent-jepa")
    if args.latent_jepa and (args.edge_weight or args.rear_from_prior or (args.objective == "height_only" and not args.align_height)):
        parser.error("--latent-jepa excludes the legacy edge/prior options and requires --align-height for height_only")
    if not np.isfinite(args.sadl_weight) or not np.isfinite(args.sigreg_weight) or not np.isfinite(args.predictive_weight) or args.sigreg_weight < 0 or args.predictive_weight < 0 or args.sadl_weight < 0 or (args.sadl_weight and not args.latent_jepa):
        parser.error("--sadl-weight requires --latent-jepa and a finite nonnegative value")
    if args.supervise_all_steps and args.latest_only:
        parser.error("Stepwise supervision requires the multi-frame input")
    if args.map_width != 33 and args.edge_weight:
        parser.error("Reduced map width is incompatible with the edge head training option")
    if args.train_occlude_percent and args.objective != "world_model" and not args.align_height:
        parser.error("--train-occlude-percent requires --objective world_model")
    if not np.isfinite(args.edge_weight) or args.edge_weight < 0 or (args.edge_weight and args.objective != "height_only"):
        parser.error("--edge-weight requires a finite nonnegative value and height_only supervision")
    if args.latest_only and args.objective != "height_only":
        parser.error("--latest-only requires --objective height_only")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        train(args)
    except BaseException as error:
        write_json(args.output / "status.json", dict(status="failed", error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
