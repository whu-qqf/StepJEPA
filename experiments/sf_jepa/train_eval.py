"""Training, loss/gradient calibration, ONNX verification, and evaluation pipeline for SF-JEPA."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from .dct2d import GRID_H, GRID_W, SpatialDCT2D, fill_invalid_smooth
from .dataset_cache import CachedSFDataset, bev_for, mask_random_half, verify_split_isolation
from .metrics import benchmark_latency_and_memory, count_inference_params_and_macs, evaluate_fast_val, evaluate_full_metrics
from .models import BEVInferenceWrapper, LOW, HIGH, LossWeights, SFJEPAModel
from .test_sf_jepa import TRT_SUPPORTED_OPS
from .visualize import generate_all_visualizations

BASELINE_PT = Path("/workspace/StepJEPA/deploy/stepjepa/weights/bev_sru_checkpoint.pt")
BASELINE_ONNX = Path("/workspace/superlocomotion/migrated_workspace/bev_full_no_fpm_3000_3000/evaluation/onnx_cpu/bev_sru.onnx")
EXPECTED_PT_SHA256 = "7bf75094e9a35b7f2e18ef8956ca9ceb0ce5b9dfe775cc8e5371e7ea1d4427e3"
EXPECTED_ONNX_SHA256 = "010763d3b172ab37abfd193880e131110a0ed46410ae1320ced936b84ff64d2a"
FORBIDDEN_GPU_UUID = "GPU-9601a4b8-9c13-cea8-f208-f5898c43c76b"


def check_gpu_safety(device: torch.device) -> dict[str, str]:
    if device.type != "cuda":
        return {"device": str(device), "uuid": "cpu", "name": "cpu"}
    import subprocess
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    # Respect CUDA_VISIBLE_DEVICES mapping via torch.cuda.get_device_properties
    props = torch.cuda.get_device_properties(device)
    dev_uuid = f"GPU-{props.uuid}"
    assert dev_uuid != FORBIDDEN_GPU_UUID, f"Forbidden GPU selected: {dev_uuid}"
    return {"device": str(device), "uuid": dev_uuid, "name": props.name}


@torch.no_grad()
def fit_mode_std_on_train(
    train_ds: CachedSFDataset, device: torch.device, max_batches: int = 160
) -> torch.Tensor:
    """Compute exact 21x23 per-eigenmode empirical signed DCT standard deviation Sigma(u, v) on train split."""
    dct = SpatialDCT2D(GRID_H, GRID_W).to(device)
    sq_sum = torch.zeros((GRID_H, GRID_W), device=device, dtype=torch.float64)
    n_frames = 0
    n_train = len(train_ds)
    bsz = 128
    for step, start_idx in enumerate(range(0, n_train, bsz)):
        if step >= max_batches:
            break
        end_idx = min(start_idx + bsz, n_train)
        gt = train_ds.tensors["height_sequence"][start_idx:end_idx, ..., -23:].to(device).clamp(LOW, HIGH)
        val = train_ds.tensors["valid_sequence"][start_idx:end_idx, ..., -23:].to(device).bool()
        filled = fill_invalid_smooth(gt, val)
        c = dct.dct2d(filled)
        sq_sum += c.double().square().sum(dim=(0, 1))
        n_frames += c.shape[0] * c.shape[1]
    return (sq_sum / max(n_frames, 1)).sqrt().clamp_min(1e-3).float().cpu()


@torch.no_grad()
def fit_band_std_on_train(
    train_ds: CachedSFDataset, device: torch.device, max_batches: int = 80
) -> tuple[float, float, float, float]:
    """Compute empirical per-band signed DCT std (dc, ac_low, mid, high) on train split only."""
    dct = SpatialDCT2D(GRID_H, GRID_W).to(device)
    loader = DataLoader(train_ds, batch_size=64, shuffle=False)
    sq_dc = sq_aclow = sq_mid = sq_high = 0.0
    n_frames = 0
    for step, batch in enumerate(loader):
        if step >= max_batches:
            break
        gt = batch["height_sequence"][..., -23:].to(device).clamp(LOW, HIGH)
        val = batch["valid_sequence"][..., -23:].to(device).bool()
        filled = fill_invalid_smooth(gt, val)
        c = dct.dct2d(filled)
        c2 = c.square()
        nf = c.shape[0] * c.shape[1]
        sq_dc += float((c2 * dct.dc_mask).sum().item())
        sq_aclow += float((c2 * dct.ac_low_mask).sum().item())
        sq_mid += float((c2 * dct.mid_mask).sum().item())
        sq_high += float((c2 * dct.high_mask).sum().item())
        n_frames += nf

    dc_std = (sq_dc / max(n_frames * float(dct.dc_mask.sum().item()), 1.0)) ** 0.5
    aclow_std = (sq_aclow / max(n_frames * float(dct.ac_low_mask.sum().item()), 1.0)) ** 0.5
    mid_std = (sq_mid / max(n_frames * float(dct.mid_mask.sum().item()), 1.0)) ** 0.5
    high_std = (sq_high / max(n_frames * float(dct.high_mask.sum().item()), 1.0)) ** 0.5
    return float(dc_std), float(aclow_std), float(mid_std), float(high_std)


def calibrate_loss_and_grad_scales(
    train_ds: CachedSFDataset,
    band_std: tuple[float, ...],
    weights: LossWeights,
    device: torch.device,
    num_batches: int = 12,
) -> dict:
    """Measure raw loss magnitudes and shared-encoder gradient norms for each term before training."""
    torch.manual_seed(7)
    model = SFJEPAModel(variant="SF3", weights=weights, band_std=band_std).to(device)
    # Give residual head tiny perturbation during probe so residual/gate gradients are also observable
    with torch.no_grad():
        model.freq_residual_head[-1].weight.normal_(0.0, 0.01)
    model.train()

    loader = DataLoader(train_ds, batch_size=16, shuffle=False)
    rng = torch.Generator().manual_seed(711)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]

    raw_sums: dict[str, float] = {}
    weighted_sums: dict[str, float] = {}
    grad_sums: dict[str, float] = {}
    count = 0

    for step, batch in enumerate(loader):
        if step >= num_batches:
            break
        masked = mask_random_half(batch["depth"], generator=rng)
        chosen = torch.rand(len(masked), generator=rng) < 0.5
        depth = torch.where(chosen[:, None, None, None, None], masked, batch["depth"])
        b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        bev = bev_for(b, depth.to(device))
        gt = b["height_sequence"][..., -23:].clamp(LOW, HIGH)
        valid = b["valid_sequence"][..., -23:].bool()

        latent = model.encoder(bev, b["state"])
        estimate, logits, aux = model.decode_with_aux(latent, bev)
        gt_zero = torch.where(valid, gt, 0.0)
        from .models import support_targets
        from torch.nn import functional as F
        sup, sup_ok = support_targets(gt_zero, valid)

        h_err = F.smooth_l1_loss(estimate, gt_zero, reduction="none", beta=0.02)
        l_height = torch.where(valid, h_err, 0.0).sum() / valid.sum().clamp_min(1)
        bce = F.binary_cross_entropy_with_logits(logits, sup.to(logits.dtype), reduction="none")
        l_support = (bce * sup_ok).sum() / sup_ok.sum().clamp_min(1)

        with torch.no_grad():
            sp_tgt = model.target_encoder(torch.stack((torch.where(valid, gt_zero + 0.5, 0.0), valid.float()), dim=2), b["state"])
        sp_pred = model.predictor(latent.flatten(0, 1)).unflatten(0, latent.shape[:2])
        l_sp_jepa = (torch.where(valid, F.smooth_l1_loss(sp_pred, sp_tgt, reduction="none").mean(dim=2), 0.0).sum() / valid.sum().clamp_min(1))

        l_grad, l_edge = model.compute_gradient_and_edge_losses(estimate, gt_zero, valid)
        with torch.no_grad():
            gt_filled = fill_invalid_smooth(gt, valid)
            freq_tgt = model.freq_target_encoder(model._spectral_input(gt_filled.flatten(0, 1))).unflatten(0, latent.shape[:2])
        l_freq_rec, _ = model.compute_frequency_recon_loss(estimate, gt_filled, valid)
        freq_pred = model.freq_predictor(aux["z_freq_ctx"].flatten(0, 1)).unflatten(0, latent.shape[:2])
        freq_w = (0.5 * model.dct.low_mask + 1.0 * model.dct.mid_mask + 1.5 * model.dct.high_mask)[None, None, None, :, :]
        l_freq_jepa = (F.smooth_l1_loss(freq_pred, freq_tgt, reduction="none").mean(dim=2, keepdim=True) * freq_w).mean()

        term_map = {
            "L_height": (l_height, weights.height),
            "L_spatial_jepa": (l_sp_jepa, weights.spatial_jepa),
            "L_frequency_jepa": (l_freq_jepa, weights.frequency_jepa),
            "L_frequency_recon": (l_freq_rec, weights.frequency_recon),
            "L_gradient": (l_grad, weights.gradient),
            "L_edge": (l_edge, weights.edge),
            "L_support": (l_support, weights.support),
        }
        for name, (val_t, w_val) in term_map.items():
            grads = torch.autograd.grad(w_val * val_t, enc_params, retain_graph=True, allow_unused=True)
            gnorm = float(torch.stack([g.norm() for g in grads if g is not None]).norm().item())
            raw_sums[name] = raw_sums.get(name, 0.0) + float(val_t.item())
            weighted_sums[name] = weighted_sums.get(name, 0.0) + float((w_val * val_t).item())
            grad_sums[name] = grad_sums.get(name, 0.0) + gnorm
        count += 1

    return {
        "band_std": {"dc": band_std[0], "ac_low": band_std[1], "mid": band_std[2], "high": band_std[3]},
        "weights": weights.__dict__,
        "terms": {
            k: {
                "raw_mean": raw_sums[k] / count,
                "weighted_mean": weighted_sums[k] / count,
                "shared_encoder_grad_norm": grad_sums[k] / count,
            }
            for k in raw_sums
        },
    }


def _grad_norm_of(module: torch.nn.Module | None) -> float:
    if module is None:
        return 0.0
    norms = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(norms).norm().item()) if norms else 0.0


def load_frozen_baseline_model(device: torch.device) -> SFJEPAModel:
    assert hashlib.sha256(BASELINE_PT.read_bytes()).hexdigest() == EXPECTED_PT_SHA256
    assert hashlib.sha256(BASELINE_ONNX.read_bytes()).hexdigest() == EXPECTED_ONNX_SHA256
    model = SFJEPAModel(variant="SF0").to(device).eval()
    state = torch.load(BASELINE_PT, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"Unexpected keys in frozen baseline checkpoint: {unexpected}"
    assert all(k in ("dct_scale", "mode_std") or k.startswith("dct.") for k in missing), f"Missing model weights: {missing}"
    model.requires_grad_(False)
    return model


def export_and_verify_onnx(model: SFJEPAModel, out_dir: Path) -> dict:
    """Export drop-in bev_sru.onnx, verify CPU FP32 parity (<1e-5), TRT op whitelist, and 400-frame sensor replay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        wrapper = BEVInferenceWrapper(model.cpu()).eval()
        onnx_path = out_dir / "bev_sru.onnx"
        ts_path = out_dir / "bev_sru.ts"

        example = (torch.zeros(1, 8, 2, GRID_H, GRID_W), torch.zeros(1, 8, 99))
        ts_mod = torch.jit.freeze(torch.jit.trace(wrapper, example).eval())
        ts_mod.save(str(ts_path))

        torch.onnx.export(
            wrapper,
            example,
            str(onnx_path),
            input_names=["coarse", "history"],
            output_names=["height", "support"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(onnx_path))
        graph = onnx.load(str(onnx_path)).graph
        ops = sorted({n.op_type for n in graph.node})
        unsupported = sorted(set(ops) - TRT_SUPPORTED_OPS)
        assert not unsupported, f"Unsupported TensorRT ops: {unsupported}"

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

        torch.manual_seed(611)
        max_rand_h = 0.0
        max_rand_s = 0.0
        for _ in range(32):
            c = torch.randn(1, 8, 2, GRID_H, GRID_W)
            c[:, :, 1] = (c[:, :, 1] > 0).float()
            h = torch.randn(1, 8, 99)
            with torch.no_grad():
                rh, rs = wrapper(c, h)
            oh, os_ = sess.run(None, {"coarse": c.numpy(), "history": h.numpy()})
            max_rand_h = max(max_rand_h, float(np.abs(rh.numpy() - oh).max()))
            max_rand_s = max(max_rand_s, float(np.abs(rs.numpy() - os_).max()))
        assert max_rand_h < 1e-5 and max_rand_s < 1e-5

        # Real 400-frame recorded G1 sensor rollout replay check
        sample_dir = Path("/workspace/StepJEPA/deploy/sample")
        replay_frames = 0
        max_replay_h = 0.0
        max_replay_s = 0.0
        if (sample_dir / "rollout.npz").is_file():
            import sys
            repo_root = Path("/workspace/superlocomotion/migrated_workspace/sf_jepa/source")
            for p in (str(repo_root), str(repo_root / "stepjepa")):
                if p not in sys.path:
                    sys.path.insert(0, p)
            from deploy import g1
            cfg = json.loads((sample_dir / "summary.json").read_text())
            inf = g1.Inference("cpu", cfg["delay"], fast=False)
            inf.runtime.reconstructor = ts_mod

            orig_rec = inf.runtime.reconstructor

            def checked_reconstructor(coarse_t, hist_t):
                nonlocal replay_frames, max_replay_h, max_replay_s
                ref_h, ref_s = orig_rec(coarse_t, hist_t)
                ort_h, ort_s = sess.run(None, {"coarse": coarse_t.numpy(), "history": hist_t.numpy()})
                max_replay_h = max(max_replay_h, float(np.abs(ref_h.numpy() - ort_h).max()))
                max_replay_s = max(max_replay_s, float(np.abs(ref_s.numpy() - ort_s).max()))
                replay_frames += 1
                return ref_h, ref_s

            inf.runtime.reconstructor = checked_reconstructor
            with torch.inference_mode(), np.load(sample_dir / "rollout.npz", allow_pickle=False) as saved:
                trace = dict(saved)
                for i, q in enumerate(trace["qpos"]):
                    st = g1.State(g1.rotation(q[3:7]), *[trace[k][i] for k in ("angular", "linear", "q", "dq")])
                    cmd = trace["command"][i] if "command" in trace else cfg["command"]
                    inf.step(trace["metres"][i], st, cmd)
            assert replay_frames == cfg["steps"] and max_replay_h < 1e-5 and max_replay_s < 1e-5

        result = {
            "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "ts_sha256": hashlib.sha256(ts_path.read_bytes()).hexdigest(),
            "opset": 17,
            "op_types": ops,
            "tensorrt_whitelist_ok": True,
            "random_32_max_height_err": max_rand_h,
            "random_32_max_support_err": max_rand_s,
            "sensor_replay_frames": replay_frames,
            "sensor_replay_max_height_err": max_replay_h,
            "sensor_replay_max_support_err": max_replay_s,
        }
        (out_dir / "onnx_checks.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        torch.set_num_threads(prev_threads)


def train_single_variant(
    variant: str,
    train_ds: CachedSFDataset,
    val_ds: CachedSFDataset,
    band_std: tuple[float, ...],
    mode_std: torch.Tensor,
    weights: LossWeights,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    out_root: Path,
    warm_start: bool = False,
    smoke_steps: int = 0,
) -> tuple[SFJEPAModel, dict]:
    """Train one variant with deterministic seeding and full telemetry."""
    torch.manual_seed(7)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(7)
    model = SFJEPAModel(variant=variant, weights=weights, band_std=band_std, mode_std=mode_std).to(device)

    if warm_start:
        base_state = torch.load(BASELINE_PT, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(base_state, strict=False)
        assert not unexpected, f"Unexpected keys during warm start: {unexpected}"

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)

    rng_mask = torch.Generator().manual_seed(711)
    rng_order = torch.Generator().manual_seed(7)
    train_keys = ("depth", "state", "height_sequence", "valid_sequence", "k", "cq", "mq", "shift")
    n_train = len(train_ds)

    ckpt_dir = out_root / "checkpoints" / variant
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "logs" / f"{variant}_train.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_mae = float("inf")
    best_epoch = 0
    total_start = time.perf_counter()
    epoch_times: list[float] = []

    with log_path.open("w") as log_f:
        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            perm = torch.randperm(n_train, generator=rng_order)
            for step, start_idx in enumerate(range(0, n_train, batch_size), start=1):
                if smoke_steps > 0 and step > smoke_steps:
                    break
                idx = perm[start_idx : start_idx + batch_size]
                raw_depth = train_ds.tensors["depth"][idx]
                masked = mask_random_half(raw_depth, generator=rng_mask)
                chosen = torch.rand(len(masked), generator=rng_mask) < 0.5
                depth = torch.where(chosen[:, None, None, None, None], masked, raw_depth)
                b = {k: train_ds.tensors[k][idx].to(device, non_blocking=True) for k in train_keys if k != "depth"}
                bev = bev_for(b, depth.to(device, non_blocking=True))
                gt = b["height_sequence"][..., -23:]
                valid = b["valid_sequence"][..., -23:]

                loss, terms = model.loss(bev, b["state"], gt, valid, return_components=True)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {variant} epoch={epoch} step={step}")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                enc_gn = _grad_norm_of(model.encoder)
                ref_gn = _grad_norm_of(getattr(model, "refiner", None))
                freq_gn = (
                    _grad_norm_of(getattr(model, "freq_encoder", None))
                    + _grad_norm_of(getattr(model, "freq_context_fusion", None))
                    + _grad_norm_of(getattr(model, "freq_residual_head", None))
                    + _grad_norm_of(getattr(model, "freq_full_head", None))
                    + _grad_norm_of(getattr(model, "freq_predictor", None))
                )
                gate_gn = _grad_norm_of(getattr(model, "gate_head", None))
                tot_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0).item())

                optimizer.step()
                model.update_ema()

                if step == 1 or step % 100 == 0 or (smoke_steps > 0 and step == smoke_steps):
                    rec = {
                        "variant": variant,
                        "epoch": epoch,
                        "step": step,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "loss_total": float(loss.item()),
                        "grad_total": tot_gn,
                        "grad_encoder": enc_gn,
                        "grad_refiner": ref_gn,
                        "grad_freq_branch": freq_gn,
                        "grad_gate": gate_gn,
                        **{k: float(v.item()) for k, v in terms.items()},
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(
                        f"[{variant}] ep={epoch}/{epochs} step={step} loss={loss.item():.5f} "
                        f"H={terms['L_height'].item():.5f} edge={terms['L_edge'].item():.5f} "
                        f"freqR={terms['L_freq_recon'].item():.5f} freqJ={terms['L_freq_jepa'].item():.5f} "
                        f"gate={terms['gate_mean'].item():.3f} res_cm={terms['residual_abs_cm'].item():.2f} "
                        f"gn_enc={enc_gn:.3f} gn_freq={freq_gn:.3f}",
                        flush=True,
                    )

            scheduler.step()
            ep_sec = time.perf_counter() - ep_t0
            epoch_times.append(ep_sec)
            train_peak_mib = (
                torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            )

            if smoke_steps > 0:
                torch.save(model.state_dict(), ckpt_dir / f"{variant}_best.pt")
                best_val_mae = 0.0
                best_epoch = epoch
                break

            # Fast exact validation under 0% and 50% occlusion
            val0 = evaluate_fast_val(model, val_ds, device, occlusion_percent=0, batch_size=128)
            val50 = evaluate_fast_val(model, val_ds, device, occlusion_percent=50, batch_size=128)
            val_score = 0.5 * (val0["mae_cm"] + val50["mae_cm"])
            val_rec = {
                "variant": variant,
                "epoch": epoch,
                "event": "val",
                "epoch_sec": ep_sec,
                "train_peak_mib": train_peak_mib,
                "val_mae_0_cm": val0["mae_cm"],
                "val_mae_50_cm": val50["mae_cm"],
                "val_mae_avg_cm": val_score,
                "val_jump_ret_0_pct": val0["single_cell_jump_retention_pct"],
                "val_support_iou_0_pct": val0["support_iou_pct"],
                "val_flat_false_edge_0_pct": val0["flat_false_edge_pct"],
            }
            log_f.write(json.dumps(val_rec) + "\n")
            log_f.flush()
            print(
                f"[{variant} VAL] ep={epoch}/{epochs} ({ep_sec:.1f}s) "
                f"MAE(0/50/avg)={val0['mae_cm']:.3f}/{val50['mae_cm']:.3f}/{val_score:.3f} cm | "
                f"JumpRet={val0['single_cell_jump_retention_pct']:.1f}% | SupIoU={val0['support_iou_pct']:.1f}%",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / f"{variant}_last.pt")
            if val_score < best_val_mae:
                best_val_mae = val_score
                best_epoch = epoch
                torch.save(model.state_dict(), ckpt_dir / f"{variant}_best.pt")

    total_sec = time.perf_counter() - total_start
    model.load_state_dict(torch.load(ckpt_dir / f"{variant}_best.pt", map_location=device, weights_only=True))
    model.eval()
    summary = {
        "variant": variant,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_mae_avg_cm": best_val_mae,
        "mean_epoch_sec": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "total_train_val_sec": total_sec,
        "warm_start": warm_start,
    }
    return model, summary


def write_csv_table(rows: list[dict], out_csv: Path) -> None:
    if not rows:
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "short_ablation", "full"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--warm-start", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "SF0_NoJEPA",
            "SF0",
            "SF1",
            "SF2",
            "SF_FreqOnly",
            "SF3_NoJEPA",
            "SF3_SpJEPA",
            "SF3",
            "SF_OrthoWiener_NoJEPA",
            "SF_OrthoWiener",
        ],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/superlocomotion/migrated_workspace/sf_jepa"),
    )
    args = parser.parse_args()
    torch.set_num_threads(4)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gpu_info = check_gpu_safety(device)
    print("[GPU CHECK]", gpu_info, flush=True)

    split_info = verify_split_isolation()
    print("[SPLIT ISOLATION]", split_info, flush=True)

    run_tag = args.mode if args.mode == "smoke" else f"{args.mode}_ep{args.epochs}"
    run_dir = args.output_dir / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    calib_path = run_dir / "calibration.json"

    t0 = time.perf_counter()
    need_train_val = not args.eval_only
    need_test = (args.mode != "smoke") and (not args.skip_eval)
    train_ds = CachedSFDataset("train") if need_train_val else None
    val_ds = CachedSFDataset("val") if need_train_val else None
    test_ds = CachedSFDataset("test") if need_test else None
    print(
        f"[DATA LOADED in {time.perf_counter()-t0:.1f}s] "
        f"train={len(train_ds) if train_ds is not None else 'skipped'} "
        f"val={len(val_ds) if val_ds is not None else 'skipped'} "
        f"test={len(test_ds) if test_ds is not None else 'skipped'}",
        flush=True,
    )

    weights = LossWeights()
    mode_std_path = run_dir / "mode_std_21x23.pt"
    if args.eval_only and calib_path.is_file():
        calib = json.loads(calib_path.read_text())
        bs = calib["band_std"]
        band_std = (float(bs["dc"]), float(bs["ac_low"]), float(bs["mid"]), float(bs["high"]))
        mode_std = torch.load(mode_std_path, map_location="cpu", weights_only=True) if mode_std_path.is_file() else None
        print(
            f"[LOADED BAND STD] dc={band_std[0]:.5f} ac_low={band_std[1]:.5f} mid={band_std[2]:.5f} high={band_std[3]:.5f}",
            flush=True,
        )
    else:
        assert train_ds is not None
        band_std = fit_band_std_on_train(train_ds, device)
        if mode_std_path.is_file():
            mode_std = torch.load(mode_std_path, map_location="cpu", weights_only=True)
        else:
            mode_std = fit_mode_std_on_train(train_ds, device)
            tmp_ms = mode_std_path.with_suffix(f".{args.variants[0]}.tmp")
            torch.save(mode_std, tmp_ms)
            tmp_ms.replace(mode_std_path)
        print(
            f"[EMPIRICAL DCT BAND STD] dc={band_std[0]:.5f} ac_low={band_std[1]:.5f} mid={band_std[2]:.5f} high={band_std[3]:.5f} | "
            f"mode_std min={mode_std.min().item():.5f} max={mode_std.max().item():.5f}",
            flush=True,
        )
        if not calib_path.is_file() or args.mode == "smoke":
            calib = calibrate_loss_and_grad_scales(train_ds, band_std, weights, device)
            calib["gpu"] = gpu_info
            calib["split"] = split_info
            tmp_calib = calib_path.with_suffix(f".{args.variants[0]}.tmp")
            tmp_calib.write_text(json.dumps(calib, indent=2) + "\n")
            tmp_calib.replace(calib_path)
            print("[CALIBRATION SAVED]", calib_path, flush=True)

    if args.mode == "smoke":
        assert train_ds is not None and val_ds is not None
        # Test both scratch and warm-start migration on SF0..SF3 for 6 steps + ONNX verification
        smoke_records = {}
        for v in args.variants:
            m, s = train_single_variant(
                variant=v,
                train_ds=train_ds,
                val_ds=val_ds,
                band_std=band_std,
                mode_std=mode_std,
                weights=weights,
                device=device,
                epochs=1,
                batch_size=16,
                lr=args.lr,
                out_root=run_dir,
                warm_start=(v == "SF3"),
                smoke_steps=6,
            )
            onnx_res = export_and_verify_onnx(m, run_dir / "onnx" / v)
            m.to(device)
            eff = {**count_inference_params_and_macs(m, device), **benchmark_latency_and_memory(m, device)}
            smoke_records[v] = {"train": s, "efficiency": eff, "onnx": onnx_res}
        (run_dir / "smoke_summary.json").write_text(json.dumps(smoke_records, indent=2) + "\n")
        print("[SMOKE PASSED]", run_dir / "smoke_summary.json", flush=True)
        return

    # Full or Short Ablation across Frozen_Orig + SF0..SF3
    trained_models: dict[str, SFJEPAModel] = {}
    train_summaries: dict[str, dict] = {}

    if not args.eval_only:
        assert train_ds is not None and val_ds is not None
        for v in args.variants:
            m, s = train_single_variant(
                variant=v,
                train_ds=train_ds,
                val_ds=val_ds,
                band_std=band_std,
                mode_std=mode_std,
                weights=weights,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                out_root=run_dir,
                warm_start=args.warm_start,
                smoke_steps=0,
            )
            onnx_res = export_and_verify_onnx(m, run_dir / "onnx" / v)
            m.to(device).eval()
            s["onnx"] = onnx_res
            s["gpu"] = gpu_info
            (run_dir / "logs" / f"{v}_summary.json").write_text(json.dumps(s, indent=2) + "\n")
            trained_models[v] = m
            train_summaries[v] = s
        if args.skip_eval:
            print("[TRAIN + ONNX DONE, EVAL SKIPPED]", args.variants, flush=True)
            return
    else:
        for v in args.variants:
            ckpt = run_dir / "checkpoints" / v / f"{v}_best.pt"
            assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
            m = SFJEPAModel(variant=v, weights=weights, band_std=band_std, mode_std=mode_std).to(device)
            state_d = torch.load(ckpt, map_location=device, weights_only=True)
            missing, unexpected = m.load_state_dict(state_d, strict=False)
            assert not unexpected, f"Unexpected keys in {v}: {unexpected}"
            assert all(k in ("mode_std",) or k.startswith("dct.") for k in missing), f"Missing weights in {v}: {missing}"
            m.eval()
            trained_models[v] = m
            sum_file = run_dir / "logs" / f"{v}_summary.json"
            if sum_file.is_file():
                train_summaries[v] = json.loads(sum_file.read_text())

    assert test_ds is not None
    frozen_base = load_frozen_baseline_model(device)

    # Evaluate Frozen_Orig + all trained models on held-out Test split (0% and 50% occlusion)
    # Reuse cached rows from metrics_full.csv if already evaluated, so incremental variants evaluate in ~90s!
    csv_path = run_dir / "evaluation" / "metrics_full.csv"
    cached_by_model: dict[str, list[dict]] = {}
    cached_eff: dict[str, dict] = {}
    if args.eval_only and csv_path.is_file():
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                cached_by_model.setdefault(row["model"], []).append(row)
        sum_json = run_dir / "evaluation" / "train_summaries.json"
        if sum_json.is_file():
            cached_eff = json.loads(sum_json.read_text()).get("efficiency", {})

    all_eval_models: dict[str, torch.nn.Module] = {"Frozen_BEV_SRU_47ep": frozen_base, **trained_models}
    flat_rows: list[dict] = []
    efficiency_table: dict[str, dict] = {}

    for name, m in all_eval_models.items():
        if name in cached_by_model and len(cached_by_model[name]) >= 36:
            print(f"[REUSING CACHED EVAL] {name} ({len(cached_by_model[name])} rows)", flush=True)
            flat_rows.extend(cached_by_model[name])
            efficiency_table[name] = cached_eff.get(
                name, {**count_inference_params_and_macs(m, device), **benchmark_latency_and_memory(m, device)}
            )
            continue

        eff = {**count_inference_params_and_macs(m, device), **benchmark_latency_and_memory(m, device)}
        efficiency_table[name] = eff
        for occ in (0, 50):
            t_ev0 = time.perf_counter()
            grouped = evaluate_full_metrics(m, test_ds, device, occlusion_percent=occ, batch_size=128)
            print(
                f"[EVAL {name} occ={occ}% in {time.perf_counter()-t_ev0:.1f}s] "
                f"All MAE={grouped['All']['mae_cm']:.3f}cm | EdgeMAE={grouped['All']['edge_mae_cm']:.3f}cm | "
                f"JumpRet={grouped['All']['single_cell_jump_retention_pct']:.1f}% | "
                f"StairsJumpRet={grouped.get('pyramid_stairs_inv', {}).get('single_cell_jump_retention_pct', float('nan')):.1f}% | "
                f"TransW={grouped['All']['step_transition_width_cm']:.2f}cm | "
                f"FlatFalseEdge={grouped.get('flat', {}).get('flat_false_edge_pct', float('nan')):.2f}% | "
                f"SupIoU={grouped['All']['support_iou_pct']:.2f}% | Jitter={grouped['All']['temporal_jitter_cm']:.2f}cm",
                flush=True,
            )
            for grp, met in grouped.items():
                flat_rows.append({
                    "model": name,
                    "occlusion_pct": occ,
                    "group": grp,
                    **met,
                    **eff,
                })

    write_csv_table(flat_rows, run_dir / "evaluation" / "metrics_full.csv")
    (run_dir / "evaluation" / "train_summaries.json").write_text(
        json.dumps({"train": train_summaries, "efficiency": efficiency_table}, indent=2) + "\n"
    )

    if "SF3" in trained_models:
        figs = generate_all_visualizations(
            baseline_model=frozen_base,
            models_dict=trained_models,
            test_dataset=test_ds,
            out_dir=run_dir / "figures",
        )
        print("[FIGURES GENERATED]", [str(p) for p in figs], flush=True)


if __name__ == "__main__":
    main()
