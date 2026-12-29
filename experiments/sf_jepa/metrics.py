"""Comprehensive spatial, geometric, edge, spectral, temporal, and efficiency metrics for SF-JEPA."""

from __future__ import annotations

import time
import math
import torch
from torch.nn import functional as F

from .dct2d import CELL_M, GRID_H, GRID_W, SpatialDCT2D, fill_invalid_smooth
from .dataset_cache import bev_for, mask_random_half
from .models import LOW, HIGH, SharedBEVSRUEncoder, support_targets


def count_inference_params_and_macs(model: torch.nn.Module, device: torch.device) -> dict[str, float]:
    """Count online inference parameters (excluding EMA targets/predictors) and approximate MACs."""
    online_prefixes = (
        "encoder.",
        "refiner.",
        "freq_encoder.",
        "freq_context_fusion.",
        "freq_residual_head.",
        "freq_full_head.",
        "gate_head.",
    )
    params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith(online_prefixes)
    )
    macs = 0

    def conv_hook(mod: torch.nn.Conv2d, inp, out):
        nonlocal macs
        out_t = out[0] if isinstance(out, tuple) else out
        batch = max(out_t.shape[0], 1)
        # Normalize MACs to a single 8-frame inference window (B=1)
        macs_per_call = out_t.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        # Note: encoder spatial runs on B*8, decoder runs on B*1 when last_only=True
        macs += macs_per_call

    def linear_hook(mod: torch.nn.Linear, inp, out):
        nonlocal macs
        out_t = out[0] if isinstance(out, tuple) else out
        macs += (out_t.numel() // mod.out_features) * mod.in_features * mod.out_features

    handles = []
    for name, m in model.named_modules():
        if not any(name.startswith(p[:-1]) for p in online_prefixes):
            continue
        if isinstance(m, torch.nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    with torch.inference_mode():
        bev = torch.zeros(1, 8, 2, GRID_H, GRID_W, device=device)
        state = torch.zeros(1, 8, 99, device=device)
        model(bev, state, last_only=True)
    for h in handles:
        h.remove()
    if was_training:
        model.train()

    # Add fixed 2D DCT/IDCT MatMul MACs for dual-domain or pure frequency-only variants
    dct_macs = 0
    if getattr(model, "is_freq_only", False):
        per_map = GRID_H * GRID_H * GRID_W + GRID_H * GRID_W * GRID_W
        dct_macs = per_map * (1 + 1 + 64 + 1 + 1)
    elif (
        getattr(model, "is_dual_domain", False)
        or getattr(model, "is_ortho_wiener", False)
        or getattr(model, "variant", "") in ("SF3", "SF3_NoJEPA", "SF3_SpJEPA", "SF_OrthoWiener", "SF_OrthoWiener_NoJEPA")
    ):
        per_map = GRID_H * GRID_H * GRID_W + GRID_H * GRID_W * GRID_W
        dct_macs = per_map * (1 + 64 + 1 + 1)
    return {
        "params_M": params / 1e6,
        "macs_M": (macs + dct_macs) / 1e6,
    }


@torch.inference_mode()
def evaluate_fast_val(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    occlusion_percent: int = 0,
    batch_size: int = 128,
) -> dict[str, float]:
    """Fast exact validation pass for per-epoch checkpoint selection (exact match with evaluate_full_metrics['All'])."""
    was_training = model.training
    model.eval()
    rng = torch.Generator().manual_seed(611)
    val_keys = ("state", "height", "valid", "k", "cq", "mq", "shift")
    n_val = len(dataset)

    abs_err_cm = 0.0
    valid_cells = 0.0
    ret_sum = 0.0
    ret_cnt = 0.0
    sup_tp = 0.0
    sup_fp = 0.0
    sup_fn = 0.0
    flat_false = 0.0
    flat_pairs = 0.0

    for start_idx in range(0, n_val, batch_size):
        end_idx = min(start_idx + batch_size, n_val)
        raw_depth = dataset.tensors["depth"][start_idx:end_idx]
        depth_in = mask_random_half(raw_depth, generator=rng, percent=occlusion_percent) if occlusion_percent > 0 else raw_depth
        b = {k: dataset.tensors[k][start_idx:end_idx].to(device, non_blocking=True) for k in val_keys}
        bev_in = bev_for(b, depth_in.to(device, non_blocking=True))

        h_out, sup_out = model(bev_in, b["state"], last_only=True)
        pred = h_out[:, -1].clamp(LOW, HIGH)
        logits = sup_out[:, -1]
        gt = b["height"][..., -23:].clamp(LOW, HIGH)
        valid = b["valid"][..., -23:].bool()

        abs_err_cm += float(((pred - gt).abs() * 100.0 * valid).sum().item())
        valid_cells += float(valid.sum().item())

        vx = valid[..., 1:] & valid[..., :-1]
        vy = valid[..., 1:, :] & valid[..., :-1, :]
        gt_safe = torch.where(valid, gt, 0.0)
        dx_gt = (gt[..., 1:] - gt[..., :-1]) * vx
        dx_pred = (pred[..., 1:] - pred[..., :-1]) * vx
        step_mask = (dx_gt.abs() >= 0.08) & vx
        signed_ratio = ((dx_pred * dx_gt.sign()) / dx_gt.abs().clamp_min(1e-4)).clamp(0.0, 2.0)
        ret_sum += float((signed_ratio * step_mask).sum().item()) * 100.0
        ret_cnt += float(step_mask.sum().item())

        jx = (gt_safe[..., 1:] - gt_safe[..., :-1]).abs() * vx
        jy = (gt_safe[..., 1:, :] - gt_safe[..., :-1, :]).abs() * vy
        flat_x = vx & (jx < 0.01)
        flat_y = vy & (jy < 0.01)
        false_x = ((pred[..., 1:] - pred[..., :-1]).abs() > 0.03) & flat_x
        false_y = ((pred[..., 1:, :] - pred[..., :-1, :]).abs() > 0.03) & flat_y
        flat_false += float((false_x.sum() + false_y.sum()).item())
        flat_pairs += float((flat_x.sum() + flat_y.sum()).item())

        sup_gt, sup_ok = support_targets(gt_safe, valid)
        sup_pred = logits > 0.0
        sup_tp += float((sup_ok & sup_pred & sup_gt).sum().item())
        sup_fp += float((sup_ok & sup_pred & ~sup_gt).sum().item())
        sup_fn += float((sup_ok & ~sup_pred & sup_gt).sum().item())

    if was_training:
        model.train()

    return {
        "mae_cm": abs_err_cm / max(valid_cells, 1.0),
        "single_cell_jump_retention_pct": ret_sum / max(ret_cnt, 1.0),
        "support_iou_pct": 100.0 * sup_tp / max(sup_tp + sup_fp + sup_fn, 1.0),
        "flat_false_edge_pct": 100.0 * flat_false / max(flat_pairs, 1.0),
    }


def benchmark_latency_and_memory(model: torch.nn.Module, device: torch.device) -> dict[str, float]:
    """Measure single-window (B=1, T=8, last_only=True) latency in ms and GPU peak memory in MiB."""
    was_training = model.training
    model.eval()
    bev = torch.randn(1, 8, 2, GRID_H, GRID_W, device=device)
    bev[:, :, 1] = (bev[:, :, 1] > 0).float()
    state = torch.randn(1, 8, 99, device=device)

    with torch.inference_mode():
        for _ in range(15):
            model(bev, state, last_only=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        iters = 100 if device.type == "cuda" else 30
        for _ in range(iters):
            model(bev, state, last_only=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        else:
            peak_mib = 0.0
        ms = (time.perf_counter() - t0) * 1000.0 / iters

    if was_training:
        model.train()
    return {"infer_ms": ms, "infer_peak_mib": peak_mib}


def _motion_compensated_jitter_per_sample(
    h_seq: torch.Tensor, valid_seq: torch.Tensor, state_seq: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized ego-motion-compensated temporal elevation jitter (cm) across t-1 -> t, per sample [B]."""
    b, t, h, w = h_seq.shape
    if t <= 1:
        z = h_seq.new_zeros((b,))
        return z, z
    prev_h = h_seq[:, :-1].reshape(b * (t - 1), 1, h, w)
    prev_v = valid_seq[:, :-1].float().reshape(b * (t - 1), 1, h, w)
    prev_s = state_seq[:, :-1].reshape(b * (t - 1), -1)
    curr_s = state_seq[:, 1:].reshape(b * (t - 1), -1)

    warped_h = SharedBEVSRUEncoder.warp_hidden(prev_h, prev_s, curr_s, dt=0.1).reshape(b, t - 1, h, w)
    warped_v = SharedBEVSRUEncoder.warp_hidden(prev_v, prev_s, curr_s, dt=0.1).reshape(b, t - 1, h, w)
    cur_h = h_seq[:, 1:]
    overlap = (warped_v > 0.95) & valid_seq[:, 1:].bool()
    dx = F.pad((cur_h[..., 1:] - cur_h[..., :-1]).abs(), (0, 1))
    dy = F.pad((cur_h[..., 1:, :] - cur_h[..., :-1, :]).abs(), (0, 0, 0, 1))
    interior = overlap & (dx < 0.08) & (dy < 0.08)
    j_sum = ((warped_h - cur_h).abs() * interior).sum(dim=(1, 2, 3)) * 100.0
    j_cnt = interior.sum(dim=(1, 2, 3)).float()
    return j_sum, j_cnt


def _step_profile_metrics_per_sample(
    pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Vectorized per-sample [B] step-edge jump retention, 25cm retention, localization error,
    transition width, overshoot, undershoot, and terrace ringing around >= 8 cm longitudinal transitions.
    """
    v = valid.bool()
    vx = v[..., 1:] & v[..., :-1]
    dx_gt = (gt[..., 1:] - gt[..., :-1]) * vx
    dx_pred = (pred[..., 1:] - pred[..., :-1]) * vx

    # 1. Single-cell step jump retention on true sharp steps (|dx_gt| >= 0.08 m = 8 cm)
    step_mask = (dx_gt.abs() >= 0.08) & vx
    signed_ratio = ((dx_pred * dx_gt.sign()) / dx_gt.abs().clamp_min(1e-4)).clamp(0.0, 2.0)
    ret_sum = (signed_ratio * step_mask).sum(dim=(1, 2)) * 100.0
    ret_cnt = step_mask.sum(dim=(1, 2)).float()

    # 2. Vectorized row-level 25cm longitudinal step profile [B, 21]
    b, rows, cols = gt.shape
    max_abs, idx_k = dx_gt.abs().max(dim=-1)  # [B, 21]
    in_bounds = (max_abs >= 0.08) & (idx_k >= 2) & (idx_k + 3 < cols)
    kc = idx_k.clamp(2, cols - 4)  # safe index in [2, 19]

    offs6 = torch.arange(-2, 4, device=gt.device).view(1, 1, 6)
    offs5 = torch.arange(-2, 3, device=gt.device).view(1, 1, 5)
    idx6 = kc.unsqueeze(-1) + offs6  # [B, 21, 6]
    idx5 = kc.unsqueeze(-1) + offs5  # [B, 21, 5]

    v_win = v.gather(-1, idx6)
    gt_win = gt.gather(-1, idx6)
    pred_win = pred.gather(-1, idx6)
    dx_pred_win = dx_pred.gather(-1, idx5)
    k_dx_gt = dx_gt.gather(-1, kc.unsqueeze(-1)).squeeze(-1)

    sign = torch.where(k_dx_gt > 0, torch.ones_like(k_dx_gt), -torch.ones_like(k_dx_gt))
    gt_cum25 = (gt_win[..., 5] - gt_win[..., 0]).abs()
    row_ok = in_bounds & v_win.all(dim=-1) & (gt_cum25 >= 0.08)
    row_m = row_ok.float()

    sub_pred_dx = dx_pred_win * sign.unsqueeze(-1)
    peak_val, best_rel = sub_pred_dx.max(dim=-1)
    loc_err_cm = (best_rel - 2).abs().float() * (CELL_M * 100.0)

    pred_cum25 = (pred_win[..., 5] - pred_win[..., 0]) * sign
    cum25_ratio = (pred_cum25 / gt_cum25.clamp_min(1e-4)).clamp(0.0, 2.0) * 100.0

    peak_single = peak_val.clamp_min(1e-3)
    eff_width_cm = (5.0 * torch.maximum(pred_cum25, peak_single) / peak_single).clamp(5.0, 25.0)

    over_pos = F.relu(pred_win[..., 3:6] - gt_win[..., 3:6]).amax(dim=-1) * 100.0
    over_neg = F.relu(pred_win[..., 0:3] - gt_win[..., 0:3]).amax(dim=-1) * 100.0
    overshoot_cm = torch.where(sign > 0, over_pos, over_neg)

    under_pos = F.relu(gt_win[..., 0:3] - pred_win[..., 0:3]).amax(dim=-1) * 100.0
    under_neg = F.relu(gt_win[..., 3:6] - pred_win[..., 3:6]).amax(dim=-1) * 100.0
    undershoot_cm = torch.where(sign > 0, under_pos, under_neg)

    # 3. Ringing amplitude (cm) on smooth terrace cells
    vxx = v[..., 2:] & v[..., 1:-1] & v[..., :-2]
    d2_gt = gt[..., 2:] - 2.0 * gt[..., 1:-1] + gt[..., :-2]
    d2_pred = pred[..., 2:] - 2.0 * pred[..., 1:-1] + pred[..., :-2]
    terrace = (d2_gt.abs() < 0.015) & vxx
    ring_sum = ((d2_pred - d2_gt).abs() * terrace).sum(dim=(1, 2)) * 100.0
    ring_cnt = terrace.sum(dim=(1, 2)).float()

    return {
        "ret_sum": ret_sum,
        "ret_cnt": ret_cnt,
        "cum25_sum": (cum25_ratio * row_m).sum(dim=-1),
        "loc_err_sum": (loc_err_cm * row_m).sum(dim=-1),
        "width_sum": (eff_width_cm * row_m).sum(dim=-1),
        "over_sum": (overshoot_cm * row_m).sum(dim=-1),
        "under_sum": (undershoot_cm * row_m).sum(dim=-1),
        "prof_cnt": row_m.sum(dim=-1),
        "ring_sum": ring_sum,
        "ring_cnt": ring_cnt,
    }


@torch.inference_mode()
def evaluate_full_metrics(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    occlusion_percent: int = 0,
    batch_size: int = 64,
) -> dict[str, dict[str, float]]:
    """Evaluate all Section VII metrics under 0% or 50% occlusion, grouped by All/Train/OOD/HighDynamic/terrain."""
    was_training = model.training
    model.eval()
    dct = SpatialDCT2D(GRID_H, GRID_W).to(device)
    rng = torch.Generator().manual_seed(611)

    eval_keys = ("depth", "state", "height", "valid", "historical", "valid_sequence", "k", "cq", "mq", "shift", "run_id")
    n_data = len(dataset)
    run_names = [r["name"] for r in dataset.runs]
    run_terrains = [n.rsplit("_s", 1)[0] for n in run_names]

    def empty_acc() -> dict[str, float]:
        return {
            "abs_err_cm": 0.0,
            "sq_err_m2": 0.0,
            "valid_cells": 0.0,
            "vis_err_cm": 0.0,
            "vis_cells": 0.0,
            "occ_err_cm": 0.0,
            "occ_cells": 0.0,
            "unseen_err_cm": 0.0,
            "unseen_cells": 0.0,
            "edge_err_cm": 0.0,
            "edge_cells": 0.0,
            "ret_sum": 0.0,
            "ret_cnt": 0.0,
            "cum25_sum": 0.0,
            "loc_err_sum": 0.0,
            "width_sum": 0.0,
            "over_sum": 0.0,
            "under_sum": 0.0,
            "prof_cnt": 0.0,
            "ring_sum": 0.0,
            "ring_cnt": 0.0,
            "flat_false_edges": 0.0,
            "flat_pairs": 0.0,
            "dct_low_abs": 0.0,
            "dct_mid_abs": 0.0,
            "dct_high_abs": 0.0,
            "dct_frames": 0.0,
            "hf_energy_pred": 0.0,
            "hf_energy_gt": 0.0,
            "hf_dot": 0.0,
            "sup_tp": 0.0,
            "sup_fp": 0.0,
            "sup_fn": 0.0,
            "jitter_cm_sum": 0.0,
            "jitter_cnt": 0.0,
            "gate_sum": 0.0,
            "gate_cnt": 0.0,
        }

    groups: dict[str, dict[str, float]] = {"All": empty_acc(), "Train": empty_acc(), "OOD": empty_acc(), "HighDynamic": empty_acc()}
    for t_name in sorted(set(run_terrains)):
        groups[t_name] = empty_acc()

    low_n = float(dct.low_mask.sum().item())
    mid_n = float(dct.mid_mask.sum().item())
    high_n = float(dct.high_mask.sum().item())

    for start_idx in range(0, n_data, batch_size):
        end_idx = min(start_idx + batch_size, n_data)
        raw_depth = dataset.tensors["depth"][start_idx:end_idx]
        if occlusion_percent > 0:
            depth_in = mask_random_half(raw_depth, generator=rng, percent=occlusion_percent)
        else:
            depth_in = raw_depth

        b = {k: dataset.tensors[k][start_idx:end_idx].to(device, non_blocking=True) for k in eval_keys}
        depth_in = depth_in.to(device)
        bev_in = bev_for(b, depth_in)
        bev_unmasked = bev_for(b, b["depth"])

        # Full 8-step forward so we also measure motion-compensated temporal jitter cleanly
        latent = model.encoder(bev_in, b["state"])
        if hasattr(model, "decode_with_aux"):
            h_seq, sup_seq, aux = model.decode_with_aux(latent, bev_in)
            gate_last = aux.get("gate", None)
            if gate_last is not None:
                gate_last = gate_last[:, -1]
        else:
            h_seq, sup_seq = model.decode(latent, bev_in)
            gate_last = None

        pred = h_seq[:, -1].clamp(LOW, HIGH)
        logits = sup_seq[:, -1]
        gt = b["height"][..., -23:].clamp(LOW, HIGH)
        valid = b["valid"][..., -23:].bool()
        valid_seq = b["valid_sequence"][..., -23:].bool()

        # Visibility masks on last frame
        cur_vis = (bev_in[:, -1, 1] > 0.5) & valid
        # Occluded: either historically observed / unmasked-visible but currently hidden by occlusion or camera FOV
        was_vis_unmasked = (bev_unmasked[:, -1, 1] > 0.5) & valid
        hist_mask = b["historical"][..., -23:].bool() & valid
        occ_mask = ((was_vis_unmasked & ~cur_vis) | (hist_mask & ~cur_vis)) & valid
        unseen_mask = valid & ~cur_vis & ~occ_mask

        # Edge cells (adjacent to GT height jump >= 5 cm)
        gt_safe = torch.where(valid, gt, 0.0)
        vx = valid[..., 1:] & valid[..., :-1]
        vy = valid[..., 1:, :] & valid[..., :-1, :]
        jx = (gt_safe[..., 1:] - gt_safe[..., :-1]).abs() * vx
        jy = (gt_safe[..., 1:, :] - gt_safe[..., :-1, :]).abs() * vy
        local_jump = torch.stack((
            F.pad(jx, (1, 0)),
            F.pad(jx, (0, 1)),
            F.pad(jy, (0, 0, 1, 0)),
            F.pad(jy, (0, 0, 0, 1)),
        )).amax(0)
        edge_mask = valid & (local_jump >= 0.05)

        # Flat false-edge pairs (where |dh_gt| < 1 cm, count |dh_pred| > 3 cm)
        flat_x = vx & (jx < 0.01)
        flat_y = vy & (jy < 0.01)
        dx_p = (pred[..., 1:] - pred[..., :-1]).abs()
        dy_p = (pred[..., 1:, :] - pred[..., :-1, :]).abs()
        false_x = (dx_p > 0.03) & flat_x
        false_y = (dy_p > 0.03) & flat_y

        # Spectral metrics (valid-isolated signed 2D DCT)
        gt_filled = fill_invalid_smooth(gt, valid)
        pred_filled = torch.where(valid, pred, gt_filled)
        c_gt = dct.dct2d(gt_filled)
        c_pred = dct.dct2d(pred_filled)
        c_diff = (c_pred - c_gt).abs()

        # Support classification
        sup_gt, sup_ok = support_targets(gt_safe, valid)
        sup_pred = logits > 0.0

        # High-dynamic motion mask (rapid pitch/roll >= 0.30 rad/s or yaw rate >= 0.40 rad/s)
        ang_xy = b["state"][:, -1, 3:5].norm(dim=-1)
        ang_z = b["state"][:, -1, 5].abs()
        high_dyn = (ang_xy >= 0.30) | (ang_z >= 0.40)

        abs_err_cm = (pred - gt).abs() * 100.0 * valid
        sq_err_m2 = (pred - gt).square() * valid

        # Accumulate per sample -> matching group buckets
        rids = b["run_id"].tolist()
        bsz = pred.size(0)

        # Precompute per-sample scalar summaries on GPU, plus profile/jitter per subgroup
        s_abs = abs_err_cm.sum(dim=(1, 2)).tolist()
        s_sq = sq_err_m2.sum(dim=(1, 2)).tolist()
        s_val = valid.sum(dim=(1, 2)).tolist()
        s_vis_e = (abs_err_cm * cur_vis).sum(dim=(1, 2)).tolist()
        s_vis_n = cur_vis.sum(dim=(1, 2)).tolist()
        s_occ_e = (abs_err_cm * occ_mask).sum(dim=(1, 2)).tolist()
        s_occ_n = occ_mask.sum(dim=(1, 2)).tolist()
        s_uns_e = (abs_err_cm * unseen_mask).sum(dim=(1, 2)).tolist()
        s_uns_n = unseen_mask.sum(dim=(1, 2)).tolist()
        s_edg_e = (abs_err_cm * edge_mask).sum(dim=(1, 2)).tolist()
        s_edg_n = edge_mask.sum(dim=(1, 2)).tolist()
        s_fx = (false_x.sum(dim=(1, 2)) + false_y.sum(dim=(1, 2))).tolist()
        s_fp = (flat_x.sum(dim=(1, 2)) + flat_y.sum(dim=(1, 2))).tolist()

        s_dlow = ((c_diff * dct.low_mask).sum(dim=(1, 2)) / low_n).tolist()
        s_dmid = ((c_diff * dct.mid_mask).sum(dim=(1, 2)) / mid_n).tolist()
        s_dhigh = ((c_diff * dct.high_mask).sum(dim=(1, 2)) / high_n).tolist()
        s_hfp = ((c_pred.square() * dct.high_mask).sum(dim=(1, 2))).tolist()
        s_hfg = ((c_gt.square() * dct.high_mask).sum(dim=(1, 2))).tolist()
        s_hfd = (((c_pred * c_gt) * dct.high_mask).sum(dim=(1, 2))).tolist()

        s_tp = (sup_ok & sup_pred & sup_gt).sum(dim=(1, 2)).tolist()
        s_fp_sup = (sup_ok & sup_pred & ~sup_gt).sum(dim=(1, 2)).tolist()
        s_fn_sup = (sup_ok & ~sup_pred & sup_gt).sum(dim=(1, 2)).tolist()
        hd_list = high_dyn.tolist()

        # Vectorized step-profile and motion-compensated jitter computed ONCE per sample on GPU
        prof = {k: v.tolist() for k, v in _step_profile_metrics_per_sample(pred, gt, valid).items()}
        j_sum_t, j_cnt_t = _motion_compensated_jitter_per_sample(h_seq, valid_seq, b["state"])
        s_jsum = j_sum_t.tolist()
        s_jcnt = j_cnt_t.tolist()
        s_gate = gate_last.mean(dim=(1, 2)).tolist() if gate_last is not None else None

        for i in range(bsz):
            t_name = run_terrains[rids[i]]
            split_tag = "OOD" if t_name.startswith("ood_") else "Train"
            targets = ["All", split_tag, t_name]
            if hd_list[i]:
                targets.append("HighDynamic")
            for g in targets:
                acc = groups[g]
                acc["abs_err_cm"] += s_abs[i]
                acc["sq_err_m2"] += s_sq[i]
                acc["valid_cells"] += s_val[i]
                acc["vis_err_cm"] += s_vis_e[i]
                acc["vis_cells"] += s_vis_n[i]
                acc["occ_err_cm"] += s_occ_e[i]
                acc["occ_cells"] += s_occ_n[i]
                acc["unseen_err_cm"] += s_uns_e[i]
                acc["unseen_cells"] += s_uns_n[i]
                acc["edge_err_cm"] += s_edg_e[i]
                acc["edge_cells"] += s_edg_n[i]
                acc["flat_false_edges"] += s_fx[i]
                acc["flat_pairs"] += s_fp[i]
                acc["dct_low_abs"] += s_dlow[i]
                acc["dct_mid_abs"] += s_dmid[i]
                acc["dct_high_abs"] += s_dhigh[i]
                acc["dct_frames"] += 1.0
                acc["hf_energy_pred"] += s_hfp[i]
                acc["hf_energy_gt"] += s_hfg[i]
                acc["hf_dot"] += s_hfd[i]
                acc["sup_tp"] += s_tp[i]
                acc["sup_fp"] += s_fp_sup[i]
                acc["sup_fn"] += s_fn_sup[i]
                acc["ret_sum"] += prof["ret_sum"][i]
                acc["ret_cnt"] += prof["ret_cnt"][i]
                acc["cum25_sum"] += prof["cum25_sum"][i]
                acc["loc_err_sum"] += prof["loc_err_sum"][i]
                acc["width_sum"] += prof["width_sum"][i]
                acc["over_sum"] += prof["over_sum"][i]
                acc["under_sum"] += prof["under_sum"][i]
                acc["prof_cnt"] += prof["prof_cnt"][i]
                acc["ring_sum"] += prof["ring_sum"][i]
                acc["ring_cnt"] += prof["ring_cnt"][i]
                acc["jitter_cm_sum"] += s_jsum[i]
                acc["jitter_cnt"] += s_jcnt[i]
                if s_gate is not None:
                    acc["gate_sum"] += s_gate[i]
                    acc["gate_cnt"] += 1.0

    if was_training:
        model.train()

    def div(a: float, b_val: float) -> float:
        return a / b_val if b_val > 0 else float("nan")

    results: dict[str, dict[str, float]] = {}
    for g, a in groups.items():
        tp, fp, fn = a["sup_tp"], a["sup_fp"], a["sup_fn"]
        iou = 100.0 * tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
        f1 = 100.0 * (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else float("nan")
        hf_cos = a["hf_dot"] / math.sqrt(max(a["hf_energy_pred"] * a["hf_energy_gt"], 1e-12)) if a["hf_energy_gt"] > 0 else float("nan")
        results[g] = {
            "mae_cm": div(a["abs_err_cm"], a["valid_cells"]),
            "rmse_cm": 100.0 * math.sqrt(a["sq_err_m2"] / a["valid_cells"]) if a["valid_cells"] > 0 else float("nan"),
            "visible_mae_cm": div(a["vis_err_cm"], a["vis_cells"]),
            "occluded_mae_cm": div(a["occ_err_cm"], a["occ_cells"]),
            "unseen_mae_cm": div(a["unseen_err_cm"], a["unseen_cells"]),
            "edge_mae_cm": div(a["edge_err_cm"], a["edge_cells"]),
            "single_cell_jump_retention_pct": div(a["ret_sum"], a["ret_cnt"]),
            "cum25_jump_retention_pct": div(a["cum25_sum"], a["prof_cnt"]),
            "edge_localization_err_cm": div(a["loc_err_sum"], a["prof_cnt"]),
            "step_transition_width_cm": div(a["width_sum"], a["prof_cnt"]),
            "dct_low_mae": div(a["dct_low_abs"], a["dct_frames"]),
            "dct_mid_mae": div(a["dct_mid_abs"], a["dct_frames"]),
            "dct_high_mae": div(a["dct_high_abs"], a["dct_frames"]),
            "hf_energy_recovery_pct": 100.0 * div(a["hf_energy_pred"], a["hf_energy_gt"]),
            "hf_signed_cosine": hf_cos,
            "flat_false_edge_pct": 100.0 * div(a["flat_false_edges"], a["flat_pairs"]),
            "overshoot_cm": div(a["over_sum"], a["prof_cnt"]),
            "undershoot_cm": div(a["under_sum"], a["prof_cnt"]),
            "ringing_cm": div(a["ring_sum"], a["ring_cnt"]),
            "support_iou_pct": iou,
            "support_f1_pct": f1,
            "temporal_jitter_cm": div(a["jitter_cm_sum"], a["jitter_cnt"]),
            "gate_mean": div(a["gate_sum"], a["gate_cnt"]),
            "valid_cells": a["valid_cells"],
            "step_profiles": a["prof_cnt"],
        }
    return results
