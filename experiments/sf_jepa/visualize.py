"""Publication-grade 10-item unified-scale comparison visualizations for SF-JEPA."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dct2d import CELL_M, GRID_H, GRID_W, LOW_CUTOFF, MID_CUTOFF, SpatialDCT2D, fill_invalid_smooth
from .dataset_cache import bev_for, mask_random_half
from .models import LOW, HIGH


def _find_representative_sample(dataset, terrain_prefix: str, require_step: bool = True) -> int:
    """Pick a deterministic representative sample index from `dataset` with strong step/obstacle geometry."""
    best_idx = 0
    best_score = -1.0
    for idx in range(0, len(dataset), max(len(dataset) // 1500, 1)):
        rid = int(dataset.tensors["run_id"][idx].item())
        rname = dataset.runs[rid]["name"]
        if not rname.startswith(terrain_prefix):
            continue
        gt = dataset.tensors["height"][idx, ..., -23:]
        val = dataset.tensors["valid"][idx, ..., -23:].bool()
        if float(val.float().mean().item()) < 0.75:
            continue
        if require_step:
            vx = val[:, 1:] & val[:, :-1]
            dx = ((gt[:, 1:] - gt[:, :-1]).abs() * vx)
            # Prefer clear central longitudinal stair/edge jump
            center_score = float(dx[7:14, 5:18].max().item())
        else:
            center_score = float(val.float().mean().item())
        if center_score > best_score:
            best_score = center_score
            best_idx = idx
    return best_idx


@torch.inference_mode()
def render_10panel_comparison(
    baseline_model: torch.nn.Module,
    sf_jepa_model: torch.nn.Module,
    dataset,
    sample_idx: int,
    out_path: Path,
    occlusion_percent: int = 0,
    title_prefix: str = "",
    extra_models: dict[str, torch.nn.Module] | None = None,
) -> Path:
    """Render all 10 required diagnostic views with strictly unified axes, colorbars, and physical units."""
    device = next(sf_jepa_model.parameters()).device
    dct = SpatialDCT2D(GRID_H, GRID_W).to(device)
    sample = dataset[sample_idx]
    batch = {k: (v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else torch.tensor([v], device=device)) for k, v in sample.items()}

    depth_raw = batch["depth"]
    if occlusion_percent > 0:
        rng = torch.Generator(device="cpu").manual_seed(611 + sample_idx)
        depth_in = mask_random_half(depth_raw.cpu(), generator=rng, percent=occlusion_percent).to(device)
    else:
        depth_in = depth_raw

    bev_in = bev_for(batch, depth_in)
    gt = batch["height"][0, ..., -23:].clamp(LOW, HIGH)
    valid = batch["valid"][0, ..., -23:].bool()

    # Baseline BEV-SRU prediction
    base_h, _ = baseline_model(bev_in, batch["state"], last_only=True)
    base_h = base_h[0, -1].clamp(LOW, HIGH)

    # SF-JEPA (SF3) prediction + residual + adaptive Gate
    sf_lat = sf_jepa_model.encoder(bev_in, batch["state"])
    sf_h_seq, _, sf_aux = sf_jepa_model.decode_with_aux(sf_lat[:, -1:], bev_in[:, -1:])
    sf_h = sf_h_seq[0, -1].clamp(LOW, HIGH)
    sf_res_cm = (sf_aux["spatial_residual"][0, -1] * 100.0) if "spatial_residual" in sf_aux else torch.zeros_like(sf_h)
    sf_gate = sf_aux["gate"][0, -1] if "gate" in sf_aux else torch.zeros_like(sf_h)

    extra_preds: dict[str, np.ndarray] = {}
    if extra_models:
        for name, m in extra_models.items():
            eh, _ = m(bev_in, batch["state"], last_only=True)
            extra_preds[name] = eh[0, -1].clamp(LOW, HIGH).cpu().numpy()

    # Spectra (valid-isolated signed 2D DCT log10 magnitude in cm)
    gt_filled = fill_invalid_smooth(gt.unsqueeze(0), valid.unsqueeze(0))[0]
    base_filled = torch.where(valid, base_h, gt_filled)
    sf_filled = torch.where(valid, sf_h, gt_filled)
    spec_gt = (dct.dct2d(gt_filled).abs() * 100.0).cpu().numpy()
    spec_base = (dct.dct2d(base_filled).abs() * 100.0).cpu().numpy()
    spec_sf = (dct.dct2d(sf_filled).abs() * 100.0).cpu().numpy()

    # Convert spatial maps to numpy (cm and m) with NaN masking on ~valid for clean ground-truth display
    valid_np = valid.cpu().numpy()
    gt_np = gt.cpu().numpy()
    base_np = base_h.cpu().numpy()
    sf_np = sf_h.cpu().numpy()
    coarse_vis = (bev_in[0, -1, 1].cpu().numpy() > 0.5)
    coarse_np = np.where(coarse_vis, bev_in[0, -1, 0].cpu().numpy() - 0.5, np.nan)
    gt_masked = np.where(valid_np, gt_np, np.nan)

    err_base_cm = np.where(valid_np, np.abs(base_np - gt_np) * 100.0, np.nan)
    err_sf_cm = np.where(valid_np, np.abs(sf_np - gt_np) * 100.0, np.nan)

    # Unified elevation colorbar range derived from GT + predictions on this scene (shared across Panels 2, 3, 4, 5!)
    valid_vals = gt_np[valid_np]
    h_vmin = float(np.floor((valid_vals.min() - 0.05) * 20.0) / 20.0) if valid_vals.size else -1.0
    h_vmax = float(np.ceil((valid_vals.max() + 0.05) * 20.0) / 20.0) if valid_vals.size else 0.2
    if h_vmax - h_vmin < 0.20:
        mid = 0.5 * (h_vmin + h_vmax)
        h_vmin, h_vmax = mid - 0.12, mid + 0.12

    x_coords = np.arange(GRID_W) * CELL_M - 0.30
    y_coords = np.arange(GRID_H) * CELL_M - 0.50
    extent = [x_coords[0] - 0.025, x_coords[-1] + 0.025, y_coords[0] - 0.025, y_coords[-1] + 0.025]

    # Pick longitudinal profile row with strongest valid GT jump near y=0
    vx_np = valid_np[:, 1:] & valid_np[:, :-1]
    jumps_by_row = (np.abs(gt_np[:, 1:] - gt_np[:, :-1]) * vx_np).max(axis=1)
    center_rows = np.arange(5, 16)
    best_row = int(center_rows[np.argmax(jumps_by_row[center_rows])]) if jumps_by_row[center_rows].max() > 0 else 10
    y_slice_m = y_coords[best_row]

    fig, axes = plt.subplots(3, 4, figsize=(20, 13.5), constrained_layout=True)
    rname = dataset.runs[int(sample["run_id"])]["name"]
    fig.suptitle(
        f"{title_prefix}SF-JEPA 10-View Diagnostic | Run: {rname} (idx={sample_idx}) | Occlusion: {occlusion_percent}% | Slice y={y_slice_m:+.2f} m",
        fontsize=14,
        fontweight="bold",
    )

    cmap_h = plt.cm.viridis.copy()
    cmap_h.set_bad("#d9d9d9")
    cmap_err = plt.cm.inferno.copy()
    cmap_err.set_bad("#d9d9d9")

    # (1) Raw Depth Image (last frame, metres)
    ax = axes[0, 0]
    depth_m = (depth_in[0, -1, 0].cpu().numpy()) * 2.5
    im_d = ax.imshow(depth_m, cmap="plasma", vmin=0.0, vmax=2.5, aspect="auto")
    ax.set_title("1. Input Depth (t, m)")
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    fig.colorbar(im_d, ax=ax, fraction=0.046, pad=0.03, label="Depth (m)")

    # (2) Coarse Projected BEV
    ax = axes[0, 1]
    im_c = ax.imshow(coarse_np, cmap=cmap_h, vmin=h_vmin, vmax=h_vmax, origin="lower", extent=extent)
    ax.axhline(y_slice_m, color="white", ls="--", lw=1.0)
    ax.set_title(f"2. Coarse Projected BEV (vis={coarse_vis.mean()*100:.0f}%)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.03, label="Height (m)")

    # (3) Ground-Truth Elevation
    ax = axes[0, 2]
    im_g = ax.imshow(gt_masked, cmap=cmap_h, vmin=h_vmin, vmax=h_vmax, origin="lower", extent=extent)
    ax.axhline(y_slice_m, color="white", ls="--", lw=1.0)
    ax.set_title("3. Ground-Truth Elevation (m)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_g, ax=ax, fraction=0.046, pad=0.03, label="Height (m)")

    # (4) Original BEV-SRU Reconstruction
    ax = axes[0, 3]
    im_b = ax.imshow(base_np, cmap=cmap_h, vmin=h_vmin, vmax=h_vmax, origin="lower", extent=extent)
    ax.axhline(y_slice_m, color="white", ls="--", lw=1.0)
    ax.set_title(f"4. Original BEV-SRU (MAE={np.nanmean(err_base_cm):.2f} cm)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_b, ax=ax, fraction=0.046, pad=0.03, label="Height (m)")

    vname = getattr(sf_jepa_model, "variant", "SF3")
    gate_label = "Wiener Gain K(x)" if getattr(sf_jepa_model, "is_ortho_wiener", False) else "Adaptive Gate"

    # (5) Primary SF-JEPA Reconstruction
    ax = axes[1, 0]
    im_s = ax.imshow(sf_np, cmap=cmap_h, vmin=h_vmin, vmax=h_vmax, origin="lower", extent=extent)
    ax.axhline(y_slice_m, color="white", ls="--", lw=1.0)
    ax.set_title(f"5. {vname} (MAE={np.nanmean(err_sf_cm):.2f} cm)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_s, ax=ax, fraction=0.046, pad=0.03, label="Height (m)")

    # (6a & 6b) Absolute Error Maps (Unified [0, 15] cm colorbar!)
    err_vmax = 15.0
    ax = axes[1, 1]
    im_eb = ax.imshow(err_base_cm, cmap=cmap_err, vmin=0.0, vmax=err_vmax, origin="lower", extent=extent)
    ax.set_title("6a. |Error| Original BEV-SRU (cm)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_eb, ax=ax, fraction=0.046, pad=0.03, label="|Error| (cm)")

    ax = axes[1, 2]
    im_es = ax.imshow(err_sf_cm, cmap=cmap_err, vmin=0.0, vmax=err_vmax, origin="lower", extent=extent)
    ax.set_title(f"6b. |Error| {vname} (cm)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_es, ax=ax, fraction=0.046, pad=0.03, label="|Error| (cm)")

    # (7) 2D DCT Spectrum Comparison (Tiled GT | BEV-SRU | SF-JEPA on unified log10(|C|+0.05 cm) scale)
    ax = axes[1, 3]
    sep = np.full((GRID_H, 1), np.nan)
    log_gt = np.log10(spec_gt + 0.05)
    log_base = np.log10(spec_base + 0.05)
    log_sf = np.log10(spec_sf + 0.05)
    s_vmin = float(min(log_gt.min(), log_base.min(), log_sf.min()))
    s_vmax = float(max(log_gt.max(), log_base.max(), log_sf.max()))
    tiled_spec = np.concatenate([log_gt, sep, log_base, sep, log_sf], axis=1)
    cmap_sp = plt.cm.magma.copy()
    cmap_sp.set_bad("white")
    im_sp = ax.imshow(tiled_spec, cmap=cmap_sp, vmin=s_vmin, vmax=s_vmax, origin="lower", aspect="auto")
    ax.set_xticks([11, 35, 59])
    ax.set_xticklabels(["GT", "BEV-SRU", vname])
    ax.set_ylabel("DCT u (y-freq)")
    ax.set_title("7. 2D DCT Spectrum log10(|C| cm)")
    fig.colorbar(im_sp, ax=ax, fraction=0.046, pad=0.03, label="log10(cm)")

    # (8) Longitudinal Height Profile along y = y_slice_m
    ax = axes[2, 0]
    row_v = valid_np[best_row]
    ax.plot(x_coords[row_v], gt_np[best_row][row_v] * 100.0, "k-o", lw=2.2, ms=4, label="GT")
    ax.plot(x_coords, base_np[best_row] * 100.0, "--s", color="#d95f02", lw=1.8, ms=3.5, label="Orig BEV-SRU")
    for ename, ep in extra_preds.items():
        ax.plot(x_coords, ep[best_row] * 100.0, ":", lw=1.5, label=ename)
    ax.plot(x_coords, sf_np[best_row] * 100.0, "-^", color="#1b9e77", lw=2.0, ms=4, label=vname)
    ax.set_title(f"8. Longitudinal Height Profile (y={y_slice_m:+.2f} m)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Elevation (cm)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # (9) Longitudinal Edge Gradient Profile (dh / dx in cm per 5cm cell)
    ax = axes[2, 1]
    x_mid = 0.5 * (x_coords[1:] + x_coords[:-1])
    row_vx = row_v[1:] & row_v[:-1]
    grad_gt = np.where(row_vx, np.diff(gt_np[best_row]) * 100.0, np.nan)
    grad_base = np.diff(base_np[best_row]) * 100.0
    grad_sf = np.diff(sf_np[best_row]) * 100.0
    ax.plot(x_mid, grad_gt, "k-o", lw=2.2, ms=4, label="GT Δh/Δx")
    ax.plot(x_mid, grad_base, "--s", color="#d95f02", lw=1.8, ms=3.5, label="BEV-SRU Δh/Δx")
    ax.plot(x_mid, grad_sf, "-^", color="#1b9e77", lw=2.0, ms=4, label=f"{vname} Δh/Δx")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_title("9. Edge Gradient Profile (cm / 5cm cell)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Δh (cm/cell)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # (10a) High-Frequency Spatial Residual IDCT(C_residual) (cm, symmetric seismic scale)
    ax = axes[2, 2]
    res_np = sf_res_cm.cpu().numpy()
    rmax = max(float(np.abs(res_np).max()), 2.0)
    im_r = ax.imshow(res_np, cmap="coolwarm", vmin=-rmax, vmax=rmax, origin="lower", extent=extent)
    ax.set_title("10a. Frequency Residual IDCT(C_res) (cm)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_r, ax=ax, fraction=0.046, pad=0.03, label="Residual (cm)")

    # (10b) Closed-Form Wiener Gain / Adaptive Gate Heatmap ([0, 1] fixed scale)
    ax = axes[2, 3]
    gate_np = sf_gate.cpu().numpy()
    im_gt_map = ax.imshow(gate_np, cmap="YlGnBu", vmin=0.0, vmax=1.0, origin="lower", extent=extent)
    ax.set_title(f"10b. {gate_label} (mean={gate_np.mean():.3f})")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_gt_map, ax=ax, fraction=0.046, pad=0.03, label=f"{gate_label} [0, 1]")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    baseline_model: torch.nn.Module,
    models_dict: dict[str, torch.nn.Module],
    test_dataset,
    out_dir: Path,
) -> list[Path]:
    """Generate 10-panel diagnostic figures across Stairs, Gaps, Stepping Stones, and Flat under 0% & 50% occlusion."""
    sf_main = models_dict.get("SF_OrthoWiener", models_dict["SF3"])
    main_tag = "SF-OrthoWiener" if "SF_OrthoWiener" in models_dict else "SF3"
    extras = {
        k: v
        for k, v in models_dict.items()
        if k in ("SF1", "SF_FreqOnly", "SF3_NoJEPA", "SF3", "SF_OrthoWiener_NoJEPA") and k != ("SF_OrthoWiener" if "SF_OrthoWiener" in models_dict else "SF3")
    }
    generated: list[Path] = []

    scenes = [
        ("pyramid_stairs_inv", True, "upstairs"),
        ("ood_concentric_gaps", True, "concentric_gaps"),
        ("stepping_stones", True, "stepping_stones"),
        ("boxes", True, "boxes"),
        ("flat", False, "flat"),
    ]
    for prefix, req_step, slug in scenes:
        idx = _find_representative_sample(test_dataset, prefix, require_step=req_step)
        for occ in (0, 50):
            out_file = out_dir / f"sf_jepa_10panel_{slug}_occ{occ}.png"
            render_10panel_comparison(
                baseline_model=baseline_model,
                sf_jepa_model=sf_main,
                dataset=test_dataset,
                sample_idx=idx,
                out_path=out_file,
                occlusion_percent=occ,
                title_prefix=f"[{slug.upper()} | {main_tag}] ",
                extra_models=extras,
            )
            generated.append(out_file)
    return generated
