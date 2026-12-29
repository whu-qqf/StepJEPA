"""Orthonormal 2D DCT-II / IDCT-II on fixed 21x23 spatial BEV grids (ONNX & TensorRT native)."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

GRID_H = 21
GRID_W = 23
CELL_M = 0.05

# Normalized radial frequency cutoffs on (u / (H-1), v / (W-1)):
# Low: r <= 0.25 (wavelength >= 40 cm, global trend / slope)
# Mid: 0.25 < r <= 0.60 (wavelength 16.7-40 cm, stair tread / stone / gap width)
# High: r > 0.60 (wavelength 10-16.7 cm, sharp single-cell 5-10 cm step edges)
LOW_CUTOFF = 0.25
MID_CUTOFF = 0.60


def make_dct_matrix(n: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Construct orthonormal 1D DCT-II matrix D of shape [n, n] with D @ D.T = I."""
    u = torch.arange(n, dtype=torch.float64, device=device).unsqueeze(1)
    x = torch.arange(n, dtype=torch.float64, device=device).unsqueeze(0)
    mat = torch.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * n))
    scale = torch.full((n, 1), math.sqrt(2.0 / n), dtype=torch.float64, device=device)
    scale[0, 0] = math.sqrt(1.0 / n)
    return (scale * mat).to(dtype=dtype)


def make_frequency_band_masks(
    h: int = GRID_H,
    w: int = GRID_W,
    low_cutoff: float = LOW_CUTOFF,
    mid_cutoff: float = MID_CUTOFF,
    device=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (low_mask, mid_mask, high_mask, radial_freq) of shape [h, w]."""
    u = torch.arange(h, dtype=torch.float32, device=device) / max(h - 1, 1)
    v = torch.arange(w, dtype=torch.float32, device=device) / max(w - 1, 1)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    radial = torch.sqrt(uu.square() + vv.square())
    low = radial <= low_cutoff
    mid = (radial > low_cutoff) & (radial <= mid_cutoff)
    high = radial > mid_cutoff
    return low, mid, high, radial


class SpatialDCT2D(nn.Module):
    """Fixed-matrix orthonormal 2D DCT-II/IDCT-II operating strictly on the last two spatial dims."""

    def __init__(self, h: int = GRID_H, w: int = GRID_W) -> None:
        super().__init__()
        self.h = h
        self.w = w
        d_h = make_dct_matrix(h)
        d_w = make_dct_matrix(w)
        low, mid, high, radial = make_frequency_band_masks(h, w)
        dc = torch.zeros((h, w), dtype=torch.bool)
        dc[0, 0] = True
        ac_low = low & (~dc)
        self.register_buffer("d_h", d_h)
        self.register_buffer("d_h_t", d_h.t().contiguous())
        self.register_buffer("d_w", d_w)
        self.register_buffer("d_w_t", d_w.t().contiguous())
        self.register_buffer("dc_mask", dc.float())
        self.register_buffer("ac_low_mask", ac_low.float())
        self.register_buffer("low_mask", low.float())
        self.register_buffer("mid_mask", mid.float())
        self.register_buffer("high_mask", high.float())
        self.register_buffer("radial_freq", radial)
        band_stack = torch.stack((low.float(), mid.float(), high.float()), dim=0)
        self.register_buffer("band_coords", band_stack)

        # Continuous normalized wavevector coordinates (u/(H-1), v/(W-1), radial_freq) — zero binary cutoffs!
        u_norm = torch.arange(h, dtype=torch.float32) / max(h - 1, 1)
        v_norm = torch.arange(w, dtype=torch.float32) / max(w - 1, 1)
        uu, vv = torch.meshgrid(u_norm, v_norm, indexing="ij")
        cont_coords = torch.stack((uu, vv, radial), dim=0)
        self.register_buffer("continuous_coords", cont_coords)

        # Smooth 4th-order Butterworth partition of unity: Phi_L + Phi_H == 1, Phi_H(0,0) == 0, C^inf smooth (no sinc ringing)
        ratio4 = (radial / LOW_CUTOFF).pow(4)
        phi_h = ratio4 / (1.0 + ratio4)
        phi_l = 1.0 - phi_h
        self.register_buffer("butterworth_high", phi_h)
        self.register_buffer("butterworth_low", phi_l)

        # Legacy SF3 residual prior
        prior = 0.20 * ac_low.float() + 1.0 * mid.float() + 1.0 * high.float()
        self.register_buffer("residual_prior", prior)

    def dct2d(self, x: torch.Tensor) -> torch.Tensor:
        """Orthonormal 2D DCT-II over last two dimensions (..., H, W). Time dim is never transformed."""
        if int(x.size(-2)) != self.h or int(x.size(-1)) != self.w:
            raise ValueError(f"Expected spatial shape {(self.h, self.w)}, got {tuple(x.shape[-2:])}")
        orig_dtype = x.dtype
        x32 = x.float()
        c = torch.matmul(torch.matmul(self.d_h, x32), self.d_w_t)
        return c.to(orig_dtype) if orig_dtype == torch.float64 else c

    def idct2d(self, c: torch.Tensor) -> torch.Tensor:
        """Exact inverse 2D DCT-II (DCT-III) over last two dimensions (..., H, W)."""
        if int(c.size(-2)) != self.h or int(c.size(-1)) != self.w:
            raise ValueError(f"Expected spectral shape {(self.h, self.w)}, got {tuple(c.shape[-2:])}")
        orig_dtype = c.dtype
        c32 = c.float()
        x = torch.matmul(torch.matmul(self.d_h_t, c32), self.d_w)
        return x.to(orig_dtype) if orig_dtype == torch.float64 else x


def fill_invalid_smooth(
    height: torch.Tensor, valid: torch.Tensor, steps: int = 14, *, trace_safe: bool = False
) -> torch.Tensor:
    """Boundary-safe smooth extrapolation into ~valid cells before 2D DCT-II.

    Avoids zero-filling invalid cells (which would create ~78 cm artificial step cliffs
    at observation borders and corrupt high-frequency DCT coefficients).
    All valid cells remain strictly identical to `height`.
    When `trace_safe=True`, uses fixed unrolled AvgPool2d steps with no data-dependent Python branching
    for 100% static ONNX / TorchScript / TensorRT export compatibility.
    """
    orig_shape = height.shape
    h2d = height.reshape(-1, 1, orig_shape[-2], orig_shape[-1]).float()
    v2d = valid.reshape(-1, 1, orig_shape[-2], orig_shape[-1]).bool()
    v_float = v2d.float()

    # Fallback per-frame mean of valid cells (or -0.75 m nominal ground if completely empty).
    denom = v_float.sum(dim=(-2, -1), keepdim=True)
    mean_val = torch.where(
        denom > 0,
        (torch.where(v2d, h2d, 0.0)).sum(dim=(-2, -1), keepdim=True) / denom.clamp_min(1.0),
        torch.full_like(denom, -0.75),
    )

    cur = torch.where(v2d, h2d, mean_val)
    known = v_float

    if trace_safe:
        for _ in range(steps):
            w_avg = F.avg_pool2d(F.pad(cur * known, (1, 1, 1, 1)), kernel_size=3, stride=1)
            w_cnt = F.avg_pool2d(F.pad(known, (1, 1, 1, 1)), kernel_size=3, stride=1)
            has_nb = w_cnt > 1e-5
            prop = torch.where(has_nb, w_avg / w_cnt.clamp_min(1e-5), cur)
            cur = torch.where(v2d, h2d, prop)
            known = torch.where(v2d, torch.ones_like(known), has_nb.to(known.dtype))
    else:
        kernel = h2d.new_ones((1, 1, 3, 3))
        for _ in range(steps):
            if bool((known > 0).all()):
                break
            weighted_sum = F.conv2d(cur * known, kernel, padding=1)
            weight_count = F.conv2d(known, kernel, padding=1)
            has_neighbor = weight_count > 0
            propagated = torch.where(has_neighbor, weighted_sum / weight_count.clamp_min(1.0), cur)
            cur = torch.where(v2d, h2d, propagated)
            known = torch.where(v2d | has_neighbor, 1.0, 0.0)

    # Smooth the extrapolated (~valid) zone slightly while keeping valid cells strictly exact.
    for _ in range(2):
        avg = F.avg_pool2d(F.pad(cur, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        cur = torch.where(v2d, h2d, avg)

    return cur.reshape(orig_shape).to(height.dtype)
