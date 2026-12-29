"""SF0-SF3 models, dual-domain Spatial-Frequency JEPA, losses, and ONNX-compatible inference."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dct2d import CELL_M, GRID_H, GRID_W, SpatialDCT2D, fill_invalid_smooth

LOW, HIGH = -1.5, 0.5
SUPPORT_FLOOR = -1.35
# Nyquist half-cell localization variance sigma_0^2 = (Delta_x / 2)^2 = (0.025 m)^2 = 6.25e-4 m^2
LOG_SIGMA0_SQ = float(torch.tensor((0.5 * CELL_M) ** 2).log().item())


def support_targets(height: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 9-cell valid neighborhood support definition matching baseline BEV-SRU."""
    size = height.shape
    h = height.reshape(-1, 1, *size[-2:])
    v = valid.reshape_as(h).bool()
    safe_h = torch.where(v, h, 0.0)
    hi = F.max_pool2d(safe_h, 3, stride=1, padding=1)
    lo = -F.max_pool2d(-safe_h, 3, stride=1, padding=1)
    complete = F.avg_pool2d(v.float(), 3, stride=1, padding=1) == 1.0
    support = (lo > SUPPORT_FLOOR) & ((hi - lo) <= 0.25)
    return support.reshape(size), complete.reshape(size)


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer preventing JEPA representation collapse."""

    def __init__(self, knots: int = 17, num_proj: int = 128) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        proj32 = proj.float()
        directions = torch.randn(proj32.size(-1), self.num_proj, device=proj.device, dtype=torch.float32)
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
        x_t = (proj32 @ directions).unsqueeze(-1) * self.t
        error = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (error @ self.weights) * proj32.size(-2)
        return statistic.mean().to(dtype=proj.dtype)


def spatial_block(in_channels: int, out_channels: int, *, stride: int = 1) -> nn.Sequential:
    groups = 8 if out_channels % 8 == 0 else 4
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GroupNorm(groups, out_channels),
        nn.GELU(),
    )


class SharedBEVSRUEncoder(nn.Module):
    """Exact Shared Context Encoder from deployed BEV-SRU (warp=True)."""

    def __init__(self, warp: bool = True) -> None:
        super().__init__()
        self.warp = warp
        self.conv_rnn = False
        self.spatial = nn.Sequential(spatial_block(2, 32), spatial_block(32, 64))
        self.proprio = nn.Sequential(nn.LayerNorm(99), nn.Linear(99, 128))
        self.update = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, groups=128),
            nn.Conv2d(128, 128, 1),
        )
        self.attention = nn.Conv2d(64, 1, 1)

    @staticmethod
    def warp_hidden(hidden: torch.Tensor, previous_state: torch.Tensor, current_state: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
        _, _, height, width = hidden.shape
        dtype = torch.float32 if hidden.dtype in (torch.bfloat16, torch.float16) else hidden.dtype
        device = hidden.device

        def planar_twist(state: torch.Tensor):
            s = state.to(device=device, dtype=dtype)
            return s[:, :2], s[:, 5]

        prev_vel, prev_rate = planar_twist(previous_state)
        curr_vel, curr_rate = planar_twist(current_state)
        dyaw = (prev_rate + curr_rate) * (0.5 * dt)
        cos_yaw, sin_yaw = dyaw.cos(), dyaw.sin()
        vx, vy = curr_vel.unbind(-1)
        curr_in_prev = torch.stack((cos_yaw * vx - sin_yaw * vy, sin_yaw * vx + cos_yaw * vy), -1)
        dx, dy = ((prev_vel + curr_in_prev) * (0.5 * dt)).unbind(-1)

        x_min = -0.30
        y_min = -0.05 * (height - 1) / 2.0
        x = torch.arange(width, device=device, dtype=dtype) * 0.05 + x_min
        y = torch.arange(height, device=device, dtype=dtype) * 0.05 + y_min
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        cos_2d, sin_2d = cos_yaw[:, None, None], sin_yaw[:, None, None]
        source_x = cos_2d * xx - sin_2d * yy + dx[:, None, None]
        source_y = sin_2d * xx + cos_2d * yy + dy[:, None, None]
        grid_x = 2.0 * (source_x - x_min) / ((width - 1) * 0.05) - 1.0
        grid_y = 2.0 * (source_y - y_min) / ((height - 1) * 0.05) - 1.0
        grid = torch.stack((grid_x, grid_y), dim=-1)
        with torch.autocast(device_type=device.type, enabled=False):
            warped = F.grid_sample(hidden.to(dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return warped.to(hidden.dtype)

    def forward(
        self,
        bev: torch.Tensor,
        state: torch.Tensor,
        hidden: torch.Tensor | None = None,
        previous_state: torch.Tensor | None = None,
        dt: float = 0.1,
    ) -> torch.Tensor:
        batch, steps = bev.shape[:2]
        features = self.spatial(bev.flatten(0, 1)).unflatten(0, (batch, steps))
        scale, bias = self.proprio(state).chunk(2, dim=-1)
        features = features * (1.0 + scale.tanh()[..., None, None]) + bias[..., None, None]
        if hidden is None:
            hidden = torch.zeros_like(features[:, 0])
        history = []
        for index, feature in enumerate(features.unbind(1)):
            if self.warp and index == 0 and previous_state is not None:
                hidden = self.warp_hidden(hidden, previous_state, state[:, index], dt)
            elif self.warp and index > 0:
                hidden = self.warp_hidden(hidden, state[:, index - 1], state[:, index], dt)
            gate, proposal = self.update(torch.cat((feature, hidden), dim=1)).chunk(2, dim=1)
            weight = gate.sigmoid() * self.attention(feature).sigmoid()
            hidden = torch.lerp(hidden, proposal.tanh().to(hidden.dtype), weight.to(hidden.dtype))
            history.append(hidden)
        return torch.stack(history, dim=1)


class Refiner(nn.Module):
    """Exact Spatial Decoder from deployed BEV-SRU (out_channels=2, or 3 with Wiener log-variance)."""

    def __init__(self, out_channels: int = 2) -> None:
        super().__init__()
        self.down1 = spatial_block(64, 48, stride=2)
        self.down2 = spatial_block(48, 64, stride=2)
        self.middle = spatial_block(64, 64)
        self.up1 = spatial_block(112, 48)
        self.up2 = spatial_block(114, 32)
        self.head = nn.Conv2d(32, out_channels, 1)

    def forward_with_features(self, features: torch.Tensor, coarse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mid = self.down1(features)
        deep = self.middle(self.down2(mid))
        up = F.interpolate(deep, size=mid.shape[-2:], mode="bilinear", align_corners=False)
        mid = self.up1(torch.cat((mid, up), dim=1))
        up = F.interpolate(mid, size=features.shape[-2:], mode="bilinear", align_corners=False)
        dec_feat = self.up2(torch.cat((features, up, coarse), dim=1))
        return self.head(dec_feat), dec_feat

    def forward(self, features: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_features(features, coarse)
        return out


class SpectralEncoder(nn.Module):
    """Encodes band-standardized signed 2D DCT map + 3 band coordinate masks into spectral embeddings."""

    def __init__(self, in_channels: int = 4, hidden_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, hidden_channels, 3, padding=1),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class LossWeights:
    height: float = 1.0
    spatial_jepa: float = 0.01
    spatial_sigreg: float = 0.0005
    frequency_jepa: float = 0.15
    frequency_sigreg: float = 0.0005
    frequency_recon: float = 0.06
    gradient: float = 0.25
    edge: float = 0.35
    support: float = 0.10


class SFJEPAModel(nn.Module):
    """Unified implementation of SF0..SF3, No-JEPA/FreqOnly ablations, and zero-heuristic SF_OrthoWiener."""

    VALID_VARIANTS = (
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
    )
    DUAL_DOMAIN_VARIANTS = ("SF3_NoJEPA", "SF3_SpJEPA", "SF3")
    ORTHO_WIENER_VARIANTS = ("SF_OrthoWiener_NoJEPA", "SF_OrthoWiener")

    def __init__(
        self,
        variant: str = "SF3",
        weights: LossWeights | None = None,
        band_std: tuple[float, ...] = (15.0, 0.30, 0.078, 0.032),
        mode_std: torch.Tensor | None = None,
        ema_tau: float = 0.004,
    ) -> None:
        super().__init__()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {self.VALID_VARIANTS}")
        self.variant = variant
        self.is_dual_domain = variant in self.DUAL_DOMAIN_VARIANTS
        self.is_ortho_wiener = variant in self.ORTHO_WIENER_VARIANTS
        self.is_freq_only = variant == "SF_FreqOnly"
        self.has_spatial_jepa = variant in ("SF0", "SF1", "SF2", "SF3_SpJEPA", "SF3", "SF_OrthoWiener")
        self.has_freq_jepa = variant in ("SF_FreqOnly", "SF3", "SF_OrthoWiener")
        self.weights = weights or LossWeights()
        self.ema_tau = ema_tau

        # 1. Shared Context Encoder & Spatial Decoder
        self.encoder = SharedBEVSRUEncoder(warp=True)
        if not self.is_freq_only:
            # OrthoWiener outputs 3 channels: (mu_sp, log_sigma_sp^2, support_logit) -> deletes black-box gate_head!
            self.refiner = Refiner(out_channels=3 if self.is_ortho_wiener else 2)
            if self.is_ortho_wiener:
                with torch.no_grad():
                    self.refiner.head.weight[1].normal_(0.0, 0.01)
                    self.refiner.head.bias[1].fill_(LOG_SIGMA0_SQ - 1.0)
        self.dct = SpatialDCT2D(GRID_H, GRID_W)

        # Empirical per-band DCT standard deviations (legacy variants) + exact 21x23 per-mode spectrum (OrthoWiener)
        if len(band_std) == 3:
            dc_s, aclow_s, mid_s, high_s = max(band_std[0] * 4.0, 1.0), band_std[0], band_std[1], band_std[2]
        else:
            dc_s, aclow_s, mid_s, high_s = band_std
        scale_map = (
            max(dc_s, 1e-3) * self.dct.dc_mask
            + max(aclow_s, 1e-3) * self.dct.ac_low_mask
            + max(mid_s, 1e-3) * self.dct.mid_mask
            + max(high_s, 1e-3) * self.dct.high_mask
        ).clamp_min(1e-4)
        self.register_buffer("dct_scale", scale_map)

        init_mode_std = mode_std.float().clamp_min(1e-3) if mode_std is not None else scale_map.clone()
        self.register_buffer("mode_std", init_mode_std)

        # 2a. Pure Frequency-Only Decoder
        if self.is_freq_only:
            self.freq_encoder = SpectralEncoder(in_channels=4, hidden_channels=64)
            self.freq_context_fusion = nn.Sequential(
                spatial_block(64 + 64 + 4, 96),
                spatial_block(96, 96),
                spatial_block(96, 96),
                spatial_block(96, 64),
            )
            self.freq_full_head = nn.Sequential(
                spatial_block(64, 32),
                nn.Conv2d(32, 2, 1),
            )
            nn.init.zeros_(self.freq_full_head[-1].weight)
            nn.init.zeros_(self.freq_full_head[-1].bias)

        # 2b. Principled Orthogonal-Wiener Spectral Branch (NO gate_head MLP, NO heuristic band masks!)
        if self.is_ortho_wiener:
            self.freq_encoder = SpectralEncoder(in_channels=4, hidden_channels=64)
            self.freq_context_fusion = nn.Sequential(
                nn.Conv2d(64 + 64 + 1, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
            self.freq_residual_head = nn.Sequential(
                spatial_block(64, 32),
                nn.Conv2d(32, 1, 1),
            )
            nn.init.zeros_(self.freq_residual_head[-1].weight)
            nn.init.zeros_(self.freq_residual_head[-1].bias)

        # 2c. Legacy SF3 Dual-Domain Spectral Branch & Black-Box Gate
        if self.is_dual_domain:
            self.freq_encoder = SpectralEncoder(in_channels=4, hidden_channels=64)
            self.freq_context_fusion = nn.Sequential(
                nn.Conv2d(64 + 64 + 1, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
            self.freq_residual_head = nn.Sequential(
                spatial_block(64, 32),
                nn.Conv2d(32, 1, 1),
            )
            nn.init.zeros_(self.freq_residual_head[-1].weight)
            nn.init.zeros_(self.freq_residual_head[-1].bias)

            self.gate_head = nn.Sequential(
                nn.Conv2d(64 + 32 + 2, 32, 3, padding=1),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 1, 1),
            )
            nn.init.normal_(self.gate_head[-1].weight, mean=0.0, std=0.01)
            nn.init.constant_(self.gate_head[-1].bias, -1.0)

        # 3. Training-only Spatial JEPA modules (initialized AFTER all online inference parameters)
        if self.has_spatial_jepa or self.has_freq_jepa:
            self.sigreg = SIGReg(num_proj=128)
        if self.has_spatial_jepa:
            self.target_encoder = deepcopy(self.encoder).requires_grad_(False)
            self.predictor = nn.Sequential(spatial_block(64, 64), nn.Conv2d(64, 64, 3, padding=1))
            self.sigreg_projection = nn.Conv2d(64, 64, 1)

        # 4. Training-only Frequency JEPA modules (SF3 only)
        if self.has_freq_jepa:
            self.freq_target_encoder = deepcopy(self.freq_encoder).requires_grad_(False)
            self.freq_predictor = nn.Sequential(
                spatial_block(64, 64),
                nn.Conv2d(64, 64, 3, padding=1),
            )
            self.freq_sigreg_projection = nn.Conv2d(64, 64, 1)

    @torch.no_grad()
    def set_band_std(self, low_std: float, mid_std: float, high_std: float, dc_std: float | None = None) -> None:
        dc_val = max(dc_std if dc_std is not None else low_std * 4.0, 1e-3)
        scale_map = (
            dc_val * self.dct.dc_mask
            + max(low_std, 1e-3) * self.dct.ac_low_mask
            + max(mid_std, 1e-3) * self.dct.mid_mask
            + max(high_std, 1e-3) * self.dct.high_mask
        )
        self.dct_scale.copy_(scale_map)

    @torch.no_grad()
    def set_mode_std(self, mode_std: torch.Tensor) -> None:
        self.mode_std.copy_(mode_std.to(device=self.mode_std.device, dtype=self.mode_std.dtype).clamp_min(1e-3))

    def _spectral_input(self, height_2d: torch.Tensor) -> torch.Tensor:
        """Convert [N, 21, 23] height map into standardized 4-channel spectral tensor [N, 4, 21, 23]."""
        scale = self.mode_std if self.is_ortho_wiener else self.dct_scale
        coord_buf = self.dct.continuous_coords if self.is_ortho_wiener else self.dct.band_coords
        c_norm = (self.dct.dct2d(height_2d) / scale).clamp(-15.0, 15.0)
        coords = coord_buf.unsqueeze(0).expand(height_2d.size(0), -1, -1, -1)
        return torch.cat((c_norm.unsqueeze(1), coords), dim=1)

    def decode_with_aux(
        self, latent: torch.Tensor, bev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Decode (H_final, support_logits) plus intermediate tensors for losses & visualization."""
        b, t = latent.shape[:2]
        n = b * t
        lat_flat = latent.flatten(0, 1)
        bev_flat = bev.flatten(0, 1)

        if self.is_freq_only:
            # 100% Pure Frequency-Domain Decoding (NO Spatial U-Net Refiner, NO Spatial Gate!)
            coarse_norm, coarse_valid = bev_flat[:, 0].float(), bev_flat[:, 1].float()
            coarse_h = coarse_norm - 0.5
            online_h_for_dct = fill_invalid_smooth(coarse_h, coarse_valid > 0.5, steps=8, trace_safe=True)
            c_base = self.dct.dct2d(online_h_for_dct)
            spec_in = self._spectral_input(online_h_for_dct)
            e_freq_obs = self.freq_encoder(spec_in)
            z_ctx_dct = self.dct.dct2d(lat_flat.float()) / 2.0
            z_freq_ctx = self.freq_context_fusion(torch.cat((z_ctx_dct, e_freq_obs, spec_in), dim=1))
            raw_c_h, raw_c_sup = self.freq_full_head(z_freq_ctx).unbind(1)
            c_delta = raw_c_h * self.dct_scale
            c_pred = c_base + c_delta
            h_final = self.dct.idct2d(c_pred).clamp(LOW, HIGH)
            raw_sup = self.dct.idct2d(raw_c_sup)
            delta_h = self.dct.idct2d(c_delta)
            aux = {
                "c_pred": c_pred.unflatten(0, (b, t)),
                "delta_h": delta_h.unflatten(0, (b, t)),
                "z_freq_ctx": z_freq_ctx.unflatten(0, (b, t)),
                "e_freq_obs": e_freq_obs.unflatten(0, (b, t)),
            }
            return h_final.unflatten(0, (b, t)), raw_sup.unflatten(0, (b, t)), aux

        raw_out, dec_feat = self.refiner.forward_with_features(lat_flat, bev_flat)
        if raw_out.dtype in (torch.bfloat16, torch.float16):
            raw_out = raw_out.float()
            dec_feat = dec_feat.float()

        if self.is_ortho_wiener:
            raw_h, raw_logvar, raw_sup = raw_out.unbind(1)
            h_spatial = raw_h.tanh() - 0.5
            # Bound log(sigma_sp^2) symmetrically within +-6 nats around Nyquist half-cell log(sigma_0^2)
            logvar_sp = raw_logvar.clamp(LOG_SIGMA0_SQ - 6.0, LOG_SIGMA0_SQ + 6.0)
            # Closed-form Spatial Wiener Gain: K(x) = sigma_sp^2 / (sigma_sp^2 + sigma_0^2) == sigmoid(s - log(sigma_0^2))
            wiener_gain = torch.sigmoid(logvar_sp - LOG_SIGMA0_SQ)

            coarse_norm, coarse_valid = bev_flat[:, 0], bev_flat[:, 1]
            coarse_h = coarse_norm - 0.5
            online_h_for_dct = torch.where(coarse_valid > 0.5, coarse_h, h_spatial.detach())
            spec_in = self._spectral_input(online_h_for_dct)
            e_freq_obs = self.freq_encoder(spec_in)

            z_ctx_dct = self.dct.dct2d(lat_flat.float()) / 2.0
            c_spatial_white = (self.dct.dct2d(h_spatial) / self.mode_std).clamp(-15.0, 15.0).unsqueeze(1)
            z_freq_ctx = self.freq_context_fusion(torch.cat((z_ctx_dct, e_freq_obs, c_spatial_white), dim=1))

            # Smooth 4th-order Butterworth high-pass shock spectrum (no 0.35 tanh, no binary cutoffs)
            raw_c_shock = self.freq_residual_head(z_freq_ctx).squeeze(1)
            c_residual = raw_c_shock * self.mode_std * self.dct.butterworth_high
            spatial_residual = self.dct.idct2d(c_residual)

            delta_h = wiener_gain * spatial_residual
            h_unclamped = h_spatial + delta_h
            h_final = h_unclamped.clamp(LOW, HIGH)

            aux = {
                "h_spatial": h_spatial.unflatten(0, (b, t)),
                "h_unclamped": h_unclamped.unflatten(0, (b, t)),
                "logvar_sp": logvar_sp.unflatten(0, (b, t)),
                "c_residual": c_residual.unflatten(0, (b, t)),
                "spatial_residual": spatial_residual.unflatten(0, (b, t)),
                "delta_h": delta_h.unflatten(0, (b, t)),
                "gate": wiener_gain.unflatten(0, (b, t)),
                "z_freq_ctx": z_freq_ctx.unflatten(0, (b, t)),
                "e_freq_obs": e_freq_obs.unflatten(0, (b, t)),
            }
            return h_final.unflatten(0, (b, t)), raw_sup.unflatten(0, (b, t)), aux

        raw_h, raw_sup = raw_out.unbind(1)
        h_spatial = raw_h.tanh() - 0.5

        aux: dict[str, torch.Tensor] = {
            "h_spatial": h_spatial.unflatten(0, (b, t)),
        }

        if not self.is_dual_domain:
            return h_spatial.unflatten(0, (b, t)), raw_sup.unflatten(0, (b, t)), aux

        # SF3 online spectral pathway (strictly uses online inputs: coarse BEV + H_spatial + Z_context; NO GT!)
        coarse_norm, coarse_valid = bev_flat[:, 0], bev_flat[:, 1]
        coarse_h = coarse_norm - 0.5
        # Fill unobserved coarse cells smoothly using H_spatial (which is already dense) so no fake 0-cliff enters DCT
        online_h_for_dct = torch.where(coarse_valid > 0.5, coarse_h, h_spatial.detach())
        spec_in = self._spectral_input(online_h_for_dct)
        e_freq_obs = self.freq_encoder(spec_in)

        # Transform Z_context spatially into frequency domain & fuse with online spectral embedding
        z_ctx_dct = self.dct.dct2d(lat_flat.float()) / 2.0
        c_spatial_norm = (self.dct.dct2d(h_spatial) / self.dct_scale).clamp(-15.0, 15.0).unsqueeze(1)
        z_freq_ctx = self.freq_context_fusion(torch.cat((z_ctx_dct, e_freq_obs, c_spatial_norm), dim=1))

        # Decode signed DCT residual focused on mid/high frequencies
        raw_c_res = self.freq_residual_head(z_freq_ctx).squeeze(1)
        c_residual = raw_c_res * self.dct_scale * self.dct.residual_prior
        spatial_residual = self.dct.idct2d(c_residual)
        bounded_residual = 0.35 * torch.tanh(spatial_residual / 0.35)

        gate = torch.sigmoid(self.gate_head(torch.cat((lat_flat.float(), dec_feat, bev_flat.float()), dim=1))).squeeze(1)
        delta_h = gate * bounded_residual
        h_final = (h_spatial + delta_h).clamp(LOW, HIGH)

        aux.update(
            c_residual=c_residual.unflatten(0, (b, t)),
            spatial_residual=bounded_residual.unflatten(0, (b, t)),
            delta_h=delta_h.unflatten(0, (b, t)),
            gate=gate.unflatten(0, (b, t)),
            z_freq_ctx=z_freq_ctx.unflatten(0, (b, t)),
            e_freq_obs=e_freq_obs.unflatten(0, (b, t)),
        )
        return h_final.unflatten(0, (b, t)), raw_sup.unflatten(0, (b, t)), aux

    def decode(self, latent: torch.Tensor, bev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, sup, _ = self.decode_with_aux(latent, bev)
        return h, sup

    def forward(
        self, bev: torch.Tensor, state: torch.Tensor, *, last_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(bev, state)
        if last_only:
            latent, bev = latent[:, -1:], bev[:, -1:]
        return self.decode(latent, bev)

    @staticmethod
    def _charbonnier(diff: torch.Tensor, eps: float = 0.01) -> torch.Tensor:
        return torch.sqrt(diff.square() + eps * eps) - eps

    @classmethod
    def compute_sobolev_w21_loss(
        cls, estimate: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Threshold-free Discrete Sobolev W^{2,1} Norm: ||e||_rho + 0.5*||grad e||_rho + 0.5*||laplacian e||_rho.

        Zero hand-crafted edge/false-edge/ringing thresholds!
        - On flat ground & constant slopes (Delta H* == 0): ||Delta e||_rho = ||Delta H_hat||_rho suppresses ringing.
        - On sharp single-cell steps (Delta H* = [+dh, -dh]): ||Delta e||_rho amplifies step-dipole sharpness 4x over L1.
        """
        v = valid.bool()
        l0 = (cls._charbonnier(estimate - target, eps=0.01) * v).sum() / v.sum().clamp_min(1)

        vx = v[..., 1:] & v[..., :-1]
        vy = v[..., 1:, :] & v[..., :-1, :]
        dx_err = (estimate[..., 1:] - estimate[..., :-1]) - (target[..., 1:] - target[..., :-1])
        dy_err = (estimate[..., 1:, :] - estimate[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])
        l1 = (
            (cls._charbonnier(dx_err, eps=0.01) * vx).sum()
            + (cls._charbonnier(dy_err, eps=0.01) * vy).sum()
        ) / (vx.sum() + vy.sum()).clamp_min(1)

        vxx = v[..., 2:] & v[..., 1:-1] & v[..., :-2]
        vyy = v[..., 2:, :] & v[..., 1:-1, :] & v[..., :-2, :]
        d2x_err = (
            (estimate[..., 2:] - 2.0 * estimate[..., 1:-1] + estimate[..., :-2])
            - (target[..., 2:] - 2.0 * target[..., 1:-1] + target[..., :-2])
        )
        d2y_err = (
            (estimate[..., 2:, :] - 2.0 * estimate[..., 1:-1, :] + estimate[..., :-2, :])
            - (target[..., 2:, :] - 2.0 * target[..., 1:-1, :] + target[..., :-2, :])
        )
        l2 = (
            (cls._charbonnier(d2x_err, eps=0.01) * vxx).sum()
            + (cls._charbonnier(d2y_err, eps=0.01) * vyy).sum()
        ) / (vxx.sum() + vyy.sum()).clamp_min(1)
        return l0, l1, l2

    def compute_per_mode_whitened_spectral_loss(
        self, estimate: torch.Tensor, gt_filled: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Exact 483-mode Mahalanobis / Whitened Spectral Norm ||Sigma(u,v)^{-1} D(H - H*)||_rho (zero band cutoffs)."""
        pred_filled = torch.where(valid.bool(), estimate, gt_filled.detach())
        c_diff_white = (self.dct.dct2d(pred_filled) - self.dct.dct2d(gt_filled.detach())) / self.mode_std
        return self._charbonnier(c_diff_white, eps=0.25).mean()

    @staticmethod
    def compute_gradient_and_edge_losses(
        estimate: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute L_gradient (1st-order x/y diffs) and L_edge (4-6cm+ step sharpening + flat anti-ringing)."""
        v = valid.bool()
        vx = v[..., 1:] & v[..., :-1]
        vy = v[..., 1:, :] & v[..., :-1, :]

        dx_pred = estimate[..., 1:] - estimate[..., :-1]
        dx_gt = target[..., 1:] - target[..., :-1]
        dy_pred = estimate[..., 1:, :] - estimate[..., :-1, :]
        dy_gt = target[..., 1:, :] - target[..., :-1, :]

        gx = F.smooth_l1_loss(dx_pred, dx_gt, reduction="none", beta=0.015) * vx
        gy = F.smooth_l1_loss(dy_pred, dy_gt, reduction="none", beta=0.015) * vy
        l_grad = (gx.sum() + gy.sum()) / (vx.sum() + vy.sum()).clamp_min(1)

        # Edge weighting: focus heavily on 4-6cm+ height jumps, plus anti-false-edge / anti-ringing on flat pairs
        ax = dx_gt.abs()
        ay = dy_gt.abs()
        wx_edge = (1.0 + 4.0 * ((ax - 0.035) / 0.025).clamp(0.0, 1.0)) * (ax >= 0.035).float() * vx
        wy_edge = (1.0 + 4.0 * ((ay - 0.035) / 0.025).clamp(0.0, 1.0)) * (ay >= 0.035).float() * vy

        ex = F.smooth_l1_loss(dx_pred, dx_gt, reduction="none", beta=0.015) * wx_edge
        ey = F.smooth_l1_loss(dy_pred, dy_gt, reduction="none", beta=0.015) * wy_edge
        step_edge_loss = (ex.sum() + ey.sum()) / (wx_edge.sum() + wy_edge.sum()).clamp_min(1.0)

        # Flat anti-false-edge & 2nd-order Laplacian anti-ringing where GT is smooth (|dh| < 1 cm)
        flat_x = (ax < 0.01) & vx
        flat_y = (ay < 0.01) & vy
        false_x = F.relu(dx_pred.abs() - 0.012) * flat_x
        false_y = F.relu(dy_pred.abs() - 0.012) * flat_y
        false_edge_loss = (false_x.sum() + false_y.sum()) / (flat_x.sum() + flat_y.sum()).clamp_min(1.0)

        vxx = v[..., 2:] & v[..., 1:-1] & v[..., :-2]
        vyy = v[..., 2:, :] & v[..., 1:-1, :] & v[..., :-2, :]
        d2x_gt = target[..., 2:] - 2.0 * target[..., 1:-1] + target[..., :-2]
        d2y_gt = target[..., 2:, :] - 2.0 * target[..., 1:-1, :] + target[..., :-2, :]
        d2x_pred = estimate[..., 2:] - 2.0 * estimate[..., 1:-1] + estimate[..., :-2]
        d2y_pred = estimate[..., 2:, :] - 2.0 * estimate[..., 1:-1, :] + estimate[..., :-2, :]
        smooth_xx = (d2x_gt.abs() < 0.015) & vxx
        smooth_yy = (d2y_gt.abs() < 0.015) & vyy
        ring_x = F.smooth_l1_loss(d2x_pred, d2x_gt, reduction="none", beta=0.01) * smooth_xx
        ring_y = F.smooth_l1_loss(d2y_pred, d2y_gt, reduction="none", beta=0.01) * smooth_yy
        ring_loss = (ring_x.sum() + ring_y.sum()) / (smooth_xx.sum() + smooth_yy.sum()).clamp_min(1.0)

        l_edge = step_edge_loss + 0.5 * false_edge_loss + 0.5 * ring_loss
        return l_grad, l_edge

    def compute_frequency_recon_loss(
        self, estimate: torch.Tensor, gt_filled: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Band-normalized signed 2D DCT reconstruction loss (non-equivalent to spatial MSE)."""
        # Match ~valid cells to detached gt_filled so pred - gt_filled == 0 outside valid cells!
        pred_filled = torch.where(valid.bool(), estimate, gt_filled.detach())
        c_pred = self.dct.dct2d(pred_filled)
        c_gt = self.dct.dct2d(gt_filled.detach())
        diff_norm = (c_pred - c_gt) / self.dct_scale

        # Per-band SmoothL1 on signed normalized DCT coefficients (mid & high emphasized)
        err = F.smooth_l1_loss(diff_norm, torch.zeros_like(diff_norm), reduction="none", beta=0.25)
        low_m, mid_m, high_m = self.dct.low_mask, self.dct.mid_mask, self.dct.high_mask

        n_frames = max(err.numel() // (GRID_H * GRID_W), 1)
        l_low = (err * low_m).sum() / (low_m.sum() * n_frames).clamp_min(1.0)
        l_mid = (err * mid_m).sum() / (mid_m.sum() * n_frames).clamp_min(1.0)
        l_high = (err * high_m).sum() / (high_m.sum() * n_frames).clamp_min(1.0)

        # Weight mid and high bands higher so low-frequency energy cannot dominate
        l_freq = 0.20 * l_low + 0.40 * l_mid + 0.40 * l_high
        band_raw = {
            "dct_low_mae": ((c_pred - c_gt).abs() * low_m).sum().detach() / (low_m.sum() * n_frames).clamp_min(1.0),
            "dct_mid_mae": ((c_pred - c_gt).abs() * mid_m).sum().detach() / (mid_m.sum() * n_frames).clamp_min(1.0),
            "dct_high_mae": ((c_pred - c_gt).abs() * high_m).sum().detach() / (high_m.sum() * n_frames).clamp_min(1.0),
        }
        return l_freq, band_raw

    def loss(
        self,
        bev: torch.Tensor,
        state: torch.Tensor,
        height: torch.Tensor,
        valid: torch.Tensor,
        return_components: bool = False,
    ):
        w = self.weights
        valid_b = valid.bool()
        latent = self.encoder(bev, state)
        estimate, logits, aux = self.decode_with_aux(latent, bev)

        gt_clamped = height.clamp(LOW, HIGH)
        gt_zero = torch.where(valid_b, gt_clamped, 0.0)
        support, support_valid = support_targets(gt_zero, valid_b)

        # Principled zero-threshold loss path for SF_OrthoWiener / SF_OrthoWiener_NoJEPA
        if self.is_ortho_wiener:
            h_eval = aux["h_unclamped"]
            l0, l1, l2 = self.compute_sobolev_w21_loss(h_eval, gt_zero, valid_b)
            # Taylor-series Sobolev W^{2,1} weights: 1.0 * L0 + 0.5 * L1 + 0.5 * L2
            l_sobolev = l0 + 0.5 * l1 + 0.5 * l2

            with torch.no_grad():
                gt_filled = fill_invalid_smooth(gt_clamped, valid_b)
            l_spec_white = self.compute_per_mode_whitened_spectral_loss(h_eval, gt_filled, valid_b)

            # Variance-decoupled Wiener NLL (Itakura-Saito divergence >= 0, Seitzer et al. ICLR 2022)
            h_sp = aux["h_spatial"]
            logvar_sp = aux["logvar_sp"]
            l_sp_base = (self._charbonnier(h_sp - gt_zero, eps=0.01) * valid_b).sum() / valid_b.sum().clamp_min(1)
            err_sq = ((gt_zero - h_sp.detach()).square() + 2.5e-5)  # floor (0.5 cm)^2
            is_div = 0.5 * (torch.exp(-logvar_sp) * err_sq + logvar_sp - err_sq.log() - 1.0)
            l_wiener_var = (is_div * valid_b).sum() / valid_b.sum().clamp_min(1)

            bce = F.binary_cross_entropy_with_logits(logits, support.to(logits.dtype), reduction="none")
            l_support = (bce * support_valid).sum() / support_valid.sum().clamp_min(1)

            if self.has_spatial_jepa:
                with torch.no_grad():
                    norm_gt = torch.where(valid_b, gt_zero + 0.5, 0.0)
                    target_bev = torch.stack((norm_gt, valid_b.to(norm_gt.dtype)), dim=2)
                    sp_target = self.target_encoder(target_bev, state)
                sp_pred = self.predictor(latent.flatten(0, 1)).unflatten(0, latent.shape[:2])
                l_sp_jepa = F.smooth_l1_loss(sp_pred, sp_target, reduction="none").mean(dim=2)
                l_sp_jepa = torch.where(valid_b, l_sp_jepa, 0.0).sum() / valid_b.sum().clamp_min(1)

                sp_emb = self.sigreg_projection(latent.flatten(0, 1))
                sp_emb = sp_emb.unflatten(0, latent.shape[:2])[..., ::4, ::4]
                sp_emb = sp_emb.permute(1, 0, 3, 4, 2).flatten(1, 3).float()
                l_sp_sigreg = self.sigreg(sp_emb)
            else:
                l_sp_jepa = l0.new_zeros(())
                l_sp_sigreg = l0.new_zeros(())

            if self.has_freq_jepa:
                with torch.no_grad():
                    gt_spec_in = self._spectral_input(gt_filled.flatten(0, 1))
                    freq_target = self.freq_target_encoder(gt_spec_in).unflatten(0, latent.shape[:2])
                z_freq_ctx = aux["z_freq_ctx"]
                freq_pred = self.freq_predictor(z_freq_ctx.flatten(0, 1)).unflatten(0, latent.shape[:2])
                # Uniform across all 483 modes since mode_std already whitens every mode to unit variance!
                l_freq_jepa = F.smooth_l1_loss(freq_pred, freq_target)

                f_emb = self.freq_sigreg_projection(aux["e_freq_obs"].flatten(0, 1))
                f_emb = f_emb.unflatten(0, latent.shape[:2])[..., ::4, ::4]
                f_emb = f_emb.permute(1, 0, 3, 4, 2).flatten(1, 3).float()
                l_freq_sigreg = self.sigreg(f_emb)
            else:
                l_freq_jepa = l0.new_zeros(())
                l_freq_sigreg = l0.new_zeros(())

            total = (
                w.height * l_sobolev
                + w.frequency_recon * l_spec_white
                + 0.25 * w.height * l_sp_base
                + 0.05 * l_wiener_var
                + w.support * l_support
                + w.spatial_jepa * l_sp_jepa
                + w.spatial_sigreg * l_sp_sigreg
                + w.frequency_jepa * l_freq_jepa
                + w.frequency_sigreg * l_freq_sigreg
            )
            gate = aux["gate"]
            components = {
                "L_height": l0.detach(),
                "L_support": l_support.detach(),
                "L_spatial_jepa": l_sp_jepa.detach(),
                "L_spatial_sigreg": l_sp_sigreg.detach(),
                "L_gradient": l1.detach(),
                "L_edge": l2.detach(),  # 2nd-order Laplacian curvature norm
                "L_freq_recon": l_spec_white.detach(),
                "L_freq_jepa": l_freq_jepa.detach(),
                "L_freq_sigreg": l_freq_sigreg.detach(),
                "L_wiener_var": l_wiener_var.detach(),
                "gate_mean": gate.mean().detach(),
                "gate_std": gate.std().detach(),
                "residual_abs_cm": (aux["delta_h"].abs().mean().detach() * 100.0),
            }
            return (total, components) if return_components else total

        # 1. L_height (legacy variants)
        if self.variant in ("SF0", "SF0_NoJEPA"):
            residual = torch.where(valid_b, estimate - gt_zero, 0.0)
            l_height = residual.square().sum() / valid_b.sum().clamp_min(1)
        else:
            h_err = F.smooth_l1_loss(estimate, gt_zero, reduction="none", beta=0.02)
            l_height = torch.where(valid_b, h_err, 0.0).sum() / valid_b.sum().clamp_min(1)

        # 7. L_support
        bce = F.binary_cross_entropy_with_logits(logits, support.to(logits.dtype), reduction="none")
        l_support = (bce * support_valid).sum() / support_valid.sum().clamp_min(1)

        # 2. L_spatial_jepa + anti-collapse SIGReg (disabled in *_NoJEPA variants)
        if self.has_spatial_jepa:
            with torch.no_grad():
                norm_gt = torch.where(valid_b, gt_zero + 0.5, 0.0)
                target_bev = torch.stack((norm_gt, valid_b.to(norm_gt.dtype)), dim=2)
                sp_target = self.target_encoder(target_bev, state)
            sp_pred = self.predictor(latent.flatten(0, 1)).unflatten(0, latent.shape[:2])
            l_sp_jepa = F.smooth_l1_loss(sp_pred, sp_target, reduction="none").mean(dim=2)
            l_sp_jepa = torch.where(valid_b, l_sp_jepa, 0.0).sum() / valid_b.sum().clamp_min(1)

            sp_emb = self.sigreg_projection(latent.flatten(0, 1))
            sp_emb = sp_emb.unflatten(0, latent.shape[:2])[..., ::4, ::4]
            sp_emb = sp_emb.permute(1, 0, 3, 4, 2).flatten(1, 3).float()
            l_sp_sigreg = self.sigreg(sp_emb)
        else:
            l_sp_jepa = l_height.new_zeros(())
            l_sp_sigreg = l_height.new_zeros(())

        total = (
            w.height * l_height
            + w.support * l_support
            + w.spatial_jepa * l_sp_jepa
            + w.spatial_sigreg * l_sp_sigreg
        )

        components: dict[str, torch.Tensor] = {
            "L_height": l_height.detach(),
            "L_support": l_support.detach(),
            "L_spatial_jepa": l_sp_jepa.detach(),
            "L_spatial_sigreg": l_sp_sigreg.detach(),
            "L_gradient": l_height.new_zeros(()),
            "L_edge": l_height.new_zeros(()),
            "L_freq_recon": l_height.new_zeros(()),
            "L_freq_jepa": l_height.new_zeros(()),
            "L_freq_sigreg": l_height.new_zeros(()),
            "gate_mean": l_height.new_zeros(()),
            "gate_std": l_height.new_zeros(()),
            "residual_abs_cm": l_height.new_zeros(()),
        }

        # 5 & 6. L_gradient + L_edge (SF1, SF2, SF_FreqOnly, SF3_NoJEPA, SF3_SpJEPA, SF3)
        if self.variant in ("SF1", "SF2", "SF_FreqOnly", *self.DUAL_DOMAIN_VARIANTS):
            l_grad, l_edge = self.compute_gradient_and_edge_losses(estimate, gt_zero, valid_b)
            total = total + w.gradient * l_grad + w.edge * l_edge
            components["L_gradient"] = l_grad.detach()
            components["L_edge"] = l_edge.detach()

        # 4. L_frequency_reconstruction (SF2, SF_FreqOnly, SF3_NoJEPA, SF3_SpJEPA, SF3)
        gt_filled = None
        if self.variant in ("SF2", "SF_FreqOnly", *self.DUAL_DOMAIN_VARIANTS):
            with torch.no_grad():
                gt_filled = fill_invalid_smooth(gt_clamped, valid_b)
            l_freq_rec, band_stats = self.compute_frequency_recon_loss(estimate, gt_filled, valid_b)
            total = total + w.frequency_recon * l_freq_rec
            components["L_freq_recon"] = l_freq_rec.detach()
            components.update(band_stats)

        if self.is_freq_only:
            components["residual_abs_cm"] = (aux["delta_h"].abs().mean().detach() * 100.0)

        # Dual-domain spatial branch anchor + Gate/Residual telemetry (SF3_NoJEPA, SF3_SpJEPA, SF3)
        if self.is_dual_domain:
            h_sp = aux["h_spatial"]
            h_sp_err = F.smooth_l1_loss(h_sp, gt_zero, reduction="none", beta=0.02)
            l_h_sp_aux = torch.where(valid_b, h_sp_err, 0.0).sum() / valid_b.sum().clamp_min(1)
            total = total + 0.25 * w.height * l_h_sp_aux

            gate = aux["gate"]
            components["gate_mean"] = gate.mean().detach()
            components["gate_std"] = gate.std().detach()
            components["residual_abs_cm"] = (aux["delta_h"].abs().mean().detach() * 100.0)

        # 3. L_frequency_jepa (SF3 only; strictly disabled in SF3_NoJEPA and SF3_SpJEPA)
        if self.has_freq_jepa:
            assert gt_filled is not None
            with torch.no_grad():
                gt_spec_in = self._spectral_input(gt_filled.flatten(0, 1))
                freq_target = self.freq_target_encoder(gt_spec_in).unflatten(0, latent.shape[:2])

            z_freq_ctx = aux["z_freq_ctx"]
            freq_pred = self.freq_predictor(z_freq_ctx.flatten(0, 1)).unflatten(0, latent.shape[:2])

            freq_w = (
                0.5 * self.dct.low_mask + 1.0 * self.dct.mid_mask + 1.5 * self.dct.high_mask
            )[None, None, None, :, :]
            freq_diff = F.smooth_l1_loss(freq_pred, freq_target, reduction="none").mean(dim=2, keepdim=True)
            l_freq_jepa = (freq_diff * freq_w).mean()

            f_emb = self.freq_sigreg_projection(aux["e_freq_obs"].flatten(0, 1))
            f_emb = f_emb.unflatten(0, latent.shape[:2])[..., ::4, ::4]
            f_emb = f_emb.permute(1, 0, 3, 4, 2).flatten(1, 3).float()
            l_freq_sigreg = self.sigreg(f_emb)

            total = total + w.frequency_jepa * l_freq_jepa + w.frequency_sigreg * l_freq_sigreg
            components["L_freq_jepa"] = l_freq_jepa.detach()
            components["L_freq_sigreg"] = l_freq_sigreg.detach()
            components["freq_target_std"] = freq_target.std().detach()

        return (total, components) if return_components else total

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.has_spatial_jepa:
            for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True):
                target.lerp_(online, self.ema_tau)
        if self.has_freq_jepa:
            for target, online in zip(self.freq_target_encoder.parameters(), self.freq_encoder.parameters(), strict=True):
                target.lerp_(online, self.ema_tau)


class BEVInferenceWrapper(nn.Module):
    """Exact drop-in ONNX/TorchScript wrapper matching deployed bev_sru.onnx signature.

    Inputs:
      coarse:  [B, 8, 2, 21, 23] float32
      history: [B, 8, 99]        float32
    Outputs:
      height:  [B, 21, 23]       float32 in [-1.5, 0.5]
      support: [B, 21, 23]       float32 in [0.0, 1.0]
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        # Strip training-only EMA target encoders, predictors, and SIGReg buffers!
        clean = deepcopy(model).eval().requires_grad_(False)
        for attr in (
            "target_encoder",
            "predictor",
            "sigreg",
            "sigreg_projection",
            "freq_target_encoder",
            "freq_predictor",
            "freq_sigreg_projection",
        ):
            if hasattr(clean, attr):
                delattr(clean, attr)
        self.model = clean

    def forward(self, coarse: torch.Tensor, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, support_logits = self.model(coarse, history, last_only=True)
        return height[:, -1].clamp(LOW, HIGH), support_logits[:, -1].sigmoid()
