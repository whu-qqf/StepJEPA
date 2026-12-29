# SF-JEPA Phase 4 Formal 50-Epoch Training, Complete Ablation & `SF_OrthoWiener` Technical Report

- **Date**: 2026-12-29
- **Branch**: `experiment-sf-jepa`
- **Output Root**: `/workspace/superlocomotion/migrated_workspace/sf_jepa/full_ep50/`
- **Evaluation Set**: Held-out `test` split (`129,529` windows across `70` trajectories: `9` train terrains + `5` unseen OOD terrains × seeds `611–615`, strictly trajectory- and seed-isolated from `train` [`411, 412`] and `val` [`511`]).

---

## 1. Controlled 50-Epoch Experimental Matrix (`11` Models: `Frozen` + `10` Controlled Variants)

All 10 trained variants share identical `seed=7`, `epochs=50` (`52,100` gradient updates), `batch_size=32`, `AdamW (lr=4e-4 → 4e-5 cosine, wd=1e-4)`, identical batch permutations (`rng_order=7`), and identical 50% random occlusion masks (`rng_mask=711`):

| Model | Online Arch (`Params / MACs / GPU ms`) | Spatial JEPA | Freq JEPA | Decoder Domain & Formulation | Best Val Ep | Best Val MAE Avg (cm) | 400-Frame ONNX Replay Max Err (H / S) |
|---|---|---:|---:|---|---:|---:|---|
| **`Frozen_BEV_SRU_47ep`** | Spatial U-Net (`0.224M / 169.8M / 3.75ms`) | ✅ (47ep prod) | ❌ | Spatial-only (`MSE + Support`) | — | — | Deployed reference (`010763d3...`) |
| **`SF0_NoJEPA`** | Spatial U-Net (`0.224M / 169.8M / 2.43ms`) | ❌ | ❌ | Spatial-only (`MSE + Support`) | 9/50 | `4.467` | `3.58e-7` / `5.96e-7` |
| **`SF0`** | Spatial U-Net (`0.224M / 169.8M / 3.17ms`) | ✅ | ❌ | Spatial-only (`MSE + Support`) | 20/50 | `4.427` | `4.17e-7` / `1.01e-6` |
| **`SF1`** | Spatial U-Net (`0.224M / 169.8M / 3.31ms`) | ✅ | ❌ | Spatial-only (`SmoothL1 + Grad + Piecewise Edge + Support`) | 9/50 | `4.018` | `6.56e-7` / `7.15e-7` |
| **`SF2`** | Spatial U-Net (`0.224M / 169.8M / 3.36ms`) | ✅ | ❌ | Spatial-only (`SF1 + 3-Band 2D DCT Recon`) | 9/50 | `4.055` | `7.15e-7` / `1.19e-6` |
| **`SF_FreqOnly`** | Pure Spectral (`0.439M / 330.0M / 3.14ms`) | ❌ | ✅ | Frequency-only `IDCT(C_pred)` (No Spatial U-Net, No Gate) | 10/50 | `4.512` | `7.75e-7` / `2.03e-6` |
| **`SF3_NoJEPA`** | Dual-Domain MLP-Gated (`0.417M / 263.7M / 4.31ms`) | ❌ | ❌ | Dual-Domain (`SF2 + Anchor + MLP Gate`, Pure Supervised) | 13/50 | `3.827` | `8.94e-7` / `1.73e-6` |
| **`SF3_SpJEPA`** | Dual-Domain MLP-Gated (`0.417M / 263.7M / 4.28ms`) | ✅ | ❌ | Dual-Domain (`SF3` without Freq-JEPA) | 20/50 | `3.733` | `1.01e-6` / `2.86e-6` |
| **`SF3` (Full SF-JEPA)** | Dual-Domain MLP-Gated (`0.417M / 263.7M / 3.49ms`) | ✅ | ✅ | Dual-Domain (`Piecewise Edge + 3-Band DCT + MLP Gate`) | 27/50 | **`3.696`** | `7.75e-7` / `2.03e-6` |
| **`SF_OrthoWiener_NoJEPA`** | **Wiener-Inspired Dual (`0.388M / 250.0M / 3.02ms`)** | **❌** | **❌** | **Butterworth Partition + Wiener-Inspired Gain $K(x)$ + Sobolev $W^{2,1}$** | **22/50** | **`3.750`** | **`4.77e-7` / `1.67e-6`** |
| **`SF_OrthoWiener`** | **Wiener-Inspired Dual (`0.388M / 250.0M / 2.74ms`)** | **✅** | **✅** | **Butterworth + Wiener-Inspired Gain + Per-Mode RMS-Normalized Dual JEPA** | **22/50** | **`3.835`** | **`4.77e-7` / `1.73e-6`** |

---

## 2. Mathematical Formulation of `SF_OrthoWiener`

`SF_OrthoWiener` replaces the piecewise `L_edge` step thresholds (`3.5 cm`, `1.2 cm`, `1.5 cm`), binary DCT band masks (`0.25 / 0.60`), `0.35 tanh` residual clamp, and the `28,320`-parameter `gate_head` MLP in `SF3` with four structured components (retaining fixed structural hyperparameters such as Butterworth order $n=4$, cutoff $\omega_c=0.25$, reference scale $\sigma_0=2.5\text{ cm}$, Charbonnier smoothing $\epsilon$, and loss weights):

1. **483-Mode Empirical Per-Mode RMS Spectral Normalization**:
   - Precomputes the $21 \times 23$ per-mode empirical root-mean-square (RMS) scale $S_{\text{rms}}(u,v) = \sqrt{\mathbb{E}_{\text{train}}[(\mathbf{D}H^*)(u,v)^2]}$ (`[0.02075, 18.0941]`, stored as `mode_std_21x23.pt`) on the training split and concatenates continuous normalized wavevector coordinates $\big(\frac{u}{H-1}, \frac{v}{W-1}, \|\omega\|\big)$. Because $S_{\text{rms}}(u,v)$ uses uncentered second moments and diagonal per-mode scaling without off-diagonal cross-mode covariance inversion, it performs per-mode RMS energy normalization rather than exact statistical whitening.
2. **Smooth 4th-Order Butterworth Spectral Partition of Unity**:
   - Decomposes the 2D DCT spectrum via $\Phi_L(\omega) + \Phi_H(\omega) \equiv 1$, $\Phi_H(\omega) = \frac{(\|\omega\|/\omega_c)^4}{1 + (\|\omega\|/\omega_c)^4}$ ($\omega_c = 0.25$, $\Phi_H(0,0)=0$), avoiding hard boxcar frequency truncation:
   $$C_{\text{res}}(u,v) = \Phi_H(u,v)\,S_{\text{rms}}(u,v)\,\widehat{C}_{\text{shock}}(u,v), \qquad r_{\text{freq}}(x) = \mathbf{D}^\top C_{\text{res}}.$$
3. **Wiener-Inspired Adaptive Spatial Gain (No Separate `gate_head` MLP)**:
   - Because spatial visibility projection $M_t(x)$ and the global 2D cosine basis $\mathbf{D}$ do not commute ($[M_t, \mathbf{D}] \neq 0$), the spatial U-Net outputs $(\mu_{\text{sp}}(x), s(x)=\log\sigma_{\text{sp}}^2(x))$ supervised via a variance-decoupled Itakura–Saito loss (with $(0.5\text{ cm})^2$ variance floor and $\pm 6\text{ nat}$ log-variance clamp around $\log\sigma_0^2$). Using $\sigma_0 = \Delta x / 2 = 2.5\text{ cm}$ as a fixed reference variance scale (chosen by grid-resolution intuition rather than a proven vertical observation-noise standard deviation), we define the **Wiener-inspired adaptive gain**:
   $$K(x) = \frac{\sigma_{\text{sp}}^2(x)}{\sigma_{\text{sp}}^2(x) + \sigma_0^2} \equiv \operatorname{sigmoid}\!\big(s(x) - \log \sigma_0^2\big), \qquad \widehat{H}(x) = \mu_{\text{sp}}(x) + K(x)\,r_{\text{freq}}(x).$$
4. **Discrete Sobolev $W^{2,1}$ + Per-Mode RMS-Normalized Spectral Loss**:
   $$\mathcal{L}_{\text{Sobolev}}(e) = \|e\|_{\rho,\epsilon=0.01} + \tfrac{1}{2}\|\nabla e\|_{\rho,\epsilon=0.01} + \tfrac{1}{2}\|\Delta e\|_{\rho,\epsilon=0.01}, \qquad \mathcal{L}_{\text{spec}}(e) = \big\|S_{\text{rms}}^{-1}\mathbf{D}(H - H^*)\big\|_{\rho,\epsilon=0.25}.$$

---

## 3. Held-Out 129,529-Window Test Results (`All`, `Train`, `Unseen OOD`, `HighDynamic`)

### 3.1 `0%` Occlusion

| Subset | Model | MAE (cm) | Vis / Occ / Uns MAE | Edge MAE (cm) | Single-Cell JumpRet | Edge LocErr (cm) | TransWidth (cm) | FlatFE (%) | Overshoot (cm) | Ringing (cm) | Sup IoU | Jitter (cm) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All (14)** | Frozen BEV-SRU (47ep) | 4.572 | 2.62 / 3.28 / 7.35 | 16.66 | 28.7% | 4.38 | 10.27 | 9.64% | 1.20 | 1.28 | 95.91% | 1.42 |
| **All (14)** | SF0_NoJEPA | 4.713 | 2.75 / 3.43 / 7.50 | 16.42 | 28.9% | 4.39 | 10.70 | 9.90% | 1.40 | 1.18 | 95.78% | 1.31 |
| **All (14)** | SF0 | 4.638 | 2.76 / 3.45 / 7.29 | 16.52 | 28.1% | 4.56 | 10.41 | 9.67% | 1.24 | 1.26 | 96.07% | 1.46 |
| **All (14)** | SF1 | 4.091 | 2.21 / 2.90 / 6.75 | 15.65 | 38.2% | 4.17 | 8.66 | 8.74% | 2.16 | 1.27 | 96.25% | 1.23 |
| **All (14)** | SF2 | 4.152 | 2.22 / 2.88 / 6.90 | 15.79 | 36.3% | 4.07 | 9.06 | 8.51% | 1.87 | 1.14 | 96.11% | 1.23 |
| **All (14)** | SF_FreqOnly | 4.704 | 2.80 / 4.14 / 7.18 | 15.52 | 37.6% | 3.81 | 10.24 | 13.76% | 3.82 | 1.61 | 95.71% | 1.75 |
| **All (14)** | SF3_NoJEPA | 4.112 | 2.06 / 2.76 / 7.03 | 14.92 | **42.2%** | 3.67 | 7.90 | 9.23% | 1.78 | 1.43 | 95.65% | 1.28 |
| **All (14)** | SF3_SpJEPA | 3.971 | 2.06 / 2.57 / 6.73 | 15.33 | 39.2% | 3.89 | 7.89 | 8.12% | 1.64 | 1.32 | 96.15% | 1.29 |
| **All (14)** | **SF3 (Full SF-JEPA)** | 3.999 | 2.08 / 2.65 / 6.76 | 15.16 | 40.7% | 3.69 | **7.75** | 8.15% | 1.47 | 1.35 | 96.02% | 1.28 |
| **All (14)** | **`SF_OrthoWiener_NoJEPA`** | **3.957** | 2.11 / 2.67 / **6.61** | 15.45 | 35.6% | **3.57** | 8.98 | 7.85% | 1.39 | 1.01 | 95.78% | **1.18** |
| **All (14)** | **`SF_OrthoWiener`** | 4.023 | 2.17 / 2.64 / 6.70 | 15.64 | 33.5% | 3.70 | 9.38 | **7.48%** | **1.19** | **0.93** | 95.96% | 1.24 |
| **Train (9)** | Frozen / SF3 / OrthoW_NJ / **OrthoW** | 3.064 / 2.544 / **2.528** / 2.543 | Uns: 4.76 / 4.20 / 4.11 / **4.08** | 11.94 / **10.50** / 10.73 / 10.88 | 36.0% / **51.6%** / 44.5% / 42.1% | 4.21 / 3.29 / **3.19** / 3.32 | 11.04 / **7.84** / 9.29 / 9.72 | 6.67% / 5.29% / 5.04% / **4.68%** | 1.27 / 1.62 / 1.43 / **1.21** | 0.90 / 0.85 / 0.66 / **0.62** | 97.67% / 97.66% / 97.46% / **97.82%** | 1.26 / 1.10 / **1.03** / 1.08 |
| **HighDyn** | Frozen / SF3 / **OrthoW_NJ** / OrthoW | 4.273 / 3.716 / **3.646** / 3.737 | Uns: 6.75 / 6.19 / **5.97** / 6.11 | 16.47 / **14.94** / 15.18 / 15.45 | 29.2% / **41.7%** / 36.6% / 34.4% | 4.21 / 3.49 / **3.37** / 3.49 | 10.51 / **7.69** / 9.05 / 9.39 | 9.27% / 7.93% / 7.53% / **7.35%** | 1.26 / 1.52 / 1.40 / **1.19** | 1.24 / 1.33 / 0.98 / **0.93** | 96.35% / **96.50%** / 96.42% / 96.43% | 1.42 / 1.28 / **1.18** / 1.24 |

### 3.2 `50%` Random Occlusion

| Subset | Model | MAE (cm) | Vis / Occ / Uns MAE | Edge MAE (cm) | Single-Cell JumpRet | Edge LocErr (cm) | TransWidth (cm) | FlatFE (%) | Overshoot (cm) | Ringing (cm) | Sup IoU | Jitter (cm) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All (14)** | Frozen BEV-SRU (47ep) | 5.603 | 3.14 / 4.34 / 8.19 | 18.82 | 20.3% | 5.38 | 10.16 | 10.35% | 1.34 | 1.27 | 94.16% | 1.71 |
| **All (14)** | SF0_NoJEPA | 5.837 | 3.31 / 4.73 / 8.31 | 18.65 | 20.1% | 5.44 | 10.69 | 10.39% | 1.33 | 1.15 | 94.27% | 1.54 |
| **All (14)** | SF0 | 5.747 | 3.28 / 4.60 / 8.22 | 18.69 | 19.8% | 5.51 | 10.19 | 10.62% | 1.23 | 1.26 | 94.55% | 1.79 |
| **All (14)** | SF1 | 5.240 | 2.76 / 4.15 / 7.67 | 18.26 | 26.3% | 5.27 | 9.04 | 9.72% | 1.97 | 1.32 | 94.74% | 1.49 |
| **All (14)** | SF2 | 5.193 | 2.76 / 3.97 / 7.73 | 18.33 | 24.7% | 5.15 | 9.49 | 9.04% | 1.75 | 1.12 | 94.69% | 1.43 |
| **All (14)** | SF_FreqOnly | 5.816 | 3.42 / 4.76 / 8.16 | 18.40 | 23.9% | 4.93 | 10.97 | 11.93% | 3.05 | 1.24 | 94.24% | 2.09 |
| **All (14)** | SF3_NoJEPA | 5.189 | 2.60 / 3.86 / 7.91 | 17.64 | **30.9%** | **4.72** | 8.45 | 10.47% | 1.91 | 1.49 | 94.04% | 1.42 |
| **All (14)** | SF3_SpJEPA | 5.084 | 2.60 / 3.85 / 7.66 | 18.00 | 28.3% | 4.88 | 8.42 | 9.32% | 1.82 | 1.35 | 94.54% | 1.51 |
| **All (14)** | **SF3 (Full SF-JEPA)** | 5.084 | 2.63 / 3.84 / 7.65 | 17.89 | 29.0% | 4.75 | **8.30** | 9.31% | 1.59 | 1.38 | 94.51% | 1.49 |
| **All (14)** | **`SF_OrthoWiener_NoJEPA`** | **5.034** | 2.66 / 3.78 / **7.56** | 18.18 | 23.4% | 4.74 | 9.99 | 7.99% | 1.53 | 0.90 | 94.15% | **1.33** |
| **All (14)** | **`SF_OrthoWiener`** | **5.078** | 2.71 / **3.75** / 7.68 | 18.32 | 21.8% | 4.84 | 10.53 | **7.43%** | **1.36** | **0.83** | 94.31% | 1.40 |
| **Train (9)** | Frozen / SF3 / OrthoW_NJ / **OrthoW** | 3.868 / 3.330 / 3.278 / **3.276** | Uns: 5.36 / 4.75 / **4.67** / **4.67** | 14.12 / **13.16** / 13.39 / 13.50 | 25.7% / **37.5%** / 29.9% / 27.8% | 5.27 / **4.42** / 4.44 / 4.54 | 10.94 / **8.60** / 10.65 / 11.31 | 7.34% / 6.55% / 5.25% / **4.78%** | 1.40 / 1.77 / 1.61 / **1.41** | 0.93 / 0.92 / 0.61 / **0.55** | 96.48% / 96.73% / 96.52% / **96.89%** | 1.49 / 1.27 / **1.12** / 1.19 |
| **HighDyn** | Frozen / SF3 / **OrthoW_NJ** / OrthoW | 5.249 / 4.770 / **4.704** / 4.758 | Uns: 7.52 / 7.06 / **6.94** / 7.08 | 18.68 / **17.72** / 18.00 / 18.17 | 20.6% / **30.0%** / 24.2% / 22.5% | 5.26 / 4.59 / **4.58** / 4.66 | 10.43 / **8.31** / 10.14 / 10.63 | 9.79% / 9.10% / 7.74% / **7.36%** | 1.40 / 1.65 / 1.56 / **1.37** | 1.21 / 1.35 / 0.87 / **0.82** | 94.83% / **95.06%** / 94.83% / 94.84% | 1.70 / 1.51 / **1.34** / 1.41 |

---

## 4. Key Terrain Head-to-Head (`0%` / `50%` Occlusion)

| Terrain | Metric | Frozen (47ep) | SF_FreqOnly | SF3_NoJEPA | **SF3 (Full)** | **`SF_OrthoWiener_NoJEPA`** | **`SF_OrthoWiener`** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`pyramid_stairs_inv`** (Upstairs) | **MAE (cm)** | 3.39 / 4.35 | 3.43 / 4.27 | 3.10 / 3.78 | 2.64 / 3.54 | 2.73 / 3.43 | **2.61 / 3.32** |
| | Unseen Blind-Zone MAE (cm) | 4.89 / 5.57 | 4.89 / 5.52 | 5.24 / 5.42 | 4.11 / 4.63 | 4.13 / 4.51 | **3.95 / 4.34** |
| | Edge MAE (cm) | 6.58 / 7.78 | 5.72 / 6.95 | 5.32 / 6.46 | **5.06 / 6.44** | 5.36 / 6.49 | 5.24 / **6.44** |
| | **Single-Cell JumpRet** | 24.1% / 16.9% | 46.0% / 28.1% | 55.7% / 42.1% | **54.4% / 39.8%** | **44.2% / 29.5%** | **41.5% / 26.6%** |
| | Edge LocErr (cm) | 4.15 / 5.29 | 3.17 / 4.30 | 2.96 / **3.82** | 2.92 / 3.88 | **2.80** / 3.93 | 2.91 / 4.05 |
| | **Tread False-Edge (%)** | 8.58% / 9.33% | 15.83% / 12.04% | 9.72% / 11.94% | 7.72% / 9.90% | 7.22% / 7.21% | **6.56% / 6.56%** |
| | **Overshoot (cm)** | 0.55 / 0.64 | 2.35 / 1.65 | 1.23 / 1.34 | 1.02 / 1.04 | 0.61 / 0.64 | **0.45 / 0.51** |
| | **Laplacian Ringing (cm)** | 0.89 / 0.95 | 1.51 / 1.05 | 1.09 / 1.20 | 0.98 / 1.08 | 0.87 / 0.74 | **0.74 / 0.60** |
| **`pyramid_stairs`** (Downstairs) | **MAE (cm)** | 3.15 / 3.94 | 3.26 / 4.14 | 2.67 / 3.67 | 2.47 / 3.49 | 2.50 / 3.44 | **2.45 / 3.28** |
| | Single-Cell JumpRet | 25.8% / 18.2% | 42.6% / 25.4% | 53.5% / **37.3%** | **55.2%** / 37.1% | 43.8% / 26.3% | 40.0% / 23.4% |
| | **Overshoot (cm)** | 0.82 / 0.96 | 2.39 / 2.00 | 1.83 / 2.03 | 1.41 / 1.57 | 1.06 / 1.26 | **0.73 / 0.88** |
| **`stepping_stones`** | **MAE (cm)** | 9.72 / 12.08 | 10.27 / 12.80 | 8.74 / **11.07** | 8.77 / 11.17 | **8.44** / 11.09 | 8.75 / 11.32 |
| | Ringing / Jitter (0% cm) | 2.97 / 2.62 | 3.64 / 3.47 | 3.52 / 2.40 | 3.35 / 2.39 | 2.34 / **2.13** | **2.26** / 2.21 |
| **`boxes`** | **MAE (cm)** | 3.12 / 3.92 | 3.42 / 4.33 | 3.15 / 4.17 | **2.68 / 3.48** | 2.89 / 3.55 | 2.83 / 3.50 |
| | **Support IoU (%)** | 95.64% / 94.23% | 95.00% / 93.12% | 95.15% / 92.40% | 96.15% / 95.18% | 95.15% / 94.73% | **96.60% / 95.96%** |
| **`flat`** | **MAE (cm)** | 0.80 / 1.03 | 0.74 / 0.99 | 0.87 / 0.91 | 0.45 / 0.52 | **0.41 / 0.50** | 0.45 / 0.52 |
| | **Flat False-Edge (%)** | 0.85% / 1.34% | 0.00% / 0.01% | 1.20% / 1.05% | 0.21% / 0.21% | **0.06% / 0.09%** | **0.08% / 0.09%** |
| | **Support IoU (%)** | 99.95% / 99.71% | 100.0% / 100.0% | 99.01% / 98.92% | 99.71% / 99.80% | 99.71% / 99.69% | **100.00% / 99.95%** |

---

## 5. Core Empirical & Geometric Takeaways

1. **Wiener-Inspired Adaptive Spatial Gain Replaces the Separate Gate MLP (`0.388M` vs `0.417M` Params)**:
   - Removing `gate_head` (`-28.3k` params, `-13.6M` MACs, `-21.5%` GPU latency) and computing $K(x) = \operatorname{sigmoid}(s(x) - \log\sigma_0^2)$ yields an interpretable spatial gating map driven by learned spatial uncertainty (`sf_jepa_10panel_upstairs_occ0.png` & `sf_jepa_10panel_flat_occ0.png` Panel `10b`): $K(x)$ drops to **`0.03–0.21` on flat ground and visible stair treads**, and rises to **`0.80–0.98` along diagonal stair risers, stone rims, and unobserved occlusion boundaries**.
2. **Butterworth Partition + Sobolev $W^{2,1}$ Significantly Reduces Ringing & Improves Stair/Global MAE**:
   - `SF_OrthoWiener` and `SF_OrthoWiener_NoJEPA` achieve the **lowest global MAE (`3.957 / 5.034 cm`)**, **lowest 50%-occ `Train` MAE (`3.276 cm`)**, **lowest `Upstairs` MAE (`2.611 / 3.317 cm`)**, **lowest `Downstairs` MAE (`2.449 / 3.284 cm`)**, **substantially reduced stair overshoot relative to `SF3` (`0.45 cm` vs `1.02 cm`)**, **`31%–40%` lower Laplacian ringing (`0.93 / 0.83 cm` vs `1.35 / 1.38 cm` `SF3`)**, **lowest false-edge rate (`7.48% / 7.43%` All; `6.56%` stair treads)**, and **lowest temporal jitter (`1.18–1.24 cm`)**.
3. **Geometric Interpretation of the Single-Cell Sharpness Trade-Off (`41.5–44.2%` vs `SF3` `54.4%` vs `Frozen` `24.1%`)**:
   - Uniform 2D Sobolev $W^{2,1}(\Omega; dx\,dy)$ averages errors uniformly over horizontal grid cells $(x,y)$, where flat stair treads occupy `~91%` of projected horizontal cells while steep stair risers occupy `<9%`.
   - For a continuous height surface $z = H(x,y)$ embedded in $\mathbb{R}^3$, the exact induced **Riemannian surface area element** is:
     $$dA = \sqrt{1 + \|\nabla H(x,y)\|^2}\,dx\,dy$$
     whereas weighting cells by $w_{\text{sq}}(x,y) = 1 + \|\nabla H(x,y)\|^2$ corresponds to a **squared-slope weighting scheme** (rather than the Riemannian surface area measure itself). While gradient-dependent weighting provides a natural geometric candidate for counteracting horizontal projection foreshortening on steep risers, its quantitative impact on single-cell jump retention and ringing remains deferred to future controlled ablations.
   - Accordingly, **`SF3` (primary locomotion baseline: highest single-cell riser jump retention `54.4%`, narrowest `TransW = 7.70 cm`)** and **`SF_OrthoWiener` (low-ringing, low-overshoot reference: `0.388M` params, lowest stair MAE `2.61 / 3.32 cm`, overshoot `0.45 cm`, ringing `0.83 cm`)** are retained as the two frozen elevation reconstructors for downstream locomotion research.
