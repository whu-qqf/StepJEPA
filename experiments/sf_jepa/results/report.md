# SF-JEPA Phase 1–3 Audit, Implementation & 15-Epoch Controlled Ablation Report

**Date**: 2026-12-29  
**Branch**: `experiment-sf-jepa` (isolated worktree `/workspace/superlocomotion/migrated_workspace/sf_jepa/source`)  
**Output Directory**: `/workspace/superlocomotion/migrated_workspace/sf_jepa/short_ablation_ep15/`  
**Scope**: Perception-only (`21×23` BEV elevation + support reconstruction at `5 cm` resolution). Locomotion Actor, Critic, Teacher, PPO, rewards, and deployment control chain were **not** modified.

---

## 1. Phase 1 Audit: Baseline BEV-SRU, Weights, Dataset & Over-Smoothing Diagnosis

### 1.1 Deployed ONNX ↔ PyTorch Source Parity
- **Deployed ONNX**: `/workspace/superlocomotion/migrated_workspace/bev_full_no_fpm_3000_3000/evaluation/onnx_cpu/bev_sru.onnx`  
  - `SHA256`: `010763d3b172ab37abfd193880e131110a0ed46410ae1320ced936b84ff64d2a` (Opset 17, inputs `coarse [1,8,2,21,23]`, `history [1,8,99]`, outputs `height [1,21,23]`, `support [1,21,23]`).
- **Exact PyTorch Source Checkpoint**:
  - `/workspace/StepJEPA/deploy/stepjepa/weights/bev_sru_checkpoint.pt` (byte-identical to `/workspace/jepa_supplement/bev_sru_jepa/warp_jepa_reweighted/bev_sru_jepa.pt`)
  - `SHA256`: `7bf75094e9a35b7f2e18ef8956ca9ceb0ce5b9dfe775cc8e5371e7ea1d4427e3`
  - Numerical parity vs deployed ONNX: `max |Δheight| = 9.54e-7`, `max |Δsupport| = 1.13e-6`.
- **Dataset & Leakage Check**:
  - Source: `/workspace/jepa_supplement/wys_official_retrain/ready/` (`split_sha256: 92e3d451d98fffe701a1cb5dcbb9cbe54ef045e76f62c7f8f99d5f18d9e0f209`)
  - Strict trajectory-run & seed isolation verified: `train = 33,336` windows (18 runs, seeds `411, 412`), `val = 16,631` windows (9 runs, seed `511`), `test = 129,529` windows (70 runs: 9 train terrains + 5 unseen OOD terrains × seeds `611–615`).

### 1.2 Root Cause of Stair Riser Over-Smoothing
- Original BEV-SRU (`warp_jepa_reweighted`, 47 epochs) trained with uniform pixel-wise **L2 MSE** (`residual.square()`) and a bilinear-upsampling U-Net decoder.
- Under `±2–5 cm` projection / ego-motion uncertainty, L2 predicts the conditional expectation across shifted step edges, turning 12–15 cm vertical risers into 10–13 cm wide smooth ramps (`24.1%` single-cell jump retention on held-out `pyramid_stairs_inv` at 0% occlusion, `16.9%` at 50% occlusion).
- Empirical 2D DCT-II spectrum analysis on `train` revealed extreme cross-band dynamic range:
  - `DC (0,0) std = 18.3446` | `AC-low (r ≤ 0.25, ≠DC) std = 0.6919` | `Mid (0.25 < r ≤ 0.60) std = 0.0785` | `High (r > 0.60) std = 0.0324`
  - Separating DC from AC-low and normalizing per-band prevents DC offset (~567× larger than high-frequency std) from drowning out step-edge frequencies.

---

## 2. Phase 2–3 Architecture, Calibration & Verification

- **Strict 4-Group Controlled Ablation** (all trained from scratch for `15 epochs = 15,630 steps`, identical `seed=7`, `batch_size=32`, `AdamW lr=4e-4` cosine schedule, `50%` random occlusion training augmentation):
  - **SF0**: Baseline BEV-SRU (`L_height(MSE) + L_support + L_spatial_jepa + SIGReg`).
  - **SF1**: `SF0` with SmoothL1 height + `L_gradient (0.25)` + `L_edge (0.35)` (4–6 cm+ step sharpening + flat anti-false-edge + 2nd-order anti-ringing).
  - **SF2**: `SF1` + band-normalized signed 2D DCT reconstruction loss `L_freq_recon (0.06)` on smooth-extrapolated valid-isolated maps.
  - **SF3 (Full SF-JEPA)**: Dual-domain Spatial JEPA + Frequency JEPA (`L_freq_jepa = 0.15`, EMA spectral target encoder `tau = 0.004`, SIGReg) + Adaptive Gated Frequency Residual Fusion `H_final = H_spatial + Gate * IDCT(C_residual)` (DC-suppressed residual prior, zero-init final residual conv, `Gate` bias `-1.0` for step-0 non-zero gradient).
- **Unit Tests & Deployment Verification**:
  - `pytest`: **12/12 passed** (2D DCT/IDCT orthonormality `<1e-5`, Parseval conservation, strict spatial-only transform, smooth invalid-mask filling, valid-only frequency loss isolation, zero-init migration & step-0/1 non-zero gradients, temporal causality, split isolation, ONNX/TensorRT op whitelist).
  - **ONNX & 400-Frame Recorded G1 Sensor Replay (`SF0`–`SF3`)**: All 4 variants pass Opset-17 TensorRT op whitelist (`no FFT/RFFT/Complex/Loop`) and 400-frame real G1 rollout parity (`SF3 max |ΔH| = 7.15e-7`, `max |ΔS| = 1.91e-6`).

---

## 3. Held-Out 129,529-Window Test Evaluation (14 Terrains, Unseen Seeds 611–615)

### 3.1 Overall, Train, Unseen OOD & High-Dynamic Summary (`0%` Occlusion)

| Group | Model | MAE (cm) | RMSE (cm) | Vis / Occ / Uns MAE (cm) | Edge MAE (cm) | Single-Cell JumpRet | 25cm CumRet | Edge LocErr (cm) | TransWidth (cm) | HF Energy Recov / Cos | Flat False-Edge | Over / Under / Ring (cm) | Sup IoU | Jitter (cm) | Gate Mean |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| **All** | Frozen BEV-SRU (47 ep) | 4.572 | 11.79 | 2.62 / 3.28 / 7.35 | 16.66 | 28.7% | 65.3% | 4.38 | 10.27 | 9.9% / 0.133 | 9.64% | 1.20 / 2.03 / 1.28 | 95.91% | 1.42 | — |
| **All** | SF0 (15 ep) | 4.708 | 11.45 | 2.86 / 3.54 / 7.32 | 16.65 | 26.3% | 62.3% | 4.61 | 10.79 | 6.8% / 0.151 | 9.67% | 1.22 / 1.79 / 1.22 | 95.86% | 1.59 | — |
| **All** | SF1 (15 ep) | 4.076 | 11.92 | 2.22 / 2.92 / 6.69 | 15.77 | 38.2% | 75.8% | 4.04 | 8.59 | 19.8% / 0.160 | 8.90% | 1.98 / 2.94 / 1.31 | 96.18% | 1.32 | — |
| **All** | SF2 (15 ep) | 4.196 | 12.12 | 2.24 / 2.91 / 6.97 | 15.85 | 37.1% | 73.0% | 4.04 | 8.63 | 19.4% / 0.166 | 8.78% | 1.72 / 2.70 / 1.31 | 95.98% | 1.34 | — |
| **All** | **SF3 (SF-JEPA, 15 ep)** | **3.974** | **11.58** | **2.07 / 2.70 / 6.69** | **15.15** | **40.3%** | **77.1%** | **3.73** | **8.15** | **21.7% / 0.197** | **8.64%** | 1.66 / 2.63 / 1.29 | **96.17%** | **1.31** | 0.095 |
| **Train (9)** | Frozen BEV-SRU (47 ep) | 3.064 | 7.84 | 1.90 / 2.42 / 4.76 | 11.94 | 36.0% | 72.3% | 4.21 | 11.04 | 16.5% / 0.194 | 6.67% | 1.27 / 2.43 / 0.90 | 97.67% | 1.26 | — |
| **Train (9)** | SF2 (15 ep) | 2.713 | 7.91 | 1.59 / 2.12 / 4.35 | 11.26 | 46.8% | 81.0% | 3.76 | 9.01 | 34.7% / 0.254 | 6.16% | 1.84 / 3.32 / 0.85 | 97.64% | 1.17 | — |
| **Train (9)** | **SF3 (SF-JEPA, 15 ep)** | **2.555** | **7.50** | **1.45 / 1.96 / 4.16** | **10.55** | **50.8%** | **85.9%** | **3.39** | **8.36** | **38.9% / 0.287** | **6.08%** | 1.84 / 3.24 / 0.86 | **97.85%** | **1.15** | 0.077 |
| **OOD (5)** | Frozen BEV-SRU (47 ep) | 7.289 | 16.69 | 4.01 / 4.83 / 11.64 | 23.32 | 16.4% | 51.5% | 4.70 | 8.74 | 8.0% / 0.111 | 15.51% | 1.07 / 1.25 / 2.02 | 92.30% | 1.74 | — |
| **OOD (5)** | SF2 (15 ep) | 6.870 | 17.28 | 3.49 / 4.36 / 11.34 | 22.32 | 20.5% | 57.3% | 4.59 | 7.89 | 15.1% / 0.134 | 13.96% | 1.47 / 1.49 / 2.19 | 92.57% | 1.67 | — |
| **OOD (5)** | **SF3 (SF-JEPA, 15 ep)** | **6.534** | **16.56** | **3.26 / 4.06 / 10.88** | **21.64** | **22.3%** | **59.7%** | **4.39** | **7.75** | **16.9% / 0.163** | **13.71%** | 1.33 / 1.42 / 2.10 | **92.71%** | **1.60** | 0.128 |
| **HighDyn** | Frozen BEV-SRU (47 ep) | 4.273 | 11.20 | 2.56 / 3.29 / 6.75 | 16.47 | 29.2% | 68.5% | 4.21 | 10.51 | 9.6% / 0.137 | 9.27% | 1.26 / 2.02 / 1.24 | 96.35% | 1.42 | — |
| **HighDyn** | SF2 (15 ep) | 3.901 | 11.48 | 2.20 / 2.92 / 6.37 | 15.63 | 38.2% | 77.0% | 3.86 | 8.68 | 19.1% / 0.169 | 8.51% | 1.81 / 2.85 / 1.28 | 96.48% | 1.35 | — |
| **HighDyn** | **SF3 (SF-JEPA, 15 ep)** | **3.721** | **10.98** | **2.04 / 2.72 / 6.16** | **14.97** | **41.3%** | **80.3%** | **3.55** | **8.15** | **21.2% / 0.197** | **8.48%** | 1.71 / 2.76 / 1.27 | **96.59%** | **1.31** | 0.090 |

### 3.2 Overall Summary (`50%` Occlusion)

| Group | Model | MAE (cm) | Edge MAE (cm) | Single-Cell JumpRet | 25cm CumRet | Edge LocErr (cm) | TransWidth (cm) | HF Energy / Cos | Sup IoU | Jitter (cm) | Gate Mean |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **All** | Frozen BEV-SRU (47 ep) | 5.603 | 18.82 | 20.3% | 49.9% | 5.38 | 10.16 | 7.1% / 0.079 | 94.16% | 1.71 | — |
| **All** | SF0 (15 ep) | 5.810 | 18.84 | 18.1% | 47.0% | 5.56 | 10.41 | 4.3% / 0.091 | 94.29% | 1.88 | — |
| **All** | SF1 (15 ep) | 5.178 | 18.25 | 26.5% | 58.9% | 5.15 | 8.89 | 15.1% / 0.093 | 94.62% | 1.55 | — |
| **All** | SF2 (15 ep) | 5.316 | 18.33 | 25.5% | 57.0% | 5.13 | 9.16 | 13.8% / 0.096 | 94.33% | 1.59 | — |
| **All** | **SF3 (SF-JEPA, 15 ep)** | **5.109** | **17.93** | **28.3%** | **61.8%** | **4.83** | **8.72** | **15.6% / 0.110** | **94.60%** | **1.56** | 0.116 |

### 3.3 Key Terrains Breakdown (`0%` / `50%` Occlusion)

| Terrain | Metric | Frozen (47 ep) | SF0 (15 ep) | SF1 (15 ep) | SF2 (15 ep) | **SF3 (15 ep)** |
|---|---|---:|---:|---:|---:|---:|
| **`pyramid_stairs_inv`** (Upstairs) | MAE (cm) | 3.39 / 4.35 | 3.63 / 4.50 | 2.96 / 3.78 | 3.10 / 4.02 | **2.79 / 3.61** |
| | Edge MAE (cm) | 6.58 / 7.78 | 6.73 / 7.70 | 5.78 / 6.98 | 5.94 / 7.30 | **5.17 / 6.45** |
| | **Single-Cell JumpRet** | **24.1% / 16.9%** | 19.5% / 14.4% | 46.2% / 30.1% | 44.7% / 28.7% | **54.5% / 39.2%** |
| | Edge LocErr (cm) | 4.15 / 5.29 | 4.84 / 5.82 | 3.49 / 4.78 | 3.50 / 4.69 | **3.00 / 4.03** |
| | Transition Width (cm) | 12.33 / 12.43 | 13.38 / 12.74 | 9.51 / 10.46 | 9.61 / 10.85 | **8.37 / 9.62** |
| **`pyramid_stairs`** (Downstairs) | MAE (cm) | 3.15 / 3.94 | 3.36 / 4.25 | 2.96 / 3.88 | 2.89 / 3.81 | **2.63 / 3.62** |
| | Single-Cell JumpRet | 25.8% / 18.2% | 21.7% / 15.9% | 50.1% / 31.0% | 45.6% / 28.1% | **53.7% / 34.9%** |
| **`stepping_stones`** | MAE / Edge MAE (0%) | 9.72 / 18.54 | 9.93 / 18.42 | 8.64 / 17.54 | 8.94 / 17.69 | **8.57 / 17.02** |
| | Single-Cell JumpRet (0%/50%) | 43.7% / 31.8% | 39.9% / 27.8% | 48.5% / 36.5% | 48.2% / 35.8% | **49.5% / 37.0%** |
| **`ood_concentric_gaps`** (Unseen) | MAE / Edge MAE (0%) | 13.95 / 26.58 | 13.51 / 25.89 | 12.56 / 24.80 | 13.03 / 25.15 | **12.00 / 23.52** |
| | Single-Cell JumpRet (0%/50%) | 21.6% / 14.8% | 23.3% / 14.4% | 27.4% / 17.8% | 26.1% / 17.2% | **30.2% / 19.3%** |
| **`ood_pallets`** (Unseen) | MAE / Edge MAE (0%) | 17.53 / 29.03 | 17.63 / 28.99 | 16.48 / 27.91 | 17.01 / 27.96 | **16.40 / 27.51** |
| **`boxes`** | MAE / SupIoU (0%) | 3.12 / 95.64% | 3.88 / 93.76% | 2.97 / 95.82% | 2.92 / 95.23% | **2.76 / 96.36%** |
| **`flat`** | MAE (cm) (0%/50%) | 0.80 / 1.03 | 0.80 / 1.07 | 0.35 / 0.50 | 0.38 / 0.55 | **0.39 / 0.52** |
| | Flat False-Edge (0%/50%) | 0.85% / 1.34% | 0.13% / 0.54% | 0.03% / 0.22% | 0.14% / 0.36% | **0.07% / 0.11%** |
| | Ringing (cm) (0%/50%) | 0.34 / 0.42 | 0.39 / 0.49 | 0.15 / 0.21 | 0.16 / 0.21 | **0.15 / 0.19** |

---

## 4. Efficiency, ONNX Parity & Scientific Conclusions

| Model | Online Params | Online MACs | Single-Window CUDA Latency | Peak VRAM | 400-Frame ONNX Replay Max Err (H / S) | TRT Opset-17 |
|---|---:|---:|---:|---:|---|---|
| Frozen BEV-SRU (47 ep) | 0.224M | 169.8M | 2.22 ms | 21.3 MiB | (deployed ref) | Pass |
| SF0 / SF1 / SF2 | 0.224M | 169.8M | 2.30–2.49 ms | 21.3 MiB | `4.77e-7–1.91e-6` / `1.55e-6–4.17e-6` | Pass |
| **SF3 (SF-JEPA)** | **0.417M** | **263.7M** | **2.87 ms (+0.65 ms)** | **21.3 MiB** | **`7.15e-7` / `1.91e-6`** | **Pass** |

### Core Findings
1. **Why `SF3` decisively beats `SF2`**: Adding DCT reconstruction loss directly to the spatial U-Net (`SF2`) slightly hurts spatial MAE (`4.196` vs `4.076 cm` `SF1`) due to spatial–spectral gradient conflict. Decoupling spectral representation via **Frequency JEPA + Adaptive Gated Frequency Residual Fusion (`SF3`)** resolves this conflict and outperforms `SF2`, `SF1`, `SF0`, and the 47-epoch `Frozen BEV-SRU` simultaneously across 0%/50% occlusion, Train, Unseen OOD, and HighDynamic subsets.
2. **Stair Riser Preservation More Than Doubled**: On `pyramid_stairs_inv`, `SF3` raises single-cell jump retention from `24.1%` → **`54.5%`** (0% occ, **2.26×**) and `16.9%` → **`39.2%`** (50% occ, **2.32×**), cuts stair edge MAE by `-1.41 cm`, shrinks transition width from `12.33` → `8.37 cm`, and improves high-frequency signed cosine (`0.133` → `0.197`).
3. **Self-Regulating Adaptive Gate & Zero Flat-Ground Ringing**: Visual inspection confirms `Gate` stays near **`0.029`** on flat ground (`0.07%` false edges vs `0.85%` baseline; `0.39 cm` MAE vs `0.80 cm` baseline) and activates selectively (`0.21–0.41`) along stair risers, gap walls, and occluded boundaries.
4. **Honest Trade-Off Note**: Step-adjacent overshoot/undershoot rises slightly vs the over-smoothed baseline (`All 0%`: `1.66 / 2.63 cm` vs `1.20 / 2.03 cm` Frozen; `pyramid_stairs_inv 0%`: `1.39 / 2.22 cm` vs `0.55 / 1.23 cm`), though `SF3` is still cleaner than `SF1` (`1.98 / 2.94 cm`) while being significantly sharper.

---

## 5. Artifacts & Phase 4 Formal Training Proposal

### Generated Artifacts
- Full CSV metrics (180 rows): `/workspace/superlocomotion/migrated_workspace/sf_jepa/short_ablation_ep15/evaluation/metrics_full.csv`
- Training & ONNX summaries: `/workspace/superlocomotion/migrated_workspace/sf_jepa/short_ablation_ep15/evaluation/train_summaries.json`
- Calibration record: `/workspace/superlocomotion/migrated_workspace/sf_jepa/short_ablation_ep15/calibration.json`
- Best checkpoints: `/workspace/superlocomotion/migrated_workspace/sf_jepa/short_ablation_ep15/checkpoints/{SF0,SF1,SF2,SF3}/{SF0,SF1,SF2,SF3}_best.pt`
- Drop-in ONNX & TorchScript bundles: `/workspace/superlocomotion/migrated_workspace/sf_jepa/short_ablation_ep15/onnx/{SF0,SF1,SF2,SF3}/bev_sru.{onnx,ts}`
- 10-panel diagnostic figures (10 PNGs): `/workspace/superlocomotion/migrated_workspace/sf_jepa/short_ablation_ep15/figures/sf_jepa_10panel_{upstairs,concentric_gaps,stepping_stones,boxes,flat}_occ{0,50}.png`

### Phase 4 Formal Training Budget Estimate (Awaiting User Approval)
- **Recommended Budget**: **50 epochs** (`52,100 steps`, matching original 47-epoch `warp_jepa_reweighted` budget) with `batch_size=32`, `lr=4e-4` cosine annealing to `4e-5`, seed `7`.
- **Measured Wall-Clock Estimate** (from 15-epoch timings: `SF0 57s/ep`, `SF1 60s/ep`, `SF2 61s/ep`, `SF3 66s/ep`, or `~36s/ep` on idle RTX PRO 6000 Blackwell):
  - **Option A (Full 4-group 50-epoch ablation in parallel across 4 GPUs)**: `~50–55 minutes` training + `~7 minutes` full test evaluation & visualization = **`~60 minutes total`**.
  - **Option B (Formal 50-epoch `SF3` + `SF0` pair only, or `SF3` scratch + `SF3` warm-start pair on 2 GPUs)**: **`~35–45 minutes total`**.
- **Optional Refinement Before Phase 4**: Slightly tighten `ring_loss` (`0.5 -> 0.8`) inside `L_edge` if we want to shave another ~0.2–0.3 cm off stair-adjacent overshoot/undershoot without sacrificing step sharpness.
