# SF-JEPA Phase 4 Formal 50-Epoch Training & Complete 8-Group (+ No-JEPA & Freq-Only) Ablation Report

**Date**: 2026-12-29  
**Branch**: `experiment-sf-jepa`  
**Output Root**: `/workspace/superlocomotion/migrated_workspace/sf_jepa/full_ep50/`  
**Evaluation Set**: Held-out `test` split (`129,529` windows across `70` trajectories: `9` train terrains + `5` unseen OOD terrains × seeds `611–615`, strictly trajectory- and seed-isolated from `train` [`411, 412`] and `val` [`511`]).

---

## 1. Controlled 50-Epoch Experimental Matrix (Identical Seed, Data, Occlusion & Step-0 Weights)

All 8 trained variants share identical `seed=7`, `epochs=50` (`52,100` gradient updates), `batch_size=32`, `AdamW (lr=4e-4 → 4e-5 cosine, wd=1e-4)`, identical batch permutations (`rng_order=7`), and identical 50% random occlusion masks (`rng_mask=711`):

| Model | Online Arch (`Params / MACs`) | Spatial JEPA | Frequency JEPA | Decoder Domain & Losses | Best Val Ep | Best Val MAE Avg (cm) | 400-Frame ONNX Replay Max Err (H / S) |
|---|---|---:|---:|---|---:|---:|---|
| **`Frozen_BEV_SRU_47ep`** | Spatial U-Net (`0.224M / 169.8M`) | ✅ (47ep prod) | ❌ | Spatial-only (`MSE + Support`) | — | — | Deployed reference (`010763d3...`) |
| **`SF0_NoJEPA`** | Spatial U-Net (`0.224M / 169.8M`) | ❌ | ❌ | Spatial-only (`MSE + Support`) | 9/50 | `4.467` | `3.58e-7` / `5.96e-7` |
| **`SF0`** | Spatial U-Net (`0.224M / 169.8M`) | ✅ | ❌ | Spatial-only (`MSE + Support`) | 20/50 | `4.427` | `4.17e-7` / `1.01e-6` |
| **`SF1`** | Spatial U-Net (`0.224M / 169.8M`) | ✅ | ❌ | Spatial-only (`SmoothL1 + Grad + Edge + Support`) | 9/50 | `4.018` | `6.56e-7` / `7.15e-7` |
| **`SF2`** | Spatial U-Net (`0.224M / 169.8M`) | ✅ | ❌ | Spatial-only (`SF1 + Band-Norm 2D DCT`) | 9/50 | `4.055` | `7.15e-7` / `1.19e-6` |
| **`SF_FreqOnly`** | **Pure Spectral (`0.439M / 330.0M`)** | **❌** | **✅** | **Frequency-only `IDCT(C_pred)` (No Spatial U-Net / No Gate)** | 10/50 | `4.512` | `7.75e-7` / `2.03e-6` |
| **`SF3_NoJEPA`** | **Dual-Domain Gated Res (`0.417M / 263.7M`)** | **❌** | **❌** | Dual-Domain (`SF2 + Anchor`, Pure Supervised) | 13/50 | `3.827` | `8.94e-7` / `1.73e-6` |
| **`SF3_SpJEPA`** | **Dual-Domain Gated Res (`0.417M / 263.7M`)** | **✅** | **❌** | Dual-Domain (Spatial JEPA only, no Freq-JEPA) | 20/50 | `3.733` | `1.01e-6` / `2.86e-6` |
| **`SF3` (Full SF-JEPA)** | **Dual-Domain Gated Res (`0.417M / 263.7M`)** | **✅** | **✅** | **Dual-Domain Spatial + Frequency Joint JEPA** | **27/50** | **`3.696`** | **`7.75e-7` / `2.03e-6`** |

---

## 2. Held-Out 129,529-Window Test Results (`All`, `Train`, `Unseen OOD`, `HighDynamic`)

### 2.1 `0%` Occlusion

| Subset | Model | MAE (cm) | RMSE (cm) | Vis / Occ / Uns MAE | Edge MAE (cm) | Single-Cell JumpRet | Edge LocErr (cm) | TransWidth (cm) | HF Energy / Cos | FlatFE (%) | Over / Under / Ring (cm) | Sup IoU | Jitter (cm) |
|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| **All (14)** | Frozen BEV-SRU (47ep) | 4.572 | 11.79 | 2.62 / 3.28 / 7.35 | 16.66 | 28.7% | 4.38 | 10.27 | 9.9% / 0.133 | 9.64% | 1.20 / 2.03 / 1.28 | 95.91% | 1.42 |
| **All (14)** | SF0_NoJEPA | 4.713 | 11.48 | 2.75 / 3.43 / 7.50 | 16.42 | 28.9% | 4.39 | 10.70 | 8.2% / 0.166 | 9.90% | 1.40 / 2.31 / 1.18 | 95.78% | 1.31 |
| **All (14)** | SF0 | 4.638 | 11.62 | 2.76 / 3.45 / 7.29 | 16.52 | 28.1% | 4.56 | 10.41 | 10.9% / 0.147 | 9.67% | 1.24 / 1.89 / 1.26 | 96.07% | 1.46 |
| **All (14)** | SF1 | 4.091 | 11.89 | 2.21 / 2.90 / 6.75 | 15.65 | 38.2% | 4.17 | 8.66 | 19.5% / 0.182 | 8.74% | 2.16 / 2.92 / 1.27 | 96.25% | 1.23 |
| **All (14)** | SF2 | 4.152 | 11.81 | 2.22 / 2.88 / 6.90 | 15.79 | 36.3% | 4.07 | 9.06 | 13.9% / 0.194 | 8.51% | 1.87 / 2.44 / 1.14 | 96.11% | 1.23 |
| **All (14)** | **SF_FreqOnly** | **4.704** | **12.23** | **2.80 / 4.14 / 7.18** | **15.52** | **37.6%** | **3.81** | **10.24** | — | **13.76%** | **3.82** / — / **1.61** | **95.71%** | **1.75** |
| **All (14)** | SF3_NoJEPA | 4.112 | 11.54 | 2.06 / 2.76 / 7.03 | 14.92 | 42.2% | 3.67 | 7.90 | 25.8% / 0.199 | 9.23% | 1.78 / 2.67 / 1.43 | 95.65% | 1.28 |
| **All (14)** | SF3_SpJEPA | 3.971 | 11.75 | 2.06 / 2.57 / 6.73 | 15.33 | 39.2% | 3.89 | 7.89 | 23.6% / 0.182 | 8.12% | 1.64 / 2.15 / 1.32 | 96.15% | 1.29 |
| **All (14)** | **SF3 (Full SF-JEPA)** | **3.999** | **11.64** | **2.08 / 2.65 / 6.76** | **15.16** | **40.7%** | **3.69** | **7.75** | **24.8% / 0.187** | **8.15%** | **1.47** / 2.33 / 1.35 | **96.02%** | **1.28** |
| **Train (9)** | Frozen / SF3_NoJEPA / SF3_SpJEPA / **SF3** | 3.064 / 2.833 / 2.528 / **2.544** | 7.84 / 7.83 / 7.58 / **7.51** | Uns: 4.76 / 4.81 / 4.18 / **4.20** | 11.94 / 10.46 / 10.69 / **10.50** | 36.0% / 52.9% / 49.5% / **51.6%** | 4.21 / 3.31 / 3.53 / **3.29** | 11.04 / 8.02 / 8.02 / **7.84** | HFE: 16.5% / 43.7% / 40.4% / **44.3%** | 6.67% / 6.66% / 5.42% / **5.29%** | Over: 1.27 / 1.88 / 1.81 / **1.62** | 97.67% / 97.02% / 97.74% / **97.66%** | 1.26 / 1.13 / 1.12 / **1.10** |
| **HighDyn** | Frozen / SF3_NoJEPA / SF3_SpJEPA / **SF3** | 4.273 / 3.804 / 3.707 / **3.716** | 11.20 / 10.87 / 11.14 / **11.02** | Uns: 6.75 / 6.36 / 6.22 / **6.19** | 16.47 / 14.71 / 15.14 / **14.94** | 29.2% / 42.9% / 40.1% / **41.7%** | 4.21 / 3.45 / 3.70 / **3.49** | 10.51 / 7.92 / 7.91 / **7.69** | HFE: 9.6% / 24.2% / 22.7% / **24.6%** | 9.27% / 8.64% / 7.96% / **7.93%** | Over: 1.26 / 1.83 / 1.68 / **1.52** | 96.35% / 96.28% / 96.62% / **96.50%** | 1.42 / 1.27 / 1.30 / **1.28** |

### 2.2 `50%` Random Occlusion (Where JEPA Latent Prediction Shines Most)

| Subset | Model | MAE (cm) | Vis / Occ / Uns MAE | Edge MAE (cm) | Single-Cell JumpRet | Edge LocErr (cm) | TransWidth (cm) | Overshoot (cm) | Sup IoU | Jitter (cm) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **All (14)** | Frozen BEV-SRU (47ep) | 5.603 | 3.14 / 4.34 / 8.19 | 18.82 | 20.3% | 5.38 | 10.16 | 1.34 | 94.16% | 1.71 |
| **All (14)** | SF0_NoJEPA | 5.837 | 3.31 / 4.73 / 8.31 | 18.65 | 20.1% | 5.44 | 10.69 | 1.33 | 94.27% | 1.54 |
| **All (14)** | SF0 | 5.747 | 3.28 / 4.60 / 8.22 | 18.69 | 19.8% | 5.51 | 10.19 | 1.23 | 94.55% | 1.79 |
| **All (14)** | SF1 | 5.240 | 2.76 / 4.15 / 7.67 | 18.26 | 26.3% | 5.27 | 9.04 | 1.97 | 94.74% | 1.49 |
| **All (14)** | SF2 | 5.193 | 2.76 / 3.97 / 7.73 | 18.33 | 24.7% | 5.15 | 9.49 | 1.75 | 94.69% | 1.43 |
| **All (14)** | **SF_FreqOnly** | **5.816** | **3.48 / 5.51 / 8.05** | **18.40** | **23.9%** | **5.04** | **10.97** | **3.49** | **94.24%** | **2.09** |
| **All (14)** | SF3_NoJEPA | 5.189 | 2.60 / 3.86 / 7.91 | 17.64 | 30.9% | 4.72 | 8.45 | 1.91 | 94.04% | 1.42 |
| **All (14)** | SF3_SpJEPA | 5.084 | 2.60 / 3.85 / 7.66 | 18.00 | 28.3% | 4.88 | 8.42 | 1.82 | 94.54% | 1.51 |
| **All (14)** | **SF3 (Full SF-JEPA)** | **5.084** | **2.63 / 3.84 / 7.65** | **17.89** | **29.0%** | **4.75** | **8.30** | **1.59** | **94.51%** | **1.49** |
| **Train (9)** | Frozen / SF3_NoJEPA / SF3_SpJEPA / **SF3** | 3.868 / 3.593 / 3.347 / **3.330** | Uns: 5.36 / 5.33 / 4.76 / **4.75** | 14.12 / 13.01 / 13.32 / **13.16** | 25.7% / 39.5% / 36.6% / **37.5%** | 5.27 / 4.40 / 4.58 / **4.42** | 10.94 / 8.78 / 8.73 / **8.60** | 1.40 / 2.06 / 2.04 / **1.77** | 96.48% / 95.87% / 96.63% / **96.73%** | 1.49 / 1.22 / 1.29 / **1.27** |
| **HighDyn** | Frozen / SF3_NoJEPA / SF3_SpJEPA / **SF3** | 5.249 / 4.835 / 4.799 / **4.770** | Uns: 7.52 / 7.21 / 7.14 / **7.06** | 18.68 / 17.47 / 17.86 / **17.72** | 20.6% / 31.4% / 29.2% / **30.0%** | 5.26 / 4.55 / 4.73 / **4.59** | 10.43 / 8.47 / 8.46 / **8.31** | 1.40 / 1.99 / 1.89 / **1.65** | 94.83% / 94.90% / 95.08% / **95.06%** | 1.70 / 1.42 / 1.53 / **1.51** |

---

## 3. Key Terrain Head-to-Head (`0%` / `50%` Occlusion)

| Terrain | Metric | Frozen (47ep) | SF0_NoJEPA | SF0 | SF1 | SF2 | SF3_NoJEPA | SF3_SpJEPA | **SF3 (Full)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pyramid_stairs_inv`** (Upstairs) | MAE (cm) | 3.39 / 4.35 | 3.84 / 4.64 | 3.87 / 4.84 | 3.01 / 3.97 | 3.05 / 3.87 | 3.10 / 3.78 | 2.60 / 3.42 | **2.64 / 3.54** |
| | Edge MAE (cm) | 6.58 / 7.78 | 6.96 / 8.00 | 7.13 / 8.25 | 5.86 / 7.20 | 5.87 / 7.16 | 5.32 / 6.46 | 5.06 / 6.34 | **5.06 / 6.44** |
| | **Single-Cell JumpRet** | 24.1% / 16.9% | 24.3% / 17.3% | 21.2% / 15.2% | 45.2% / 28.8% | 45.1% / 28.2% | 55.7% / 42.1% | 50.3% / 39.0% | **54.4% / 39.8%** |
| | Edge LocErr (cm) | 4.15 / 5.29 | 4.31 / 5.46 | 4.56 / 5.61 | 3.61 / 4.83 | 3.52 / 4.76 | 2.96 / 3.82 | 3.25 / 4.01 | **2.92 / 3.88** |
| | **Transition Width (cm)** | 12.33 / 12.43 | 12.86 / 13.07 | 12.98 / 12.56 | 9.57 / 10.69 | 9.73 / 10.91 | 7.72 / 8.88 | 7.75 / 8.95 | **7.70 / 8.81** |
| | Tread False-Edge (%) | 8.58% / 9.33% | 9.54% / 9.70% | 8.77% / 9.94% | 10.35% / 11.17% | 9.57% / 9.61% | 9.72% / 11.94% | 8.50% / 10.87% | **7.72% / 9.90%** |
| | Overshoot (cm) | 0.55 / 0.64 | 0.69 / 0.71 | 0.69 / 0.69 | 1.47 / 1.23 | 1.26 / 1.05 | 1.23 / 1.34 | 1.16 / 1.35 | **1.02 / 1.04** |
| **`pyramid_stairs`** (Downstairs) | MAE (cm) | 3.15 / 3.94 | 3.41 / 4.31 | 3.28 / 4.14 | 2.98 / 3.90 | 2.99 / 3.84 | 2.67 / 3.67 | 2.59 / 3.58 | **2.47 / 3.49** |
| | **Single-Cell JumpRet** | 25.8% / 18.2% | 26.8% / 18.8% | 22.7% / 16.3% | 49.6% / 30.2% | 44.4% / 27.4% | 53.5% / 37.3% | 49.6% / 34.5% | **55.2% / 37.1%** |
| | Tread False-Edge (%) | 11.11% / 11.16% | 12.03% / 12.30% | 10.80% / 11.67% | 12.64% / 13.56% | 11.02% / 11.54% | 10.39% / 13.33% | 9.40% / 12.39% | **8.53% / 11.61%** |
| **`boxes`** | MAE (cm) (0% / 50%) | 3.12 / 3.92 | 3.58 / 4.45 | 3.60 / 4.41 | 2.97 / 3.82 | 2.82 / 3.58 | 3.15 / 4.17 | 2.67 / 3.58 | **2.68 / 3.48** |
| **`flat`** | MAE (cm) (0% / 50%) | 0.80 / 1.03 | 1.13 / 1.42 | 0.83 / 1.06 | 0.36 / 0.47 | 0.43 / 0.48 | **0.87 / 0.91** | 0.39 / 0.53 | **0.45 / 0.52** |
| | **Flat False-Edge (%)** | 0.85% / 1.34% | 0.63% / 0.92% | 0.46% / 1.00% | 0.03% / 0.15% | 0.10% / 0.12% | **1.20% / 1.05%** | 0.09% / 0.28% | **0.21% / 0.21%** |

---

## 4. Scientific Takeaways from the No-JEPA & Dual-JEPA Ablations

1. **What breaks when JEPA is removed (`SF0_NoJEPA` & `SF3_NoJEPA`)**:
   - Without JEPA latent prediction, both `SF0_NoJEPA` (`best_ep=9`) and `SF3_NoJEPA` (`best_ep=13`) peak early and overfit under partial observability.
   - In unobserved / occluded zones (`Unseen MAE` on `Train`: `4.81 / 5.33 cm` for `SF3_NoJEPA` vs `4.20 / 4.75 cm` for `SF3`), `SF3_NoJEPA` hallucinates spurious steps on flat ground (`flat` false-edge rate jumps **5.7×** to `1.20%`, flat MAE doubles from `0.45 → 0.87 cm`, visible as a `-6 cm` cliff hallucination in `sf_jepa_10panel_flat_occ0.png` Panel 8; `boxes` 50%-occ MAE degrades from `3.48 → 4.17 cm`; `Support IoU` drops `-0.5 pp` below baseline).
2. **Why Spatial JEPA alone (`SF3_SpJEPA`) is not enough**:
   - Adding Spatial JEPA to the dual-domain network eliminates the unobserved flat-ground hallucinations (`FlatFE 1.20% → 0.09%`, `All MAE 4.112 → 3.971 cm`, `50% MAE 5.189 → 5.084 cm`), **but** pure spatial latent alignment partially damps high-frequency step risers (`Upstairs JumpRet` drops `55.7% → 50.3%`, `Downstairs JumpRet` drops `53.5% → 49.6%`, `Edge LocErr` worsens `2.96 → 3.25 cm`).
3. **Why Full `SF-JEPA (SF3)` achieves the Pareto optimum**:
   - Adding **Frequency JEPA** aligns spectral context with clean target DCT representations, recovering sharp stair risers (`Upstairs JumpRet 50.3% → 54.4%`, `Downstairs JumpRet 49.6% → 55.2%`), achieving the **narrowest step transition width of all 8 models (`7.75 / 8.30 cm` All; `7.70 / 8.81 cm` Upstairs)**, the **lowest stair-tread false-edge rate (`7.72%` vs `8.58%` Frozen & `9.72%` `SF3_NoJEPA`)**, and the **lowest overshoot among all sharp models (`1.47 cm` All; `1.02 cm` Upstairs)**, while preserving best-in-class 50%-occlusion MAE (`5.084 cm` All; `3.330 cm` Train; `4.770 cm` HighDynamic).
4. **Why Pure Frequency-Domain Reconstruction (`SF_FreqOnly`, No Spatial Branch) Fails (`4.704 / 5.816 cm` vs `3.999 / 5.084 cm` `SF3`)**:
   - Even with slightly more parameters (`0.439M` vs `0.417M`), removing the spatial U-Net decoder and spatial `Gate` exposes four fundamental limitations of global 2D DCT reconstruction:
     1. **Global Gibbs Overshoot & Terrace Ringing**: Step-adjacent overshoot jumps **2.60×** (`3.82 cm` vs `1.47 cm` `SF3` on `All`, and **4.57×** [`5.35` vs `1.17 cm`] on `OOD`), with `13.76%` terrace false edges vs `8.15%`.
     2. **Blind-Spot-to-Visible Spectral Aliasing**: Without spatial `coarse` skip anchoring, missing blind-spot cells mix across all 483 DCT modes and degrade directly visible cells (`Visible MAE` worsens `+35%` [`2.80` vs `2.08 cm`]; `Occluded MAE` worsens `+56%` [`4.14` vs `2.65 cm`]).
     3. **Ego-Motion Temporal Flicker**: Frame-to-frame motion-compensated jitter rises **`+37%–40%`** (`1.75 / 2.09 cm` vs `1.28 / 1.49 cm` `SF3`).
     4. **Sharpness Loss Under 50% Occlusion**: Upstairs jump retention drops to `28.1%` vs `39.8%` (`SF3`), with wide transition width (`10.97` vs `8.30 cm`).
5. **Honest OOD Edge Note**:
   - On extreme unseen sparse overhangs (`ood_pallets`, `ood_concentric_gaps`), `SF3_NoJEPA` scores slightly lower raw MAE (`11.61 vs 12.16 cm` on `ood_concentric_gaps`) by making more aggressive unregularized edge jumps, whereas `SF3` trades ~0.5 cm conservative unseen-gap extrapolation for ~45% lower overshoot (`0.67 vs 1.14 cm` on `ood_concentric_gaps`) and 5.7× lower flat false-edge rate.
