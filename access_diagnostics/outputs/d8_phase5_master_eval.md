# D8: Phase 5 (40-Run Interventional Suite) Master Evaluation, Crossed Seed+Map CIs & Welch TOST

## 1. All Phase 5 Groups Across DPM, IRT2 (0-shot), and carsDPM (0-shot)
| Group | n | DPM All | DPM MAE | DPM LOS | DPM NLOS | Edge (1–3px) | IRT2 (0-shot) | carsDPM (0-shot) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p5_2dpe_unit_correct` | 3 | 1.6553±0.0077 | 0.7735 | 1.485 | 1.906 | 2.280 | 3.666 | 2.202 |
| `p5_2dpe_unit_buggy` | 3 | 2.0373±0.0063 | 1.0173 | 1.916 | 2.374 | 2.578 | 3.848 | 2.460 |
| `p5_radiounet_3ch_correct` | 3 | 1.6826±0.0190 | 0.7750 | 1.499 | 1.962 | 2.285 | 3.675 | 2.224 |
| `p5_radiounet_3ch_buggy` | 3 | 1.7474±0.0060 | 0.8339 | 1.571 | 2.044 | 2.329 | 3.672 | 2.250 |
| `p5_2dpe_qk_unit_zero` | 3 | 2.0766±0.0076 | 1.0373 | 1.972 | 2.422 | 2.600 | 3.830 | 2.472 |
| `p5_coordconv_4ch` | 3 | 2.0158±0.0158 | 0.9939 | 1.854 | 2.352 | 2.610 | 3.818 | 2.455 |
| `p5_byte_balanced_correct` | 3 | 1.8079±0.0591 | 0.9854 | 1.569 | 2.088 | 2.500 | 3.727 | 2.307 |
| `p5_los_gated_lam0p3` | 3 | 1.5770±0.0023 | 0.7165 | 1.397 | 1.831 | 2.203 | 3.666 | 2.174 |
| `p5_calib_p2_uncond_lam0p3` | 1 | 1.6906±0.0000 | 0.7945 | 1.403 | 2.008 | 2.625 | 3.711 | 2.251 |
| `p5_unit_logdist` | 3 | 1.6447±0.0125 | 0.7654 | 1.447 | 1.906 | 2.269 | 3.691 | 2.212 |
| `p5_extra_hybrid_byte_buggy` | 2 | 3.7208±0.1433 | 2.0671 | 3.618 | 4.403 | 4.561 | 4.992 | 3.888 |
| `p5_extra_hybrid_byte_correct` | 2 | 2.0991±0.0633 | 1.0950 | 1.955 | 2.447 | 2.760 | 3.876 | 2.511 |
| `p5_extra_hybrid_unit_buggy` | 2 | 2.2206±0.0180 | 1.1396 | 2.182 | 2.569 | 2.776 | 3.902 | 2.568 |
| `p5_extra_hybrid_unit_correct` | 2 | 1.6405±0.0006 | 0.7569 | 1.447 | 1.896 | 2.277 | 3.668 | 2.207 |
| `p5_extra_hybrid_unit_zero` | 2 | 6.7714±0.0142 | 4.5031 | 8.553 | 7.247 | 7.450 | 7.248 | 6.646 |
| `p5_extra_hybrid_2dpe_unit_zero` | 2 | 2.0352±0.0062 | 1.0180 | 1.967 | 2.356 | 2.573 | 3.800 | 2.433 |

## 2. Scaling Mechanistic Probe on `byte_balanced_correct` (B, T, D*255 all in [0,255])
- Converged `||W_d|| / ||W_b||`: **1.132x**
- Converged Pre-Act RMS `b / d`: **2.054x** (Energy share: **80.7% / 19.3%**)
- `layer0.0` zero-activation sparsity: **49.2%**
- Step-0 pooled RMSE (200-sample val): **582.8 dB** (D1 15-sample batch: **604.1 dB**)
- Pre-LN `x3 / MHSA` RMS ratio: **15.82x** (init) -> **2.27x** (converged)
- `dec0` raw-skip `x_raw / up0` RMS ratio: **25.20x** (init) -> **31.58x** (converged)

## 2b. Unified Validation Gradient Probe on LOS-Gated Prior (lambda=0.3, 3 seeds)
- Val `R_rad_outdoor` (overall): **0.00105** | Val `R_rad_los` (LOS-only): **0.00003**
- Weighted gradient norm ratio: **9.1%** | Cosine: **-0.041** | Conflict batches: **54.9%**

## 3. Core Hybrid Cells (n=5) & Crossed (Seed + Map) Variance-Component 95% CIs
| Cell (n=5) | Seeds 42, 123, 3407, 7, 2024 | Mean ± SD |
| :--- | :--- | :---: |
| `byte_buggy` | [3.6129, 3.6248, 3.9113, 3.8222, 3.6195] | **3.7181 ± 0.1393** |
| `byte_correct` | [2.1537, 2.1255, 2.1898, 2.0544, 2.1439] | **2.1335 ± 0.0500** |
| `unit_buggy` | [2.2461, 2.1919, 2.2126, 2.2334, 2.2079] | **2.2184 ± 0.0214** |
| `unit_correct` | [1.624, 1.6248, 1.6515, 1.641, 1.6401] | **1.6363 ± 0.0117** |
| `unit_zero` | [6.7638, 6.7432, 6.7434, 6.7814, 6.7615] | **6.7587 ± 0.0160** |
| `2dpe_zero` | [2.0729, 2.0577, 2.0093, 2.0396, 2.0308] | **2.0421 ± 0.0245** |

| Contrast (n=5) | Mean ± SD | Seed t 95% CI | **Crossed (Seed+Map) 95% CI** | Map Boot 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| `dist_at_byte` | -1.5847 ± 0.1476 | [-1.7679, -1.4014] | **[-1.7943, -1.375]** | [-1.6826, -1.4836] |
| `dist_at_unit` | -0.5821 ± 0.0254 | [-0.6137, -0.5506] | **[-0.6268, -0.5374]** | [-0.6128, -0.5509] |
| `scale_at_buggy` | -1.4997 ± 0.1391 | [-1.6724, -1.327] | **[-1.7074, -1.292]** | [-1.6106, -1.386] |
| `scale_at_correct` | -0.4972 ± 0.0496 | [-0.5588, -0.4356] | **[-0.562, -0.4324]** | [-0.5162, -0.4772] |
| `main_distance` | -1.0834 ± 0.0722 | [-1.1731, -0.9937] | **[-1.1863, -0.9805]** | [-1.1304, -1.0343] |
| `main_scaling` | -0.9985 ± 0.0700 | [-1.0854, -0.9115] | **[-1.1047, -0.8922]** | [-1.0569, -0.9394] |
| `interaction` | +1.0025 ± 0.1550 | [0.8101, 1.1949] | **[0.7799, 1.2251]** | [0.8932, 1.1098] |
| `combined` | -2.0819 ± 0.1298 | [-2.243, -1.9207] | **[-2.2757, -1.888]** | [-2.1853, -1.9783] |
| `buggy_minus_zero` | -4.5403 ± 0.0155 | [-4.5595, -4.521] | **[-4.7099, -4.3706]** | [-4.7157, -4.3816] |
| `pe2d_minus_zero` | -4.7166 ± 0.0263 | [-4.7476, -4.6856] | **[-4.8899, -4.5432]** | [-4.8966, -4.5559] |
| `pe2d_minus_buggy` | -0.1763 ± 0.0265 | [-0.21, -0.1427] | **[-0.2115, -0.1412]** | [-0.1861, -0.167] |

## 4. Unpaired Welch TOST Equivalence Test (`Hybrid unit_correct` vs `RadioWNet secondU`, bound ±0.05 dB)
- Primary (5v3 Welch): mean diff **-0.0141 dB**, 90% CI = **[-0.0501, 0.022]**, $p_{\text{TOST}}$ = **0.0502** (Equivalent at $\alpha=0.05$: **False**)
- Matched-3 (3v3 Welch): mean diff **-0.0169 dB**, 90% CI = **[-0.0529, 0.0191]**, $p_{\text{TOST}}$ = **0.0602** (cross-seed Pearson $r=-0.1317$)
