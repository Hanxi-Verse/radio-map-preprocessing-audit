# D12: Comprehensive Peer-Review Statistical, Physical, Mechanistic & Network-KPI Remediation

Runtime contract: strict 23-bit IEEE FP32 (`matmul_tf32=False`, `cudnn_tf32=False`, `deterministic=True`), PyTorch `2.14.1+cu126`.

## Block 1: Strict 3-Pixel Wall-Free GT Monotonicity & Full-Test Ray-Cast Audit

### 1A. Pure 3-Pixel Wall-Free Same-Stratum GT Monotonicity (Matching `train_phase5_planC.py` L519–520)
| Dataset (Samples) | Out. Flat-0 | Out. Any | Out. NF >1q | NLOS NF >1q | LOS Open (Raw) | LOS Edge (Raw / NF >1q) | NLOS Open (Raw / NF >1q) | NLOS Edge (Raw / >0.4 dB / NF >1q) | GT `R_rad` (Legacy / Pure3-Out / LOS3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_DPM` (8,000) | 11.9% | 15.77% | 5.17% | 8.37% | 0.22% | 2.34% / 1.95% | 17.75% / 2.46% | 29.28% / 13.23% / 18.11% | 0.00138 / 0.00138 / 0.00053 |
| `test_DPM` (7,920) | 14.4% | 16.88% | 5.68% | 8.32% | 0.30% | 2.21% / 1.81% | 17.76% / 2.50% | 27.54% / 12.36% / 17.53% | 0.00143 / 0.00143 / 0.00058 |
| `test_IRT2` (7,920) | 28.3% | 10.96% | 6.90% | 11.06% | 0.68% | 4.62% / 2.95% | 12.91% / 6.66% | 15.91% / 9.31% / 18.96% | 0.00176 / 0.00176 / 0.00076 |
| `test_carsDPM` (7,920) | 15.8% | 18.47% | 7.07% | 9.51% | 3.96% | 6.25% / 3.64% | 19.18% / 4.17% | 27.30% / 12.32% / 18.01% | 0.00153 / 0.00153 / 0.00094 |

### 1B. Wall-Crossing Artifact Fraction (Anchor-Only vs Pure-3px Outdoor / Same-Stratum, >1q Violations)
| Dataset | Out. Wall-Cross % | LOS-Edge Wall-Cross % (Wall+LOS-Bdry %) | NLOS-Edge Wall-Cross % (Wall+LOS-Bdry %) | LOS-Edge Cond. Mean Viol (Anc -> Pure3 dB/px) |
| :--- | :---: | :---: | :---: | :---: |
| `val_DPM` | 13.6% | 35.5% (62.0%) | 27.5% (28.8%) | 8.32 -> 7.61 |
| `test_DPM` | 13.9% | 37.5% (63.9%) | 27.7% (28.8%) | 8.02 -> 6.93 |
| `test_IRT2` | 8.5% | 28.5% (54.4%) | 22.2% (24.2%) | 7.79 -> 6.01 |
| `test_carsDPM` | 11.4% | 28.0% (47.9%) | 27.1% (28.3%) | 4.62 -> 2.81 |

### 1C. Full 99-Test-Map Ray-Caster & Dataset Edge-Case Audit
- 512-step vs integer Bresenham across all 99 test maps (99,000 rays): **99.669%** (95% Clopper–Pearson CI `[99.631%, 99.704%]`, map range `98.50%–100.00%`).
- 512-step vs exact continuous DDA (9,900 rays): **99.939%** (95% CI `[99.868%, 99.978%]`).
- Building-interior transmitters (`B(p_tx)=1`): Test = **56 / 7920 (0.707%)**; Val = **53 / 8000 (0.662%)**.
- Building-interior pixels with `y_GT > 0`: DPM Test = **2.750%** (max u8 `255`), IRT2 Test = **1.948%**, carsDPM Test = **2.681%**.
- Eq. (11) forward-diff wall-damping asymmetry (1-px wall-adjacent outdoor pixels across 99 test maps): **42.2%** touch walls strictly on the left/top (`w=0.999`, undamped).

## Block 2: Gold-Standard Statistical Re-Analysis

### 2A. Table 4 Part A (n=5 Core Hybrid): Seed t-CI vs Crossed (Seed+Map) 95% CIs
| Contrast | Test | Mean ± SD | Seed t 95% CI | Graybill–Wang Crossed 95% CI (Ratio vs Seed) | Welch–Satterthwaite 95% CI (Ratio) | p (Holm) | Map Win % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dist_at_byte` | paired_t | -1.5847 ± 0.1476 | [-1.7679, -1.4014] | [-1.7943, -1.3750] (1.14×) | [-1.7706, -1.3987] (1.01×) | 1.79e-05 (7.02e-05) | 100.0% |
| `dist_at_unit` | paired_t | -0.5821 ± 0.0254 | [-0.6137, -0.5506] | [-0.6268, -0.5374] (1.42×) | [-0.6221, -0.5422] (1.27×) | 8.67e-07 (7.80e-06) | 100.0% |
| `scale_at_buggy` | paired_t | -1.4997 ± 0.1391 | [-1.6724, -1.3270] | [-1.7074, -1.2920] (1.20×) | [-1.6828, -1.3166] (1.06×) | 1.76e-05 (7.02e-05) | 100.0% |
| `scale_at_correct` | paired_t | -0.4972 ± 0.0496 | [-0.5588, -0.4356] | [-0.5620, -0.4324] (1.05×) | [-0.5573, -0.4371] (0.98×) | 2.34e-05 (7.02e-05) | 100.0% |
| `main_distance` | paired_t | -1.0834 ± 0.0722 | [-1.1731, -0.9937] | [-1.1863, -0.9805] (1.15×) | [-1.1746, -0.9922] (1.02×) | 4.71e-06 (2.83e-05) | — |
| `main_scaling` | paired_t | -0.9985 ± 0.0700 | [-1.0854, -0.9115] | [-1.1047, -0.8922] (1.22×) | [-1.0921, -0.9048] (1.08×) | 5.76e-06 (2.88e-05) | — |
| `interaction` | paired_t | +1.0025 ± 0.1550 | [+0.8101, +1.1949] | [+0.7799, +1.2251] (1.16×) | [+0.8055, +1.1995] (1.02×) | 1.33e-04 (1.33e-04) | — |
| `combined` | paired_t | -2.0819 ± 0.1298 | [-2.2430, -1.9207] | [-2.2757, -1.8880] (1.20×) | [-2.2528, -1.9110] (1.06×) | 3.60e-06 (2.52e-05) | 100.0% |
| `buggy_minus_zero` | paired_t | -4.5403 ± 0.0155 | [-4.5595, -4.5210] | [-4.7099, -4.3706] (8.82×) | [-4.7094, -4.3711] (8.79×) | 3.25e-11 (3.25e-10) | 100.0% |
| `pe2d_minus_zero` | welch_unpaired_t | -4.7166 ± 0.0263 | [-4.7476, -4.6856] | [-4.8899, -4.5432] (5.59×) | [-4.8890, -4.5442] (5.56×) | 4.44e-16 (4.88e-15) | 100.0% |
| `pe2d_minus_buggy` | welch_unpaired_t | -0.1763 ± 0.0265 | [-0.2100, -0.1427] | [-0.2115, -0.1412] (1.04×) | [-0.2107, -0.1419] (1.02×) | 2.31e-06 (1.85e-05) | 100.0% |

### 2B. Table 4 Parts B & C Contrasts: Paired (Same-Arch/HW) vs Unpaired Welch + Holm–Bonferroni
| Contrast | Primary Test | Mean Diff | Primary 95% CI | p_raw | p_Holm (19) | Legacy Paired p | Agg. Map Win % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2dpe_cor_minus_2dpe_zero` | welch_unpaired_t | -0.3914 | [-0.4686, -0.3142] | 0.0015 | 0.0168* | 0.0022 | 100.0% |
| `2dpe_bug_minus_2dpe_zero` | welch_unpaired_t | -0.0093 | [-0.0881, +0.0694] | 0.6768 | 1.0000 | 0.7016 | 56.6% |
| `2dpe_cor_minus_2dpe_bug` | paired_t | -0.3820 | [-0.4167, -0.3473] | 0.0004 | — | 0.0004 | 100.0% |
| `2dpe_cor_minus_nope_cor` | welch_unpaired_t | +0.0218 | [-0.0107, +0.0544] | 0.1209 | 0.6047 | 0.2030 | 18.2% |
| `qk_pe_minus_nope_zero` | welch_unpaired_t | -4.6735 | [-4.6977, -4.6494] | 0.0000 | 0.0000* | 0.0000 | 100.0% |
| `coordconv_minus_nope_zero` | welch_unpaired_t | -4.7344 | [-4.7672, -4.7015] | 0.0000 | 0.0000* | 0.0000 | 100.0% |
| `coordconv_minus_nope_buggy` | welch_unpaired_t | -0.2011 | [-0.2571, -0.1451] | 0.0012 | 0.0140* | 0.0034 | 100.0% |
| `byte_bal_minus_byte_cor` | welch_unpaired_t | -0.3484 | [-0.4700, -0.2268] | 0.0026 | 0.0233* | 0.0024 | 100.0% |
| `unit_cor_minus_byte_bal` | welch_unpaired_t | -0.1745 | [-0.3099, -0.0391] | 0.0294 | 0.1766 | 0.0254 | 99.0% |
| `logdist_minus_linear_cor` | welch_unpaired_t | +0.0113 | [-0.0214, +0.0440] | 0.3863 | 1.0000 | 0.0254 | 31.3% |
| `radio3ch_cor_minus_radio2ch_s1` | welch_unpaired_t | -0.0544 | [-0.0935, -0.0152] | 0.0191 | 0.1351 | 0.0745 | 88.9% |
| `radio3ch_bug_minus_radio2ch_s1` | welch_unpaired_t | +0.0104 | [-0.0194, +0.0402] | 0.3314 | 1.0000 | 0.2725 | 32.3% |
| `radio3ch_cor_minus_radio3ch_bug` | paired_t | -0.0648 | [-0.1045, -0.0250] | 0.0197 | — | 0.0197 | 91.9% |
| `los_lam0p3_minus_uncond_lam0p3` | welch_unpaired_t | -0.1098 | [-0.1263, -0.0933] | 0.0006 | 0.0089* | 0.0021 | 100.0% |
| `los_lam0p3_minus_lam0` | welch_unpaired_t | +0.0010 | [-0.0077, +0.0097] | 0.7452 | 1.0000 | 0.5656 | 50.5% |
| `cnn_dist_at_byte` | paired_t | -2.4483 | [-2.4710, -2.4256] | 0.0000 | 0.0001* | 0.0000 | 100.0% |
| `cnn_dist_at_unit` | welch_unpaired_t | -2.5005 | [-2.5293, -2.4717] | 0.0000 | 0.0000* | 0.0000 | 100.0% |
| `cnn_scale_at_buggy` | paired_t | -0.1830 | [-0.2142, -0.1518] | 0.0016 | 0.0168* | 0.0016 | 99.0% |
| `cnn_scale_at_correct` | welch_unpaired_t | -0.2352 | [-0.2873, -0.1832] | 0.0007 | 0.0092* | 0.0065 | 98.0% |
| `cnn_correct_minus_zero` | paired_t | -2.8503 | [-2.9196, -2.7810] | 0.0000 | 0.0005* | 0.0000 | 100.0% |
| `cnn_buggy_minus_zero` | welch_unpaired_t | -0.3498 | [-0.3812, -0.3183] | 0.0000 | — | 0.0001 | 97.0% |
| `radio2ch_s1_unit_minus_byte` | welch_unpaired_t | -16.9081 | [-16.9430, -16.8733] | 0.0000 | — | 0.0000 | 100.0% |
| `hybrid_uc_n3_minus_radiownet_s2` | welch_unpaired_t | -0.0169 | [-0.0645, +0.0307] | 0.3635 | — | 0.4285 | 63.6% |
| `hybrid_uc_n5_minus_radiownet_s2` | welch_unpaired_t | -0.0141 | [-0.0639, +0.0358] | 0.4111 | — | — | 61.6% |
| `cnn_interaction` | welch_unpaired_t | -0.0522 | [-0.0885, -0.0160] | 0.0169 | 0.1351 | 0.0899 | — |

### 2C. Welch TOST Equivalence (`Hybrid Unit+Correct` vs `RadioWNet S2`, bound ±0.05 dB)
- Cross-seed Pearson correlation (3v3): `r = -0.1317`
- **Welch TOST (3v3)**: diff = `-0.0169 dB`, df = `3.50`, 90% CI = `[-0.0529, +0.0191]`, `p_TOST = 0.0602`
- **Welch TOST (5v3, all Hybrid seeds)**: diff = `-0.0141 dB`, df = `2.62`, 90% CI = `[-0.0501, +0.0220]`, `p_TOST = 0.0502`
- Legacy paired TOST (3v3, ref): 90% CI = `[-0.0670, +0.0332]`, `p_TOST = 0.0967`

### 2D. Table 5 (Phase 6 Noise Sweep): Welch at σ=0.00, Paired at σ>0 + Holm–Bonferroni
| Sigma | Primary Test | Matched Diff | Matched 95% CI | p_raw (p_Holm) | Clean Eval Diff | Clean 95% CI | Clean p (p_Holm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | welch_unpaired_t | +0.0218 | [-0.0107, +0.0544] | 0.1209 (—) | +0.0218 | [-0.0107, +0.0544] | 0.1209 (—) |
| `0.05` | paired_t | -0.0391 | [-0.0534, -0.0249] | 0.0071 (0.0071) | -0.0285 | [-0.0358, -0.0212] | 0.0035 (0.0142) |
| `0.15` | paired_t | -0.1866 | [-0.2025, -0.1707] | 0.0004 (0.0016) | -0.1952 | [-0.2642, -0.1261] | 0.0067 (0.0201) |
| `0.30` | paired_t | -0.3998 | [-0.4598, -0.3397] | 0.0012 (0.0025) | -0.4485 | [-0.8079, -0.0892] | 0.0330 (0.0330) |
| `0.50` | paired_t | -0.6867 | [-0.7728, -0.6005] | 0.0008 (0.0025) | -0.7778 | [-1.1629, -0.3926] | 0.0130 (0.0260) |

### 2E. Unrounded Verification of MAJ-05, MAJ-06 & Byte FP32 Drift
- `Byte+Buggy` n=5 IRT2 = `4.962 ± 0.079`, carsDPM = `3.871 ± 0.108`
- `Byte+Correct` n=5 IRT2 = `3.876 ± 0.025`, carsDPM = `2.523 ± 0.030`
- `Unit+Cor. - Byte-Bal.+Cor.` mean = `-0.174502` (`-0.175`), paired t-CI = `[-0.296545, -0.052459]` (`[-0.297, -0.052]`), Welch t-CI = `[-0.3099, -0.0391]`
- `Byte+Correct (n=5)` DPM RMSE = `2.133466` (`2.133`), `Main effect: Scaling` = `-0.998457` (`-0.998`), `Full 2D-PE Zero - No-PE Buggy` SD = `0.026549` (`0.027`), `RadioWNet 3ch S1 B=15` (refreshed D11) = `4.2401` (`4.24`)
- Byte-model FP32 drift: `Byte-Bal.+Cor.` RMSE `+0.0045 dB`, MAE `+0.0143 dB`; `CNN Byte+Cor.` MAE `+0.0112 dB`; `CNN Byte+Buggy` MAE `-0.0084 dB`.

## Block 3: Full Mechanistic Scaling Probe (Unified 200-Sample Validation Subset, n=3 Seeds)

| Backbone / Regime | Step-0 MSE (Val200 Pooled dB / D1-b15 dB) | L0 Pre-Act `b/d` (Init -> Conv) | L0 `W_d/W_b` | L0 Energy 3ch (`b`/`d`) | L0 Zero-Act % (Dead/64) | Pre-LN `x3/MHSA` (Init -> Conv) | `dec0` `x_raw/up0` (Init -> Conv; Conv Pre-Act) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hybrid `byte_buggy` | 43.652 (528.6 / 548.2) | 218.24× -> 36.76× | 1.96× | 99.9% / 0.1% | 45.4% ([0, 0, 0]) | 17.28× -> 1.97× | 25.56× -> 29.82× (3.02×) |
| Hybrid `byte_correct` | 43.673 (528.7 / 548.4) | 372.40× -> 24.14× | 3.83× | 99.8% / 0.2% | 44.2% ([0, 0, 0]) | 17.37× -> 2.24× | 25.56× -> 30.37× (2.98×) |
| Hybrid `byte_balanced_correct` | 53.068 (582.8 / 604.1) | 1.46× -> 2.05× | 1.13× | 80.7% / 19.3% | 49.2% ([0, 0, 0]) | 15.82× -> 2.27× | 25.20× -> 31.58× (2.74×) |
| Hybrid `unit_buggy` | 0.037 (15.3 / 15.3) | 0.86× -> 0.97× | 0.81× | 48.2% / 51.8% | 54.6% ([0, 0, 0]) | 0.08× -> 0.49× | 18.54× -> 2.60× (0.18×) |
| Hybrid `unit_correct` | 0.039 (15.7 / 15.8) | 1.46× -> 1.07× | 0.81× | 53.4% / 46.6% | 53.8% ([0, 0, 0]) | 0.07× -> 0.83× | 15.73× -> 2.32× (0.37×) |
| Local CNN `byte_buggy` | 43.652 (528.6 / 548.2) | 218.24× -> 43.16× | 2.03× | 99.9% / 0.1% | 59.9% ([0, 0, 0]) | — (No LN) | 25.56× -> 48.99× (3.79×) |
| Local CNN `byte_correct` | 43.673 (528.7 / 548.4) | 372.40× -> 54.01× | 2.03× | 99.9% / 0.0% | 48.0% ([0, 0, 0]) | — (No LN) | 25.56× -> 23.96× (2.83×) |
| Local CNN `unit_buggy` | 0.037 (15.3 / 15.3) | 0.86× -> 1.10× | 0.81× | 54.9% / 45.1% | 69.7% ([0, 0, 0]) | — (No LN) | 18.54× -> 4.43× (0.91×) |
| Local CNN `unit_correct` | 0.039 (15.7 / 15.8) | 1.46× -> 1.21× | 0.93× | 59.3% / 40.7% | 51.4% ([0, 0, 0]) | — (No LN) | 15.73× -> 2.67× (0.41×) |

## Block 4: Unified Table 9 (Strict-FP32 Evaluation + Unified 100-Map Val Gradient Probe, bs=15)

| Setting | FP32 All RMSE (AMP) | FP32 MAE | Open | LOS | NLOS | Edge | IRT2 | carsDPM | Val `R_out` / `R_los` | `||g_reg||/||g_mse||` | `cos` (Per-Seed Signs) | Conf. % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lam0` | 1.5760 (1.5761) | 0.7109 | 1.452 | 1.374 | 1.834 | 2.174 | 3.658 | 2.171 | 0.00111 / 0.00021 | 0.0% | +0.228±0.095 (+++) | 0.0% |
| `lam0p003` | 1.5712 (1.5712) | 0.7102 | 1.450 | 1.369 | 1.831 | 2.167 | 3.654 | 2.164 | 0.00108 / 0.00020 | 1.6% | +0.210±0.165 (+++) | 7.8% |
| `lam0p03` | 1.5675 (1.5676) | 0.7185 | 1.440 | 1.367 | 1.824 | 2.169 | 3.637 | 2.147 | 0.00085 / 0.00016 | 9.9% | +0.071±0.115 (++-) | 35.3% |
| `lam0p3_uncond` | 1.6869 (1.6869) | 0.8007 | 1.449 | 1.386 | 2.007 | 2.610 | 3.684 | 2.229 | 0.00021 / 0.00005 | 30.5% | -0.089±0.243 (--+) | 52.9% |
| `lam0p3_los_gated` | 1.5770 (1.5770) | 0.7165 | 1.445 | 1.397 | 1.831 | 2.203 | 3.666 | 2.174 | 0.00105 / 0.00003 | 9.1% | -0.041±0.070 (-+-) | 54.9% |

- `λ=0.03 vs λ=0` **Strict-FP32** paired t-CI: `[-0.01722, +0.00015]` (`p=0.0517`, spans zero: `True`).
- `λ=0.03 vs λ=0` **Saved Training-AMP** paired t-CI: `[-0.01678, -0.00023]` (`p=0.0475`, spans zero: `False`).
- `λ=0.3 LOS-Gated vs λ=0` Strict-FP32 Welch t-CI: `[-0.0074, +0.0094]` (`p=0.7338`).

## Block 5: Zero-Retraining Deployment-Time Fault Tolerance & Coherent Tx-Localization Jitter (Clean Checkpoints, n=3)

### 5A. Deployment-Time Auxiliary-Channel Faults (Clean `(B, T)`, Corrupted `d`)
| Model (Clean-Trained) | Clean | Zero `d` | Buggy Ramp | `σ=0.05` | `σ=0.15` | `σ=0.30` | `σ=0.50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_nope_unit_correct` | 1.634 | 36.786 | 15.690 | 2.266 | 4.008 | 6.736 | 11.867 |
| `hybrid_2dpe_unit_correct` | 1.655 | 36.877 | 15.663 | 2.231 | 3.676 | 5.273 | 9.702 |
| `radiownet_2ch_s2` | 1.650 | 1.650 | 1.650 | 1.650 | 1.650 | 1.650 | 1.650 |
| `radiownet_3ch_s1_correct` | 1.683 | 13.735 | 15.740 | 1.798 | 3.003 | 8.051 | 13.693 |

### 5B. Physically Coherent Tx-Localization Offset (Both `T` and `d` Shifted Together on Valid Outdoor Pixels)
| Model (Clean-Trained) | Clean (0 m) | 2 m Shift (Δ) | 5 m Shift (Δ) | 10 m Shift (Δ) |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid_nope_unit_correct` | 1.634 | 1.877 (+0.243) | 2.589 (+0.955) | 3.919 (+2.285) |
| `hybrid_2dpe_unit_correct` | 1.655 | 1.892 (+0.237) | 2.603 (+0.947) | 3.925 (+2.269) |
| `radiownet_2ch_s2` | 1.650 | 1.885 (+0.235) | 2.592 (+0.942) | 3.919 (+2.268) |
| `radiownet_3ch_s1_correct` | 1.683 | 1.899 (+0.216) | 2.579 (+0.896) | 3.891 (+2.209) |

## Block 6: Wireless Coverage / Outage-Zone Network KPIs (Outdoor Pixels, 99 Test Maps, n=3)
GT Outdoor Coverage Fraction: DPM (`-100 dB`: 25.4%, `-115 dB`: 52.8%); IRT2 (`-100 dB`: 21.7%, `-115 dB`: 50.2%); carsDPM (`-100 dB`: 22.2%, `-115 dB`: 50.8%).

### 6A. DPM Test Outdoor Network KPIs
| Model | Out. RMSE | P95 |Err| (dB) | Cov. F1 (-100 dB) | Acc (-100 dB) | Cov. F1 (-115 dB) | Outage F1 (-115 dB) | Acc (-115 dB) | Missed-Outage (-115 dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_byte_buggy` | 4.175 | 9.36 | 92.26% | 96.21% | 90.53% | 89.05% | 89.84% | 12.47% |
| `hybrid_unit_zero` | 7.632 | 16.24 | 70.98% | 87.60% | 79.13% | 76.31% | 77.81% | 24.22% |
| `hybrid_unit_buggy` | 2.457 | 5.38 | 95.94% | 97.98% | 95.04% | 94.52% | 94.79% | 4.87% |
| `hybrid_2dpe_unit_zero` | 2.261 | 4.91 | 96.45% | 98.22% | 95.62% | 95.14% | 95.39% | 4.33% |
| `hybrid_byte_bal_correct` | 1.951 | 4.16 | 97.03% | 98.51% | 96.50% | 96.12% | 96.32% | 3.32% |
| `hybrid_unit_correct` | 1.769 | 3.69 | 97.80% | 98.89% | 96.92% | 96.59% | 96.77% | 2.82% |
| `hybrid_2dpe_unit_correct` | 1.792 | 3.73 | 97.64% | 98.82% | 96.90% | 96.57% | 96.74% | 2.84% |
| `radiownet_3ch_s1_correct` | 1.837 | 3.84 | 97.53% | 98.76% | 96.73% | 96.38% | 96.57% | 3.09% |
| `radiownet_2ch_s2` | 1.802 | 3.72 | 97.75% | 98.86% | 96.85% | 96.51% | 96.69% | 3.04% |
| `p2_lam0` | 1.711 | 3.54 | 98.15% | 99.07% | 97.06% | 96.74% | 96.90% | 2.77% |
| `p2_lam0p3_uncond` | 1.846 | 3.85 | 97.75% | 98.87% | 96.72% | 96.37% | 96.55% | 3.02% |
| `p2_lam0p3_los_gated` | 1.715 | 3.56 | 98.08% | 99.03% | 97.08% | 96.75% | 96.92% | 2.86% |

### 6B. Zero-Shot IRT2 & carsDPM Outdoor Network KPIs
| Model | IRT2 Cov. F1 (-100 / -115) | IRT2 Out. F1 (-115) | IRT2 P95 (dB) | carsDPM Cov. F1 (-100 / -115) | carsDPM Out. F1 (-115) | carsDPM P95 (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_byte_buggy` | 88.56% / 88.06% | 86.89% | 12.05 | 89.00% / 90.08% | 88.99% | 9.24 |
| `hybrid_unit_zero` | 71.19% / 79.22% | 77.62% | 16.49 | 73.79% / 78.68% | 76.78% | 15.49 |
| `hybrid_unit_buggy` | 90.64% / 91.78% | 91.37% | 9.33 | 91.27% / 94.60% | 94.27% | 6.07 |
| `hybrid_2dpe_unit_zero` | 90.86% / 92.06% | 91.65% | 9.14 | 91.52% / 95.09% | 94.77% | 5.82 |
| `hybrid_byte_bal_correct` | 90.89% / 92.55% | 92.16% | 8.81 | 91.72% / 95.79% | 95.53% | 5.49 |
| `hybrid_unit_correct` | 90.79% / 92.73% | 92.36% | 8.64 | 92.10% / 96.12% | 95.88% | 5.29 |
| `hybrid_2dpe_unit_correct` | 90.89% / 92.74% | 92.37% | 8.67 | 92.06% / 96.10% | 95.86% | 5.29 |
| `radiownet_3ch_s1_correct` | 90.81% / 92.72% | 92.34% | 8.70 | 91.94% / 95.96% | 95.71% | 5.36 |
| `radiownet_2ch_s2` | 90.74% / 92.70% | 92.31% | 8.77 | 92.01% / 96.04% | 95.78% | 5.37 |
| `p2_lam0` | 90.62% / 92.76% | 92.38% | 8.63 | 92.24% / 96.19% | 95.94% | 5.29 |
| `p2_lam0p3_uncond` | 90.89% / 92.64% | 92.27% | 8.71 | 92.06% / 96.01% | 95.76% | 5.35 |
| `p2_lam0p3_los_gated` | 90.65% / 92.72% | 92.32% | 8.67 | 92.22% / 96.18% | 95.92% | 5.30 |

