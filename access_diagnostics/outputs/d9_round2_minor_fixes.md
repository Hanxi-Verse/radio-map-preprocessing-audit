# D9: Statistical Contrast Verification, C5 GT Monotonicity Audit & Held-Out Mutation Suite

## 1. Secondary Contrasts: Map-Clustered 95% CIs, Seed t-CIs, and Win Rates
| Contrast | n | Mean ± SD | Map Boot 95% CI | Seed t 95% CI | Sample Win % | Map Win % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2dpe_cor_minus_2dpe_zero` | 3 | -0.391 ± 0.032 | [-0.419, -0.363] | [-0.471, -0.312] | 91.88% | 100.0% |
| `2dpe_bug_minus_2dpe_zero` | 3 | -0.009 ± 0.037 | [-0.016, -0.002] | [-0.100, +0.081] | 51.64% | 55.6% |
| `2dpe_cor_minus_nope_cor` | 3 | +0.022 ± 0.020 | [+0.016, +0.027] | [-0.029, +0.072] | 44.89% | 33.0% |
| `qk_pe_minus_nope_zero` | 3 | -4.674 ± 0.006 | [-4.844, -4.517] | [-4.688, -4.659] | 100.00% | 100.0% |
| `coordconv_minus_nope_zero` | 3 | -4.734 ± 0.007 | [-4.910, -4.576] | [-4.753, -4.716] | 100.00% | 100.0% |
| `coordconv_minus_nope_buggy` | 3 | -0.201 ± 0.020 | [-0.218, -0.185] | [-0.252, -0.150] | 76.18% | 99.0% |
| `byte_bal_minus_byte_cor` | 3 | -0.348 ± 0.030 | [-0.365, -0.332] | [-0.422, -0.275] | 90.03% | 100.0% |
| `unit_cor_minus_byte_bal` | 3 | -0.175 ± 0.049 | [-0.187, -0.162] | [-0.297, -0.052] | 82.51% | 98.7% |
| `logdist_minus_linear_cor` | 3 | +0.011 ± 0.003 | [+0.006, +0.017] | [+0.003, +0.019] | 46.49% | 36.7% |
| `radio3ch_cor_minus_radio2ch_s1` | 3 | -0.054 ± 0.027 | [-0.063, -0.045] | [-0.122, +0.013] | 62.55% | 81.5% |
| `radio3ch_bug_minus_radio2ch_s1` | 3 | +0.010 ± 0.012 | [+0.005, +0.016] | [-0.019, +0.040] | 47.17% | 42.1% |
| `los_lam0p3_minus_uncond_lam0p3` | 3 | -0.110 ± 0.009 | [-0.119, -0.101] | [-0.132, -0.088] | 79.79% | 98.7% |
| `los_lam0p3_minus_lam0` | 3 | +0.001 ± 0.003 | [-0.003, +0.006] | [-0.005, +0.007] | 49.26% | 48.1% |
| `cnn_dist_at_byte` | 3 | -2.448 ± 0.009 | [-2.564, -2.329] | [-2.471, -2.426] | 97.14% | 100.0% |
| `cnn_dist_at_unit` | 3 | -2.501 ± 0.025 | [-2.608, -2.389] | [-2.563, -2.438] | 97.43% | 100.0% |
| `cnn_scale_at_buggy` | 3 | -0.183 ± 0.013 | [-0.207, -0.161] | [-0.214, -0.152] | 70.76% | 95.6% |
| `cnn_scale_at_correct` | 3 | -0.235 ± 0.033 | [-0.261, -0.210] | [-0.317, -0.153] | 72.29% | 90.9% |
| `cnn_correct_minus_zero` | 3 | -2.850 ± 0.028 | [-2.968, -2.734] | [-2.920, -2.781] | 98.61% | 100.0% |

## 2. Core Factorial (n=5) Seed t-Interval Cross-Check (df=4)
- `main_distance`: mean `-1.083 ± 0.072` | t-CI `[-1.173, -0.994]` | Hier CI `[-1.159, -1.008]`
- `main_scaling`: mean `-0.999 ± 0.070` | t-CI `[-1.085, -0.912]` | Hier CI `[-1.084, -0.920]`
- `interaction`: mean `+1.002 ± 0.155` | t-CI `[+0.810, +1.195]` | Hier CI `[+0.837, +1.160]`
- `combined`: mean `-2.082 ± 0.130` | t-CI `[-2.243, -1.921]` | Hier CI `[-2.231, -1.938]`
- `buggy_minus_zero`: mean `-4.540 ± 0.015` | t-CI `[-4.560, -4.521]` | Hier CI `[-4.716, -4.380]`
- `pe2d_minus_zero`: mean `-4.717 ± 0.026` | t-CI `[-4.749, -4.684]` | Hier CI `[-4.898, -4.553]`

## 3. Exact C5 GT Monotonicity Audit on 200 Strided DPM Validation Samples (Unified `radiomap_audit`)
- **Canonical pure 3-px outdoor stencil**: `n_samples=200`, `outdoor_edges=9847272`, `flat_zero=12.4%`, `any_viol=15.5%`, `gt1q_nonflat=5.14%`, `gt1q_all_out=4.5%`, `mean_r_rad=0.00136`
- **Anchor-only comparison**: `outdoor_edges=10164660`, `flat_zero=13.1%`, `any_viol=15.84%`, `gt1q_nonflat=5.82%`, `gt1q_all_out=5.05%`, `mean_r_rad=0.00136` (wall-crossing artifact share of >1q count: `13.66%`)

## 4. Strictly Held-Out 16-Case Mutation Suite (Unified `radiomap_audit`, Frozen Thresholds)
- **Scope**: validation slice indices `12..23` -> actual RadioMapSeer map IDs `[294, 401, 123, 184, 203, 439, 247, 416, 620, 130, 403, 551]`, Tx pair `(10, 60)`
- **Held-out TPR**: **7/8 (87.5%)**, 95% Clopper-Pearson CI `[47.3%, 99.7%]`
- **Held-out FPR**: **0/8 (0.0%)**, 95% Clopper-Pearson CI `[0.0%, 36.9%]`
- **Combined two-split FPR**: **0/12 (0.0%)**, 95% Clopper-Pearson CI `[0.0%, 26.5%]`
- **Combined post-tuning TPR**: **23/24 (95.8%)**, 95% Clopper-Pearson CI `[78.9%, 99.9%]`
  - `ho_clean_01_diag_360p62` -> **TN** (`PASS`): Valid unit EDT normalized by exact corner-to-corner 255*sqrt(2)=360.62
  - `ho_clean_02_log10_dist` -> **TN** (`PASS`): Valid base-10 log-distance channel log10(1+d)/log10(1+362)
  - `ho_clean_03_fspl_5p9_dmin2m` -> **TN** (`PASS`): Valid 5.9 GHz FSPL prior with d_min=2m reference clamp
  - `ho_clean_04_fspl_2p4_dmin1m` -> **TN** (`PASS`): Valid 2.4 GHz FSPL prior with d_min=1m clamp + PE-grounded hybrid
  - `ho_clean_05_sqrt_dist` -> **TN** (`PASS`): Valid concave sqrt-distance monotonic encoding
  - `ho_clean_06_radiownet_3ch_edt` -> **TN** (`PASS`): Valid 3-ch RadioWNet with linear unit EDT
  - `ho_clean_07_local_cnn_unit_edt` -> **TN** (`PASS`): Valid 3-ch local CNN (no attention) with linear unit EDT
  - `ho_clean_08_pe_hybrid_zero_ok` -> **TN** (`PASS`): Valid PE-grounded hybrid with intentionally zeroed distance channel (WARN only, not FLAG)
  - `ho_bug_01_rot90_distance` -> **TP** (`C1_NON_MONOTONIC_OR_INVERTED_GEOMETRY, C1_TX_ZERO_SEED_MISALIGNED`): Unseen bug: 90-degree rotated distance channel relative to building/Tx
  - `ho_bug_02_fliplr_distance` -> **TP** (`C1_NON_MONOTONIC_OR_INVERTED_GEOMETRY, C1_TX_ZERO_SEED_MISALIGNED`): Unseen bug: horizontal flip on distance channel
  - `ho_bug_03_constant_half_dist` -> **TP** (`C1_TX_INDEPENDENT_DISTANCE`): Unseen bug: constant non-zero 0.5 distance channel (Tx-independent)
  - `ho_bug_04_tx_byte_only_imbal` -> **TP** (`C2_CROSS_CHANNEL_SCALE_DISPARITY, C2_UNNORMALIZED_BYTE_INPUT`): Unseen bug: only Tx channel left in [0,255] while B and D are unit-scaled
  - `ho_bug_05_empty_tx_mask` -> **TP** (`C1_INVALID_TX_MASK`): Unseen bug: missing/all-zero Tx indicator mask
  - `ho_bug_06_negative_dist_shift` -> **TP** (`C1_DISTANCE_NORM_OUT_OF_RANGE, C2_NEGATIVE_MASK_OR_OVERFLOW`): Unseen bug: negative offset (-0.1) in distance channel
  - `ho_bug_07_target_inf_corrupt` -> **TP** (`C3_TARGET_OUT_OF_UNIT_RANGE`): Unseen bug: Inf corruption in high-gain target pixels
  - `ho_bug_08_wrong_norm_256_strict` -> **FN** (`PASS`): Boundary check: d/256 under general monotonic mode (max=1.042 <= 1.05 tolerance)
