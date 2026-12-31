# D3-A (Unified 55-Run Master): Per-Seed Factorial Effects (Hybrid & CNN), Positional Grounding, RadioWNet Byte Collapse & Map-Clustered Bootstrap

## 0. Cross-Hardware Calibration (RTX 4070 Laptop PyTorch 2.6 vs Blackwell RTX PRO 6000 PyTorch 2.14, seed=42)
- Local RTX 4070 (`unit_correct`): Test RMSE = **1.6240 dB**, MAE = **0.7606 dB**
- Cloud PRO 6000 (`unit_correct`): Test RMSE = **1.6275 dB**, MAE = **0.7535 dB**
- Absolute difference = **0.0036 dB** (per-sample Pearson r = **0.90823**)

## 1. Per-Seed Main, Conditional & Interaction Effects (Test RMSE Δ in dB)
| Effect | Seed 42 | Seed 123 | Seed 3407 | Mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| Hybrid: Distance fix at Byte | -1.4592 | -1.4993 | -1.7214 | -1.5600 ± 0.1412 |
| Hybrid: Distance fix at Unit | -0.6222 | -0.5671 | -0.5612 | -0.5835 ± 0.0336 |
| Hybrid: Scaling fix at Buggy | -1.3668 | -1.4329 | -1.6986 | -1.4994 ± 0.1756 |
| Hybrid: Scaling fix at Correct | -0.5298 | -0.5006 | -0.5384 | -0.5229 ± 0.0198 |
| Hybrid: Main effect Distance | -1.0407 | -1.0332 | -1.1413 | -1.0717 ± 0.0604 |
| Hybrid: Main effect Scaling | -0.9483 | -0.9668 | -1.1185 | -1.0112 ± 0.0934 |
| Hybrid: Interaction (`dist_unit - dist_byte`) | +0.8370 | +0.9322 | +1.1602 | +0.9765 ± 0.1661 |
| Hybrid: Combined (`unit_correct - byte_buggy`) | -1.9890 | -2.0000 | -2.2598 | -2.0829 ± 0.1533 |
| Hybrid: `unit_correct - unit_zero` | -5.1398 | -5.1184 | -5.0919 | -5.1167 ± 0.0240 |
| Hybrid: `unit_buggy - unit_zero` (Accidental Coord) | -4.5177 | -4.5513 | -4.5307 | -4.5332 ± 0.0170 |
| Hybrid: `2D-PE unit_zero - no-PE unit_zero` (Causal PE) | -4.6909 | -4.6855 | -4.7341 | -4.7035 ± 0.0266 |
| Hybrid: `2D-PE unit_zero - no-PE unit_buggy` | -0.1733 | -0.1342 | -0.2033 | -0.1703 ± 0.0347 |
| Hybrid: `unit_correct - 2D-PE unit_zero` (True Tx-Dist) | -0.4489 | -0.4329 | -0.3578 | -0.4132 ± 0.0486 |
| CNN: Distance fix at Byte | -2.4545 | -2.4526 | -2.4378 | -2.4483 ± 0.0092 |
| CNN: Distance fix at Unit | -2.4732 | -2.5230 | -2.5054 | -2.5005 ± 0.0253 |
| CNN: Scaling fix at Buggy | -0.1806 | -0.1718 | -0.1966 | -0.1830 ± 0.0126 |
| CNN: Scaling fix at Correct | -0.1992 | -0.2423 | -0.2642 | -0.2352 ± 0.0331 |
| CNN: Main effect Distance | -2.4638 | -2.4878 | -2.4716 | -2.4744 ± 0.0122 |
| CNN: Main effect Scaling | -0.1899 | -0.2071 | -0.2304 | -0.2091 ± 0.0203 |
| CNN: Interaction (`dist_unit - dist_byte`) | -0.0186 | -0.0705 | -0.0676 | -0.0522 ± 0.0291 |
| CNN: Combined (`unit_correct - byte_buggy`) | -2.6537 | -2.6949 | -2.7020 | -2.6835 ± 0.0260 |
| CNN: `unit_correct - unit_zero` | -2.8231 | -2.8788 | -2.8490 | -2.8503 ± 0.0279 |
| CNN: `unit_buggy - unit_zero` | -0.3499 | -0.3558 | -0.3436 | -0.3498 ± 0.0061 |
| RadioUNet firstU: `unit - byte` (Rectifier-Collapse Recovery) | -16.8921 | -16.9181 | -16.9142 | -16.9081 ± 0.0140 |
| Hybrid `unit_correct - RadioUNet secondU` | -0.0509 | -0.0037 | +0.0039 | -0.0169 ± 0.0297 |

## 2. Paired Comparisons: Sample/Map Win Rates & 2,000-Resample Map-Clustered Bootstrap (99 maps)
| Comparison | Global ΔRMSE (Mean±SD) | Map-Cluster Boot 95% CI | Sample Win % | Map Win % | Sample Δ (p05 / p50 / p95) |
| --- | ---: | :---: | ---: | ---: | :---: |
| Hybrid Combined (Unit/Correct - Byte/Buggy) | -2.083 ± 0.153 | [-2.192, -1.983] | **99.91%** | **100.0%** | -3.91 / -1.75 / -0.70 |
| Hybrid Dist at Unit (Unit/Correct - Unit/Buggy) | -0.583 ± 0.034 | [-0.616, -0.552] | **97.09%** | **100.0%** | -1.26 / -0.50 / -0.06 |
| Hybrid Dist at Byte (Byte/Correct - Byte/Buggy) | -1.560 ± 0.141 | [-1.662, -1.465] | **98.65%** | **100.0%** | -3.36 / -1.23 / -0.27 |
| Hybrid Scale at Correct (Unit/Correct - Byte/Correct) | -0.523 ± 0.020 | [-0.544, -0.502] | **97.18%** | **100.0%** | -1.06 / -0.48 / -0.07 |
| Hybrid Scale at Buggy (Unit/Buggy - Byte/Buggy) | -1.499 ± 0.176 | [-1.615, -1.390] | **98.38%** | **100.0%** | -3.36 / -1.16 / -0.23 |
| Hybrid Correct - Zero | -5.117 ± 0.024 | [-5.285, -4.952] | **100.00%** | **100.0%** | -7.37 / -4.91 / -3.09 |
| Hybrid Buggy - Zero (Accidental Coord Field) | -4.533 ± 0.017 | [-4.695, -4.380] | **100.00%** | **100.0%** | -6.81 / -4.34 / -2.60 |
| Hybrid+2D-PE Zero - Hybrid Zero (Causal PE Gain) | -4.703 ± 0.027 | [-4.867, -4.547] | **100.00%** | **100.0%** | -6.95 / -4.51 / -2.76 |
| Hybrid+2D-PE Zero - Hybrid Buggy | -0.170 ± 0.035 | [-0.181, -0.160] | **73.57%** | **99.7%** | -0.68 / -0.15 / +0.30 |
| Hybrid Correct - Hybrid+2D-PE Zero (True Tx-Dist Gain) | -0.413 ± 0.049 | [-0.442, -0.385] | **92.19%** | **100.0%** | -0.99 / -0.34 / +0.04 |
| CNN Combined (Unit/Correct - Byte/Buggy) | -2.684 ± 0.026 | [-2.786, -2.576] | **98.25%** | **100.0%** | -4.65 / -2.73 / -0.67 |
| CNN Dist at Unit (Unit/Correct - Unit/Buggy) | -2.501 ± 0.025 | [-2.609, -2.384] | **97.43%** | **100.0%** | -4.57 / -2.50 / -0.43 |
| CNN Dist at Byte (Byte/Correct - Byte/Buggy) | -2.448 ± 0.009 | [-2.564, -2.328] | **97.14%** | **100.0%** | -4.50 / -2.47 / -0.37 |
| CNN Scale at Correct (Unit/Correct - Byte/Correct) | -0.235 ± 0.033 | [-0.259, -0.211] | **72.29%** | **90.9%** | -0.95 / -0.25 / +0.46 |
| CNN Scale at Buggy (Unit/Buggy - Byte/Buggy) | -0.183 ± 0.013 | [-0.208, -0.160] | **70.76%** | **95.6%** | -0.82 / -0.20 / +0.42 |
| CNN Correct - Zero | -2.850 ± 0.028 | [-2.962, -2.735] | **98.61%** | **100.0%** | -4.89 / -2.88 / -0.79 |
| CNN Buggy - Zero | -0.350 ± 0.006 | [-0.413, -0.296] | **74.17%** | **95.3%** | -1.35 / -0.32 / +0.53 |
| RadioUNet firstU Unit - Byte (Rectifier-Collapse Recovery) | -16.908 ± 0.014 | [-17.797, -16.014] | **100.00%** | **100.0%** | -25.76 / -15.54 / -9.26 |
| Hybrid Unit/Correct - RadioUNet secondU | -0.017 ± 0.030 | [-0.029, -0.004] | **52.12%** | **61.3%** | -0.36 / -0.01 / +0.31 |
| Regularizer lam=0.03 - lam=0 | -0.009 ± 0.003 | [-0.012, -0.005] | **52.62%** | **60.3%** | -0.25 / -0.01 / +0.24 |
| Regularizer lam=0.3 - lam=0 | +0.111 ± 0.009 | [+0.102, +0.120] | **20.43%** | **1.0%** | -0.14 / +0.12 / +0.36 |

## 3. Stratification by Map Building Density Quartiles (Test RMSE dB, n=3)
| Model | Q1_sparse (<17.4%) | Q2_low_mid (17.4-22.7%) | Q3_high_mid (22.7-30.9%) | Q4_dense (>=30.9%) |
| --- | ---: | ---: | ---: | ---: |
| `hybrid_byte_buggy` | 3.165 | 3.762 | 3.929 | 3.956 |
| `hybrid_byte_correct` | 1.991 | 2.302 | 2.198 | 2.128 |
| `hybrid_unit_buggy` | 2.175 | 2.445 | 2.218 | 2.019 |
| `hybrid_unit_correct` | 1.539 | 1.754 | 1.670 | 1.567 |
| `hybrid_unit_zero` | 6.645 | 7.226 | 6.768 | 6.351 |
| `hybrid_2dpe_unit_zero` | 2.019 | 2.245 | 2.055 | 1.858 |
| `cnn_byte_buggy` | 7.574 | 7.615 | 7.185 | 6.450 |
| `cnn_byte_correct` | 5.259 | 5.075 | 4.623 | 4.035 |
| `cnn_unit_buggy` | 7.346 | 7.445 | 7.000 | 6.305 |
| `cnn_unit_correct` | 5.010 | 4.861 | 4.419 | 3.751 |
| `cnn_unit_zero` | 7.841 | 7.800 | 7.268 | 6.572 |
| `radiounet_firstU` | 1.673 | 1.865 | 1.766 | 1.640 |
| `radiounet_secondU` | 1.581 | 1.772 | 1.685 | 1.559 |
| `radiounet_firstU_byte` | 23.978 | 18.750 | 16.211 | 14.193 |

## 4. Stratification by Tx Proximity to Image Border (Test RMSE dB, n=3)
| Model | Edge_Q1 (<62px) | NearEdge_Q2 (62-74px) | Mid_Q3 (74-89px) | Interior_Q4 (>=89px) |
| --- | ---: | ---: | ---: | ---: |
| `hybrid_byte_buggy` | 3.944 | 3.811 | 3.641 | 3.479 |
| `hybrid_byte_correct` | 2.204 | 2.194 | 2.125 | 2.105 |
| `hybrid_unit_buggy` | 2.335 | 2.259 | 2.161 | 2.119 |
| `hybrid_unit_correct` | 1.638 | 1.646 | 1.616 | 1.633 |
| `hybrid_unit_zero` | 6.914 | 6.985 | 6.693 | 6.407 |
| `hybrid_2dpe_unit_zero` | 2.162 | 2.092 | 1.985 | 1.952 |
| `cnn_byte_buggy` | 7.532 | 7.442 | 7.151 | 6.752 |
| `cnn_byte_correct` | 4.791 | 4.762 | 4.770 | 4.756 |
| `cnn_unit_buggy` | 7.463 | 7.308 | 6.932 | 6.438 |
| `cnn_unit_correct` | 4.567 | 4.521 | 4.534 | 4.517 |
| `cnn_unit_zero` | 7.634 | 7.583 | 7.346 | 6.982 |
| `radiounet_firstU` | 1.755 | 1.750 | 1.727 | 1.718 |
| `radiounet_secondU` | 1.665 | 1.664 | 1.641 | 1.632 |
| `radiounet_firstU_byte` | 18.125 | 18.335 | 18.985 | 19.073 |
