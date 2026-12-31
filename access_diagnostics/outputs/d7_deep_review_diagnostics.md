# D7: Spatial, Quantization-Tolerant GT Monotonicity, Receptive-Field & Reference-Metric Diagnostics

## 1. Full Theoretical Receptive Field (Encoder Bottleneck vs Full U-Net Output)
- Shallow encoder bottleneck (`layer3`): **46 px**
- `CNNOnly` full U-Net output RF: **94 px**
- `HybridRadioUNet` full output RF (via global bottleneck attention): **256 px** (full 256×256 grid)
- `RadioWNet firstU` full output RF: **256 px** (full 256×256 grid)

## 2. Factorial Interaction Map-Clustered Bootstrap 95% CIs (n=3, 2,000 resamples)
- `HybridRadioUNet` interaction: **+0.9757 dB**, 95% CI **[+0.8680, +1.0861]**
- `CNNOnly` interaction: **-0.0521 dB**, 95% CI **[-0.0800, -0.0239]**

## 3. Quantization-Tolerant (>1q = 0.392 dB, >2q = 0.784 dB) & Flat-Zero Shadow Floor Audit (pure3_same_stratum (strict 3-px wall-free outdoor & same-stratum LOS/NLOS))
| Dataset | Outdoor Flat-Zero % | Outdoor Viol (>0 / >1q / >2q) | Non-Flat Outdoor Viol (>0 / >1q) | NLOS Non-Flat Viol (>0 / >1q) | LOS Near-Edge Non-Flat (>1q; Flat-0 %) | NLOS Near-Edge Non-Flat (>1q; Flat-0 %) | NLOS Near-Edge All-Edges (>0 / >0.4dB / >0.8dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_DPM` | 11.9% | 15.77% / 4.56% / 2.52% | 17.91% / 5.17% | 30.32% / 8.37% | 1.95% (0.00%) | 18.11% (26.26%) | 29.28% / 13.23% / 8.30% |
| `test_DPM` | 14.4% | 16.88% / 4.86% / 2.69% | 19.72% / 5.68% | 30.11% / 8.32% | 1.81% (0.00%) | 17.53% (28.86%) | 27.54% / 12.36% / 7.79% |
| `test_IRT2` | 28.3% | 10.96% / 4.95% / 3.12% | 15.28% / 6.90% | 25.02% / 11.06% | 2.95% (0.00%) | 18.96% (50.61%) | 15.91% / 9.31% / 6.84% |
| `test_carsDPM` | 15.8% | 18.47% / 5.95% / 3.23% | 21.93% / 7.07% | 31.53% / 9.51% | 3.64% (0.00%) | 18.01% (30.89%) | 27.30% / 12.32% / 7.59% |

## 4. Tx-Border Geometry Shift & Distance-Controlled Border Penalty (Q1 Edge minus Q4 Center, dB)
- Mean outdoor pixel-to-Tx distance: Q1 Edge = **120.14 px** vs Q4 Center = **101.68 px**
- Fraction outdoor pixels >100 px from Tx: Q1 = **61.1%** vs Q4 = **52.6%**

| Model | 0-50px (Q1-Q4) | 50-100px (Q1-Q4) | 100-150px (Q1-Q4) | 150-200px (Q1-Q4) |
| :--- | ---: | ---: | ---: | ---: |
| `hybrid_byte_buggy` | +0.112 | +0.565 | +0.880 | +0.827 |
| `hybrid_unit_buggy` | +0.079 | +0.231 | +0.318 | +0.283 |
| `hybrid_2dpe_unit_zero` | +0.018 | +0.126 | +0.316 | +0.353 |
| `hybrid_unit_correct` | -0.018 | -0.015 | +0.024 | +0.092 |
| `radiounet_secondU` | -0.004 | -0.027 | +0.050 | +0.161 |

## 5. Original RadioUNet (Levie et al., IEEE TWC 2021) Normalized Metric Benchmark
| Model | Test RMSE (dB) | Normalized RMSE ([0,1]) | NMSE (Levie et al.) |
| :--- | ---: | ---: | ---: |
| `radiounet_firstU` | 1.7370 | 0.02171±0.00018 | 0.00868±0.00014 |
| `radiounet_secondU` | 1.6503 | 0.02063±0.00029 | 0.00784±0.00022 |
| `hybrid_unit_correct` | 1.6334 | 0.02042±0.00020 | 0.00768±0.00015 |
