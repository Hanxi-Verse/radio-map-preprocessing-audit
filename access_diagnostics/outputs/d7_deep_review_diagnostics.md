# D7: Deep Review Diagnostics (M5, M7, M8, M9)

## 1. Full Theoretical Receptive Field (Encoder Bottleneck vs Full U-Net Output)
- Shallow encoder bottleneck (`layer3`): **46 px**
- `CNNOnly` full U-Net output RF: **94 px**
- `TransRadioUNet` full output RF (via global bottleneck attention): **256 px** (full 256×256 grid)
- `RadioWNet firstU` full output RF: **256 px** (full 256×256 grid)

## 2. M5 Factorial Interaction Map-Clustered Bootstrap 95% CIs (n=3, 2,000 resamples)
- `TransRadioUNet` interaction: **+0.9757 dB**, 95% CI **[+0.8680, +1.0861]**
- `CNNOnly` interaction: **-0.0521 dB**, 95% CI **[-0.0800, -0.0239]**

## 3. M7 Quantization Tolerance (>1q = 0.392 dB, >2q = 0.784 dB) & Flat-Zero Shadow Floor Audit
| Dataset | Outdoor Flat-Zero % | Outdoor Viol (>0 / >1q / >2q) | Non-Flat Outdoor Viol (>0 / >1q) | NLOS Non-Flat Viol (>0 / >1q) | NLOS Near-Edge (>0 / >0.4dB / >0.8dB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `val_DPM` | 12.6% | 16.11% / 5.11% / 3.07% | 18.44% / 5.84% | 30.76% / 9.45% | 29.09% / 15.12% / 10.72% |
| `test_DPM` | 15.2% | 17.17% / 5.44% / 3.28% | 20.26% / 6.42% | 30.54% / 9.40% | 27.36% / 14.16% / 10.08% |
| `test_IRT2` | 29.4% | 11.07% / 5.21% / 3.42% | 15.68% / 7.38% | 25.55% / 11.87% | 15.78% / 10.01% / 7.80% |
| `test_carsDPM` | 16.6% | 18.69% / 6.47% / 3.79% | 22.41% / 7.76% | 31.93% / 10.54% | 27.06% / 14.02% / 9.79% |

## 4. M8 Tx-Border Geometry Shift & Distance-Controlled Border Penalty (Q1 Edge minus Q4 Center, dB)
- Mean outdoor pixel-to-Tx distance: Q1 Edge = **120.14 px** vs Q4 Center = **101.68 px**
- Fraction outdoor pixels >100 px from Tx: Q1 = **61.1%** vs Q4 = **52.6%**

| Model | 0-50px (Q1-Q4) | 50-100px (Q1-Q4) | 100-150px (Q1-Q4) | 150-200px (Q1-Q4) |
| :--- | ---: | ---: | ---: | ---: |
| `hybrid_byte_buggy` | +0.112 | +0.565 | +0.880 | +0.827 |
| `hybrid_unit_buggy` | +0.079 | +0.231 | +0.318 | +0.283 |
| `hybrid_2dpe_unit_zero` | +0.018 | +0.126 | +0.316 | +0.353 |
| `hybrid_unit_correct` | -0.018 | -0.015 | +0.024 | +0.092 |
| `radiounet_secondU` | -0.004 | -0.027 | +0.050 | +0.161 |

## 5. M9 Original RadioUNet (Levie et al., IEEE TWC 2021) Normalized Metric Benchmark
| Model | Test RMSE (dB) | Normalized RMSE ([0,1]) | NMSE (Levie et al.) |
| :--- | ---: | ---: | ---: |
| `radiounet_firstU` | 1.7370 | 0.02171±0.00018 | 0.00868±0.00014 |
| `radiounet_secondU` | 1.6503 | 0.02063±0.00029 | 0.00784±0.00022 |
| `hybrid_unit_correct` | 1.6334 | 0.02042±0.00020 | 0.00768±0.00015 |
