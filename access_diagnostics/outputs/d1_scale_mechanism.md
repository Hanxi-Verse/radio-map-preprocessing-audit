# D1: Input Scaling & First-Layer Channel Dominance Mechanism (R1.4)

## 1. Input Channel Distributions (400 strided val samples)
| Cell | Building RMS (max) | Tx RMS (max) | Distance RMS (max) | RMS ratio (b/d) |
| --- | ---: | ---: | ---: | ---: |
| `byte_buggy` | 118.9109 (255.0) | 0.9961 (255.0) | 0.5774 (0.998) | 205.9x |
| `byte_correct` | 118.9109 (255.0) | 0.9961 (255.0) | 0.3315 (0.781) | 358.7x |
| `unit_buggy` | 0.4663 (1.0) | 0.0039 (1.0) | 0.5774 (0.998) | 0.8x |
| `unit_correct` | 0.4663 (1.0) | 0.0039 (1.0) | 0.3315 (0.781) | 1.4x |
| `unit_zero` | 0.4663 (1.0) | 0.0039 (1.0) | 0.0000 (0.000) | N/A |

## 2. Trained First-Layer (`layer0.0`) Weight Compensation & Effective Pre-Activation Dominance (n=3)
| Cell | `||W_b||` | `||W_tx||` | `||W_d||` | `W_d/W_b` | Pre-Act RMS (b / tx / d) | Pre-Act `b/d` | Energy Share (b / tx / d) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `byte_buggy` | 1.838±0.160 | 2.850±0.088 | 3.567±0.423 | **1.96x** | 18.99 / 0.35 / 0.54 | **36.30x** | 99.9% / 0.0% / 0.1% |
| `byte_correct` | 1.858±0.018 | 2.623±0.100 | 7.109±1.193 | **3.83x** | 19.49 / 0.33 / 0.83 | **24.14x** | 99.8% / 0.0% / 0.2% |
| `unit_buggy` | 3.261±0.089 | 4.362±0.060 | 2.627±0.030 | **0.81x** | 0.15 / 0.00 / 0.15 | **0.95x** | 47.5% / 0.0% / 52.5% |
| `unit_correct` | 3.409±0.077 | 4.056±0.127 | 2.767±0.055 | **0.81x** | 0.15 / 0.00 / 0.14 | **1.07x** | 53.4% / 0.0% / 46.6% |

## 3. Fresh-Init (Step 0) & Early Optimization (Step 19) Probe (n=3)
| Cell | Step-0 MSE (dB) | Step-0 Pre-Act `b/d` | Step-0 Grad `b/d` | Step-0 Total Grad Norm | Step-19 MSE (dB) | Step-19 Pre-Act `b/d` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `byte_buggy` | 46.9645 (476.1) | **226.1x** | **414.5x** | 1731.18 | 1.8498 (103.6) | 223.7x |
| `byte_correct` | 46.9859 (476.2) | **374.8x** | **701.4x** | 1731.36 | 1.8452 (103.5) | 389.4x |
| `unit_buggy` | 0.0366 (15.2) | **0.9x** | **0.4x** | 0.17 | 0.0265 (13.0) | 0.9x |
| `unit_correct` | 0.0391 (15.7) | **1.5x** | **1.7x** | 0.15 | 0.0272 (13.2) | 1.5x |
