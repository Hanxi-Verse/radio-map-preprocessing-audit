# D11: Computational Efficiency, Training Wall-Clock Time & Pre-Training Audit Runtime Benchmark

- **Inference Hardware**: `NVIDIA GeForce RTX 4070 Laptop GPU` (8187.5 MiB VRAM), strict IEEE FP32 (`allow_tf32=False`), PyTorch `2.6.0+cu124`, Python `3.9.25`
- **FLOPs / MACs**: Exact per `256×256` map, cross-verified to the single MAC between analytical hooks and `torch.utils.flop_counter.FlopCounterMode` (`1 MAC = 2 FLOPs`).
- **Latency / VRAM**: Synchronized CUDA events (30 warmup + 100 timed iters at batch=1; 30 warmup + 50 timed iters at batch=15); peak VRAM is `torch.cuda.max_memory_allocated()` in MiB. Stage-1 rows use a pure Stage-1-only module holding zero Stage-2 `W*` weights on GPU.

## 1. Per-Architecture Parameter Count, Compute (GMACs), Latency (ms/map), and Peak VRAM (MiB)
| Architecture | Ch | Active / Total Params | Weights (MiB) | GMACs / map | Batch=1 Latency (ms/map) | Batch=1 Peak VRAM (MiB) | Batch=15 Latency (ms/map) | Batch=15 Peak VRAM (MiB) |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `Local CNN` | 3 | 5,895,617 / 5,895,617 | 22.49 | 10.1712 | 2.932 ± 0.383 | 79.5 | 4.279 ± 0.229 | 867.0 |
| `Hybrid (No-PE)` | 3 | 9,048,001 / 9,048,001 | 34.52 | 11.0436 | 3.314 ± 0.566 | 99.6 | 4.513 ± 0.160 | 895.1 |
| `Hybrid + Full 2D-PE` | 3 | 9,048,001 / 9,048,001 | 34.52 | 11.0436 | 3.375 ± 0.439 | 101.5 | 4.652 ± 0.336 | 895.6 |
| `Hybrid + Q/K-PE` | 3 | 9,048,001 / 9,048,001 | 34.52 | 11.0436 | 3.338 ± 0.508 | 101.5 | 4.598 ± 0.132 | 895.6 |
| `Hybrid + CoordConv` | 4 | 9,048,865 / 9,048,865 | 34.52 | 11.1002 | 3.580 ± 0.424 | 101.5 | 4.698 ± 0.291 | 903.6 |
| `RadioWNet 2-ch S1` | 2 | 10,921,405 / 13,274,031 | 41.66 | 7.1269 | 6.525 ± 0.790 | 162.7 | 4.263 ± 0.125 | 728.1 |
| `RadioWNet 2-ch S2 (S1+S2)` | 2 | 13,274,031 / 13,274,031 | 50.64 | 12.7313 | 12.140 ± 1.088 | 171.7 | 9.000 ± 0.207 | 1247.2 |
| `RadioWNet 3-ch S1` | 3 | 10,921,984 / 13,275,315 | 41.66 | 7.1648 | 6.971 ± 0.735 | 163.0 | 4.240 ± 0.110 | 734.9 |

> **Upstream `RadioWNet(phase='firstU')` unpruned wrapper note**: Unpruned upstream `forward()` holds and executes detached `W*` Stage-2 layers internally (12.7313 GMACs, weights `50.64` MiB, batch=1 `11.994` ms/map / `171.7` MiB, batch=15 `8.992` ms/map / `1245.7` MiB). Table rows for `RadioWNet 2-ch S1` and `3-ch S1` report true deployed Stage-1-only inference cost.

## 2. Unified `radiomap_audit` CPU Wall-Clock Runtime (5 Repeats after Warmup)
| Audit Stage | Scope | Mean ± SD (s) | Median (s) |
| :--- | :--- | :---: | ---: |
| **C1–C4 (3-ch Hybrid, strict EDT)** | 16 map pairs (32 samples) + analytical RF | 0.534 ± 0.103 | 0.470 |
| **C1–C4 (3-ch Hybrid, general monotonic)** | 16 map pairs (Unit+Log-Dist) + analytical RF | 0.535 ± 0.052 | 0.526 |
| **C1–C4 (2-ch RadioWNet)** | 16 map pairs (32 samples) + analytical RF | 0.425 ± 0.083 | 0.393 |
| **C5 (GT Prior Pre-Check)** | 200 strided DPM val samples (pure 3-px + anchor) | 1.794 ± 0.123 | 1.734 |
| **Single Pipeline Total (C1–C5)** | 3-ch strict C1–C4 + 200-sample C5 | **2.328 ± 0.224** | **2.188** |

## 3. Empirical Wall-Clock Training Time Across All 119 Completed Runs
| Hardware & Architecture Group | Runs | Epochs | Mean ± SD (min) | Mean (h) | Sec / Epoch |
| :--- | :---: | :---: | :---: | ---: | ---: |
| `pro6000__hybrid__p1_50ep_dedicated` | 16 | 50 | 60.2 ± 0.4 | 1.00 | 72.2 |
| `pro6000__hybrid__p1_50ep_parallel3` | 18 | 50 | 188.9 ± 20.7 | 3.15 | 226.7 |
| `pro6000__hybrid__p2_80ep_amp_parallel3` | 4 | 80 | 183.2 ± 1.1 | 3.05 | 137.4 |
| `pro6000__hybrid__p6_noise_50ep_parallel3` | 24 | 50 | 199.2 ± 4.6 | 3.32 | 239.1 |
| `pro6000__local_cnn__p1_50ep_dedicated` | 9 | 50 | 54.9 ± 0.1 | 0.91 | 65.9 |
| `pro6000__radiownet_2ch_s1__p1_50ep_dedicated` | 3 | 50 | 106.5 ± 0.1 | 1.78 | 127.8 |
| `pro6000__radiownet_3ch_s1__p1_50ep_dedicated` | 6 | 50 | 106.7 ± 0.1 | 1.78 | 128.0 |
| `rtx4070__hybrid__p1_50ep_orig` | 12 | 50 | 806.6 ± 135.5 | 13.44 | 967.9 |
| `rtx4070__hybrid__p1_50ep_workers4` | 3 | 50 | 516.9 ± 41.1 | 8.61 | 620.3 |
| `rtx4070__hybrid__p2_80ep_amp` | 12 | 80 | 489.3 ± 103.1 | 8.16 | 367.0 |
| `rtx4070__local_cnn__p1_50ep` | 6 | 50 | 368.4 ± 20.7 | 6.14 | 442.1 |
| `rtx4070__radiownet_2ch_s1__p1_50ep` | 3 | 50 | 546.0 ± 52.2 | 9.10 | 655.3 |
| `rtx4070__radiownet_2ch_s2__p1_50ep` | 3 | 50 | 489.4 ± 9.1 | 8.16 | 587.3 |
| `rtx4070__hybrid__p1_50ep_all` | 15 | 50 | 748.6 ± 170.5 | 12.48 | 898.4 |
| `pro6000__radiownet_s1_all__p1_50ep_dedicated` | 9 | 50 | 106.6 ± 0.1 | 1.78 | 127.9 |
| `rtx4070__radiownet_2ch_s1_plus_s2__100ep_total` | 3 | 100 | 1035.5 ± 61.3 | 17.26 | 621.3 |

> **Note**: RTX 4070 runs read PNGs from disk (phase1/phase2/phase3 used workers=4; initial paper_experiments factorial runs computed SciPy EDT online with fewer workers). RTX PRO 6000 runs used lossless GPU-VRAM caching; dedicated 1-job runs reflect uncontended GPU time, whereas parallel-3 runs shared one PRO 6000 across 3 concurrent processes (~1/3 wall-clock amortized GPU time per run). Upstream RadioWNet S1 training invokes the full unpruned RadioWNet.forward(phase='firstU'), which executes the detached Stage-2 branch.
