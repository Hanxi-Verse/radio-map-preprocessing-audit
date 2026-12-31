# D5: Pre-Training Geometric, Scale, Spatial-Grounding & Prior Audit Report

Verified independent public implementation: `RonLevie/RadioUNet` commit `36ab70663443af615c37051ce97da14d04925c7a` (AST SHA `18fc94e0a37b16c2...`).
Live audit scope: validation slice indices `0..15` -> actual RadioMapSeer map IDs `[124, 594, 97, 144, 240, 395, 470, 198, 98, 372, 325, 280, 294, 401, 123, 184]`, Tx pair `(0, 40)`.

| Pipeline | Origin | Ch | C1: Geometry / Tx-Align | C2: Channel Scale (b/d peak) | C3: Target | C4: Spatial Grounding (RF) |
| --- | --- | :---: | --- | --- | :---: | --- |
| `HybridRadioUNet__byte_buggy` | Local hybrid pipeline | 3 | FAIL (TX_INDEPENDENT) | FAIL (SCALE_DISPARITY) (255.47x) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `HybridRadioUNet__byte_correct` | Local hybrid pipeline | 3 | PASS | FAIL (SCALE_DISPARITY) (331.32x) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `HybridRadioUNet__byte_balanced_correct` | Local hybrid pipeline | 3 | PASS | FAIL (UNNORMALIZED_BYTE) (1.30x) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `HybridRadioUNet__unit_buggy` | Local hybrid pipeline | 3 | FAIL (TX_INDEPENDENT) | PASS (1.00x) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `HybridRadioUNet__unit_zero` | Local hybrid pipeline | 3 | WARN (ALL_ZERO) | PASS | PASS | FAIL (UNGROUNDED_ATTENTION) (46 px) |
| `HybridRadioUNet__unit_correct` | Local hybrid pipeline | 3 | PASS | PASS (1.30x) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `HybridRadioUNet__unit_logdist` | Local hybrid pipeline | 3 | PASS | PASS (1.05x) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `HybridRadioUNet_2DPE__unit_correct` | Local hybrid pipeline | 3 | PASS | PASS (1.30x) | PASS | PASS (PE_GROUNDED) (46 px) |
| `HybridRadioUNet_2DPE__unit_zero` | Local hybrid pipeline | 3 | WARN (ALL_ZERO) | PASS | PASS | PASS (PE_GROUNDED) (46 px) |
| `CNNOnly__unit_zero` | Local CNN ablation | 3 | WARN (ALL_ZERO) | PASS | PASS | WARN (SUB_GLOBAL_RF) (46 px) |
| `CNNOnly__unit_correct` | Local CNN ablation | 3 | PASS | PASS (1.30x) | PASS | WARN (SUB_GLOBAL_RF) (46 px) |
| `Upstream_RadioWNet__2ch_unit` | Public upstream RadioUNet (commit 36ab7066, AST SHA 18fc94e0a37b) | 2 | N/A (2-ch no distance) | PASS | PASS | PASS (FULL_RF) (350 px) |
| `Upstream_RadioWNet__2ch_byte` | Public upstream RadioUNet under byte-scale stress test | 2 | N/A (2-ch no distance) | FAIL (UNNORMALIZED_BYTE) | PASS | PASS (FULL_RF) (350 px) |
| `Upstream_RadioWNet__3ch_unit_correct` | Upstream RadioWNet 3-ch extension | 3 | PASS | PASS (1.30x) | PASS | PASS (FULL_RF) (350 px) |
| `Upstream_RadioWNet__3ch_unit_buggy` | Upstream RadioWNet 3-ch extension | 3 | FAIL (TX_INDEPENDENT) | PASS (1.00x) | PASS | PASS (FULL_RF) (350 px) |

## Consistent Peak Ratio Comparison (max(b)/max(d))
| Condition | 16-Pair Live Audit (32 samples) | 400-Sample Strided Val (D1 set) |
| :--- | :---: | :---: |
| `byte_buggy` | 255.47x (RMS 197.14x) | 255.47x (RMS 205.94x) |
| `byte_correct` | 331.32x (RMS 340.05x) | 326.35x (RMS 358.68x) |
| `byte_balanced_correct` | 1.30x (RMS 1.33x) | 1.28x (RMS 1.41x) |
| `unit_buggy` | 1.00x (RMS 0.77x) | 1.00x (RMS 0.81x) |
| `unit_correct` | 1.30x (RMS 1.33x) | 1.28x (RMS 1.41x) |
| `unit_logdist` | 1.05x (RMS 0.57x) | 1.04x (RMS 0.60x) |

## C5: Ground-Truth Prior Compatibility Pre-Check (200 Strided DPM Val Samples)
- **Status**: **WARN (NONZERO_GT_VIOLATION)**
- **Canonical pure 3-px outdoor stencil**: raw viol `15.50%`, flat-zero `12.4%`, >1q non-flat `5.14%` (all-outdoor `4.50%`), mean R_rad `0.00136`
- **Anchor-only comparison**: raw viol `15.84%`, flat-zero `13.1%`, >1q non-flat `5.82%` (all-outdoor `5.05%`), mean R_rad `0.00136` (wall-crossing artifact share of >1q count: `13.7%`)
