# D5: Pre-Training Geometric, Scale, Spatial-Grounding & Prior Audit Report (R1.1 / R2.1)

Verified independent public implementation: `RonLevie/RadioUNet` commit `36ab70663443af615c37051ce97da14d04925c7a` (AST SHA `18fc94e0a37b16c2...`).

| Pipeline | Origin | Ch | C1: Geometry / Tx-Align | C2: Channel Scale | C3: Target | C4: Spatial Grounding (RF) |
| --- | --- | :---: | --- | --- | :---: | --- |
| `TransRadioUNet__byte_buggy` | Local hybrid pipeline | 3 | FAIL (TX_INDEPENDENT) | FAIL (SCALE_DISPARITY) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `TransRadioUNet__byte_correct` | Local hybrid pipeline | 3 | PASS | FAIL (SCALE_DISPARITY) | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `TransRadioUNet__unit_buggy` | Local hybrid pipeline | 3 | FAIL (TX_INDEPENDENT) | PASS | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `TransRadioUNet__unit_zero` | Local hybrid pipeline | 3 | WARN (ALL_ZERO) | PASS | PASS | FAIL (UNGROUNDED_ATTENTION) (46 px) |
| `TransRadioUNet__unit_correct` | Local hybrid pipeline | 3 | PASS | PASS | PASS | WARN (INPUT_DEPENDENT_GROUNDING) (46 px) |
| `CNNOnly__unit_zero` | Local CNN ablation | 3 | WARN (ALL_ZERO) | PASS | PASS | WARN (SUB_GLOBAL_RF) (46 px) |
| `CNNOnly__unit_correct` | Local CNN ablation | 3 | PASS | PASS | PASS | WARN (SUB_GLOBAL_RF) (46 px) |
| `Upstream_RadioWNet__2ch_unit` | Public upstream RadioUNet (commit 36ab7066, AST SHA 18fc94e0a37b) | 2 | N/A (2-ch no distance) | PASS | PASS | PASS (FULL_RF) (350 px) |
| `Upstream_RadioWNet__2ch_byte` | Public upstream RadioUNet under byte-scale stress test | 2 | N/A (2-ch no distance) | WARN (UNNORMALIZED_BYTE) | PASS | PASS (FULL_RF) (350 px) |

## C5: Ground-Truth Prior Compatibility Pre-Check
- Status: **WARN (NONZERO_GT_VIOLATION)**
- Detail: Ground-truth DPM violates outward radial monotonicity on 16.26% of outdoor aligned edges (mean R_rad(y_GT)=0.00136); heavy penalty weights will conflict with diffraction/NLOS targets.
