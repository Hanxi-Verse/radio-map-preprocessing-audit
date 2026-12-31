# D6: Systematic Bug-Injection Mutation Benchmark for `radiomap_audit` (Development Split)

- **Audit engine**: Unified `radiomap_audit.audit_pipeline` (single source of truth)
- **Scope**: 20 cases (16 injected defects + 4 valid controls) on validation slice indices `0..11` -> actual RadioMapSeer map IDs `[124, 594, 97, 144, 240, 395, 470, 198, 98, 372, 325, 280]`, Tx pair `(0, 40)`
- **Pre-tuning TPR (`mask_upper_bound=2.0`)**: **15/16 (93.8%)**, 95% Clopper-Pearson CI `[69.8%, 99.8%]` (missed: `bug_10_uint8_underflow_mask`)
- **Post-tuning TPR (`mask_upper_bound=1.05`)**: **16/16 (100.0%)**, 95% Clopper-Pearson CI `[79.4%, 100.0%]`
- **False-Alarm Rate (FPR)**: **0/4 (0.0%)**, 95% Clopper-Pearson CI `[0.0%, 60.2%]`

| Case ID | Category | Expected | Detected | Outcome | Triggered Flags | Description |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `clean_01_unit_linear_edt_pe` | clean | PASS | PASS | **TN** | `PASS` | Valid 3-ch unit [B, T, d/362] with PE-grounded shallow hybrid |
| `clean_02_unit_logdist_pe` | clean | PASS | PASS | **TN** | `PASS` | Valid 3-ch unit [B, T, log(1+d)/log(1+362)] log-distance channel |
| `clean_03_icassp_fspl_5p9ghz_3ch` | clean | PASS | PASS | **TN** | `PASS` | Valid 3-ch 5.9 GHz FSPL prior channel + full-RF CNN |
| `clean_04_canonical_2ch_radiownet` | clean | PASS | PASS | **TN** | `PASS` | Valid canonical 2-ch [B, T] upstream RadioWNet (RF=350 px) |
| `bug_01_tx_independent_edt_ramp` | geometry | FLAG | FLAG | **TP** | `C1_TX_INDEPENDENT_DISTANCE` | Audited bug: SciPy EDT on 1.0 - T_u8 (Tx-independent corner ramp) |
| `bug_02_all_zero_ungrounded_attn` | grounding | FLAG | FLAG | **TP** | `C4_UNGROUNDED_ATTENTION` | All-zero distance channel paired with shallow PE-free Transformer |
| `bug_03_axis_transpose_distance` | geometry | FLAG | FLAG | **TP** | `C1_NON_MONOTONIC_OR_INVERTED_GEOMETRY, C1_TX_ZERO_SEED_MISALIGNED` | Row/column axis transpose in distance channel (d.T) |
| `bug_04_tx_shift_1px` | geometry | FLAG | FLAG | **TP** | `C1_ANALYTIC_EDT_MISMATCH, C1_TX_ZERO_SEED_MISALIGNED` | 1-pixel off-by-one Tx coordinate shift in EDT seed |
| `bug_05_tx_shift_5px_radial` | geometry | FLAG | FLAG | **TP** | `C1_TX_ZERO_SEED_MISALIGNED` | 5-pixel Tx offset under general radial-monotonic check (even without exact formula) |
| `bug_06_wrong_norm_const_256` | geometry | FLAG | FLAG | **TP** | `C1_ANALYTIC_EDT_MISMATCH, C1_DISTANCE_NORM_OUT_OF_RANGE` | Wrong distance normalization denominator (W=256 instead of 362) |
| `bug_07_inverted_distance_polarity` | geometry | FLAG | FLAG | **TP** | `C1_NON_MONOTONIC_OR_INVERTED_GEOMETRY, C1_TX_ZERO_SEED_MISALIGNED` | Inverted distance polarity (1 - d_cor; peaks at Tx instead of 0) |
| `bug_08_channel_swap_building_dist` | channel_order | FLAG | FLAG | **TP** | `C1_TX_INDEPENDENT_DISTANCE` | Swapped building (ch 0) and distance (ch 2) channels |
| `bug_09_channel_swap_tx_dist` | channel_order | FLAG | FLAG | **TP** | `C1_INVALID_TX_MASK` | Swapped Tx (ch 1) and distance (ch 2) channels |
| `bug_10_uint8_underflow_mask` | dtype_overflow | FLAG | FLAG | **TP** | `C2_MASK_EXCEEDS_UNIT_BOUND` | Unsigned uint8 arithmetic underflow (uint8(1) - B_u8 wraps to 2) |
| `bug_11_byte_scale_imbalance` | scale | FLAG | FLAG | **TP** | `C2_CROSS_CHANNEL_SCALE_DISPARITY, C2_UNNORMALIZED_BYTE_INPUT` | Mixed byte [0,255] masks with unit [0,1] distance (331x peak disparity) |
| `bug_12_byte_scale_all_balanced` | scale | FLAG | FLAG | **TP** | `C2_UNNORMALIZED_BYTE_INPUT` | All 3 channels unnormalized [0,255] relative to unit [0,1] target (1.3x peak ratio) |
| `bug_13_byte_scale_2ch_radiownet` | scale | FLAG | FLAG | **TP** | `C2_UNNORMALIZED_BYTE_INPUT` | Unnormalized [0,255] inputs to canonical 2-ch RadioWNet (dead-ReLU risk) |
| `bug_14_log_zero_nan_at_tx` | numerical | FLAG | FLAG | **TP** | `C1_NONFINITE_INPUT, C2_NEGATIVE_MASK_OR_OVERFLOW, C2_UNNORMALIZED_BYTE_INPUT` | NaN/Inf at Tx pixel from log(d) FSPL without minimum distance clamp |
| `bug_15_target_raw_255` | target | FLAG | FLAG | **TP** | `C3_TARGET_OUT_OF_UNIT_RANGE` | Unnormalized [0,255] supervision target (breaks 80 dB metric calibration) |
| `bug_16_target_unclamped_negative` | target | FLAG | FLAG | **TP** | `C3_TARGET_OUT_OF_UNIT_RANGE` | Target threshold subtraction without max(g, 0.2) floor clamp (negative values) |
