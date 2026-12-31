"""Systematic Bug-Injection Mutation Benchmark for radiomap_audit (D6, Development Split).

Evaluates the unified pre-training audit suite (radiomap_audit.audit_pipeline) on a
20-case deterministic development split (4 valid controls + 16 injected defects) using
disjoint validation maps (val slice indices 0..11, Tx 0 vs. 40):
  - Pre-tuning binary-mask bound (mask_upper_bound=2.0): verifies 15/16 TPR, 0/4 FPR
  - Post-tuning binary-mask bound (mask_upper_bound=1.05): verifies 16/16 TPR, 0/4 FPR
Reports exact per-case verdicts, exact actual RadioMapSeer map IDs, and exact two-sided
95% Clopper-Pearson binomial confidence intervals.

Outputs:
  access_diagnostics/outputs/d6_audit_mutation_benchmark.json
  access_diagnostics/outputs/d6_audit_mutation_benchmark.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ControlledRadioMapDataset, DISTANCE_SCALE  # noqa: E402
from radiomap_audit import (  # noqa: E402
    H,
    RADIOWNET_ENCODER_SPEC,
    SHALLOW_ENCODER_SPEC,
    W,
    XS,
    YS,
    audit_pipeline,
    clopper_pearson_ci,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"
BUGGY_EDT = (distance_transform_edt(np.ones((H, W), dtype=np.uint8)) / DISTANCE_SCALE).astype(np.float32)


def _eval_split(cases, n_maps: int, mask_upper_bound: float) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    results = []
    tp = fp = tn = fn = 0
    for cid, cat, expected_flag, fn_sample, has_d, dmode, enc, has_attn, has_pe, desc in cases:
        res = audit_pipeline(
            sample_fn=fn_sample,
            n_pairs=n_maps,
            has_distance_channel=has_d,
            distance_mode=dmode,
            encoder_spec=enc,
            has_global_attention=has_attn,
            has_positional_encoding=has_pe,
            mask_upper_bound=mask_upper_bound,
            pipeline_name=cid,
        )
        detected = bool(res["flagged"])
        if expected_flag and detected:
            tp += 1
            outcome = "TP"
        elif expected_flag and not detected:
            fn += 1
            outcome = "FN"
        elif not expected_flag and detected:
            fp += 1
            outcome = "FP"
        else:
            tn += 1
            outcome = "TN"
        results.append({
            "case_id": cid,
            "category": cat,
            "expected_flag": expected_flag,
            "detected": detected,
            "outcome": outcome,
            "description": desc,
            "flags": res["flags"],
            "warnings": res["warnings"],
            "flagged": res["flagged"],
            "peak_ratio": res["peak_ratio"],
            "bd_peak_ratio": res["bd_peak_ratio"],
            "channel_max": res["channel_max"],
            "min_radial_corr": res["min_radial_corr"],
            "max_tx_min_err": res["max_tx_min_err"],
            "max_analytic_err": res["max_analytic_err"],
            "encoder_rf_px": res["encoder_rf_px"],
        })

    n_bug = tp + fn
    n_clean = fp + tn
    tpr = tp / max(n_bug, 1)
    fpr = fp / max(n_clean, 1)
    tpr_ci = clopper_pearson_ci(tp, n_bug)
    fpr_ci = clopper_pearson_ci(fp, n_clean)
    summary = {
        "mask_upper_bound": mask_upper_bound,
        "total_cases": len(cases),
        "clean_cases": n_clean,
        "injected_bug_cases": n_bug,
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
        "detection_rate_tpr": tpr,
        "detection_rate_tpr_ci95_cp": [round(tpr_ci[0], 4), round(tpr_ci[1], 4)],
        "false_alarm_rate_fpr": fpr,
        "false_alarm_rate_fpr_ci95_cp": [round(fpr_ci[0], 4), round(fpr_ci[1], 4)],
    }
    return summary, results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 20-case development split mutation benchmark using unified radiomap_audit."
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "RadioMapSeer", help="Path to RadioMapSeer dataset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root
    ds = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")

    # Preload 12 validation maps (val slice indices 0..11) x 2 distinct Tx positions (0 vs 40)
    n_maps = 12
    val_slice_indices = list(range(n_maps))
    actual_map_ids = [int(ds.map_ids[m]) for m in val_slice_indices]
    tx_pair = [0, 40]

    base_pairs = []
    for m in val_slice_indices:
        xa, ya, _, _, _ = ds[m * ds.num_tx + tx_pair[0]]
        xb, yb, _, _, _ = ds[m * ds.num_tx + tx_pair[1]]
        base_pairs.append(((xa.numpy().copy(), ya.numpy().copy()), (xb.numpy().copy(), yb.numpy().copy())))

    def get_rc(x: np.ndarray) -> Tuple[int, int]:
        nz = np.argwhere(x[1] > 0)
        return int(nz[0, 0]), int(nz[0, 1])

    def make_fspl_norm(r_tx: int, c_tx: int, freq_ghz: float = 5.9) -> np.ndarray:
        """5.9 GHz FSPL prior normalized into [0, 1], with d_min=1m regularization."""
        d_m = np.maximum(np.sqrt((YS - r_tx) ** 2 + (XS - c_tx) ** 2), 1.0)
        fspl = 20.0 * np.log10(d_m) + 20.0 * math.log10(freq_ghz) + 32.45
        fspl_min = 20.0 * np.log10(1.0) + 20.0 * math.log10(freq_ghz) + 32.45
        fspl_max = 20.0 * np.log10(DISTANCE_SCALE) + 20.0 * math.log10(freq_ghz) + 32.45
        out = ((fspl - fspl_min) / (fspl_max - fspl_min)).astype(np.float32)
        out[r_tx, c_tx] = 0.0
        return out

    # Define 4 clean controls + 16 realistic injected bugs
    cases = [
        # --- 4 CLEAN CONTROLS (expected_flag = False) ---
        (
            "clean_01_unit_linear_edt_pe", "clean", False,
            lambda m, k: base_pairs[m][k],
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "Valid 3-ch unit [B, T, d/362] with PE-grounded shallow hybrid",
        ),
        (
            "clean_02_unit_logdist_pe", "clean", False,
            lambda m, k: (
                np.stack([
                    base_pairs[m][k][0][0],
                    base_pairs[m][k][0][1],
                    (np.log1p(np.sqrt((YS - get_rc(base_pairs[m][k][0])[0]) ** 2 + (XS - get_rc(base_pairs[m][k][0])[1]) ** 2)) / math.log1p(DISTANCE_SCALE)).astype(np.float32),
                ], axis=0),
                base_pairs[m][k][1],
            ),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "Valid 3-ch unit [B, T, log(1+d)/log(1+362)] log-distance channel",
        ),
        (
            "clean_03_icassp_fspl_5p9ghz_3ch", "clean", False,
            lambda m, k: (
                np.stack([
                    base_pairs[m][k][0][0],
                    base_pairs[m][k][0][1],
                    make_fspl_norm(*get_rc(base_pairs[m][k][0])),
                ], axis=0),
                base_pairs[m][k][1],
            ),
            True, "general_monotonic", RADIOWNET_ENCODER_SPEC, False, False,
            "Valid 3-ch 5.9 GHz FSPL prior channel + full-RF CNN",
        ),
        (
            "clean_04_canonical_2ch_radiownet", "clean", False,
            lambda m, k: (base_pairs[m][k][0][:2], base_pairs[m][k][1]),
            False, "none", RADIOWNET_ENCODER_SPEC, False, False,
            "Valid canonical 2-ch [B, T] upstream RadioWNet (RF=350 px)",
        ),
        # --- 16 INJECTED REALISTIC BUGS (expected_flag = True) ---
        (
            "bug_01_tx_independent_edt_ramp", "geometry", True,
            lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], BUGGY_EDT], axis=0), base_pairs[m][k][1]),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "Audited bug: SciPy EDT on 1.0 - T_u8 (Tx-independent corner ramp)",
        ),
        (
            "bug_02_all_zero_ungrounded_attn", "grounding", True,
            lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], np.zeros((H, W), dtype=np.float32)], axis=0), base_pairs[m][k][1]),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, False,
            "All-zero distance channel paired with shallow PE-free Transformer",
        ),
        (
            "bug_03_axis_transpose_distance", "geometry", True,
            lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], base_pairs[m][k][0][2].T.copy()], axis=0), base_pairs[m][k][1]),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "Row/column axis transpose in distance channel (d.T)",
        ),
        (
            "bug_04_tx_shift_1px", "geometry", True,
            lambda m, k: (
                np.stack([
                    base_pairs[m][k][0][0],
                    base_pairs[m][k][0][1],
                    (np.sqrt((YS - min(255, get_rc(base_pairs[m][k][0])[0] + 1)) ** 2 + (XS - get_rc(base_pairs[m][k][0])[1]) ** 2) / DISTANCE_SCALE).astype(np.float32),
                ], axis=0),
                base_pairs[m][k][1],
            ),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "1-pixel off-by-one Tx coordinate shift in EDT seed",
        ),
        (
            "bug_05_tx_shift_5px_radial", "geometry", True,
            lambda m, k: (
                np.stack([
                    base_pairs[m][k][0][0],
                    base_pairs[m][k][0][1],
                    (np.sqrt((YS - min(255, get_rc(base_pairs[m][k][0])[0] + 5)) ** 2 + (XS - get_rc(base_pairs[m][k][0])[1]) ** 2) / DISTANCE_SCALE).astype(np.float32),
                ], axis=0),
                base_pairs[m][k][1],
            ),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "5-pixel Tx offset under general radial-monotonic check (even without exact formula)",
        ),
        (
            "bug_06_wrong_norm_const_256", "geometry", True,
            lambda m, k: (
                np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], base_pairs[m][k][0][2] * (362.0 / 256.0)], axis=0),
                base_pairs[m][k][1],
            ),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "Wrong distance normalization denominator (W=256 instead of 362)",
        ),
        (
            "bug_07_inverted_distance_polarity", "geometry", True,
            lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], 1.0 - base_pairs[m][k][0][2]], axis=0), base_pairs[m][k][1]),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "Inverted distance polarity (1 - d_cor; peaks at Tx instead of 0)",
        ),
        (
            "bug_08_channel_swap_building_dist", "channel_order", True,
            lambda m, k: (np.stack([base_pairs[m][k][0][2], base_pairs[m][k][0][1], base_pairs[m][k][0][0]], axis=0), base_pairs[m][k][1]),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "Swapped building (ch 0) and distance (ch 2) channels",
        ),
        (
            "bug_09_channel_swap_tx_dist", "channel_order", True,
            lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][2], base_pairs[m][k][0][1]], axis=0), base_pairs[m][k][1]),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "Swapped Tx (ch 1) and distance (ch 2) channels",
        ),
        (
            "bug_10_uint8_underflow_mask", "dtype_overflow", True,
            lambda m, k: (
                np.stack([
                    (np.uint8(1) - (base_pairs[m][k][0][0] * 255).astype(np.uint8)).astype(np.float32),
                    base_pairs[m][k][0][1],
                    base_pairs[m][k][0][2],
                ], axis=0),
                base_pairs[m][k][1],
            ),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "Unsigned uint8 arithmetic underflow (uint8(1) - B_u8 wraps to 2)",
        ),
        (
            "bug_11_byte_scale_imbalance", "scale", True,
            lambda m, k: (np.stack([base_pairs[m][k][0][0] * 255.0, base_pairs[m][k][0][1] * 255.0, base_pairs[m][k][0][2]], axis=0), base_pairs[m][k][1]),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "Mixed byte [0,255] masks with unit [0,1] distance (331x peak disparity)",
        ),
        (
            "bug_12_byte_scale_all_balanced", "scale", True,
            lambda m, k: (base_pairs[m][k][0] * 255.0, base_pairs[m][k][1]),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "All 3 channels unnormalized [0,255] relative to unit [0,1] target (1.3x peak ratio)",
        ),
        (
            "bug_13_byte_scale_2ch_radiownet", "scale", True,
            lambda m, k: (base_pairs[m][k][0][:2] * 255.0, base_pairs[m][k][1]),
            False, "none", RADIOWNET_ENCODER_SPEC, False, False,
            "Unnormalized [0,255] inputs to canonical 2-ch RadioWNet (dead-ReLU risk)",
        ),
        (
            "bug_14_log_zero_nan_at_tx", "numerical", True,
            lambda m, k: (
                np.stack([
                    base_pairs[m][k][0][0],
                    base_pairs[m][k][0][1],
                    np.where(base_pairs[m][k][0][2] == 0.0, np.nan, np.log(np.maximum(base_pairs[m][k][0][2], 1e-12))),
                ], axis=0).astype(np.float32),
                base_pairs[m][k][1],
            ),
            True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
            "NaN/Inf at Tx pixel from log(d) FSPL without minimum distance clamp",
        ),
        (
            "bug_15_target_raw_255", "target", True,
            lambda m, k: (base_pairs[m][k][0], base_pairs[m][k][1] * 255.0),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "Unnormalized [0,255] supervision target (breaks 80 dB metric calibration)",
        ),
        (
            "bug_16_target_unclamped_negative", "target", True,
            lambda m, k: (base_pairs[m][k][0], (base_pairs[m][k][1] * 0.8 - 0.2) / 0.8),
            True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
            "Target threshold subtraction without max(g, 0.2) floor clamp (negative values)",
        ),
    ]

    pre_summary, pre_results = _eval_split(cases, n_maps=n_maps, mask_upper_bound=2.0)
    post_summary, post_results = _eval_split(cases, n_maps=n_maps, mask_upper_bound=1.05)

    payload = {
        "split_metadata": {
            "split_name": "development",
            "val_slice_indices": val_slice_indices,
            "actual_map_ids": actual_map_ids,
            "tx_pair": tx_pair,
            "audit_engine": "radiomap_audit.audit_pipeline",
        },
        "pre_tuning_summary": pre_summary,
        "summary": post_summary,
        "cases": post_results,
        "pre_tuning_missed_cases": [r["case_id"] for r in pre_results if r["outcome"] == "FN"],
    }
    (OUT_DIR / "d6_audit_mutation_benchmark.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    pre_ci = pre_summary["detection_rate_tpr_ci95_cp"]
    post_ci = post_summary["detection_rate_tpr_ci95_cp"]
    fpr_ci = post_summary["false_alarm_rate_fpr_ci95_cp"]
    lines = [
        "# D6: Systematic Bug-Injection Mutation Benchmark for `radiomap_audit` (Development Split)",
        "",
        f"- **Audit engine**: Unified `radiomap_audit.audit_pipeline` (single source of truth)",
        f"- **Scope**: {len(cases)} cases ({post_summary['injected_bug_cases']} injected defects + {post_summary['clean_cases']} valid controls) on validation slice indices `0..11` -> actual RadioMapSeer map IDs `{actual_map_ids}`, Tx pair `(0, 40)`",
        f"- **Pre-tuning TPR (`mask_upper_bound=2.0`)**: **{pre_summary['TP']}/{pre_summary['injected_bug_cases']} ({100*pre_summary['detection_rate_tpr']:.1f}%)**, 95% Clopper-Pearson CI `[{100*pre_ci[0]:.1f}%, {100*pre_ci[1]:.1f}%]` (missed: `{', '.join(payload['pre_tuning_missed_cases'])}`)",
        f"- **Post-tuning TPR (`mask_upper_bound=1.05`)**: **{post_summary['TP']}/{post_summary['injected_bug_cases']} ({100*post_summary['detection_rate_tpr']:.1f}%)**, 95% Clopper-Pearson CI `[{100*post_ci[0]:.1f}%, {100*post_ci[1]:.1f}%]`",
        f"- **False-Alarm Rate (FPR)**: **{post_summary['FP']}/{post_summary['clean_cases']} ({100*post_summary['false_alarm_rate_fpr']:.1f}%)**, 95% Clopper-Pearson CI `[{100*fpr_ci[0]:.1f}%, {100*fpr_ci[1]:.1f}%]`",
        "",
        "| Case ID | Category | Expected | Detected | Outcome | Triggered Flags | Description |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in post_results:
        fl = ", ".join(r["flags"]) if r["flags"] else "PASS"
        lines.append(
            f"| `{r['case_id']}` | {r['category']} | {'FLAG' if r['expected_flag'] else 'PASS'} | "
            f"{'FLAG' if r['detected'] else 'PASS'} | **{r['outcome']}** | `{fl}` | {r['description']} |"
        )
    (OUT_DIR / "d6_audit_mutation_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[D6 COMPLETE] Pre-tuning TPR={pre_summary['TP']}/{pre_summary['injected_bug_cases']} "
        f"(95% CP CI [{100*pre_ci[0]:.1f}%, {100*pre_ci[1]:.1f}%]) | "
        f"Post-tuning TPR={post_summary['TP']}/{post_summary['injected_bug_cases']} "
        f"(95% CP CI [{100*post_ci[0]:.1f}%, {100*post_ci[1]:.1f}%]) | "
        f"FPR={post_summary['FP']}/{post_summary['clean_cases']} "
        f"(95% CP CI [{100*fpr_ci[0]:.1f}%, {100*fpr_ci[1]:.1f}%])"
    )


if __name__ == "__main__":
    main()
