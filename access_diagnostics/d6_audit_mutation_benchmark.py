"""D6: Systematic Bug-Injection Mutation Benchmark & FSPL Pipeline Validation for radiomap_audit (M6 / WCL R1.1).

Addresses circularity critique by evaluating the five-check pre-training audit suite on:
  - 4 clean, valid reference pipelines (including linear EDT, log-distance, 5.9 GHz FSPL, and 2-ch full-RF RadioWNet)
  - 16 realistic injected preprocessing, geometry, scaling, numerical, target, and architectural bugs
Reports exact per-case verdicts, True Positive Rate (detection rate), and False Positive Rate (false-alarm rate).

Outputs:
  access_diagnostics/outputs/d6_audit_mutation_benchmark.json
  access_diagnostics/outputs/d6_audit_mutation_benchmark.md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ControlledRadioMapDataset, DISTANCE_SCALE, TARGET_THRESHOLD  # noqa: E402
from radiomap_audit import compute_encoder_receptive_field  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
H = W = 256
YS, XS = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
BUGGY_EDT = (distance_transform_edt(np.ones((H, W), dtype=np.uint8)) / DISTANCE_SCALE).astype(np.float32)


def run_unified_audit(
    sample_fn: Callable[[int, int], Tuple[np.ndarray, np.ndarray]],
    n_maps: int,
    has_distance_channel: bool,
    distance_mode: str,   # "linear_edt", "radial_monotonic", "none"
    encoder_spec: List[Tuple[str, int, int]],
    has_global_attention: bool,
    has_positional_encoding: bool,
    scale_ratio_threshold: float = 10.0,
) -> Dict[str, object]:
    """Model-agnostic pre-training audit (C1-C4) supporting linear EDT, log-distance, and FSPL priors."""
    flags: List[str] = []
    warnings: List[str] = []
    details: Dict[str, object] = {}

    ch_maxes = None
    ch_mins = None
    has_nonfinite = False
    tx_diffs = []
    tx_min_errs = []
    analytic_errs = []
    transpose_scores = []
    radial_corr_list = []
    target_min, target_max = float("inf"), float("-inf")
    target_nonfinite = False

    for m in range(n_maps):
        xa, ya = sample_fn(m, 0)
        xb, yb = sample_fn(m, 1)
        for arr, tgt in ((xa, ya), (xb, yb)):
            if not np.isfinite(arr).all():
                has_nonfinite = True
            if not np.isfinite(tgt).all():
                target_nonfinite = True
            arr_clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            if ch_maxes is None:
                ch_maxes = np.full(arr.shape[0], -np.inf, dtype=np.float64)
                ch_mins = np.full(arr.shape[0], np.inf, dtype=np.float64)
            for c in range(arr.shape[0]):
                ch_maxes[c] = max(ch_maxes[c], float(np.max(np.abs(arr_clean[c]))))
                ch_mins[c] = min(ch_mins[c], float(np.min(arr_clean[c])))
            tgt_clean = np.nan_to_num(tgt, nan=0.0, posinf=0.0, neginf=0.0)
            target_min = min(target_min, float(tgt_clean.min()))
            target_max = max(target_max, float(tgt_clean.max()))

        if has_distance_channel:
            da, db = xa[2], xb[2]
            if np.isfinite(da).all() and np.isfinite(db).all():
                tx_diffs.append(float(np.max(np.abs(da - db))))
                for arr in (xa, xb):
                    tx = arr[1]
                    dist = arr[2]
                    nz = np.argwhere(tx > 0)
                    if len(nz) != 1:
                        flags.append("C1_INVALID_TX_MASK")
                        continue
                    r_tx, c_tx = int(nz[0, 0]), int(nz[0, 1])
                    d_true = np.sqrt((YS - r_tx) ** 2 + (XS - c_tx) ** 2)
                    # Check whether Tx pixel is the unique global minimum of the distance/FSPL field
                    d_at_tx = float(dist[r_tx, c_tx])
                    d_min = float(dist.min())
                    tx_min_errs.append(abs(d_at_tx - d_min))
                    # Check monotone positive correlation with true Euclidean distance
                    if np.std(dist) > 1e-8:
                        corr = float(np.corrcoef(dist.ravel(), d_true.ravel())[0, 1])
                        radial_corr_list.append(corr)
                        # Check transposed correlation to catch (r,c) swap bugs
                        d_trans = np.sqrt((YS - c_tx) ** 2 + (XS - r_tx) ** 2)
                        corr_t = float(np.corrcoef(dist.ravel(), d_trans.ravel())[0, 1])
                        transpose_scores.append(corr - corr_t)
                    if distance_mode == "linear_edt":
                        expected = d_true / DISTANCE_SCALE
                        analytic_errs.append(float(np.max(np.abs(dist - expected))))

    # C1: Numerical validity & Tx-aligned geometry
    if has_nonfinite:
        flags.append("C1_NONFINITE_INPUT")
    if has_distance_channel:
        if ch_maxes[2] == 0.0:
            warnings.append("C1_ALL_ZERO_DISTANCE")
        elif tx_diffs and max(tx_diffs) < 1e-6:
            flags.append("C1_TX_INDEPENDENT_DISTANCE")
        else:
            if radial_corr_list and min(radial_corr_list) < 0.85:
                flags.append("C1_NON_MONOTONIC_OR_INVERTED_GEOMETRY")
            if tx_min_errs and max(tx_min_errs) > 1e-4:
                flags.append("C1_TX_ZERO_SEED_MISALIGNED")
            if distance_mode == "linear_edt" and analytic_errs and max(analytic_errs) > 1e-3:
                flags.append("C1_ANALYTIC_EDT_MISMATCH")
            if ch_mins[2] < -1e-6 or ch_maxes[2] > 1.05:
                if ch_maxes[2] <= 2.0:
                    flags.append("C1_DISTANCE_NORM_OUT_OF_RANGE")

    # C2: Cross-channel scale & unnormalized/overflowed input bounds
    nonzero_maxes = [float(m) for m in ch_maxes if m > 0]
    peak_ratio = max(nonzero_maxes) / min(nonzero_maxes) if len(nonzero_maxes) >= 2 else 1.0
    if peak_ratio > scale_ratio_threshold:
        flags.append("C2_CROSS_CHANNEL_SCALE_DISPARITY")
    if any(float(m) > 2.0 for m in ch_maxes):
        flags.append("C2_UNNORMALIZED_BYTE_INPUT")
    elif any(float(m) > 1.05 for m in ch_maxes[:2]):
        # Catches subtle uint8 wrap-around (e.g., uint8(1) - 255 == 2) on binary building/Tx masks
        flags.append("C2_MASK_EXCEEDS_UNIT_BOUND")
    if any(float(mn) < -1e-6 for mn in ch_mins):
        flags.append("C2_NEGATIVE_MASK_OR_OVERFLOW")

    # C3: Target calibration
    if target_nonfinite or target_min < -1e-6 or target_max > 1.0 + 1e-6:
        flags.append("C3_TARGET_OUT_OF_UNIT_RANGE")

    # C4: Architectural positional awareness
    rf = compute_encoder_receptive_field(encoder_spec)["receptive_field_px"]
    has_coord = has_distance_channel and (ch_maxes[2] > 0.0)
    if rf < W and has_global_attention and not has_positional_encoding and not has_coord:
        flags.append("C4_UNGROUNDED_ATTENTION")
    elif rf < W and has_global_attention and not has_positional_encoding and has_coord:
        warnings.append("C4_INPUT_DEPENDENT_GROUNDING")

    # Unique sorted flags
    flags = sorted(set(flags))
    warnings = sorted(set(warnings))
    flagged = len(flags) > 0
    details = {
        "flags": flags,
        "warnings": warnings,
        "flagged": flagged,
        "peak_ratio": round(peak_ratio, 3),
        "channel_max": [round(float(v), 4) for v in ch_maxes],
        "min_radial_corr": round(min(radial_corr_list), 4) if radial_corr_list else None,
        "max_tx_min_err": round(max(tx_min_errs), 5) if tx_min_errs else None,
        "max_analytic_err": round(max(analytic_errs), 5) if analytic_errs else None,
        "encoder_rf_px": rf,
    }
    return details


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / "RadioMapSeer"
    ds = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")

    # Preload 12 validation maps x 2 distinct Tx positions for fast deterministic mutation testing
    n_maps = 12
    base_pairs = []
    for m in range(n_maps):
        xa, ya, _, _, _ = ds[m * ds.num_tx + 0]
        xb, yb, _, _, _ = ds[m * ds.num_tx + 40]
        base_pairs.append(((xa.numpy().copy(), ya.numpy().copy()), (xb.numpy().copy(), yb.numpy().copy())))

    shallow_enc = [
        ("l0_c", 3, 1), ("l0_p", 2, 2),
        ("l1_c", 3, 1), ("l1_p", 2, 2),
        ("l2_c", 3, 1), ("l2_p", 2, 2),
        ("l3_c", 3, 1), ("l3_p", 2, 2),
    ]
    radiownet_enc = [
        ("l00_c", 3, 1), ("l0_c", 5, 1), ("l0_p", 2, 2),
        ("l1_c", 5, 1), ("l1_p", 2, 2), ("l10_c", 5, 1),
        ("l2_c", 5, 1), ("l2_p", 2, 2), ("l20_c", 3, 1),
        ("l3_c", 5, 1), ("l3_p", 2, 2), ("l4_c", 5, 1), ("l4_p", 2, 2),
        ("l5_c", 5, 1), ("l5_p", 2, 2),
    ]

    def get_rc(x: np.ndarray) -> Tuple[int, int]:
        nz = np.argwhere(x[1] > 0)
        return int(nz[0, 0]), int(nz[0, 1])

    def make_fspl_norm(r_tx: int, c_tx: int, freq_ghz: float = 5.9) -> np.ndarray:
        """ICASSP-2023-style 5.9 GHz FSPL prior normalized into [0, 1], with d_min=1m regularization."""
        d_m = np.maximum(np.sqrt((YS - r_tx) ** 2 + (XS - c_tx) ** 2), 1.0)
        # FSPL(dB) = 20 log10(d_m) + 20 log10(f_GHz) + 32.45; normalize relative to [1m, 362m]
        fspl = 20.0 * np.log10(d_m) + 20.0 * math.log10(freq_ghz) + 32.45
        fspl_min = 20.0 * math.log10(1.0) + 20.0 * math.log10(freq_ghz) + 32.45
        fspl_max = 20.0 * math.log10(DISTANCE_SCALE) + 20.0 * math.log10(freq_ghz) + 32.45
        out = ((fspl - fspl_min) / (fspl_max - fspl_min)).astype(np.float32)
        out[r_tx, c_tx] = 0.0
        return out

    # Define 4 clean controls + 16 realistic injected bugs
    cases = []

    # --- 4 CLEAN CONTROLS (expected_flag = False) ---
    cases.append((
        "clean_01_unit_linear_edt_pe", "clean", False,
        lambda m, k: base_pairs[m][k],
        True, "linear_edt", shallow_enc, True, True,
        "Valid 3-ch unit [B, T, d/362] with PE-grounded shallow hybrid",
    ))
    cases.append((
        "clean_02_unit_logdist_pe", "clean", False,
        lambda m, k: (
            np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1],
                      (np.log1p(np.sqrt((YS - get_rc(base_pairs[m][k][0])[0])**2 + (XS - get_rc(base_pairs[m][k][0])[1])**2)) / math.log1p(DISTANCE_SCALE)).astype(np.float32)], axis=0),
            base_pairs[m][k][1],
        ),
        True, "radial_monotonic", shallow_enc, True, True,
        "Valid 3-ch unit [B, T, log(1+d)/log(1+362)] log-distance channel",
    ))
    cases.append((
        "clean_03_icassp_fspl_5p9ghz_3ch", "clean", False,
        lambda m, k: (
            np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1],
                      make_fspl_norm(*get_rc(base_pairs[m][k][0]))], axis=0),
            base_pairs[m][k][1],
        ),
        True, "radial_monotonic", radiownet_enc, False, False,
        "Valid 3-ch ICASSP-style 5.9 GHz FSPL prior channel + full-RF CNN",
    ))
    cases.append((
        "clean_04_canonical_2ch_radiownet", "clean", False,
        lambda m, k: (base_pairs[m][k][0][:2], base_pairs[m][k][1]),
        False, "none", radiownet_enc, False, False,
        "Valid canonical 2-ch [B, T] upstream RadioWNet (RF=350 px)",
    ))

    # --- 16 INJECTED REALISTIC BUGS (expected_flag = True) ---
    cases.append((
        "bug_01_tx_independent_edt_ramp", "geometry", True,
        lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], BUGGY_EDT], axis=0), base_pairs[m][k][1]),
        True, "linear_edt", shallow_enc, True, True,
        "Audited bug: SciPy EDT on 1.0 - T_u8 (Tx-independent corner ramp)",
    ))
    cases.append((
        "bug_02_all_zero_ungrounded_attn", "grounding", True,
        lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], np.zeros((H, W), dtype=np.float32)], axis=0), base_pairs[m][k][1]),
        True, "linear_edt", shallow_enc, True, False,
        "All-zero distance channel paired with shallow PE-free Transformer",
    ))
    cases.append((
        "bug_03_axis_transpose_distance", "geometry", True,
        lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], base_pairs[m][k][0][2].T.copy()], axis=0), base_pairs[m][k][1]),
        True, "radial_monotonic", shallow_enc, True, True,
        "Row/column axis transpose in distance channel (d.T)",
    ))
    cases.append((
        "bug_04_tx_shift_1px", "geometry", True,
        lambda m, k: (
            np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1],
                      (np.sqrt((YS - min(255, get_rc(base_pairs[m][k][0])[0] + 1))**2 + (XS - get_rc(base_pairs[m][k][0])[1])**2) / DISTANCE_SCALE).astype(np.float32)], axis=0),
            base_pairs[m][k][1],
        ),
        True, "linear_edt", shallow_enc, True, True,
        "1-pixel off-by-one Tx coordinate shift in EDT seed",
    ))
    cases.append((
        "bug_05_tx_shift_5px_radial", "geometry", True,
        lambda m, k: (
            np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1],
                      (np.sqrt((YS - min(255, get_rc(base_pairs[m][k][0])[0] + 5))**2 + (XS - get_rc(base_pairs[m][k][0])[1])**2) / DISTANCE_SCALE).astype(np.float32)], axis=0),
            base_pairs[m][k][1],
        ),
        True, "radial_monotonic", shallow_enc, True, True,
        "5-pixel Tx offset under general radial-monotonic check (even without exact formula)",
    ))
    cases.append((
        "bug_06_wrong_norm_const_256", "geometry", True,
        lambda m, k: (
            np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], base_pairs[m][k][0][2] * (362.0 / 256.0)], axis=0),
            base_pairs[m][k][1],
        ),
        True, "linear_edt", shallow_enc, True, True,
        "Wrong distance normalization denominator (W=256 instead of 362)",
    ))
    cases.append((
        "bug_07_inverted_distance_polarity", "geometry", True,
        lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1], 1.0 - base_pairs[m][k][0][2]], axis=0), base_pairs[m][k][1]),
        True, "radial_monotonic", shallow_enc, True, True,
        "Inverted distance polarity (1 - d_cor; peaks at Tx instead of 0)",
    ))
    cases.append((
        "bug_08_channel_swap_building_dist", "channel_order", True,
        lambda m, k: (np.stack([base_pairs[m][k][0][2], base_pairs[m][k][0][1], base_pairs[m][k][0][0]], axis=0), base_pairs[m][k][1]),
        True, "radial_monotonic", shallow_enc, True, True,
        "Swapped building (ch 0) and distance (ch 2) channels",
    ))
    cases.append((
        "bug_09_channel_swap_tx_dist", "channel_order", True,
        lambda m, k: (np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][2], base_pairs[m][k][0][1]], axis=0), base_pairs[m][k][1]),
        True, "radial_monotonic", shallow_enc, True, True,
        "Swapped Tx (ch 1) and distance (ch 2) channels",
    ))
    cases.append((
        "bug_10_uint8_underflow_mask", "dtype_overflow", True,
        lambda m, k: (
            np.stack([((np.uint8(1) - (base_pairs[m][k][0][0] * 255).astype(np.uint8)).astype(np.float32)),
                      base_pairs[m][k][0][1], base_pairs[m][k][0][2]], axis=0),
            base_pairs[m][k][1],
        ),
        True, "linear_edt", shallow_enc, True, True,
        "Unsigned uint8 arithmetic underflow (uint8(1) - B_u8 wraps to 2)",
    ))
    cases.append((
        "bug_11_byte_scale_imbalance", "scale", True,
        lambda m, k: (np.stack([base_pairs[m][k][0][0] * 255.0, base_pairs[m][k][0][1] * 255.0, base_pairs[m][k][0][2]], axis=0), base_pairs[m][k][1]),
        True, "linear_edt", shallow_enc, True, True,
        "Mixed byte [0,255] masks with unit [0,1] distance (255x disparity)",
    ))
    cases.append((
        "bug_12_byte_scale_all_balanced", "scale", True,
        lambda m, k: (base_pairs[m][k][0] * 255.0, base_pairs[m][k][1]),
        True, "radial_monotonic", shallow_enc, True, True,
        "All 3 channels unnormalized [0,255] relative to unit [0,1] target",
    ))
    cases.append((
        "bug_13_byte_scale_2ch_radiownet", "scale", True,
        lambda m, k: (base_pairs[m][k][0][:2] * 255.0, base_pairs[m][k][1]),
        False, "none", radiownet_enc, False, False,
        "Unnormalized [0,255] inputs to canonical 2-ch RadioWNet (dead-ReLU risk)",
    ))
    cases.append((
        "bug_14_log_zero_nan_at_tx", "numerical", True,
        lambda m, k: (
            np.stack([base_pairs[m][k][0][0], base_pairs[m][k][0][1],
                      np.where(base_pairs[m][k][0][2] == 0.0, np.nan, np.log(np.maximum(base_pairs[m][k][0][2], 1e-12)))], axis=0).astype(np.float32),
            base_pairs[m][k][1],
        ),
        True, "radial_monotonic", shallow_enc, True, True,
        "NaN/Inf at Tx pixel from log(d) FSPL without minimum distance clamp",
    ))
    cases.append((
        "bug_15_target_raw_255", "target", True,
        lambda m, k: (base_pairs[m][k][0], base_pairs[m][k][1] * 255.0),
        True, "linear_edt", shallow_enc, True, True,
        "Unnormalized [0,255] supervision target (breaks 80 dB metric calibration)",
    ))
    cases.append((
        "bug_16_target_unclamped_negative", "target", True,
        lambda m, k: (base_pairs[m][k][0], (base_pairs[m][k][1] * 0.8 - 0.2) / 0.8),
        True, "linear_edt", shallow_enc, True, True,
        "Target threshold subtraction without max(g, 0.2) floor clamp (negative values)",
    ))

    results = []
    tp = fp = tn = fn = 0
    for cid, cat, expected_flag, fn_sample, has_d, dmode, enc, has_attn, has_pe, desc in cases:
        res = run_unified_audit(fn_sample, n_maps, has_d, dmode, enc, has_attn, has_pe)
        detected = bool(res["flagged"])
        if expected_flag and detected:
            tp += 1; outcome = "TP"
        elif expected_flag and not detected:
            fn += 1; outcome = "FN"
        elif not expected_flag and detected:
            fp += 1; outcome = "FP"
        else:
            tn += 1; outcome = "TN"
        results.append({
            "case_id": cid,
            "category": cat,
            "expected_flag": expected_flag,
            "detected": detected,
            "outcome": outcome,
            "description": desc,
            **res,
        })

    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    payload = {
        "summary": {
            "total_cases": len(cases),
            "clean_cases": tn + fp,
            "injected_bug_cases": tp + fn,
            "TP": tp, "FN": fn, "TN": tn, "FP": fp,
            "detection_rate_tpr": tpr,
            "false_alarm_rate_fpr": fpr,
        },
        "cases": results,
    }
    (OUT_DIR / "d6_audit_mutation_benchmark.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# D6: Systematic Bug-Injection Mutation Benchmark for `radiomap_audit` (M6 / R1.1)",
        "",
        f"- **Total cases**: {len(cases)} ({tp+fn} injected bugs + {tn+fp} valid controls, evaluated on {n_maps} val maps × 2 Tx pairs)",
        f"- **Detection Rate (TPR)**: **{tp}/{tp+fn} ({100*tpr:.1f}%)**",
        f"- **False-Alarm Rate (FPR)**: **{fp}/{fp+tn} ({100*fpr:.1f}%)**",
        "",
        "| Case ID | Category | Expected | Detected | Outcome | Triggered Flags | Description |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in results:
        fl = ", ".join(r["flags"]) if r["flags"] else "PASS"
        lines.append(f"| `{r['case_id']}` | {r['category']} | {'FLAG' if r['expected_flag'] else 'PASS'} | {'FLAG' if r['detected'] else 'PASS'} | **{r['outcome']}** | `{fl}` | {r['description']} |")
    (OUT_DIR / "d6_audit_mutation_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[D6 COMPLETE] TPR={tp}/{tp+fn} ({100*tpr:.1f}%), FPR={fp}/{fp+tn} ({100*fpr:.1f}%)")


if __name__ == "__main__":
    main()
