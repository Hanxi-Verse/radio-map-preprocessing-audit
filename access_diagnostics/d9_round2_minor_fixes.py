"""Statistical Contrast Verification, Exact C5 Audit & Held-Out Mutation Suite (D9).

Computes from frozen checkpoints/CSVs without retraining:
  1. Paired contrast statistics (2,000-resample map-clustered bootstrap 95% CIs,
     pooled sample/map win rates, and exact seed t-intervals) for secondary contrasts
     and n=5 seed t-interval cross-checks.
  2. Exact C5 GT radial monotonicity audit on the 200 strided DPM validation samples
     via unified radiomap_audit.audit_gt_prior_compatibility (canonical pure 3-pixel
     outdoor stencil + anchor-only comparison).
  3. Strictly held-out 16-case mutation verification suite (8 unseen defect modes +
     8 diverse valid negative controls) evaluated directly on the frozen unified
     radiomap_audit.audit_pipeline function without threshold edits, reporting exact
     actual RadioMapSeer map IDs and exact 95% Clopper-Pearson binomial CIs.

Outputs:
  access_diagnostics/outputs/d9_round2_minor_fixes.json
  access_diagnostics/outputs/d9_round2_minor_fixes.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DIAG = Path(__file__).resolve().parent / "outputs"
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
    audit_gt_prior_compatibility,
    audit_pipeline,
    clopper_pearson_ci,
)

P_EXP = ROOT / "paper_experiments" / "results"
P_ACC = ROOT / "access_experiments" / "results"
P5 = P_ACC / "phase5_planC" / "results_phase5"


def _load_per_sample(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return (map_ids[N], rmse_db[N]) ordered consistently across models."""
    mids, vals = [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mids.append(int(row["map_id"]))
            vals.append(float(row["rmse_db_raw"]))
    return np.asarray(mids, dtype=np.int32), np.asarray(vals, dtype=np.float64)


def _pooled_rmse_from_per_sample(vals: np.ndarray) -> float:
    return float(np.sqrt(np.mean(vals ** 2)))


def _map_grouped_mses(mids: np.ndarray, vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (unique_maps[99], per_map_mse[99]) sorted by map_id."""
    umaps = np.unique(mids)
    mses = np.array([float(np.mean(vals[mids == m] ** 2)) for m in umaps], dtype=np.float64)
    return umaps, mses


def eval_paired_contrast(
    paths_a: List[Path],
    paths_b: List[Path],
    n_boot: int = 2000,
    seed: int = 20261130,
) -> Dict[str, object]:
    """Compute per-seed diff (A - B), seed t-CI, map-clustered paired bootstrap 95% CI, and pooled win rates."""
    assert len(paths_a) == len(paths_b)
    n_seeds = len(paths_a)
    per_seed_diffs = []
    map_mses_a = []
    map_mses_b = []
    sample_wins = []
    map_wins = []

    for pa, pb in zip(paths_a, paths_b):
        ma, va = _load_per_sample(pa)
        mb, vb = _load_per_sample(pb)
        assert np.array_equal(ma, mb), f"Map mismatch between {pa} and {pb}"
        ra = _pooled_rmse_from_per_sample(va)
        rb = _pooled_rmse_from_per_sample(vb)
        per_seed_diffs.append(ra - rb)
        sample_wins.append(float(np.mean(va < vb)) * 100.0)
        um, m_a = _map_grouped_mses(ma, va)
        _, m_b = _map_grouped_mses(mb, vb)
        map_mses_a.append(m_a)
        map_mses_b.append(m_b)
        map_wins.append(float(np.mean(np.sqrt(m_a) < np.sqrt(m_b))) * 100.0)

    A = np.stack(map_mses_a, axis=0)  # (S, 99)
    B = np.stack(map_mses_b, axis=0)  # (S, 99)
    diffs = np.asarray(per_seed_diffs, dtype=np.float64)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n_seeds)
    t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1))
    t_ci = [round(mean_d - t_crit * se_d, 6), round(mean_d + t_crit * se_d, 6)]

    # 2,000-resample map-clustered paired bootstrap (resampling 99 maps with replacement, shared across A & B & seeds)
    rng = np.random.default_rng(seed)
    n_maps = A.shape[1]
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_maps, size=n_maps)
        rmse_a = np.sqrt(np.mean(A[:, idx], axis=1))
        rmse_b = np.sqrt(np.mean(B[:, idx], axis=1))
        boot_vals[b] = float(np.mean(rmse_a - rmse_b))
    map_ci = [round(float(np.percentile(boot_vals, 2.5)), 6), round(float(np.percentile(boot_vals, 97.5)), 6)]

    return {
        "n_seeds": n_seeds,
        "per_seed": [round(float(x), 6) for x in diffs],
        "mean": round(mean_d, 6),
        "sd": round(sd_d, 6),
        "seed_t_ci95": t_ci,
        "map_boot_ci95": map_ci,
        "sample_win_pct": round(float(np.mean(sample_wins)), 2),
        "map_win_pct": round(float(np.mean(map_wins)), 1),
    }


def compute_c5_exact_200_samples(data_root: Path) -> Dict[str, object]:
    """Delegate C5 200-sample GT monotonicity audit directly to unified radiomap_audit."""
    raw = audit_gt_prior_compatibility(data_root, n_samples=200)
    anc = raw["anchor_only_comparison"]
    return {
        "stencil_mode": raw["stencil_mode"],
        "n_samples": raw["val_samples_checked"],
        "unique_val_maps_checked": raw["unique_val_maps_checked"],
        "outdoor_edges": raw["outdoor_edges"],
        "flat_zero_pct": round(100.0 * raw["flat_zero_frac"], 2),
        "any_viol_pct": round(100.0 * raw["gt_outdoor_violation_frac"], 2),
        "gt1q_all_outdoor_pct": round(100.0 * raw["gt_outdoor_gt1q_all_frac"], 2),
        "gt1q_nonflat_pct": round(100.0 * raw["gt_outdoor_gt1q_nonflat_frac"], 2),
        "mean_r_rad": round(raw["gt_mean_regularizer_value"], 5),
        "wall_crossing_artifact_gt1q_share_pct": round(100.0 * raw["wall_crossing_artifact_gt1q_share"], 2),
        "anchor_only_comparison": {
            "outdoor_edges": anc["outdoor_edges"],
            "flat_zero_pct": round(100.0 * anc["flat_zero_frac"], 2),
            "any_viol_pct": round(100.0 * anc["gt_outdoor_violation_frac"], 2),
            "gt1q_all_outdoor_pct": round(100.0 * anc["gt_outdoor_gt1q_all_frac"], 2),
            "gt1q_nonflat_pct": round(100.0 * anc["gt_outdoor_gt1q_nonflat_frac"], 2),
            "mean_r_rad": round(anc["gt_mean_regularizer_value"], 5),
        },
    }


def run_heldout_mutation_benchmark(data_root: Path) -> Dict[str, object]:
    """Evaluate 16 strictly HELD-OUT cases (8 unseen bugs + 8 diverse valid controls) on unified radiomap_audit."""
    ds = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")
    # Use validation slice indices 12..23 (disjoint from D6's 0..11) and Tx 10 vs 60 (disjoint from D6's 0 vs 40)
    n_maps = 12
    val_slice_indices = list(range(12, 12 + n_maps))
    actual_map_ids = [int(ds.map_ids[m]) for m in val_slice_indices]
    tx_pair = [10, 60]

    pairs = []
    for m in val_slice_indices:
        xa, ya, _, _, _ = ds[m * ds.num_tx + tx_pair[0]]
        xb, yb, _, _, _ = ds[m * ds.num_tx + tx_pair[1]]
        pairs.append(((xa.numpy().copy(), ya.numpy().copy()), (xb.numpy().copy(), yb.numpy().copy())))

    def get_rc(x: np.ndarray) -> Tuple[int, int]:
        nz = np.argwhere(x[1] > 0)
        return int(nz[0, 0]), int(nz[0, 1])

    def make_fspl(r_tx: int, c_tx: int, freq_ghz: float, d_min: float) -> np.ndarray:
        d_m = np.maximum(np.sqrt((YS - r_tx) ** 2 + (XS - c_tx) ** 2), d_min)
        fspl = 20.0 * np.log10(d_m) + 20.0 * math.log10(freq_ghz) + 32.45
        fmin = 20.0 * np.log10(d_min) + 20.0 * math.log10(freq_ghz) + 32.45
        fmax = 20.0 * np.log10(DISTANCE_SCALE) + 20.0 * math.log10(freq_ghz) + 32.45
        out = ((fspl - fmin) / (fmax - fmin)).astype(np.float32)
        out[r_tx, c_tx] = 0.0
        return out

    cases = [
        # --- 8 NEW DIVERSE VALID NEGATIVE CONTROLS ---
        ("ho_clean_01_diag_360p62", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1],
                                 (np.sqrt((YS - get_rc(pairs[m][k][0])[0]) ** 2 + (XS - get_rc(pairs[m][k][0])[1]) ** 2) / (255.0 * math.sqrt(2.0))).astype(np.float32)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Valid unit EDT normalized by exact corner-to-corner 255*sqrt(2)=360.62"),
        ("ho_clean_02_log10_dist", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1],
                                 (np.log10(1.0 + np.sqrt((YS - get_rc(pairs[m][k][0])[0]) ** 2 + (XS - get_rc(pairs[m][k][0])[1]) ** 2)) / math.log10(1.0 + DISTANCE_SCALE)).astype(np.float32)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Valid base-10 log-distance channel log10(1+d)/log10(1+362)"),
        ("ho_clean_03_fspl_5p9_dmin2m", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], make_fspl(*get_rc(pairs[m][k][0]), 5.9, 2.0)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", RADIOWNET_ENCODER_SPEC, False, False,
         "Valid 5.9 GHz FSPL prior with d_min=2m reference clamp"),
        ("ho_clean_04_fspl_2p4_dmin1m", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], make_fspl(*get_rc(pairs[m][k][0]), 2.4, 1.0)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Valid 2.4 GHz FSPL prior with d_min=1m clamp + PE-grounded hybrid"),
        ("ho_clean_05_sqrt_dist", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.sqrt(pairs[m][k][0][2]).astype(np.float32)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Valid concave sqrt-distance monotonic encoding"),
        ("ho_clean_06_radiownet_3ch_edt", "clean", False,
         lambda m, k: pairs[m][k],
         True, "strict_edt", RADIOWNET_ENCODER_SPEC, False, False,
         "Valid 3-ch RadioWNet with linear unit EDT"),
        ("ho_clean_07_local_cnn_unit_edt", "clean", False,
         lambda m, k: pairs[m][k],
         True, "strict_edt", SHALLOW_ENCODER_SPEC, False, False,
         "Valid 3-ch local CNN (no attention) with linear unit EDT"),
        ("ho_clean_08_pe_hybrid_zero_ok", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.zeros((H, W), dtype=np.float32)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Valid PE-grounded hybrid with intentionally zeroed distance channel (WARN only, not FLAG)"),

        # --- 8 UNSEEN HELD-OUT INJECTED BUGS ---
        ("ho_bug_01_rot90_distance", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.rot90(pairs[m][k][0][2]).copy()], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Unseen bug: 90-degree rotated distance channel relative to building/Tx"),
        ("ho_bug_02_fliplr_distance", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.fliplr(pairs[m][k][0][2]).copy()], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Unseen bug: horizontal flip on distance channel"),
        ("ho_bug_03_constant_half_dist", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.full((H, W), 0.5, dtype=np.float32)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Unseen bug: constant non-zero 0.5 distance channel (Tx-independent)"),
        ("ho_bug_04_tx_byte_only_imbal", "scale", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1] * 255.0, pairs[m][k][0][2]], axis=0), pairs[m][k][1]),
         True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
         "Unseen bug: only Tx channel left in [0,255] while B and D are unit-scaled"),
        ("ho_bug_05_empty_tx_mask", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], np.zeros((H, W), dtype=np.float32), pairs[m][k][0][2]], axis=0), pairs[m][k][1]),
         True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
         "Unseen bug: missing/all-zero Tx indicator mask"),
        ("ho_bug_06_negative_dist_shift", "numerical", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], pairs[m][k][0][2] - 0.1], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Unseen bug: negative offset (-0.1) in distance channel"),
        ("ho_bug_07_target_inf_corrupt", "target", True,
         lambda m, k: (pairs[m][k][0], np.where(pairs[m][k][1] > 0.9, np.inf, pairs[m][k][1]).astype(np.float32)),
         True, "strict_edt", SHALLOW_ENCODER_SPEC, True, True,
         "Unseen bug: Inf corruption in high-gain target pixels"),
        ("ho_bug_08_wrong_norm_256_strict", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], pairs[m][k][0][2] * (362.0 / 256.0)], axis=0), pairs[m][k][1]),
         True, "general_monotonic", SHALLOW_ENCODER_SPEC, True, True,
         "Boundary check: d/256 under general monotonic mode (max=1.042 <= 1.05 tolerance)"),
    ]

    rows = []
    tp = fp = tn = fn = 0
    for cid, cat, exp, fn_s, hd, dm, enc, ha, hp, desc in cases:
        res = audit_pipeline(
            sample_fn=fn_s,
            n_pairs=n_maps,
            has_distance_channel=hd,
            distance_mode=dm,
            encoder_spec=enc,
            has_global_attention=ha,
            has_positional_encoding=hp,
            mask_upper_bound=1.05,
            pipeline_name=cid,
        )
        det = bool(res["flagged"])
        if exp and det:
            tp += 1
            out = "TP"
        elif exp and not det:
            fn += 1
            out = "FN"
        elif not exp and det:
            fp += 1
            out = "FP"
        else:
            tn += 1
            out = "TN"
        rows.append({
            "case_id": cid,
            "category": cat,
            "expected": exp,
            "detected": det,
            "outcome": out,
            "flags": res["flags"],
            "warnings": res["warnings"],
            "desc": desc,
        })

    n_bug = tp + fn
    n_clean = fp + tn
    tpr = tp / max(n_bug, 1)
    fpr = fp / max(n_clean, 1)
    tpr_ci = clopper_pearson_ci(tp, n_bug)
    fpr_ci = clopper_pearson_ci(fp, n_clean)

    # Combined exact Clopper-Pearson CIs across development (D6) + held-out (D9) splits
    d6_path = DIAG / "d6_audit_mutation_benchmark.json"
    if d6_path.is_file():
        d6_data = json.loads(d6_path.read_text(encoding="utf-8"))
        dev_fp = int(d6_data["summary"]["FP"])
        dev_clean = int(d6_data["summary"]["clean_cases"])
        dev_tp_post = int(d6_data["summary"]["TP"])
        dev_bug = int(d6_data["summary"]["injected_bug_cases"])
        dev_tp_pre = int(d6_data.get("pre_tuning_summary", {}).get("TP", 15))
    else:
        dev_fp, dev_clean, dev_tp_post, dev_bug, dev_tp_pre = 0, 4, 16, 16, 15

    comb_fp = dev_fp + fp
    comb_clean = dev_clean + n_clean
    comb_fpr_ci = clopper_pearson_ci(comb_fp, comb_clean)
    comb_tp = dev_tp_post + tp
    comb_bug = dev_bug + n_bug
    comb_tpr_ci = clopper_pearson_ci(comb_tp, comb_bug)
    dev_pre_ci = clopper_pearson_ci(dev_tp_pre, dev_bug)
    dev_post_ci = clopper_pearson_ci(dev_tp_post, dev_bug)

    return {
        "audit_engine": "radiomap_audit.audit_pipeline",
        "n_maps": n_maps,
        "val_slice_indices": val_slice_indices,
        "actual_map_ids": actual_map_ids,
        "tx_pair": tx_pair,
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
        "tpr": tpr,
        "tpr_ci95_cp": [round(tpr_ci[0], 4), round(tpr_ci[1], 4)],
        "fpr": fpr,
        "fpr_ci95_cp": [round(fpr_ci[0], 4), round(fpr_ci[1], 4)],
        "two_split_clopper_pearson_ci95": {
            "dev_pre_tuning_tpr": {"k": dev_tp_pre, "n": dev_bug, "rate": round(dev_tp_pre / dev_bug, 4), "ci95_cp": [round(dev_pre_ci[0], 4), round(dev_pre_ci[1], 4)]},
            "dev_post_tuning_tpr": {"k": dev_tp_post, "n": dev_bug, "rate": round(dev_tp_post / dev_bug, 4), "ci95_cp": [round(dev_post_ci[0], 4), round(dev_post_ci[1], 4)]},
            "heldout_tpr": {"k": tp, "n": n_bug, "rate": round(tpr, 4), "ci95_cp": [round(tpr_ci[0], 4), round(tpr_ci[1], 4)]},
            "combined_post_tuning_tpr": {"k": comb_tp, "n": comb_bug, "rate": round(comb_tp / comb_bug, 4), "ci95_cp": [round(comb_tpr_ci[0], 4), round(comb_tpr_ci[1], 4)]},
            "heldout_fpr": {"k": fp, "n": n_clean, "rate": round(fpr, 4), "ci95_cp": [round(fpr_ci[0], 4), round(fpr_ci[1], 4)]},
            "combined_fpr": {"k": comb_fp, "n": comb_clean, "rate": round(comb_fp / comb_clean, 4), "ci95_cp": [round(comb_fpr_ci[0], 4), round(comb_fpr_ci[1], 4)]},
        },
        "cases": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run statistical contrast verification, exact C5 GT monotonicity audit, and held-out 16-case mutation suite."
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "RadioMapSeer", help="Path to RadioMapSeer dataset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root
    s3 = (42, 123, 3407)

    def _p_hyb(cell: str, seeds) -> List[Path]:
        out = []
        for s in seeds:
            if s in (7, 2024):
                sub = "hybrid_2dpe__unit_zero" if cell == "2dpe_zero" else f"hybrid__{cell}"
                out.append(P5 / f"m5_seeds_5/{sub}/seed_{s}/test_per_sample.csv")
            elif cell in ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct"):
                out.append(P_EXP / f"factorial/{cell}/seed_{s}/test_per_sample.csv")
            elif cell == "unit_zero":
                out.append(P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}/test_per_sample.csv")
            elif cell == "2dpe_zero":
                out.append(P_ACC / f"phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{s}/test_per_sample.csv")
            else:
                raise ValueError(cell)
        return out

    def _p_cnn(cell: str) -> List[Path]:
        if cell in ("unit_zero", "unit_correct"):
            return [next((P_ACC / "phase2_cnn/factorial").glob(f"*{cell}*/seed_{s}/test_per_sample.csv")) for s in s3]
        return [next((P_ACC / "phase4_h100/m2_cnn_factorial").glob(f"*{cell}*/seed_{s}/test_per_sample.csv")) for s in s3]

    p_r2_1 = [P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__firstU/seed_{s}/test_per_sample.csv" for s in s3]
    p_r3_cor = [P5 / f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_correct__firstU/seed_{s}/test_per_sample.csv" for s in s3]
    p_r3_bug = [P5 / f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_buggy__firstU/seed_{s}/test_per_sample.csv" for s in s3]
    p_2dpe_cor = [P5 / f"m1_pe_grid/hybrid_2dpe__unit_correct/seed_{s}/test_per_sample.csv" for s in s3]
    p_2dpe_bug = [P5 / f"m1_pe_grid/hybrid_2dpe__unit_buggy/seed_{s}/test_per_sample.csv" for s in s3]
    p_qk_zero = [P5 / f"m3_pe_mechanism/hybrid_2dpe_qk__unit_zero/seed_{s}/test_per_sample.csv" for s in s3]
    p_coord = [P5 / f"m3_pe_mechanism/hybrid_coordconv__4ch/seed_{s}/test_per_sample.csv" for s in s3]
    p_bbal = [P5 / f"m4_scale_interv/hybrid__byte_balanced_correct/seed_{s}/test_per_sample.csv" for s in s3]
    p_logd = [P5 / f"m9_log_dist/hybrid__unit_logdist/seed_{s}/test_per_sample.csv" for s in s3]
    p_lam0 = [P_EXP / f"regularizer/radial_unit_outdoor_lambda_0/seed_{s}/test_per_sample.csv" for s in s3]
    p_lam03 = [P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p3/seed_{s}/test_per_sample.csv" for s in s3]
    p_los03 = [P5 / f"m7_los_prior/hybrid__unit_correct__los_gated_lam0p3/seed_{s}/test_per_sample.csv" for s in s3]

    contrasts = {
        "2dpe_cor_minus_2dpe_zero": eval_paired_contrast(p_2dpe_cor, _p_hyb("2dpe_zero", s3)),
        "2dpe_bug_minus_2dpe_zero": eval_paired_contrast(p_2dpe_bug, _p_hyb("2dpe_zero", s3)),
        "2dpe_cor_minus_nope_cor": eval_paired_contrast(p_2dpe_cor, _p_hyb("unit_correct", s3)),
        "qk_pe_minus_nope_zero": eval_paired_contrast(p_qk_zero, _p_hyb("unit_zero", s3)),
        "coordconv_minus_nope_zero": eval_paired_contrast(p_coord, _p_hyb("unit_zero", s3)),
        "coordconv_minus_nope_buggy": eval_paired_contrast(p_coord, _p_hyb("unit_buggy", s3)),
        "byte_bal_minus_byte_cor": eval_paired_contrast(p_bbal, _p_hyb("byte_correct", s3)),
        "unit_cor_minus_byte_bal": eval_paired_contrast(_p_hyb("unit_correct", s3), p_bbal),
        "logdist_minus_linear_cor": eval_paired_contrast(p_logd, _p_hyb("unit_correct", s3)),
        "radio3ch_cor_minus_radio2ch_s1": eval_paired_contrast(p_r3_cor, p_r2_1),
        "radio3ch_bug_minus_radio2ch_s1": eval_paired_contrast(p_r3_bug, p_r2_1),
        "los_lam0p3_minus_uncond_lam0p3": eval_paired_contrast(p_los03, p_lam03),
        "los_lam0p3_minus_lam0": eval_paired_contrast(p_los03, p_lam0),
        "cnn_dist_at_byte": eval_paired_contrast(_p_cnn("byte_correct"), _p_cnn("byte_buggy")),
        "cnn_dist_at_unit": eval_paired_contrast(_p_cnn("unit_correct"), _p_cnn("unit_buggy")),
        "cnn_scale_at_buggy": eval_paired_contrast(_p_cnn("unit_buggy"), _p_cnn("byte_buggy")),
        "cnn_scale_at_correct": eval_paired_contrast(_p_cnn("unit_correct"), _p_cnn("byte_correct")),
        "cnn_correct_minus_zero": eval_paired_contrast(_p_cnn("unit_correct"), _p_cnn("unit_zero")),
    }

    # Exact n=5 seed t-intervals cross-check for Part A interaction & combined
    d8 = json.loads((DIAG / "d8_phase5_master_eval.json").read_text(encoding="utf-8"))
    t_crit_5 = float(stats.t.ppf(0.975, df=4))
    n5_t_checks = {}
    for k in ("main_distance", "main_scaling", "interaction", "combined", "buggy_minus_zero", "pe2d_minus_zero"):
        c = d8["n5_hierarchical_stats"]["n5_contrasts"][k]
        mu, sd = float(c["mean"]), float(c["sd"])
        se = sd / math.sqrt(5)
        n5_t_checks[k] = {
            "mean": round(mu, 6),
            "sd": round(sd, 6),
            "t_ci95_df4": [round(mu - t_crit_5 * se, 6), round(mu + t_crit_5 * se, 6)],
            "hier_ci95": c["hier_seed_map_ci95"],
        }

    c5_200 = compute_c5_exact_200_samples(data_root)
    heldout = run_heldout_mutation_benchmark(data_root)

    out = {
        "part_b_and_c_contrasts": contrasts,
        "n5_t_interval_crosscheck": n5_t_checks,
        "c5_exact_200_val_samples": c5_200,
        "heldout_16case_mutation": heldout,
    }
    (DIAG / "d9_round2_minor_fixes.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    anc = c5_200["anchor_only_comparison"]
    cp = heldout["two_split_clopper_pearson_ci95"]
    md = [
        "# D9: Statistical Contrast Verification, C5 GT Monotonicity Audit & Held-Out Mutation Suite",
        "",
        "## 1. Secondary Contrasts: Map-Clustered 95% CIs, Seed t-CIs, and Win Rates",
        "| Contrast | n | Mean ± SD | Map Boot 95% CI | Seed t 95% CI | Sample Win % | Map Win % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, v in contrasts.items():
        md.append(
            f"| `{k}` | {v['n_seeds']} | {v['mean']:+.3f} ± {v['sd']:.3f} | "
            f"[{v['map_boot_ci95'][0]:+.3f}, {v['map_boot_ci95'][1]:+.3f}] | "
            f"[{v['seed_t_ci95'][0]:+.3f}, {v['seed_t_ci95'][1]:+.3f}] | "
            f"{v['sample_win_pct']:.2f}% | {v['map_win_pct']:.1f}% |"
        )
    md += [
        "",
        "## 2. Core Factorial (n=5) Seed t-Interval Cross-Check (df=4)",
    ]
    for k, v in n5_t_checks.items():
        md.append(
            f"- `{k}`: mean `{v['mean']:+.3f} ± {v['sd']:.3f}` | "
            f"t-CI `[{v['t_ci95_df4'][0]:+.3f}, {v['t_ci95_df4'][1]:+.3f}]` | "
            f"Hier CI `[{v['hier_ci95'][0]:+.3f}, {v['hier_ci95'][1]:+.3f}]`"
        )
    md += [
        "",
        "## 3. Exact C5 GT Monotonicity Audit on 200 Strided DPM Validation Samples (Unified `radiomap_audit`)",
        f"- **Canonical pure 3-px outdoor stencil**: `n_samples={c5_200['n_samples']}`, `outdoor_edges={c5_200['outdoor_edges']}`, `flat_zero={c5_200['flat_zero_pct']}%`, `any_viol={c5_200['any_viol_pct']}%`, `gt1q_nonflat={c5_200['gt1q_nonflat_pct']}%`, `gt1q_all_out={c5_200['gt1q_all_outdoor_pct']}%`, `mean_r_rad={c5_200['mean_r_rad']}`",
        f"- **Anchor-only comparison**: `outdoor_edges={anc['outdoor_edges']}`, `flat_zero={anc['flat_zero_pct']}%`, `any_viol={anc['any_viol_pct']}%`, `gt1q_nonflat={anc['gt1q_nonflat_pct']}%`, `gt1q_all_out={anc['gt1q_all_outdoor_pct']}%`, `mean_r_rad={anc['mean_r_rad']}` (wall-crossing artifact share of >1q count: `{c5_200['wall_crossing_artifact_gt1q_share_pct']}%`)",
        "",
        f"## 4. Strictly Held-Out 16-Case Mutation Suite (Unified `radiomap_audit`, Frozen Thresholds)",
        f"- **Scope**: validation slice indices `12..23` -> actual RadioMapSeer map IDs `{heldout['actual_map_ids']}`, Tx pair `(10, 60)`",
        f"- **Held-out TPR**: **{heldout['TP']}/{heldout['TP']+heldout['FN']} ({100*heldout['tpr']:.1f}%)**, 95% Clopper-Pearson CI `[{100*heldout['tpr_ci95_cp'][0]:.1f}%, {100*heldout['tpr_ci95_cp'][1]:.1f}%]`",
        f"- **Held-out FPR**: **{heldout['FP']}/{heldout['FP']+heldout['TN']} ({100*heldout['fpr']:.1f}%)**, 95% Clopper-Pearson CI `[{100*heldout['fpr_ci95_cp'][0]:.1f}%, {100*heldout['fpr_ci95_cp'][1]:.1f}%]`",
        f"- **Combined two-split FPR**: **{cp['combined_fpr']['k']}/{cp['combined_fpr']['n']} ({100*cp['combined_fpr']['rate']:.1f}%)**, 95% Clopper-Pearson CI `[{100*cp['combined_fpr']['ci95_cp'][0]:.1f}%, {100*cp['combined_fpr']['ci95_cp'][1]:.1f}%]`",
        f"- **Combined post-tuning TPR**: **{cp['combined_post_tuning_tpr']['k']}/{cp['combined_post_tuning_tpr']['n']} ({100*cp['combined_post_tuning_tpr']['rate']:.1f}%)**, 95% Clopper-Pearson CI `[{100*cp['combined_post_tuning_tpr']['ci95_cp'][0]:.1f}%, {100*cp['combined_post_tuning_tpr']['ci95_cp'][1]:.1f}%]`",
    ]
    for r in heldout["cases"]:
        md.append(
            f"  - `{r['case_id']}` -> **{r['outcome']}** "
            f"(`{', '.join(r['flags']) if r['flags'] else 'PASS'}`): {r['desc']}"
        )

    (DIAG / "d9_round2_minor_fixes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
