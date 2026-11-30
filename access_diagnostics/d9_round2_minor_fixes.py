"""D9: Round-2 Minor-Revision CPU Verification & Statistical Completion (B2, B3, B5, §3.1).

Computes from frozen checkpoints/CSVs without any retraining:
  1. B5 / B2: 2,000-resample map-clustered paired bootstrap 95% CIs, pooled sample/map win rates,
     and exact seed t-intervals for ALL Table 4 Part B (n=3), Part C (split Byte/Unit + Correct-Zero),
     and Part A (n=5 t-interval cross-check) contrasts.
  2. §3.1(g): Exact C5 >1q (0.392 dB/px) non-flat violation rate strictly on the 200 strided DPM
     validation samples (avoiding mixing 200-sample Table 1 with 8,000-sample Table 7).
  3. B3: Strictly held-out 16-case mutation verification suite (8 unseen defect modes + 8 diverse
     valid negative controls) evaluated on the FROZEN D6 audit function without any threshold edits.

Outputs:
  access_diagnostics/outputs/d9_round2_minor_fixes.json
  access_diagnostics/outputs/d9_round2_minor_fixes.md
"""

from __future__ import annotations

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
from d6_audit_mutation_benchmark import run_unified_audit, H, W, YS, XS  # noqa: E402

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
    t_ci = [round(mean_d - t_crit * se_d, 4), round(mean_d + t_crit * se_d, 4)]

    # 2,000-resample map-clustered paired bootstrap (resampling 99 maps with replacement, shared across A & B & seeds)
    rng = np.random.default_rng(seed)
    n_maps = A.shape[1]
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_maps, size=n_maps)
        # Pooled RMSE per seed on resampled maps, then average across seeds
        rmse_a = np.sqrt(np.mean(A[:, idx], axis=1))
        rmse_b = np.sqrt(np.mean(B[:, idx], axis=1))
        boot_vals[b] = float(np.mean(rmse_a - rmse_b))
    map_ci = [round(float(np.percentile(boot_vals, 2.5)), 4), round(float(np.percentile(boot_vals, 97.5)), 4)]

    return {
        "n_seeds": n_seeds,
        "per_seed": [round(float(x), 4) for x in diffs],
        "mean": round(mean_d, 4),
        "sd": round(sd_d, 4),
        "seed_t_ci95": t_ci,
        "map_boot_ci95": map_ci,
        "sample_win_pct": round(float(np.mean(sample_wins)), 2),
        "map_win_pct": round(float(np.mean(map_wins)), 1),
    }


def compute_c5_exact_200_samples() -> Dict[str, float]:
    """Compute exact raw & quantization-tolerant (>1q = 0.392 dB/px) non-flat GT violation on the 200 strided val samples."""
    ds = ControlledRadioMapDataset(ROOT / "RadioMapSeer", phase="val", preprocess="unit_correct", split_mode="legacy")
    stride = max(len(ds) // 200, 1)
    indices = list(range(0, len(ds), stride))[:200]

    total_out = 0
    flat_zero = 0
    viol_any = 0
    viol_gt1q = 0
    r_rad_sum = 0.0
    eps = 1e-8
    q_step_norm = (100.0 / 255.0) / 80.0  # 1 PNG quantization step in [0,1] y-units (~0.004902)

    for idx in indices:
        x, y, _, _, _ = ds[idx]
        b = x[0].numpy().astype(np.float64)
        d = x[2].numpy().astype(np.float64)
        yt = y[0].numpy().astype(np.float64)

        dx_y = yt[:-1, :-1] - yt[:-1, 1:]
        dy_y = yt[:-1, :-1] - yt[1:, :-1]
        dx_d = d[:-1, :-1] - d[:-1, 1:]
        dy_d = d[:-1, :-1] - d[1:, :-1]
        dx_b = b[:-1, :-1] - b[:-1, 1:]
        dy_b = b[:-1, :-1] - b[1:, :-1]

        d_norm = np.maximum(np.sqrt(dx_d ** 2 + dy_d ** 2), eps)
        proj = (dx_y * dx_d + dy_y * dy_d) / d_norm
        out_mask = (b[:-1, :-1] < 0.5)

        # Flat-zero shadow floor: pixel and its two forward neighbors are all 0
        is_flat0 = out_mask & (yt[:-1, :-1] == 0.0) & (yt[:-1, 1:] == 0.0) & (yt[1:, :-1] == 0.0)
        n_out = int(out_mask.sum())
        n_f0 = int(is_flat0.sum())
        total_out += n_out
        flat_zero += n_f0
        viol_any += int((out_mask & (proj > 0.0)).sum())
        viol_gt1q += int((out_mask & (~is_flat0) & (proj > q_step_norm)).sum())

        w = out_mask.astype(np.float64) * np.exp(-10.0 * np.sqrt(dx_b ** 2 + dy_b ** 2 + eps))
        r_rad_sum += float(np.sum(w * np.maximum(proj, 0.0)) / max(float(np.sum(w)), 1.0))

    nonflat = total_out - flat_zero
    return {
        "n_samples": len(indices),
        "outdoor_edges": total_out,
        "flat_zero_pct": round(100.0 * flat_zero / total_out, 2),
        "any_viol_pct": round(100.0 * viol_any / total_out, 2),
        "gt1q_all_outdoor_pct": round(100.0 * viol_gt1q / total_out, 2),
        "gt1q_nonflat_pct": round(100.0 * viol_gt1q / max(nonflat, 1), 2),
        "mean_r_rad": round(r_rad_sum / len(indices), 5),
    }


def run_heldout_mutation_benchmark() -> Dict[str, object]:
    """Evaluate 16 strictly HELD-OUT cases (8 unseen bugs + 8 diverse valid controls) on FROZEN D6 audit."""
    ds = ControlledRadioMapDataset(ROOT / "RadioMapSeer", phase="val", preprocess="unit_correct", split_mode="legacy")
    # Use maps 12..23 (disjoint from D6's maps 0..11!) and Tx 10 vs 60 (disjoint from D6's 0 vs 40!)
    n_maps = 12
    pairs = []
    for m in range(12, 12 + n_maps):
        xa, ya, _, _, _ = ds[m * ds.num_tx + 10]
        xb, yb, _, _, _ = ds[m * ds.num_tx + 60]
        pairs.append(((xa.numpy().copy(), ya.numpy().copy()), (xb.numpy().copy(), yb.numpy().copy())))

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
                                 (np.sqrt((YS - get_rc(pairs[m][k][0])[0])**2 + (XS - get_rc(pairs[m][k][0])[1])**2) / (255.0 * math.sqrt(2.0))).astype(np.float32)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Valid unit EDT normalized by exact corner-to-corner 255*sqrt(2)=360.62"),
        ("ho_clean_02_log10_dist", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1],
                                 (np.log10(1.0 + np.sqrt((YS - get_rc(pairs[m][k][0])[0])**2 + (XS - get_rc(pairs[m][k][0])[1])**2)) / math.log10(1.0 + DISTANCE_SCALE)).astype(np.float32)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Valid base-10 log-distance channel log10(1+d)/log10(1+362)"),
        ("ho_clean_03_fspl_5p9_dmin2m", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], make_fspl(*get_rc(pairs[m][k][0]), 5.9, 2.0)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", radiownet_enc, False, False,
         "Valid 5.9 GHz FSPL prior with d_min=2m reference clamp"),
        ("ho_clean_04_fspl_2p4_dmin1m", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], make_fspl(*get_rc(pairs[m][k][0]), 2.4, 1.0)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Valid 2.4 GHz FSPL prior with d_min=1m clamp + PE-grounded hybrid"),
        ("ho_clean_05_sqrt_dist", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.sqrt(pairs[m][k][0][2]).astype(np.float32)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Valid concave sqrt-distance monotonic encoding"),
        ("ho_clean_06_radiownet_3ch_edt", "clean", False,
         lambda m, k: pairs[m][k],
         True, "linear_edt", radiownet_enc, False, False,
         "Valid 3-ch RadioWNet with linear unit EDT"),
        ("ho_clean_07_local_cnn_unit_edt", "clean", False,
         lambda m, k: pairs[m][k],
         True, "linear_edt", shallow_enc, False, False,
         "Valid 3-ch local CNN (no attention) with linear unit EDT"),
        ("ho_clean_08_pe_hybrid_zero_ok", "clean", False,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.zeros((H, W), dtype=np.float32)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Valid PE-grounded hybrid with intentionally zeroed distance channel (WARN only, not FLAG)"),

        # --- 8 UNSEEN HELD-OUT INJECTED BUGS ---
        ("ho_bug_01_rot90_distance", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.rot90(pairs[m][k][0][2]).copy()], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Unseen bug: 90-degree rotated distance channel relative to building/Tx"),
        ("ho_bug_02_fliplr_distance", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.fliplr(pairs[m][k][0][2]).copy()], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Unseen bug: horizontal flip on distance channel"),
        ("ho_bug_03_constant_half_dist", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], np.full((H, W), 0.5, dtype=np.float32)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Unseen bug: constant non-zero 0.5 distance channel (Tx-independent)"),
        ("ho_bug_04_tx_byte_only_imbal", "scale", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1] * 255.0, pairs[m][k][0][2]], axis=0), pairs[m][k][1]),
         True, "linear_edt", shallow_enc, True, True,
         "Unseen bug: only Tx channel left in [0,255] while B and D are unit-scaled"),
        ("ho_bug_05_empty_tx_mask", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], np.zeros((H, W), dtype=np.float32), pairs[m][k][0][2]], axis=0), pairs[m][k][1]),
         True, "linear_edt", shallow_enc, True, True,
         "Unseen bug: missing/all-zero Tx indicator mask"),
        ("ho_bug_06_negative_dist_shift", "numerical", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], pairs[m][k][0][2] - 0.1], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Unseen bug: negative offset (-0.1) in distance channel"),
        ("ho_bug_07_target_inf_corrupt", "target", True,
         lambda m, k: (pairs[m][k][0], np.where(pairs[m][k][1] > 0.9, np.inf, pairs[m][k][1]).astype(np.float32)),
         True, "linear_edt", shallow_enc, True, True,
         "Unseen bug: Inf corruption in high-gain target pixels"),
        ("ho_bug_08_wrong_norm_256_strict", "geometry", True,
         lambda m, k: (np.stack([pairs[m][k][0][0], pairs[m][k][0][1], pairs[m][k][0][2] * (362.0 / 256.0)], axis=0), pairs[m][k][1]),
         True, "radial_monotonic", shallow_enc, True, True,
         "Boundary check: d/256 exceeds unit bound (>1.05; triggers C1_DISTANCE_NORM_OUT_OF_RANGE)"),
    ]

    rows = []
    tp = fp = tn = fn = 0
    for cid, cat, exp, fn_s, hd, dm, enc, ha, hp, desc in cases:
        res = run_unified_audit(fn_s, n_maps, hd, dm, enc, ha, hp)
        det = bool(res["flagged"])
        if exp and det: tp += 1; out = "TP"
        elif exp and not det: fn += 1; out = "FN"
        elif not exp and det: fp += 1; out = "FP"
        else: tn += 1; out = "TN"
        rows.append({"case_id": cid, "category": cat, "expected": exp, "detected": det, "outcome": out, "flags": res["flags"], "desc": desc})

    return {
        "n_maps": n_maps,
        "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        "tpr": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "cases": rows,
    }


def main() -> None:
    s3 = (42, 123, 3407)
    s5 = (42, 123, 3407, 7, 2024)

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
    p_r2_2 = [P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{s}/test_per_sample.csv" for s in s3]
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
        # Table 4 Part B (all 11 rows + LOS-gated vs lam0)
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
        # Table 4 Part C split rows + B2 harmonized Local CNN Correct - Zero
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
            "mean": round(mu, 4), "sd": round(sd, 4),
            "t_ci95_df4": [round(mu - t_crit_5 * se, 4), round(mu + t_crit_5 * se, 4)],
            "hier_ci95": c["hier_seed_map_ci95"],
        }

    c5_200 = compute_c5_exact_200_samples()
    heldout = run_heldout_mutation_benchmark()

    out = {
        "part_b_and_c_contrasts": contrasts,
        "n5_t_interval_crosscheck": n5_t_checks,
        "c5_exact_200_val_samples": c5_200,
        "heldout_16case_mutation": heldout,
    }
    (DIAG / "d9_round2_minor_fixes.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md = ["# D9: Round-2 Minor-Revision Verification (B2, B3, B5, §3.1)", "", "## 1. Part B & C Map-Clustered 95% CIs, Seed t-CIs, and Win Rates"]
    md.append("| Contrast | n | Mean ± SD | Map Boot 95% CI | Seed t 95% CI | Sample Win % | Map Win % |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k, v in contrasts.items():
        md.append(f"| `{k}` | {v['n_seeds']} | {v['mean']:+.3f} ± {v['sd']:.3f} | [{v['map_boot_ci95'][0]:+.3f}, {v['map_boot_ci95'][1]:+.3f}] | [{v['seed_t_ci95'][0]:+.3f}, {v['seed_t_ci95'][1]:+.3f}] | {v['sample_win_pct']:.2f}% | {v['map_win_pct']:.1f}% |")
    md.append("")
    md.append("## 2. Part A (n=5) Seed t-Interval Cross-Check (df=4)")
    for k, v in n5_t_checks.items():
        md.append(f"- `{k}`: mean `{v['mean']:+.3f} ± {v['sd']:.3f}` | t-CI `[{v['t_ci95_df4'][0]:+.3f}, {v['t_ci95_df4'][1]:+.3f}]` | Hier CI `[{v['hier_ci95'][0]:+.3f}, {v['hier_ci95'][1]:+.3f}]`")
    md.append("")
    md.append("## 3. Exact C5 Audit on 200 Strided DPM Validation Samples (§3.1g)")
    md.append(f"- `n_samples={c5_200['n_samples']}`, `flat_zero={c5_200['flat_zero_pct']}%`, `any_viol={c5_200['any_viol_pct']}%`, `gt1q_nonflat={c5_200['gt1q_nonflat_pct']}%`, `gt1q_all_out={c5_200['gt1q_all_outdoor_pct']}%`, `mean_r_rad={c5_200['mean_r_rad']}`")
    md.append("")
    md.append(f"## 4. Strictly Held-Out 16-Case Mutation Suite (Frozen D6 Thresholds; Maps 12..23, Tx 10/60)")
    md.append(f"- **TPR = {heldout['TP']}/{heldout['TP']+heldout['FN']} ({100*heldout['tpr']:.1f}%)**, **FPR = {heldout['FP']}/{heldout['FP']+heldout['TN']} ({100*heldout['fpr']:.1f}%)**")
    for r in heldout["cases"]:
        md.append(f"  - `{r['case_id']}` -> **{r['outcome']}** (`{', '.join(r['flags']) if r['flags'] else 'PASS'}`): {r['desc']}")

    (DIAG / "d9_round2_minor_fixes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
