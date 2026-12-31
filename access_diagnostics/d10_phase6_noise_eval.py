"""D10: Phase 6 Distance-Channel Gaussian Noise Robustness Evaluation & CIs.

Combines:
  - sigma = 0.00 matched n=3 seeds {42, 123, 3407} from Phase 0 (Hybrid No-PE Unit+Correct)
    and Phase 5 (Hybrid Full 2D-PE Unit+Correct)
  - sigma in {0.05, 0.15, 0.30, 0.50} matched n=3 seeds {42, 123, 3407} from Phase 6 (24 runs)

Computes exact pooled RMSE/MAE, matched-sigma & clean-distance evaluation metrics,
per-seed paired differences (2D-PE minus No-PE), 2,000-resample map-clustered paired
bootstrap 95% CIs, parametric n=3 seed-level t-intervals (df=2), and pooled sample/map win rates.

Outputs:
  access_diagnostics/outputs/d10_phase6_noise_eval.json
  access_diagnostics/outputs/d10_phase6_noise_eval.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parent.parent
P0_ROOT = ROOT / "paper_experiments" / "results" / "factorial"
P5_ROOT = ROOT / "access_experiments" / "results" / "phase5_planC" / "results_phase5"
P6_ROOT = ROOT / "access_experiments" / "results" / "phase6_noise" / "results_phase6_noise"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 123, 3407)
SIGMAS = (0.00, 0.05, 0.15, 0.30, 0.50)
N_BOOT = 2000


def _sigma_tag(s: float) -> str:
    return f"sigma_{s:.2f}".replace(".", "p")


def _load_per_sample(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (map_ids, rmse_db_raw, mae_db_raw) aligned by sample_index."""
    rows = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["sample_index"]), int(r["map_id"]), float(r["rmse_db_raw"]), float(r["mae_db_raw"])))
    rows.sort(key=lambda t: t[0])
    assert len(rows) == 7920, f"Expected 7920 rows in {csv_path}, got {len(rows)}"
    mids = np.array([t[1] for t in rows], dtype=np.int32)
    rmse = np.array([t[2] for t in rows], dtype=np.float64)
    mae = np.array([t[3] for t in rows], dtype=np.float64)
    return mids, rmse, mae


def _pooled_rmse(rmse_per_sample: np.ndarray) -> float:
    return float(math.sqrt(float(np.mean(np.square(rmse_per_sample)))))


def _seed_t_ci95(vals: List[float]) -> List[float]:
    a = np.asarray(vals, dtype=np.float64)
    mu = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    hw = float(stats.t.ppf(0.975, len(a) - 1) * sd / math.sqrt(len(a)))
    return [mu - hw, mu + hw]


def _run_dir(arch: str, sigma: float, seed: int) -> Path:
    if sigma == 0.0:
        if arch == "hybrid":
            return P0_ROOT / "unit_correct" / f"seed_{seed}"
        elif arch == "hybrid_2dpe":
            return P5_ROOT / "m1_pe_grid" / "hybrid_2dpe__unit_correct" / f"seed_{seed}"
        raise ValueError(arch)
    st = _sigma_tag(sigma)
    return P6_ROOT / st / f"{arch}__unit_correct_{st}" / f"seed_{seed}"


def _paired_contrast_stats(
    paths_a: List[Path],
    paths_b: List[Path],
    boot_seed: int = 202612,
) -> Dict[str, object]:
    """Compute (A - B) per-seed diffs, map-clustered 95% bootstrap CI, seed t-CI, and win rates."""
    per_seed_diffs = []
    map_mse_a_list = []
    map_mse_b_list = []
    sample_wins = 0
    sample_total = 0
    map_wins = 0
    map_total = 0
    unique_maps_ref = None

    for pa, pb in zip(paths_a, paths_b):
        mids_a, ra, _ = _load_per_sample(pa)
        mids_b, rb, _ = _load_per_sample(pb)
        assert np.array_equal(mids_a, mids_b)
        per_seed_diffs.append(_pooled_rmse(ra) - _pooled_rmse(rb))
        sample_wins += int(np.sum(ra < rb))
        sample_total += len(ra)

        umaps = np.unique(mids_a)
        if unique_maps_ref is None:
            unique_maps_ref = umaps
        assert np.array_equal(umaps, unique_maps_ref)
        mse_a_by_map = np.array([float(np.mean(np.square(ra[mids_a == m]))) for m in umaps], dtype=np.float64)
        mse_b_by_map = np.array([float(np.mean(np.square(rb[mids_b == m]))) for m in umaps], dtype=np.float64)
        map_wins += int(np.sum(mse_a_by_map < mse_b_by_map))
        map_total += len(umaps)
        map_mse_a_list.append(mse_a_by_map)
        map_mse_b_list.append(mse_b_by_map)

    # Shape: (n_seeds, 99)
    ma = np.stack(map_mse_a_list, axis=0)
    mb = np.stack(map_mse_b_list, axis=0)
    n_maps = ma.shape[1]

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n_maps, size=(N_BOOT, n_maps))
    # For each bootstrap replicate, compute seed-averaged pooled RMSE diff across resampled maps
    boot_a = np.sqrt(ma[:, idx].mean(axis=2))  # (n_seeds, N_BOOT)
    boot_b = np.sqrt(mb[:, idx].mean(axis=2))
    boot_diffs = (boot_a - boot_b).mean(axis=0)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    t_ci = _seed_t_ci95(per_seed_diffs)
    return {
        "n": len(per_seed_diffs),
        "per_seed": [round(x, 6) for x in per_seed_diffs],
        "mean": float(np.mean(per_seed_diffs)),
        "sd": float(np.std(per_seed_diffs, ddof=1)),
        "map_boot_ci95": [float(ci_lo), float(ci_hi)],
        "seed_t_ci95": [float(t_ci[0]), float(t_ci[1])],
        "seed_t_spans_zero": bool(t_ci[0] <= 0.0 <= t_ci[1]),
        "sample_win_pct": 100.0 * sample_wins / sample_total,
        "map_win_pct": 100.0 * map_wins / map_total,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D10: Phase 6 distance-channel Gaussian noise robustness evaluation & CIs."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Directory for d10_phase6_noise_eval.{json,md} outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    per_level: Dict[str, dict] = {}
    contrasts_matched: Dict[str, dict] = {}
    contrasts_clean: Dict[str, dict] = {}

    for i_s, sg in enumerate(SIGMAS):
        key = f"{sg:.2f}"
        per_level[key] = {}
        for arch in ("hybrid", "hybrid_2dpe"):
            rmses, maes, crmses, cmaes, vals, best_eps = [], [], [], [], [], []
            for s in SEEDS:
                rd = _run_dir(arch, sg, s)
                m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
                _, r_arr, m_arr = _load_per_sample(rd / "test_per_sample.csv")
                p_rmse = _pooled_rmse(r_arr)
                p_mae = float(np.mean(m_arr))
                assert abs(p_rmse - m["test"]["rmse_db"]) < 1e-4, f"Mismatch in {rd}"
                rmses.append(p_rmse)
                maes.append(p_mae)
                vals.append(float(m["val"]["rmse_db"]))
                best_eps.append(int(m["best_epoch"]))

                if sg == 0.0:
                    crmses.append(p_rmse)
                    cmaes.append(p_mae)
                else:
                    _, cr_arr, cm_arr = _load_per_sample(rd / "test_clean_per_sample.csv")
                    crmses.append(_pooled_rmse(cr_arr))
                    cmaes.append(float(np.mean(cm_arr)))

            per_level[key][arch] = {
                "n": len(SEEDS),
                "val_rmse_mean": float(np.mean(vals)),
                "val_rmse_std": float(np.std(vals, ddof=1)),
                "test_rmse_mean": float(np.mean(rmses)),
                "test_rmse_std": float(np.std(rmses, ddof=1)),
                "test_mae_mean": float(np.mean(maes)),
                "test_mae_std": float(np.std(maes, ddof=1)),
                "test_clean_rmse_mean": float(np.mean(crmses)),
                "test_clean_rmse_std": float(np.std(crmses, ddof=1)),
                "test_clean_mae_mean": float(np.mean(cmaes)),
                "test_clean_mae_std": float(np.std(cmaes, ddof=1)),
                "per_seed_test_rmse": [round(x, 6) for x in rmses],
                "per_seed_clean_rmse": [round(x, 6) for x in crmses],
                "best_epochs": best_eps,
            }

        # Paired contrast: Hybrid+2D-PE minus Hybrid(No-PE)
        pa_m = [_run_dir("hybrid_2dpe", sg, s) / "test_per_sample.csv" for s in SEEDS]
        pb_m = [_run_dir("hybrid", sg, s) / "test_per_sample.csv" for s in SEEDS]
        contrasts_matched[key] = _paired_contrast_stats(pa_m, pb_m, boot_seed=202612 + i_s)

        if sg == 0.0:
            contrasts_clean[key] = contrasts_matched[key]
        else:
            pa_c = [_run_dir("hybrid_2dpe", sg, s) / "test_clean_per_sample.csv" for s in SEEDS]
            pb_c = [_run_dir("hybrid", sg, s) / "test_clean_per_sample.csv" for s in SEEDS]
            contrasts_clean[key] = _paired_contrast_stats(pa_c, pb_c, boot_seed=302612 + i_s)

    # Degradation from sigma=0 to sigma=0.50 for each arch
    deg_nope = [
        per_level["0.50"]["hybrid"]["per_seed_test_rmse"][i] - per_level["0.00"]["hybrid"]["per_seed_test_rmse"][i]
        for i in range(3)
    ]
    deg_pe = [
        per_level["0.50"]["hybrid_2dpe"]["per_seed_test_rmse"][i] - per_level["0.00"]["hybrid_2dpe"]["per_seed_test_rmse"][i]
        for i in range(3)
    ]

    # Compare 2D-PE at sigma=0.50 vs 2D-PE + Zero (n=3 matched seeds from Phase 4)
    p4_2dpe_zero = [
        ROOT / "access_experiments" / "results" / "phase4_h100" / "m1_hybrid_2dpe" / "hybrid_2dpe__unit_zero" / f"seed_{s}" / "test_per_sample.csv"
        for s in SEEDS
    ]
    p6_2dpe_050 = [_run_dir("hybrid_2dpe", 0.50, s) / "test_per_sample.csv" for s in SEEDS]
    pe050_vs_pezero = _paired_contrast_stats(p6_2dpe_050, p4_2dpe_zero, boot_seed=402612)

    payload = {
        "protocol": "P1 (50ep, Adam lr=1e-4, FP32, batch 15, n=3 matched seeds {42,123,3407})",
        "sigmas": list(SIGMAS),
        "per_level": per_level,
        "contrasts_pe_minus_nope_matched_sigma": contrasts_matched,
        "contrasts_pe_minus_nope_clean_eval": contrasts_clean,
        "degradation_0_to_0p50": {
            "hybrid_nope": {"per_seed": [round(x, 6) for x in deg_nope], "mean": float(np.mean(deg_nope)), "sd": float(np.std(deg_nope, ddof=1)), "t_ci95": _seed_t_ci95(deg_nope)},
            "hybrid_2dpe": {"per_seed": [round(x, 6) for x in deg_pe], "mean": float(np.mean(deg_pe)), "sd": float(np.std(deg_pe, ddof=1)), "t_ci95": _seed_t_ci95(deg_pe)},
            "ratio_nope_over_pe": float(np.mean(deg_nope) / np.mean(deg_pe)),
        },
        "pe_sigma0p50_minus_pe_zero": pe050_vs_pezero,
    }

    (out_dir / "d10_phase6_noise_eval.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# D10: Phase 6 Distance-Channel Gaussian Noise Robustness Evaluation",
        "",
        "## 1. Matched-Sigma DPM Test RMSE (dB, n=3 Matched Seeds {42, 123, 3407})",
        "| Sigma | No-PE RMSE | 2D-PE RMSE | 2D-PE − No-PE | Map Boot 95% CI | Seed t 95% CI | Spans 0? | Sample Win | Map Win |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sg in SIGMAS:
        k = f"{sg:.2f}"
        h = per_level[k]["hybrid"]
        p = per_level[k]["hybrid_2dpe"]
        c = contrasts_matched[k]
        dag = "†" if c["seed_t_spans_zero"] else ""
        lines.append(
            f"| {k} | {h['test_rmse_mean']:.3f} ± {h['test_rmse_std']:.3f} | "
            f"{p['test_rmse_mean']:.3f} ± {p['test_rmse_std']:.3f} | "
            f"{c['mean']:+.3f} ± {c['sd']:.3f}{dag} | "
            f"[{c['map_boot_ci95'][0]:+.3f}, {c['map_boot_ci95'][1]:+.3f}] | "
            f"[{c['seed_t_ci95'][0]:+.3f}, {c['seed_t_ci95'][1]:+.3f}] | "
            f"{c['seed_t_spans_zero']} | {c['sample_win_pct']:.2f}% | {c['map_win_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 2. Clean-Distance Diagnostic Evaluation (sigma_eval = 0.00)",
        "| Train Sigma | No-PE Clean RMSE | 2D-PE Clean RMSE | 2D-PE − No-PE (Clean) | Seed t 95% CI | Sample Win |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sg in SIGMAS:
        k = f"{sg:.2f}"
        h = per_level[k]["hybrid"]
        p = per_level[k]["hybrid_2dpe"]
        c = contrasts_clean[k]
        dag = "†" if c["seed_t_spans_zero"] else ""
        lines.append(
            f"| {k} | {h['test_clean_rmse_mean']:.3f} ± {h['test_clean_rmse_std']:.3f} | "
            f"{p['test_clean_rmse_mean']:.3f} ± {p['test_clean_rmse_std']:.3f} | "
            f"{c['mean']:+.3f} ± {c['sd']:.3f}{dag} | "
            f"[{c['seed_t_ci95'][0]:+.3f}, {c['seed_t_ci95'][1]:+.3f}] | {c['sample_win_pct']:.2f}% |"
        )

    d_np = payload["degradation_0_to_0p50"]["hybrid_nope"]
    d_pe = payload["degradation_0_to_0p50"]["hybrid_2dpe"]
    lines += [
        "",
        "## 3. Summary Key Contrasts",
        f"- No-PE degradation (0.00 -> 0.50): {d_np['mean']:+.3f} ± {d_np['sd']:.3f} dB (t-CI [{d_np['t_ci95'][0]:+.3f}, {d_np['t_ci95'][1]:+.3f}])",
        f"- 2D-PE degradation (0.00 -> 0.50): {d_pe['mean']:+.3f} ± {d_pe['sd']:.3f} dB (t-CI [{d_pe['t_ci95'][0]:+.3f}, {d_pe['t_ci95'][1]:+.3f}])",
        f"- Degradation ratio (No-PE / 2D-PE): {payload['degradation_0_to_0p50']['ratio_nope_over_pe']:.2f}x",
        f"- 2D-PE (sigma=0.50) minus 2D-PE + Zero: {pe050_vs_pezero['mean']:+.3f} ± {pe050_vs_pezero['sd']:.3f} dB "
        f"(map CI [{pe050_vs_pezero['map_boot_ci95'][0]:+.3f}, {pe050_vs_pezero['map_boot_ci95'][1]:+.3f}], "
        f"t-CI [{pe050_vs_pezero['seed_t_ci95'][0]:+.3f}, {pe050_vs_pezero['seed_t_ci95'][1]:+.3f}], "
        f"sample win {pe050_vs_pezero['sample_win_pct']:.2f}%, map win {pe050_vs_pezero['map_win_pct']:.1f}%)",
    ]

    md_text = "\n".join(lines) + "\n"
    (out_dir / "d10_phase6_noise_eval.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
