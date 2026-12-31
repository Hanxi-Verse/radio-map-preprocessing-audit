"""D3 & D4 (Unified 55-Run Master Evaluator): Per-Sample, Map-Clustered Bootstrap,
Regional/LOS-NLOS Stratification, and Cross-Simulator Transfer (DPM -> IRT2 & carsDPM).

Evaluates ALL 19 model/condition groups = ALL 55 completed formal checkpoints:
  - 13 original local RTX 4070 groups (39 runs): Hybrid 2x2 + unit_zero, CNN unit_zero/correct,
    Upstream RadioWNet firstU/secondU (unit), Regularizer sweep (lam=0, 0.003, 0.03, 0.3)
  - 6 new Blackwell PRO 6000 groups (16 runs): Cross-hardware calibration (1 run),
    M1 Hybrid+2D-PE unit_zero (3 runs), M2 CNN byte_buggy/byte_correct/unit_buggy (9 runs),
    M3 Upstream RadioWNet firstU byte (3 runs)

Uses eval_bs=16 (~1.1 GB VRAM, zero PCIe spill) + per-group incremental cache.
Strictly read-only on all original experiment artifacts.

Outputs:
  access_diagnostics/outputs/d3_csv_and_bootstrap.json
  access_diagnostics/outputs/d3_csv_and_bootstrap.md
  access_diagnostics/outputs/d3_d4_regional_and_xsim.json
  access_diagnostics/outputs/d3_d4_regional_and_xsim.md
  access_diagnostics/outputs/qualitative_cases.npz
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
try:
    from skimage import io
except ImportError:
    from PIL import Image as _PILImage

    class _PilIoFallback:
        @staticmethod
        def imread(path):
            with _PILImage.open(path) as img:
                return np.asarray(img)

    io = _PilIoFallback()

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(ROOT / "access_experiments" / "baselines"))
sys.path.insert(0, str(ROOT / "colab_runners"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DB_RANGE,
    DISTANCE_SCALE,
    TARGET_THRESHOLD,
    HybridRadioUNet,
    load_state_dict_file,
    split_map_ids,
)
from geometry_utils import (  # noqa: E402
    compute_building_distance_px,
    compute_los_masks_for_map,
    extract_tx_coord,
)
from models import CNNOnly, RadioStage  # noqa: E402
from train_h100 import HybridRadioUNet as H100HybridRadioUNet  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
SEEDS3 = (42, 123, 3407)

# Registry of ALL 19 formal model/condition groups (55 runs total)
# Tuple: (group_id, backbone_kind, preprocess_mode, channels, seeds, dir_template)
MODEL_GROUPS = [
    # Original 13 local RTX 4070 groups (39 runs)
    ("hybrid_byte_buggy", "hybrid", "byte_buggy", 3, SEEDS3, "paper_experiments/results/factorial/byte_buggy/seed_{seed}"),
    ("hybrid_byte_correct", "hybrid", "byte_correct", 3, SEEDS3, "paper_experiments/results/factorial/byte_correct/seed_{seed}"),
    ("hybrid_unit_buggy", "hybrid", "unit_buggy", 3, SEEDS3, "paper_experiments/results/factorial/unit_buggy/seed_{seed}"),
    ("hybrid_unit_correct", "hybrid", "unit_correct", 3, SEEDS3, "paper_experiments/results/factorial/unit_correct/seed_{seed}"),
    ("hybrid_unit_zero", "hybrid", "unit_zero", 3, SEEDS3, "access_experiments/results/phase1_zero_distance/factorial/unit_zero/seed_{seed}"),
    ("cnn_unit_zero", "cnn", "unit_zero", 3, SEEDS3, "access_experiments/results/phase2_cnn/factorial/cnn_identity__unit_zero__single/seed_{seed}"),
    ("cnn_unit_correct", "cnn", "unit_correct", 3, SEEDS3, "access_experiments/results/phase2_cnn/factorial/cnn_identity__unit_correct__single/seed_{seed}"),
    ("radiounet_firstU", "radiounet_firstU", "unit_zero", 2, SEEDS3, "access_experiments/results/phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__firstU/seed_{seed}"),
    ("radiounet_secondU", "radiounet_secondU", "unit_zero", 2, SEEDS3, "access_experiments/results/phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{seed}"),
    ("reg_lam0", "hybrid", "unit_correct", 3, SEEDS3, "paper_experiments/results/regularizer/radial_unit_outdoor_lambda_0/seed_{seed}"),
    ("reg_lam0p003", "hybrid", "unit_correct", 3, SEEDS3, "paper_experiments/results/regularizer/radial_unit_outdoor_lambda_0p003/seed_{seed}"),
    ("reg_lam0p03", "hybrid", "unit_correct", 3, SEEDS3, "paper_experiments/results/regularizer/radial_unit_outdoor_lambda_0p03/seed_{seed}"),
    ("reg_lam0p3", "hybrid", "unit_correct", 3, SEEDS3, "paper_experiments/results/regularizer/radial_unit_outdoor_lambda_0p3/seed_{seed}"),
    # New 6 Blackwell PRO 6000 groups (16 runs)
    ("calib_pro6000_uc", "hybrid", "unit_correct", 3, (42,), "access_experiments/results/phase4_h100/calib_h100/hybrid__unit_correct/seed_{seed}"),
    ("hybrid_2dpe_unit_zero", "hybrid_2dpe", "unit_zero", 3, SEEDS3, "access_experiments/results/phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{seed}"),
    ("cnn_unit_buggy", "cnn", "unit_buggy", 3, SEEDS3, "access_experiments/results/phase4_h100/m2_cnn_factorial/cnn_identity__unit_buggy__single/seed_{seed}"),
    ("cnn_byte_correct", "cnn", "byte_correct", 3, SEEDS3, "access_experiments/results/phase4_h100/m2_cnn_factorial/cnn_identity__byte_correct__single/seed_{seed}"),
    ("cnn_byte_buggy", "cnn", "byte_buggy", 3, SEEDS3, "access_experiments/results/phase4_h100/m2_cnn_factorial/cnn_identity__byte_buggy__single/seed_{seed}"),
    ("radiounet_firstU_byte", "radiounet_firstU", "byte_zero", 2, SEEDS3, "access_experiments/results/phase4_h100/m3_radiounet_byte/upstream_radiownet_2ch__byte__firstU/seed_{seed}"),
]


def _load_per_sample_arrays(run_dir: Path, test_map_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    map_pos = {int(m): i for i, m in enumerate(test_map_ids)}
    rmse = np.full((len(test_map_ids), 80), np.nan, dtype=np.float64)
    mae = np.full((len(test_map_ids), 80), np.nan, dtype=np.float64)
    with (run_dir / "test_per_sample.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mi = map_pos[int(row["map_id"])]
            ti = int(row["tx_index"])
            rmse[mi, ti] = float(row["rmse_db_raw"])
            mae[mi, ti] = float(row["mae_db_raw"])
    if np.isnan(rmse).any():
        raise ValueError(f"Missing sample rows in {run_dir / 'test_per_sample.csv'}")
    return rmse, mae


def run_part_a_csv_and_bootstrap(
    test_map_ids: np.ndarray,
    map_b_frac: np.ndarray,
    tx_border_dist: np.ndarray,
) -> Dict[str, object]:
    print("[D3-A] Loading all 55 test_per_sample.csv files...")
    data_rmse: Dict[str, Dict[int, np.ndarray]] = {}
    data_mae: Dict[str, Dict[int, np.ndarray]] = {}
    global_summary = {}

    for gid, _, _, _, seeds, tmpl in MODEL_GROUPS:
        data_rmse[gid] = {}
        data_mae[gid] = {}
        seed_rmses, seed_maes, seed_map_stds = [], [], []
        per_seed_records = {}
        for seed in seeds:
            rdir = ROOT / tmpl.format(seed=seed)
            metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            rmse_arr, mae_arr = _load_per_sample_arrays(rdir, test_map_ids)
            data_rmse[gid][seed] = rmse_arr
            data_mae[gid][seed] = mae_arr

            g_rmse = float(np.sqrt(np.mean(rmse_arr ** 2)))
            g_mae = float(np.mean(mae_arr))
            saved_rmse = float(metrics["test"]["rmse_db"])
            if abs(g_rmse - saved_rmse) > 1e-4:
                raise RuntimeError(f"CSV vs metrics.json mismatch for {gid} seed {seed}: {g_rmse} vs {saved_rmse}")

            map_rmse = np.sqrt(np.mean(rmse_arr ** 2, axis=1))
            seed_rmses.append(g_rmse)
            seed_maes.append(g_mae)
            seed_map_stds.append(float(np.std(map_rmse, ddof=1)))
            per_seed_records[str(seed)] = {
                "best_epoch": int(metrics["best_epoch"]),
                "val_rmse_db": float(metrics["val"]["rmse_db"]),
                "test_rmse_db": g_rmse,
                "test_mae_db": g_mae,
                "map_rmse_median": float(np.median(map_rmse)),
                "map_rmse_p90": float(np.quantile(map_rmse, 0.90)),
                "map_rmse_max": float(np.max(map_rmse)),
            }

        n = len(seeds)
        global_summary[gid] = {
            "n": n,
            "test_rmse_mean": float(np.mean(seed_rmses)),
            "test_rmse_std": float(np.std(seed_rmses, ddof=1)) if n > 1 else 0.0,
            "test_mae_mean": float(np.mean(seed_maes)),
            "test_mae_std": float(np.std(seed_maes, ddof=1)) if n > 1 else 0.0,
            "across_map_rmse_std_mean": float(np.mean(seed_map_stds)),
            "per_seed": per_seed_records,
        }

    # Exact per-seed factorial main/conditional/interaction effects for BOTH Hybrid AND CNN!
    per_seed_factorial = {}
    for seed in SEEDS3:
        s = str(seed)
        h_bb = global_summary["hybrid_byte_buggy"]["per_seed"][s]["test_rmse_db"]
        h_bc = global_summary["hybrid_byte_correct"]["per_seed"][s]["test_rmse_db"]
        h_ub = global_summary["hybrid_unit_buggy"]["per_seed"][s]["test_rmse_db"]
        h_uc = global_summary["hybrid_unit_correct"]["per_seed"][s]["test_rmse_db"]
        h_uz = global_summary["hybrid_unit_zero"]["per_seed"][s]["test_rmse_db"]
        h_pe = global_summary["hybrid_2dpe_unit_zero"]["per_seed"][s]["test_rmse_db"]

        c_bb = global_summary["cnn_byte_buggy"]["per_seed"][s]["test_rmse_db"]
        c_bc = global_summary["cnn_byte_correct"]["per_seed"][s]["test_rmse_db"]
        c_ub = global_summary["cnn_unit_buggy"]["per_seed"][s]["test_rmse_db"]
        c_uc = global_summary["cnn_unit_correct"]["per_seed"][s]["test_rmse_db"]
        c_uz = global_summary["cnn_unit_zero"]["per_seed"][s]["test_rmse_db"]

        r1_u = global_summary["radiounet_firstU"]["per_seed"][s]["test_rmse_db"]
        r2_u = global_summary["radiounet_secondU"]["per_seed"][s]["test_rmse_db"]
        r1_b = global_summary["radiounet_firstU_byte"]["per_seed"][s]["test_rmse_db"]

        per_seed_factorial[s] = {
            # Hybrid 2x2
            "hybrid_dist_at_byte": h_bc - h_bb,
            "hybrid_dist_at_unit": h_uc - h_ub,
            "hybrid_scale_at_buggy": h_ub - h_bb,
            "hybrid_scale_at_correct": h_uc - h_bc,
            "hybrid_main_distance": 0.5 * ((h_bc - h_bb) + (h_uc - h_ub)),
            "hybrid_main_scaling": 0.5 * ((h_ub - h_bb) + (h_uc - h_bc)),
            "hybrid_interaction": (h_uc - h_ub) - (h_bc - h_bb),
            "hybrid_combined": h_uc - h_bb,
            # Hybrid Positional Grounding / Silent Bug Paradox
            "hybrid_uc_minus_zero": h_uc - h_uz,
            "hybrid_ub_minus_zero": h_ub - h_uz,
            "hybrid_2dpe_minus_zero": h_pe - h_uz,
            "hybrid_2dpe_minus_ub": h_pe - h_ub,
            "hybrid_uc_minus_2dpe": h_uc - h_pe,
            # CNN 2x2
            "cnn_dist_at_byte": c_bc - c_bb,
            "cnn_dist_at_unit": c_uc - c_ub,
            "cnn_scale_at_buggy": c_ub - c_bb,
            "cnn_scale_at_correct": c_uc - c_bc,
            "cnn_main_distance": 0.5 * ((c_bc - c_bb) + (c_uc - c_ub)),
            "cnn_main_scaling": 0.5 * ((c_ub - c_bb) + (c_uc - c_bc)),
            "cnn_interaction": (c_uc - c_ub) - (c_bc - c_bb),
            "cnn_combined": c_uc - c_bb,
            "cnn_uc_minus_zero": c_uc - c_uz,
            "cnn_ub_minus_zero": c_ub - c_uz,
            # Canonical RadioWNet
            "radiounet_firstU_unit_minus_byte": r1_u - r1_b,
            "hybrid_uc_minus_radiounet_secondU": h_uc - r2_u,
            "hybrid_uc_minus_radiounet_firstU": h_uc - r1_u,
        }

    # Paired comparisons + 2,000-resample map-clustered bootstrap
    comparisons = [
        ("hybrid_unit_correct", "hybrid_byte_buggy", "Hybrid Combined (Unit/Correct - Byte/Buggy)"),
        ("hybrid_unit_correct", "hybrid_unit_buggy", "Hybrid Dist at Unit (Unit/Correct - Unit/Buggy)"),
        ("hybrid_byte_correct", "hybrid_byte_buggy", "Hybrid Dist at Byte (Byte/Correct - Byte/Buggy)"),
        ("hybrid_unit_correct", "hybrid_byte_correct", "Hybrid Scale at Correct (Unit/Correct - Byte/Correct)"),
        ("hybrid_unit_buggy", "hybrid_byte_buggy", "Hybrid Scale at Buggy (Unit/Buggy - Byte/Buggy)"),
        ("hybrid_unit_correct", "hybrid_unit_zero", "Hybrid Correct - Zero"),
        ("hybrid_unit_buggy", "hybrid_unit_zero", "Hybrid Buggy - Zero (Accidental Coord Field)"),
        ("hybrid_2dpe_unit_zero", "hybrid_unit_zero", "Hybrid+2D-PE Zero - Hybrid Zero (Causal PE Gain)"),
        ("hybrid_2dpe_unit_zero", "hybrid_unit_buggy", "Hybrid+2D-PE Zero - Hybrid Buggy"),
        ("hybrid_unit_correct", "hybrid_2dpe_unit_zero", "Hybrid Correct - Hybrid+2D-PE Zero (True Tx-Dist Gain)"),
        ("cnn_unit_correct", "cnn_byte_buggy", "CNN Combined (Unit/Correct - Byte/Buggy)"),
        ("cnn_unit_correct", "cnn_unit_buggy", "CNN Dist at Unit (Unit/Correct - Unit/Buggy)"),
        ("cnn_byte_correct", "cnn_byte_buggy", "CNN Dist at Byte (Byte/Correct - Byte/Buggy)"),
        ("cnn_unit_correct", "cnn_byte_correct", "CNN Scale at Correct (Unit/Correct - Byte/Correct)"),
        ("cnn_unit_buggy", "cnn_byte_buggy", "CNN Scale at Buggy (Unit/Buggy - Byte/Buggy)"),
        ("cnn_unit_correct", "cnn_unit_zero", "CNN Correct - Zero"),
        ("cnn_unit_buggy", "cnn_unit_zero", "CNN Buggy - Zero"),
        ("radiounet_firstU", "radiounet_firstU_byte", "RadioUNet firstU Unit - Byte (Rectifier-Collapse Recovery)"),
        ("hybrid_unit_correct", "radiounet_secondU", "Hybrid Unit/Correct - RadioUNet secondU"),
        ("reg_lam0p03", "reg_lam0", "Regularizer lam=0.03 - lam=0"),
        ("reg_lam0p3", "reg_lam0", "Regularizer lam=0.3 - lam=0"),
    ]

    rng = np.random.RandomState(20261121)
    n_maps = len(test_map_ids)
    n_boot = 2000
    boot_idx = rng.randint(0, n_maps, size=(n_boot, n_maps))

    paired_results = {}
    for g1, g2, label in comparisons:
        win_samples, win_maps, med_deltas, q05_list, q25_list, q75_list, q95_list = [], [], [], [], [], [], []
        seed_deltas = []
        boot_ci_per_seed = {}
        map_mse_1_all, map_mse_2_all = [], []

        for seed in SEEDS3:
            r1, r2 = data_rmse[g1][seed], data_rmse[g2][seed]
            diff_s = (r1 - r2).reshape(-1)
            win_samples.append(float(np.mean(diff_s < 0)))
            med_deltas.append(float(np.median(diff_s)))
            q05_list.append(float(np.quantile(diff_s, 0.05)))
            q25_list.append(float(np.quantile(diff_s, 0.25)))
            q75_list.append(float(np.quantile(diff_s, 0.75)))
            q95_list.append(float(np.quantile(diff_s, 0.95)))

            m1_mse = np.mean(r1 ** 2, axis=1)
            m2_mse = np.mean(r2 ** 2, axis=1)
            map_mse_1_all.append(m1_mse)
            map_mse_2_all.append(m2_mse)
            win_maps.append(float(np.mean(m1_mse < m2_mse)))

            g_delta = float(np.sqrt(np.mean(m1_mse)) - np.sqrt(np.mean(m2_mse)))
            seed_deltas.append(g_delta)

            b1 = np.sqrt(np.mean(m1_mse[boot_idx], axis=1))
            b2 = np.sqrt(np.mean(m2_mse[boot_idx], axis=1))
            b_diff = b1 - b2
            boot_ci_per_seed[str(seed)] = {
                "delta_global_rmse": g_delta,
                "boot95_low": float(np.quantile(b_diff, 0.025)),
                "boot95_high": float(np.quantile(b_diff, 0.975)),
            }

        b_diffs_3 = [
            np.sqrt(np.mean(map_mse_1_all[i][boot_idx], axis=1)) - np.sqrt(np.mean(map_mse_2_all[i][boot_idx], axis=1))
            for i in range(3)
        ]
        b_mean_3 = np.mean(b_diffs_3, axis=0)

        paired_results[f"{g1}__minus__{g2}"] = {
            "label": label,
            "seed_delta_mean": float(np.mean(seed_deltas)),
            "seed_delta_std": float(np.std(seed_deltas, ddof=1)),
            "per_seed": boot_ci_per_seed,
            "map_cluster_boot95_low": float(np.quantile(b_mean_3, 0.025)),
            "map_cluster_boot95_high": float(np.quantile(b_mean_3, 0.975)),
            "sample_win_rate_mean": float(np.mean(win_samples)),
            "map_win_rate_mean": float(np.mean(win_maps)),
            "sample_delta_quantiles_mean": {
                "p05": float(np.mean(q05_list)),
                "p25": float(np.mean(q25_list)),
                "p50": float(np.mean(med_deltas)),
                "p75": float(np.mean(q75_list)),
                "p95": float(np.mean(q95_list)),
            },
        }

    # Layout building-density quartiles & Tx border-distance quartiles
    q_b = np.quantile(map_b_frac, [0.25, 0.50, 0.75])
    density_masks = {
        f"Q1_sparse (<{100*q_b[0]:.1f}%)": map_b_frac < q_b[0],
        f"Q2_low_mid ({100*q_b[0]:.1f}-{100*q_b[1]:.1f}%)": (map_b_frac >= q_b[0]) & (map_b_frac < q_b[1]),
        f"Q3_high_mid ({100*q_b[1]:.1f}-{100*q_b[2]:.1f}%)": (map_b_frac >= q_b[1]) & (map_b_frac < q_b[2]),
        f"Q4_dense (>={100*q_b[2]:.1f}%)": map_b_frac >= q_b[2],
    }
    q_tx = np.quantile(tx_border_dist, [0.25, 0.50, 0.75])
    tx_loc_masks = {
        f"Edge_Q1 (<{q_tx[0]:.0f}px)": tx_border_dist < q_tx[0],
        f"NearEdge_Q2 ({q_tx[0]:.0f}-{q_tx[1]:.0f}px)": (tx_border_dist >= q_tx[0]) & (tx_border_dist < q_tx[1]),
        f"Mid_Q3 ({q_tx[1]:.0f}-{q_tx[2]:.0f}px)": (tx_border_dist >= q_tx[1]) & (tx_border_dist < q_tx[2]),
        f"Interior_Q4 (>={q_tx[2]:.0f}px)": tx_border_dist >= q_tx[2],
    }

    key_models = [
        "hybrid_byte_buggy", "hybrid_byte_correct", "hybrid_unit_buggy", "hybrid_unit_correct",
        "hybrid_unit_zero", "hybrid_2dpe_unit_zero",
        "cnn_byte_buggy", "cnn_byte_correct", "cnn_unit_buggy", "cnn_unit_correct", "cnn_unit_zero",
        "radiounet_firstU", "radiounet_secondU", "radiounet_firstU_byte",
    ]
    layout_strat, tx_loc_strat = {}, {}
    for gid in key_models:
        layout_strat[gid] = {
            k: {
                "mean": float(np.mean([float(np.sqrt(np.mean(data_rmse[gid][s][mm] ** 2))) for s in SEEDS3])),
                "std": float(np.std([float(np.sqrt(np.mean(data_rmse[gid][s][mm] ** 2))) for s in SEEDS3], ddof=1)),
            }
            for k, mm in density_masks.items()
        }
        tx_loc_strat[gid] = {
            k: {
                "mean": float(np.mean([float(np.sqrt(np.mean(data_rmse[gid][s][tm] ** 2))) for s in SEEDS3])),
                "std": float(np.std([float(np.sqrt(np.mean(data_rmse[gid][s][tm] ** 2))) for s in SEEDS3], ddof=1)),
            }
            for k, tm in tx_loc_masks.items()
        }

    # Worst-5 test maps
    uc_map_rmse = np.mean([np.sqrt(np.mean(data_rmse["hybrid_unit_correct"][s] ** 2, axis=1)) for s in SEEDS3], axis=0)
    bb_map_rmse = np.mean([np.sqrt(np.mean(data_rmse["hybrid_byte_buggy"][s] ** 2, axis=1)) for s in SEEDS3], axis=0)
    r2_map_rmse = np.mean([np.sqrt(np.mean(data_rmse["radiounet_secondU"][s] ** 2, axis=1)) for s in SEEDS3], axis=0)
    pe_map_rmse = np.mean([np.sqrt(np.mean(data_rmse["hybrid_2dpe_unit_zero"][s] ** 2, axis=1)) for s in SEEDS3], axis=0)
    worst_idx = np.argsort(uc_map_rmse)[::-1][:5]
    worst_maps = [
        {
            "map_id": int(test_map_ids[i]),
            "building_frac": float(map_b_frac[i]),
            "hybrid_byte_buggy_rmse": float(bb_map_rmse[i]),
            "hybrid_2dpe_unit_zero_rmse": float(pe_map_rmse[i]),
            "hybrid_unit_correct_rmse": float(uc_map_rmse[i]),
            "radiounet_secondU_rmse": float(r2_map_rmse[i]),
            "delta_uc_minus_bb": float(uc_map_rmse[i] - bb_map_rmse[i]),
        }
        for i in worst_idx
    ]

    # Cross-hardware calibration summary (seed 42 local RTX 4070 vs cloud Blackwell PRO 6000)
    r_4070 = data_rmse["hybrid_unit_correct"][42]
    r_pro = data_rmse["calib_pro6000_uc"][42]
    calib_summary = {
        "local_4070_test_rmse": float(np.sqrt(np.mean(r_4070 ** 2))),
        "cloud_pro6000_test_rmse": float(np.sqrt(np.mean(r_pro ** 2))),
        "abs_diff_rmse_db": float(abs(np.sqrt(np.mean(r_4070 ** 2)) - np.sqrt(np.mean(r_pro ** 2)))),
        "local_4070_test_mae": float(np.mean(data_mae["hybrid_unit_correct"][42])),
        "cloud_pro6000_test_mae": float(np.mean(data_mae["calib_pro6000_uc"][42])),
        "per_sample_corr": float(np.corrcoef(r_4070.reshape(-1), r_pro.reshape(-1))[0, 1]),
    }

    return {
        "global_summary": global_summary,
        "per_seed_factorial": per_seed_factorial,
        "paired_comparisons": paired_results,
        "layout_density_stratification": layout_strat,
        "tx_border_distance_stratification": tx_loc_strat,
        "worst_5_maps_by_unit_correct": worst_maps,
        "cross_hardware_calibration": calib_summary,
    }


def _build_model_for_group(kind: str, device: torch.device) -> torch.nn.Module:
    if kind == "hybrid":
        return HybridRadioUNet(inputs=3, output_sigmoid=False).to(device)
    if kind == "hybrid_2dpe":
        return H100HybridRadioUNet(inputs=3, use_2d_pe=True).to(device)
    if kind == "cnn":
        return CNNOnly().to(device)
    if kind == "radiounet_firstU":
        return RadioStage("firstU").to(device)
    if kind == "radiounet_secondU":
        return RadioStage("secondU").to(device)
    raise ValueError(f"Unknown model kind: {kind}")


@torch.no_grad()
def run_part_b_and_c_frozen_gpu(
    data_root: Path,
    test_map_ids: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    t0 = time.time()
    n_maps = len(test_map_ids)
    print(f"[D3/D4-B] Pre-loading {n_maps} test maps (7920 samples) for DPM, IRT2, carsDPM into RAM...")

    b_dir = data_root / "png" / "buildings_complete"
    tx_dir = data_root / "png" / "antennas"
    dpm_dir = data_root / "gain" / "DPM"
    irt2_dir = data_root / "gain" / "IRT2"
    cars_dir = data_root / "gain" / "carsDPM"

    buildings_u8 = np.zeros((n_maps, 256, 256), dtype=np.uint8)
    b_dist_px = np.zeros((n_maps, 256, 256), dtype=np.float32)
    tx_coords = np.zeros((n_maps, 80, 2), dtype=np.int16)
    los_masks = np.zeros((n_maps, 80, 256, 256), dtype=bool)
    dpm_u8 = np.zeros((n_maps, 80, 256, 256), dtype=np.uint8)
    irt2_u8 = np.zeros((n_maps, 80, 256, 256), dtype=np.uint8)
    cars_u8 = np.zeros((n_maps, 80, 256, 256), dtype=np.uint8)

    for mi, mid in enumerate(test_map_ids):
        m_int = int(mid)
        b_arr = np.asarray(io.imread(str(b_dir / f"{m_int}.png")), dtype=np.uint8)
        buildings_u8[mi] = b_arr
        b_dist_px[mi] = compute_building_distance_px(b_arr)
        for ti in range(80):
            tx_arr = np.asarray(io.imread(str(tx_dir / f"{m_int}_{ti}.png")), dtype=np.uint8)
            tx_coords[mi, ti] = extract_tx_coord(tx_arr)
            dpm_u8[mi, ti] = np.asarray(io.imread(str(dpm_dir / f"{m_int}_{ti}.png")), dtype=np.uint8)
            irt2_u8[mi, ti] = np.asarray(io.imread(str(irt2_dir / f"{m_int}_{ti}.png")), dtype=np.uint8)
            cars_u8[mi, ti] = np.asarray(io.imread(str(cars_dir / f"{m_int}_{ti}.png")), dtype=np.uint8)
        los_masks[mi] = compute_los_masks_for_map(b_arr, tx_coords[mi], device=device)

    print(f"[D3/D4-B] Pre-load & exact ray-cast LOS complete in {time.time() - t0:.1f}s.")

    buggy_dist_t = torch.from_numpy(
        (distance_transform_edt(np.ones((256, 256), dtype=np.uint8)) / DISTANCE_SCALE).astype(np.float32)
    ).to(device)
    ys_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 256)

    def _u8_to_target(u8_t: torch.Tensor) -> torch.Tensor:
        g = u8_t.float() / 255.0
        g = torch.clamp(g, min=TARGET_THRESHOLD)
        return (g - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)

    # Pre-registered deterministic qualitative selection on seed 42
    uc42_rmse, _ = _load_per_sample_arrays(ROOT / "paper_experiments/results/factorial/unit_correct/seed_42", test_map_ids)
    bb42_rmse, _ = _load_per_sample_arrays(ROOT / "paper_experiments/results/factorial/byte_buggy/seed_42", test_map_ids)
    map_b_frac = (buildings_u8 > 127).mean(axis=(1, 2))
    outdoor_pix = (buildings_u8 <= 127)[:, None, :, :]
    nlos_frac = ((~los_masks) & outdoor_pix).sum(axis=(2, 3)) / np.maximum(outdoor_pix.sum(axis=(2, 3)), 1)

    med_val = float(np.median(uc42_rmse))
    cand1 = (nlos_frac >= 0.35) & (nlos_frac <= 0.65)
    c1_mi, c1_ti = np.unravel_index(int(np.argmin(np.where(cand1, np.abs(uc42_rmse - med_val), np.inf))), uc42_rmse.shape)

    b_q75 = float(np.quantile(map_b_frac, 0.75))
    bb_p90 = float(np.quantile(bb42_rmse, 0.90))
    cand2 = (map_b_frac[:, None] >= b_q75) & (nlos_frac >= 0.60)
    c2_mi, c2_ti = np.unravel_index(int(np.argmin(np.where(cand2, np.abs(bb42_rmse - bb_p90), np.inf))), uc42_rmse.shape)

    gain_arr = bb42_rmse - uc42_rmse
    g_p90 = float(np.quantile(gain_arr, 0.90))
    c3_mi, c3_ti = np.unravel_index(int(np.argmin(np.abs(gain_arr - g_p90))), uc42_rmse.shape)

    uc_p99 = float(np.quantile(uc42_rmse, 0.99))
    c4_mi, c4_ti = np.unravel_index(int(np.argmin(np.abs(uc42_rmse - uc_p99))), uc42_rmse.shape)

    qual_specs = {
        "median_case": (int(c1_mi), int(c1_ti)),
        "dense_nlos_case": (int(c2_mi), int(c2_ti)),
        "large_gain_case": (int(c3_mi), int(c3_ti)),
        "hard_tail_case": (int(c4_mi), int(c4_ti)),
    }
    qual_payload = {
        "meta": {
            k: {
                "map_id": int(test_map_ids[mi]),
                "tx_index": int(ti),
                "tx_coord": [int(tx_coords[mi, ti, 0]), int(tx_coords[mi, ti, 1])],
                "building_frac": float(map_b_frac[mi]),
                "nlos_frac": float(nlos_frac[mi, ti]),
                "uc42_rmse_db": float(uc42_rmse[mi, ti]),
                "bb42_rmse_db": float(bb42_rmse[mi, ti]),
            }
            for k, (mi, ti) in qual_specs.items()
        }
    }
    npz_store: Dict[str, np.ndarray] = {}
    for cname, (mi, ti) in qual_specs.items():
        npz_store[f"{cname}__building"] = buildings_u8[mi]
        npz_store[f"{cname}__tx_coord"] = tx_coords[mi, ti]
        npz_store[f"{cname}__los_mask"] = los_masks[mi, ti]
        npz_store[f"{cname}__gt_dpm"] = _u8_to_target(torch.from_numpy(dpm_u8[mi, ti])).numpy()
        npz_store[f"{cname}__gt_irt2"] = _u8_to_target(torch.from_numpy(irt2_u8[mi, ti])).numpy()
        npz_store[f"{cname}__gt_carsdpm"] = _u8_to_target(torch.from_numpy(cars_u8[mi, ti])).numpy()

    dpm_strata = [
        "all", "outdoor", "building", "los", "nlos",
        "edge_1_3px", "canyon_4_10px", "open_gt10px",
        "dist_0_50", "dist_50_100", "dist_100_150", "dist_150_200", "dist_200_plus",
    ]
    xsim_strata = ["all", "outdoor", "los", "nlos"]

    all_results: Dict[str, dict] = {}
    cache_dir = OUT_DIR / "_d3d4_group_cache_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    eval_bs = 16  # 5 batches per map -> ~1.0 GB VRAM total, ZERO PCIe shared-memory thrashing!

    for gid, kind, prep_mode, channels, seeds, tmpl in MODEL_GROUPS:
        t_g = time.time()
        grp_cache = cache_dir / f"{gid}.json"
        qual_cache = cache_dir / f"{gid}__qual.npz"
        if grp_cache.is_file() and qual_cache.is_file():
            all_results[gid] = json.loads(grp_cache.read_text(encoding="utf-8"))
            with np.load(str(qual_cache)) as zf:
                for k in zf.files:
                    npz_store[k] = zf[k]
            print(f"[D3/D4-B] [CACHED] {gid}")
            continue

        per_seed_out = []
        grp_qual_store: Dict[str, np.ndarray] = {}
        is_byte = prep_mode.startswith("byte_")
        dist_kind = prep_mode.split("_", 1)[1]

        for seed in seeds:
            rdir = ROOT / tmpl.format(seed=seed)
            saved_m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            model = _build_model_for_group(kind, device)
            model.load_state_dict(load_state_dict_file(rdir / "best.pt", device), strict=True)
            model.eval()

            acc_dpm = {k: torch.zeros(3, device=device, dtype=torch.float64) for k in dpm_strata}
            acc_irt2 = {k: torch.zeros(3, device=device, dtype=torch.float64) for k in xsim_strata}
            acc_cars = {k: torch.zeros(3, device=device, dtype=torch.float64) for k in xsim_strata}
            scalar_acc = torch.zeros(4, device=device, dtype=torch.float64)

            for mi in range(n_maps):
                b_u8_t = torch.from_numpy(buildings_u8[mi]).to(device, non_blocking=True)
                b_in = b_u8_t.float() if is_byte else (b_u8_t.float() / 255.0)
                b_mask = b_u8_t > 127
                out_mask = ~b_mask
                bdist_t = torch.from_numpy(b_dist_px[mi]).to(device, non_blocking=True)

                edge_m = out_mask & (bdist_t < 3.5)
                canyon_m = out_mask & (bdist_t >= 3.5) & (bdist_t < 10.5)
                open_m = out_mask & (bdist_t >= 10.5)

                for start in range(0, 80, eval_bs):
                    end = start + eval_bs
                    B = end - start
                    coords = tx_coords[mi, start:end]
                    r0 = torch.from_numpy(coords[:, 0].astype(np.float32)).to(device).view(B, 1, 1)
                    c0 = torch.from_numpy(coords[:, 1].astype(np.float32)).to(device).view(B, 1, 1)

                    b_ch = b_in.view(1, 256, 256).expand(B, 256, 256)
                    tx_ch = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                    tx_val = 255.0 if is_byte else 1.0
                    tx_ch[
                        torch.arange(B, device=device),
                        torch.from_numpy(coords[:, 0]).long().to(device),
                        torch.from_numpy(coords[:, 1]).long().to(device),
                    ] = tx_val

                    dist_px = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square())
                    if channels == 2:
                        x_in = torch.stack((b_ch, tx_ch), dim=1)
                    else:
                        if dist_kind == "correct":
                            d_ch = dist_px / DISTANCE_SCALE
                        elif dist_kind == "buggy":
                            d_ch = buggy_dist_t.unsqueeze(0).expand(B, 256, 256)
                        else:
                            d_ch = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                        x_in = torch.stack((b_ch, tx_ch, d_ch), dim=1)

                    pred = model(x_in).squeeze(1).float()

                    if seed == 42:
                        for cname, (q_mi, q_ti) in qual_specs.items():
                            if q_mi == mi and start <= q_ti < end:
                                arr_q = pred[q_ti - start].cpu().numpy().astype(np.float32)
                                npz_store[f"{cname}__pred__{gid}"] = arr_q
                                grp_qual_store[f"{cname}__pred__{gid}"] = arr_q

                    y_dpm = _u8_to_target(torch.from_numpy(dpm_u8[mi, start:end]).to(device, non_blocking=True))
                    y_irt2 = _u8_to_target(torch.from_numpy(irt2_u8[mi, start:end]).to(device, non_blocking=True))
                    y_cars = _u8_to_target(torch.from_numpy(cars_u8[mi, start:end]).to(device, non_blocking=True))

                    los_b = torch.from_numpy(los_masks[mi, start:end]).to(device, non_blocking=True)
                    out_b = out_mask.unsqueeze(0).expand(B, 256, 256)
                    bld_b = b_mask.unsqueeze(0).expand(B, 256, 256)
                    nlos_b = out_b & (~los_b)

                    scalar_acc[0] += (pred.clamp(0.0, 1.0) - y_dpm).square().sum(dtype=torch.float64)
                    scalar_acc[1] += (pred < -1e-4).sum(dtype=torch.float64)
                    scalar_acc[2] += (pred > 1.0 + 1e-4).sum(dtype=torch.float64)
                    scalar_acc[3] += float(B * 256 * 256)

                    e_dpm = pred - y_dpm
                    sq_dpm = e_dpm.square()
                    ab_dpm = e_dpm.abs()

                    acc_dpm["all"][0] += sq_dpm.sum(dtype=torch.float64)
                    acc_dpm["all"][1] += ab_dpm.sum(dtype=torch.float64)
                    acc_dpm["all"][2] += float(B * 256 * 256)

                    dpm_mask_map = {
                        "outdoor": out_b,
                        "building": bld_b,
                        "los": los_b,
                        "nlos": nlos_b,
                        "edge_1_3px": edge_m.unsqueeze(0).expand(B, 256, 256),
                        "canyon_4_10px": canyon_m.unsqueeze(0).expand(B, 256, 256),
                        "open_gt10px": open_m.unsqueeze(0).expand(B, 256, 256),
                        "dist_0_50": out_b & (dist_px < 50.0),
                        "dist_50_100": out_b & (dist_px >= 50.0) & (dist_px < 100.0),
                        "dist_100_150": out_b & (dist_px >= 100.0) & (dist_px < 150.0),
                        "dist_150_200": out_b & (dist_px >= 150.0) & (dist_px < 200.0),
                        "dist_200_plus": out_b & (dist_px >= 200.0),
                    }
                    for sk, sm in dpm_mask_map.items():
                        sm_f = sm.to(torch.float32)
                        acc_dpm[sk][0] += (sq_dpm * sm_f).sum(dtype=torch.float64)
                        acc_dpm[sk][1] += (ab_dpm * sm_f).sum(dtype=torch.float64)
                        acc_dpm[sk][2] += sm_f.sum(dtype=torch.float64)

                    for acc_x, y_x in ((acc_irt2, y_irt2), (acc_cars, y_cars)):
                        ex = pred - y_x
                        sqx, abx = ex.square(), ex.abs()
                        acc_x["all"][0] += sqx.sum(dtype=torch.float64)
                        acc_x["all"][1] += abx.sum(dtype=torch.float64)
                        acc_x["all"][2] += float(B * 256 * 256)
                        for sk, sm in (("outdoor", out_b), ("los", los_b), ("nlos", nlos_b)):
                            sm_f = sm.to(torch.float32)
                            acc_x[sk][0] += (sqx * sm_f).sum(dtype=torch.float64)
                            acc_x[sk][1] += (abx * sm_f).sum(dtype=torch.float64)
                            acc_x[sk][2] += sm_f.sum(dtype=torch.float64)

            def _finalize(acc_dict: dict) -> dict:
                out = {}
                for k, t_vec in acc_dict.items():
                    sq, ab, cnt = t_vec.cpu().tolist()
                    c = max(cnt, 1.0)
                    out[k] = {
                        "rmse_db": float(math.sqrt(sq / c) * DB_RANGE),
                        "mae_db": float((ab / c) * DB_RANGE),
                        "pixels": int(cnt),
                    }
                return out

            dpm_fin = _finalize(acc_dpm)
            irt2_fin = _finalize(acc_irt2)
            cars_fin = _finalize(acc_cars)
            clamped_sq_sum, oob_below0, oob_above1, total_pix = scalar_acc.cpu().tolist()

            recomp = dpm_fin["all"]["rmse_db"]
            saved = float(saved_m["test"]["rmse_db"])
            diff_check = abs(recomp - saved)
            if diff_check > 2e-2:
                raise RuntimeError(f"Independent eval mismatch on {gid} seed {seed}: {recomp:.6f} vs {saved:.6f}")

            per_seed_out.append({
                "seed": seed,
                "saved_dpm_rmse_db": saved,
                "recomputed_dpm_rmse_db": recomp,
                "abs_verification_diff_db": diff_check,
                "clamped_dpm_rmse_db": float(math.sqrt(clamped_sq_sum / total_pix) * DB_RANGE),
                "oob_below_0_frac": float(oob_below0 / total_pix),
                "oob_above_1_frac": float(oob_above1 / total_pix),
                "oob_total_frac": float((oob_below0 + oob_above1) / total_pix),
                "dpm": dpm_fin,
                "irt2": irt2_fin,
                "carsDPM": cars_fin,
            })
            del model
            torch.cuda.empty_cache()

        n = len(per_seed_out)

        def _agg_domain(dom: str, strata_list: List[str]) -> dict:
            res = {}
            for sk in strata_list:
                rmses = [s[dom][sk]["rmse_db"] for s in per_seed_out]
                maes = [s[dom][sk]["mae_db"] for s in per_seed_out]
                res[sk] = {
                    "rmse_mean": float(np.mean(rmses)),
                    "rmse_std": float(np.std(rmses, ddof=1)) if n > 1 else 0.0,
                    "mae_mean": float(np.mean(maes)),
                    "mae_std": float(np.std(maes, ddof=1)) if n > 1 else 0.0,
                }
            return res

        all_results[gid] = {
            "n": n,
            "per_seed": per_seed_out,
            "max_verification_diff_db": float(max(s["abs_verification_diff_db"] for s in per_seed_out)),
            "summary": {
                "clamped_dpm_rmse_mean": float(np.mean([s["clamped_dpm_rmse_db"] for s in per_seed_out])),
                "oob_below_0_frac_mean": float(np.mean([s["oob_below_0_frac"] for s in per_seed_out])),
                "oob_above_1_frac_mean": float(np.mean([s["oob_above_1_frac"] for s in per_seed_out])),
                "oob_total_frac_mean": float(np.mean([s["oob_total_frac"] for s in per_seed_out])),
                "dpm": _agg_domain("dpm", dpm_strata),
                "irt2": _agg_domain("irt2", xsim_strata),
                "carsDPM": _agg_domain("carsDPM", xsim_strata),
            },
        }
        grp_cache.write_text(json.dumps(all_results[gid], indent=2), encoding="utf-8")
        np.savez_compressed(str(qual_cache), **grp_qual_store)
        s_dpm = all_results[gid]["summary"]["dpm"]
        s_irt = all_results[gid]["summary"]["irt2"]
        s_car = all_results[gid]["summary"]["carsDPM"]
        print(
            f"[D3/D4-B] {gid:22s} ({time.time() - t_g:4.1f}s) | "
            f"DPM all={s_dpm['all']['rmse_mean']:.3f} (LOS={s_dpm['los']['rmse_mean']:.3f}, NLOS={s_dpm['nlos']['rmse_mean']:.3f}) | "
            f"IRT2={s_irt['all']['rmse_mean']:.3f} | carsDPM={s_car['all']['rmse_mean']:.3f} | "
            f"verify_diff={all_results[gid]['max_verification_diff_db']:.2e}",
            flush=True,
        )

    np.savez_compressed(str(OUT_DIR / "qualitative_cases.npz"), **npz_store)
    return all_results, qual_payload


def write_part_a_md(part_a: dict, out_path: Path) -> None:
    cal = part_a["cross_hardware_calibration"]
    lines = [
        "# D3-A (Unified 55-Run Master): Per-Seed Factorial Effects (Hybrid & CNN), Positional Grounding, RadioWNet Byte Collapse & Map-Clustered Bootstrap",
        "",
        "## 0. Cross-Hardware Calibration (RTX 4070 Laptop PyTorch 2.6 vs Blackwell RTX PRO 6000 PyTorch 2.14, seed=42)",
        f"- Local RTX 4070 (`unit_correct`): Test RMSE = **{cal['local_4070_test_rmse']:.4f} dB**, MAE = **{cal['local_4070_test_mae']:.4f} dB**",
        f"- Cloud PRO 6000 (`unit_correct`): Test RMSE = **{cal['cloud_pro6000_test_rmse']:.4f} dB**, MAE = **{cal['cloud_pro6000_test_mae']:.4f} dB**",
        f"- Absolute difference = **{cal['abs_diff_rmse_db']:.4f} dB** (per-sample Pearson r = **{cal['per_sample_corr']:.5f}**)",
        "",
        "## 1. Per-Seed Main, Conditional & Interaction Effects (Test RMSE Δ in dB)",
        "| Effect | Seed 42 | Seed 123 | Seed 3407 | Mean ± SD |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    effect_keys = [
        ("hybrid_dist_at_byte", "Hybrid: Distance fix at Byte"),
        ("hybrid_dist_at_unit", "Hybrid: Distance fix at Unit"),
        ("hybrid_scale_at_buggy", "Hybrid: Scaling fix at Buggy"),
        ("hybrid_scale_at_correct", "Hybrid: Scaling fix at Correct"),
        ("hybrid_main_distance", "Hybrid: Main effect Distance"),
        ("hybrid_main_scaling", "Hybrid: Main effect Scaling"),
        ("hybrid_interaction", "Hybrid: Interaction (`dist_unit - dist_byte`)"),
        ("hybrid_combined", "Hybrid: Combined (`unit_correct - byte_buggy`)"),
        ("hybrid_uc_minus_zero", "Hybrid: `unit_correct - unit_zero`"),
        ("hybrid_ub_minus_zero", "Hybrid: `unit_buggy - unit_zero` (Accidental Coord)"),
        ("hybrid_2dpe_minus_zero", "Hybrid: `2D-PE unit_zero - no-PE unit_zero` (Causal PE)"),
        ("hybrid_2dpe_minus_ub", "Hybrid: `2D-PE unit_zero - no-PE unit_buggy`"),
        ("hybrid_uc_minus_2dpe", "Hybrid: `unit_correct - 2D-PE unit_zero` (True Tx-Dist)"),
        ("cnn_dist_at_byte", "CNN: Distance fix at Byte"),
        ("cnn_dist_at_unit", "CNN: Distance fix at Unit"),
        ("cnn_scale_at_buggy", "CNN: Scaling fix at Buggy"),
        ("cnn_scale_at_correct", "CNN: Scaling fix at Correct"),
        ("cnn_main_distance", "CNN: Main effect Distance"),
        ("cnn_main_scaling", "CNN: Main effect Scaling"),
        ("cnn_interaction", "CNN: Interaction (`dist_unit - dist_byte`)"),
        ("cnn_combined", "CNN: Combined (`unit_correct - byte_buggy`)"),
        ("cnn_uc_minus_zero", "CNN: `unit_correct - unit_zero`"),
        ("cnn_ub_minus_zero", "CNN: `unit_buggy - unit_zero`"),
        ("radiounet_firstU_unit_minus_byte", "RadioUNet firstU: `unit - byte` (Rectifier-Collapse Recovery)"),
        ("hybrid_uc_minus_radiounet_secondU", "Hybrid `unit_correct - RadioUNet secondU`"),
    ]
    for ek, elabel in effect_keys:
        vals = [part_a["per_seed_factorial"][str(s)][ek] for s in SEEDS3]
        lines.append(
            f"| {elabel} | {vals[0]:+.4f} | {vals[1]:+.4f} | {vals[2]:+.4f} | {np.mean(vals):+.4f} ± {np.std(vals, ddof=1):.4f} |"
        )

    lines += [
        "",
        "## 2. Paired Comparisons: Sample/Map Win Rates & 2,000-Resample Map-Clustered Bootstrap (99 maps)",
        "| Comparison | Global ΔRMSE (Mean±SD) | Map-Cluster Boot 95% CI | Sample Win % | Map Win % | Sample Δ (p05 / p50 / p95) |",
        "| --- | ---: | :---: | ---: | ---: | :---: |",
    ]
    for _, v in part_a["paired_comparisons"].items():
        q = v["sample_delta_quantiles_mean"]
        lines.append(
            f"| {v['label']} | {v['seed_delta_mean']:+.3f} ± {v['seed_delta_std']:.3f} | "
            f"[{v['map_cluster_boot95_low']:+.3f}, {v['map_cluster_boot95_high']:+.3f}] | "
            f"**{100*v['sample_win_rate_mean']:.2f}%** | **{100*v['map_win_rate_mean']:.1f}%** | "
            f"{q['p05']:+.2f} / {q['p50']:+.2f} / {q['p95']:+.2f} |"
        )

    lines += ["", "## 3. Stratification by Map Building Density Quartiles (Test RMSE dB, n=3)"]
    dens_cols = list(next(iter(part_a["layout_density_stratification"].values())).keys())
    lines.append("| Model | " + " | ".join(dens_cols) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(dens_cols)) + " |")
    for gid, d in part_a["layout_density_stratification"].items():
        lines.append("| `" + gid + "` | " + " | ".join(f"{d[c]['mean']:.3f}" for c in dens_cols) + " |")

    lines += ["", "## 4. Stratification by Tx Proximity to Image Border (Test RMSE dB, n=3)"]
    tx_cols = list(next(iter(part_a["tx_border_distance_stratification"].values())).keys())
    lines.append("| Model | " + " | ".join(tx_cols) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(tx_cols)) + " |")
    for gid, d in part_a["tx_border_distance_stratification"].items():
        lines.append("| `" + gid + "` | " + " | ".join(f"{d[c]['mean']:.3f}" for c in tx_cols) + " |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_part_b_md(part_b: dict, qual_meta: dict, out_path: Path) -> None:
    lines = [
        "# D3-B & D4 (All 55 Checkpoints): Regional / LOS-NLOS Stratification, Out-of-Range Rates, and Cross-Simulator Transfer (DPM → IRT2 & carsDPM)",
        "",
        "## 1. DPM Physical & Regional Stratification (Test RMSE dB, Mean±SD)",
        "| Model | n | All-Pixel | Outdoor | Building | **LOS** | **NLOS** | Edge (1–3px) | Canyon (4–10px) | Open (>10px) | Clamped RMSE | OOB % (`<0` / `>1`) |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for gid, _, _, _, _, _ in MODEL_GROUPS:
        s = part_b[gid]["summary"]
        d = s["dpm"]
        lines.append(
            f"| `{gid}` | {part_b[gid]['n']} | {d['all']['rmse_mean']:.3f}±{d['all']['rmse_std']:.3f} | "
            f"{d['outdoor']['rmse_mean']:.3f} | {d['building']['rmse_mean']:.3f} | "
            f"**{d['los']['rmse_mean']:.3f}** | **{d['nlos']['rmse_mean']:.3f}** | "
            f"{d['edge_1_3px']['rmse_mean']:.3f} | {d['canyon_4_10px']['rmse_mean']:.3f} | "
            f"{d['open_gt10px']['rmse_mean']:.3f} | {s['clamped_dpm_rmse_mean']:.3f} | "
            f"{100*s['oob_below_0_frac_mean']:.1f}% / {100*s['oob_above_1_frac_mean']:.2f}% |"
        )

    lines += [
        "",
        "## 2. DPM Outdoor RMSE by Tx Distance Band (dB, Mean)",
        "| Model | 0–50 px | 50–100 px | 100–150 px | 150–200 px | 200+ px |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gid, _, _, _, _, _ in MODEL_GROUPS:
        d = part_b[gid]["summary"]["dpm"]
        lines.append(
            f"| `{gid}` | {d['dist_0_50']['rmse_mean']:.3f} | {d['dist_50_100']['rmse_mean']:.3f} | "
            f"{d['dist_100_150']['rmse_mean']:.3f} | {d['dist_150_200']['rmse_mean']:.3f} | {d['dist_200_plus']['rmse_mean']:.3f} |"
        )

    lines += [
        "",
        "## 3. Cross-Simulator Zero-Shot Transfer (`DPM -> IRT2` and `DPM -> carsDPM`, 7,920 test samples)",
        "| Model | DPM All | **IRT2 All** | IRT2 Outdoor | IRT2 LOS | IRT2 NLOS | **carsDPM All** | carsDPM Outdoor |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gid, _, _, _, _, _ in MODEL_GROUPS:
        s = part_b[gid]["summary"]
        d, r, c = s["dpm"], s["irt2"], s["carsDPM"]
        lines.append(
            f"| `{gid}` | {d['all']['rmse_mean']:.3f} | "
            f"**{r['all']['rmse_mean']:.3f}±{r['all']['rmse_std']:.3f}** | "
            f"{r['outdoor']['rmse_mean']:.3f} | {r['los']['rmse_mean']:.3f} | {r['nlos']['rmse_mean']:.3f} | "
            f"**{c['all']['rmse_mean']:.3f}±{c['all']['rmse_std']:.3f}** | {c['outdoor']['rmse_mean']:.3f} |"
        )

    lines += [
        "",
        "## 4. Pre-Registered Qualitative Examples (Seed 42, saved in `qualitative_cases.npz`)",
        "| Case | Map ID | Tx | Building % | NLOS % | `byte_buggy` | `unit_correct` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, m in qual_meta["meta"].items():
        lines.append(
            f"| `{k}` | {m['map_id']} | {m['tx_index']} ({m['tx_coord']}) | "
            f"{100*m['building_frac']:.1f}% | {100*m['nlos_frac']:.1f}% | "
            f"{m['bb42_rmse_db']:.3f} | {m['uc42_rmse_db']:.3f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ROOT / "RadioMapSeer"
    test_map_ids = split_map_ids("legacy", "test")

    b_dir = data_root / "png" / "buildings_complete"
    tx_dir = data_root / "png" / "antennas"
    map_b_frac = np.zeros(len(test_map_ids), dtype=np.float64)
    tx_border_dist = np.zeros((len(test_map_ids), 80), dtype=np.float64)
    for mi, mid in enumerate(test_map_ids):
        b = np.asarray(io.imread(str(b_dir / f"{int(mid)}.png")), dtype=np.uint8)
        map_b_frac[mi] = float((b > 127).mean())
        for ti in range(80):
            r, c = extract_tx_coord(np.asarray(io.imread(str(tx_dir / f"{int(mid)}_{ti}.png")), dtype=np.uint8))
            tx_border_dist[mi, ti] = float(min(r, c, 255 - r, 255 - c))

    part_a = run_part_a_csv_and_bootstrap(test_map_ids, map_b_frac, tx_border_dist)
    (OUT_DIR / "d3_csv_and_bootstrap.json").write_text(json.dumps(part_a, indent=2), encoding="utf-8")
    write_part_a_md(part_a, OUT_DIR / "d3_csv_and_bootstrap.md")
    print("[D3-A] Saved unified 55-run d3_csv_and_bootstrap.json and .md", flush=True)

    part_b, qual_meta = run_part_b_and_c_frozen_gpu(data_root, test_map_ids, device)
    (OUT_DIR / "d3_d4_regional_and_xsim.json").write_text(
        json.dumps({"results": part_b, "qualitative_cases": qual_meta}, indent=2), encoding="utf-8"
    )
    write_part_b_md(part_b, qual_meta, OUT_DIR / "d3_d4_regional_and_xsim.md")
    print("[D3/D4-B] Saved unified 55-run d3_d4_regional_and_xsim.json, .md, and qualitative_cases.npz", flush=True)


if __name__ == "__main__":
    main()
