"""D2: Ground-Truth Physical Validation of Radial Monotonicity Prior + LOS/NLOS Stratification.

Applies the exact aligned finite-difference radial monotonicity operator from common.py
directly to:
  1) Ground-truth DPM (val 8,000 + test 7,920)
  2) Ground-truth IRT2 (val 8,000 + test 7,920)
  3) Ground-truth carsDPM (test 7,920)
Stratified by:
  - LOS vs NLOS (via vectorized 2D ray-casting)
  - Tx Euclidean distance bands ([0,50), [50,100), [100,150), [150,200), [200,362] px)
  - Proximity to nearest building boundary (1-3 px, 4-10 px, >10 px)
Also measures MSE vs weighted radial-regularizer gradient norms & cosine alignment across
the trained regularizer sweep (lambda in {0, 0.003, 0.03, 0.3}, 3 seeds) on validation data.

Outputs:
  access_diagnostics/outputs/d2_prior_gt_physics.json
  access_diagnostics/outputs/d2_prior_gt_physics.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DB_RANGE,
    DISTANCE_SCALE,
    TARGET_THRESHOLD,
    ControlledRadioMapDataset,
    RegularizedMSE,
    HybridRadioUNet,
    _aligned_gradients,
    load_state_dict_file,
    split_map_ids,
)
from geometry_utils import (  # noqa: E402
    compute_building_distance_px,
    compute_los_masks_for_map,
    extract_tx_coord,
    verify_raycaster_vs_bresenham,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"
SEEDS = (42, 123, 3407)
REG_LAMBDAS = (
    ("0", 0.0, "radial_unit_outdoor_lambda_0"),
    ("0.003", 0.003, "radial_unit_outdoor_lambda_0p003"),
    ("0.03", 0.03, "radial_unit_outdoor_lambda_0p03"),
    ("0.3", 0.3, "radial_unit_outdoor_lambda_0p3"),
)

DIST_BINS = [
    ("0-50px", 0.0, 50.0),
    ("50-100px", 50.0, 100.0),
    ("100-150px", 100.0, 150.0),
    ("150-200px", 150.0, 200.0),
    ("200+px", 200.0, 400.0),
]

EDGE_BINS = [
    ("near_edge_1_3px", 0.0, 3.5),
    ("mid_canyon_4_10px", 3.5, 10.5),
    ("open_gt10px", 10.5, 400.0),
]


def _target_from_u8(arr_u8: np.ndarray) -> np.ndarray:
    g = arr_u8.astype(np.float32) / 255.0
    g = np.maximum(g, TARGET_THRESHOLD)
    return (g - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)


@torch.no_grad()
def analyze_gt_monotonicity(
    data_root: Path,
    phase: str,
    sim_name: str,
    device: torch.device,
) -> Dict[str, object]:
    """Compute exact ground-truth radial monotonicity violations stratified by LOS/NLOS, Tx distance, and building proximity."""
    map_ids = split_map_ids("legacy", phase)
    b_dir = data_root / "png" / "buildings_complete"
    tx_dir = data_root / "png" / "antennas"
    g_dir = data_root / "gain" / sim_name

    ys_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 256)

    # Accumulators for strata
    strata_names = (
        ["outdoor_all", "los", "nlos"]
        + [f"dist_{name}" for name, _, _ in DIST_BINS]
        + [f"edge_{name}" for name, _, _ in EDGE_BINS]
        + ["los_near_edge", "los_open", "nlos_near_edge", "nlos_open"]
    )
    acc = {
        k: {
            "count": 0.0,
            "viol_gt0": 0.0,         # directional > 1e-6 (any outward increase)
            "viol_gt_0p08db": 0.0,   # directional > 0.001 (0.08 dB/px)
            "viol_gt_0p4db": 0.0,    # directional > 0.005 (0.40 dB/px)
            "viol_gt_0p8db": 0.0,    # directional > 0.01  (0.80 dB/px)
            "pos_sum": 0.0,          # sum of relu(directional)
            "weighted_num": 0.0,     # sum of w * relu(directional)
            "weighted_den": 0.0,     # sum of w
        }
        for k in strata_names
    }
    per_sample_r_rad = []
    los_outdoor_frac_sum = 0.0
    n_samples = 0

    for map_id in map_ids:
        b_u8 = np.asarray(io.imread(str(b_dir / f"{int(map_id)}.png")))
        b_dist = compute_building_distance_px(b_u8)  # (256, 256)

        tx_coords = np.zeros((80, 2), dtype=np.int32)
        gains = np.zeros((80, 256, 256), dtype=np.float32)
        for tx_i in range(80):
            tx_u8 = np.asarray(io.imread(str(tx_dir / f"{int(map_id)}_{tx_i}.png")))
            tx_coords[tx_i] = extract_tx_coord(tx_u8)
            g_u8 = np.asarray(io.imread(str(g_dir / f"{int(map_id)}_{tx_i}.png")))
            gains[tx_i] = _target_from_u8(g_u8)

        los_np = compute_los_masks_for_map(b_u8, tx_coords, device=device)  # (80, 256, 256)

        # Move to GPU for exact aligned gradient computation matching common.py
        b_t = torch.from_numpy((b_u8.astype(np.float32) / 255.0)).to(device).view(1, 1, 256, 256).expand(80, 1, 256, 256)
        y_t = torch.from_numpy(gains).to(device).unsqueeze(1)  # (80, 1, 256, 256)

        r0 = torch.from_numpy(tx_coords[:, 0].astype(np.float32)).to(device).view(80, 1, 1)
        c0 = torch.from_numpy(tx_coords[:, 1].astype(np.float32)).to(device).view(80, 1, 1)
        dist_px = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square())  # (80, 256, 256)
        d_t = (dist_px / DISTANCE_SCALE).unsqueeze(1)  # (80, 1, 256, 256)

        # Exact _aligned_gradients from common.py
        gy_x, gy_y = _aligned_gradients(y_t)
        gb_x, gb_y = _aligned_gradients(b_t)
        gd_x, gd_y = _aligned_gradients(d_t)

        w_bound = torch.exp(-10.0 * torch.sqrt(gb_x.square() + gb_y.square() + 1e-8))
        gd_norm = torch.sqrt(gd_x.square() + gd_y.square()).clamp_min(1e-8)
        directional = gy_x * (gd_x / gd_norm) + gy_y * (gd_y / gd_norm)  # (80, 1, 255, 255)
        pos = F.relu(directional)

        outdoor = (b_t[:, :, :-1, :-1] < 0.5)
        w_valid = w_bound * outdoor.to(y_t.dtype)

        # Per-sample exact R_rad
        num_s = (w_valid * pos).sum(dim=(1, 2, 3))
        den_s = w_valid.sum(dim=(1, 2, 3)).clamp_min(1.0)
        per_sample_r_rad.extend((num_s / den_s).cpu().tolist())

        # Masks on aligned 255x255 grid
        los_m = torch.from_numpy(los_np[:, :-1, :-1]).to(device).unsqueeze(1) & outdoor
        nlos_m = outdoor & (~los_m)
        dist_m = dist_px[:, :-1, :-1].unsqueeze(1)
        bdist_m = torch.from_numpy(b_dist[:-1, :-1]).to(device).view(1, 1, 255, 255).expand(80, 1, 255, 255)

        los_outdoor_frac_sum += float(los_m.sum().item() / max(outdoor.sum().item(), 1)) * 80.0
        n_samples += 80

        masks = {
            "outdoor_all": outdoor,
            "los": los_m,
            "nlos": nlos_m,
            "los_near_edge": los_m & (bdist_m < 3.5),
            "los_open": los_m & (bdist_m >= 10.5),
            "nlos_near_edge": nlos_m & (bdist_m < 3.5),
            "nlos_open": nlos_m & (bdist_m >= 10.5),
        }
        for name, lo, hi in DIST_BINS:
            masks[f"dist_{name}"] = outdoor & (dist_m >= lo) & (dist_m < hi)
        for name, lo, hi in EDGE_BINS:
            masks[f"edge_{name}"] = outdoor & (bdist_m >= lo) & (bdist_m < hi)

        gt0 = directional > 1e-6
        gt_001 = directional > 0.001
        gt_005 = directional > 0.005
        gt_010 = directional > 0.01

        for k, m in masks.items():
            cnt = float(m.sum().item())
            if cnt == 0:
                continue
            a = acc[k]
            a["count"] += cnt
            a["viol_gt0"] += float((gt0 & m).sum().item())
            a["viol_gt_0p08db"] += float((gt_001 & m).sum().item())
            a["viol_gt_0p4db"] += float((gt_005 & m).sum().item())
            a["viol_gt_0p8db"] += float((gt_010 & m).sum().item())
            a["pos_sum"] += float(pos[m].sum().item())
            a["weighted_num"] += float((w_bound * pos)[m].sum().item())
            a["weighted_den"] += float(w_bound[m].sum().item())

    strata_summary = {}
    for k, a in acc.items():
        cnt = max(a["count"], 1.0)
        v_cnt = max(a["viol_gt0"], 1.0)
        strata_summary[k] = {
            "edge_count": int(a["count"]),
            "viol_rate_any": a["viol_gt0"] / cnt,
            "viol_rate_gt_0p08db": a["viol_gt_0p08db"] / cnt,
            "viol_rate_gt_0p4db": a["viol_gt_0p4db"] / cnt,
            "viol_rate_gt_0p8db": a["viol_gt_0p8db"] / cnt,
            "mean_pos_norm": a["pos_sum"] / cnt,
            "mean_pos_db_per_px": (a["pos_sum"] / cnt) * DB_RANGE,
            "mean_pos_db_given_viol": (a["pos_sum"] / v_cnt) * DB_RANGE,
            "weighted_r_rad": a["weighted_num"] / max(a["weighted_den"], 1.0),
        }

    arr_r = np.array(per_sample_r_rad, dtype=np.float64)
    return {
        "phase": phase,
        "simulator": sim_name,
        "maps": int(len(map_ids)),
        "samples": int(n_samples),
        "mean_los_fraction_of_outdoor": float(los_outdoor_frac_sum / n_samples),
        "per_sample_r_rad": {
            "mean": float(arr_r.mean()),
            "std": float(arr_r.std(ddof=1)),
            "median": float(np.median(arr_r)),
            "p90": float(np.quantile(arr_r, 0.90)),
            "p99": float(np.quantile(arr_r, 0.99)),
        },
        "strata": strata_summary,
    }


def analyze_regularizer_gradients(data_root: Path, device: torch.device, n_batches: int = 16) -> Dict[str, dict]:
    """Measure MSE vs weighted radial-prior gradient norms & cosine alignment on val batches."""
    ds = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")
    batch_size = 16
    idxs = np.linspace(0, len(ds) - 1, num=n_batches * batch_size, dtype=int)
    batches = []
    for b in range(n_batches):
        sl = idxs[b * batch_size:(b + 1) * batch_size]
        xs = torch.stack([ds[int(i)][0] for i in sl], dim=0)
        ys = torch.stack([ds[int(i)][1] for i in sl], dim=0)
        batches.append((xs, ys))

    reg_loss = RegularizedMSE(kind="radial_unit_outdoor", weight=1.0)
    results = {}

    for lam_tag, lam_val, cell_dir in REG_LAMBDAS:
        per_seed = []
        for seed in SEEDS:
            ckpt = ROOT / "paper_experiments" / "results" / "regularizer" / cell_dir / f"seed_{seed}" / "best.pt"
            model = HybridRadioUNet(inputs=3, output_sigmoid=False).to(device)
            model.load_state_dict(load_state_dict_file(ckpt, device), strict=True)
            model.eval()
            params = [p for p in model.parameters() if p.requires_grad]

            mse_norms, raw_reg_norms, w_reg_norms, cos_sims, mse_vals, reg_vals = [], [], [], [], [], []
            for xb, yb in batches:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                mse = F.mse_loss(pred, yb)
                reg = reg_loss.regularizer(pred, xb)

                g_mse = torch.autograd.grad(mse, params, retain_graph=True)
                g_reg = torch.autograd.grad(reg, params, retain_graph=False)

                v_mse = torch.cat([g.reshape(-1) for g in g_mse])
                v_reg = torch.cat([g.reshape(-1) for g in g_reg])

                n_m = float(v_mse.norm(2).item())
                n_r = float(v_reg.norm(2).item())
                cos = float(F.cosine_similarity(v_mse.unsqueeze(0), v_reg.unsqueeze(0)).item())

                mse_norms.append(n_m)
                raw_reg_norms.append(n_r)
                w_reg_norms.append(lam_val * n_r)
                cos_sims.append(cos)
                mse_vals.append(float(mse.item()))
                reg_vals.append(float(reg.item()))

            per_seed.append({
                "seed": seed,
                "val_mse_mean": float(np.mean(mse_vals)),
                "val_reg_mean": float(np.mean(reg_vals)),
                "weighted_reg_to_mse_loss_ratio": float(lam_val * np.mean(reg_vals) / max(np.mean(mse_vals), 1e-12)),
                "grad_norm_mse": float(np.mean(mse_norms)),
                "grad_norm_reg_raw": float(np.mean(raw_reg_norms)),
                "grad_norm_reg_weighted": float(np.mean(w_reg_norms)),
                "grad_norm_ratio_weighted_over_mse": float(np.mean(w_reg_norms) / max(np.mean(mse_norms), 1e-12)),
                "grad_cosine_mse_reg": float(np.mean(cos_sims)),
                "grad_conflict_batch_frac": float(np.mean([c < 0 for c in cos_sims])),
            })

        def _agg(key: str):
            vals = [s[key] for s in per_seed]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

        results[lam_tag] = {
            "lambda": lam_val,
            "per_seed": per_seed,
            "summary": {
                k: _agg(k)
                for k in (
                    "val_mse_mean",
                    "val_reg_mean",
                    "weighted_reg_to_mse_loss_ratio",
                    "grad_norm_mse",
                    "grad_norm_reg_raw",
                    "grad_norm_reg_weighted",
                    "grad_norm_ratio_weighted_over_mse",
                    "grad_cosine_mse_reg",
                    "grad_conflict_batch_frac",
                )
            },
        }
    return results


def write_markdown(payload: dict, out_path: Path) -> None:
    lines = [
        "# D2: Ground-Truth Physical Validation of Radial Monotonicity Prior & LOS/NLOS Analysis",
        "",
        f"Ray-caster verification vs exact Bresenham line algorithm: **{100*payload['raycaster_bresenham_agreement']:.2f}%** agreement.",
        "",
        "## 1. Ground-Truth Outward Radial Monotonicity Violations (DPM vs IRT2 vs carsDPM)",
        "| Dataset / Split | Mean LOS % | Mean GT `R_rad` | Outdoor Any Viol % | Outdoor >0.08 dB % | Outdoor >0.4 dB % | LOS Any Viol % | NLOS Any Viol % | LOS Mean Viol (dB/px) | NLOS Mean Viol (dB/px) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, d in payload["gt_monotonicity"].items():
        st = d["strata"]
        lines.append(
            f"| `{key}` | {100*d['mean_los_fraction_of_outdoor']:.1f}% | "
            f"{d['per_sample_r_rad']['mean']:.5f} | "
            f"{100*st['outdoor_all']['viol_rate_any']:.2f}% | "
            f"{100*st['outdoor_all']['viol_rate_gt_0p08db']:.2f}% | "
            f"{100*st['outdoor_all']['viol_rate_gt_0p4db']:.2f}% | "
            f"{100*st['los']['viol_rate_any']:.2f}% | "
            f"{100*st['nlos']['viol_rate_any']:.2f}% | "
            f"{st['los']['mean_pos_db_per_px']:.4f} | "
            f"{st['nlos']['mean_pos_db_per_px']:.4f} |"
        )

    for ds_key in ("val_DPM", "test_DPM", "test_IRT2"):
        d = payload["gt_monotonicity"][ds_key]
        lines += [
            "",
            f"### Stratification Breakdown: `{ds_key}`",
            "| Stratum | Edges | Any Viol % | >0.08 dB % | >0.40 dB % | >0.80 dB % | Mean Viol (dB/px) | Mean Viol Given Viol>0 (dB/px) | Weighted `R_rad` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for sname, sv in d["strata"].items():
            lines.append(
                f"| `{sname}` | {sv['edge_count']:,} | {100*sv['viol_rate_any']:.2f}% | "
                f"{100*sv['viol_rate_gt_0p08db']:.2f}% | {100*sv['viol_rate_gt_0p4db']:.2f}% | "
                f"{100*sv['viol_rate_gt_0p8db']:.2f}% | {sv['mean_pos_db_per_px']:.4f} | "
                f"{sv['mean_pos_db_given_viol']:.4f} | {sv['weighted_r_rad']:.5f} |"
            )

    lines += [
        "",
        "## 2. Regularizer vs. MSE Gradient Norms & Cosine Alignment on Validation Batches (n=3)",
        "| `lambda` | Val `R_rad(pred)` | Loss Ratio `lambda*R/MSE` | `||grad MSE||` | `||grad lambda*R||` | Grad Ratio `||g_reg||/||g_mse||` | Cosine `cos(g_mse, g_reg)` | Conflict Batches (`cos<0`) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lam_tag, _, _ in REG_LAMBDAS:
        s = payload["regularizer_gradients"][lam_tag]["summary"]
        lines.append(
            f"| {lam_tag} | {s['val_reg_mean']['mean']:.5f} | "
            f"{100*s['weighted_reg_to_mse_loss_ratio']['mean']:.2f}% | "
            f"{s['grad_norm_mse']['mean']:.4f} | "
            f"{s['grad_norm_reg_weighted']['mean']:.4f} | "
            f"**{100*s['grad_norm_ratio_weighted_over_mse']['mean']:.1f}%** | "
            f"**{s['grad_cosine_mse_reg']['mean']:+.4f}**±{s['grad_cosine_mse_reg']['std']:.4f} | "
            f"{100*s['grad_conflict_batch_frac']['mean']:.1f}% |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ROOT / "RadioMapSeer"
    print(f"[D2] Device: {device}")

    # Sanity-check ray-caster against exact Bresenham on map 1 / Tx 0
    b1 = np.asarray(io.imread(str(data_root / "png" / "buildings_complete" / "1.png")))
    t1 = extract_tx_coord(np.asarray(io.imread(str(data_root / "png" / "antennas" / "1_0.png"))))
    agree = verify_raycaster_vs_bresenham(b1, t1[0], t1[1], device)
    print(f"[D2] Ray-caster vs Bresenham agreement: {100*agree:.2f}%")

    gt_results = {}
    for key, phase, sim in [
        ("val_DPM", "val", "DPM"),
        ("test_DPM", "test", "DPM"),
        ("val_IRT2", "val", "IRT2"),
        ("test_IRT2", "test", "IRT2"),
        ("test_carsDPM", "test", "carsDPM"),
    ]:
        print(f"[D2] Analyzing GT monotonicity for {key}...")
        gt_results[key] = analyze_gt_monotonicity(data_root, phase, sim, device)
        st = gt_results[key]["strata"]
        print(
            f"     -> {key}: LOS={100*gt_results[key]['mean_los_fraction_of_outdoor']:.1f}%, "
            f"Outdoor viol={100*st['outdoor_all']['viol_rate_any']:.2f}%, "
            f"LOS viol={100*st['los']['viol_rate_any']:.2f}%, "
            f"NLOS viol={100*st['nlos']['viol_rate_any']:.2f}%"
        )

    print("[D2] Measuring regularizer vs MSE gradient norms & cosine alignment...")
    reg_grads = analyze_regularizer_gradients(data_root, device, n_batches=16)

    payload = {
        "device": str(device),
        "raycaster_bresenham_agreement": agree,
        "gt_monotonicity": gt_results,
        "regularizer_gradients": reg_grads,
    }
    json_path = OUT_DIR / "d2_prior_gt_physics.json"
    md_path = OUT_DIR / "d2_prior_gt_physics.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(payload, md_path)
    print(f"[D2] Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
