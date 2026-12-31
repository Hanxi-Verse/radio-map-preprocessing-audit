"""D7: Spatial, Quantization-Tolerant GT Monotonicity, Receptive-Field, and Reference-Metric Diagnostics.

Runs strictly on already-trained checkpoints and ground-truth RadioMapSeer data (zero retraining):
  1) Quantization-Tolerant & Flat-Zero Shadow-Floor GT Monotonicity Audit:
     - Strict 3-pixel wall-free same-stratum stencil (matching LOS-gated training mask) AND legacy anchor-only stencil
     - Exact violation rates at >0 dB, >0.392 dB/px (>1 8-bit PNG step), >0.40 dB/px, >0.784 dB/px (>2 steps), >0.80 dB/px
     - Flat zero-clipped shadow-floor fraction across DPM val/test, IRT2 test, carsDPM test
     - Absolute per-seed LOS / NLOS / Near-Edge shifts for lambda = 0 -> 0.3
  2) Fine-Grained 10-px Tx-Distance Curve, Distance-Controlled Border Analysis, and Full Output RF:
     - Exact 26-bin (10-px width, 0..260 px) outdoor RMSE curve across key models (3-seed mean)
     - Mean Tx-to-outdoor-pixel distance per Tx-border quartile Q1..Q4
     - Distance-controlled border stratification (Q1..Q4 RMSE inside fixed pixel-to-Tx distance bands)
     - Empirical impulse-gradient full-network theoretical receptive field (encoder + decoder)
  3) Reference Benchmark on Original RadioUNet (Levie et al., IEEE TWC 2021) Normalized Metrics:
     - Normalized RMSE in [0, 1] and NMSE = sum((y_hat - y)^2) / sum(y^2) on DPM test
  4) Map-Clustered Bootstrap 95% CI for Factorial Interaction Terms & Main Effects (n=3)

Outputs:
  access_diagnostics/outputs/d7_deep_review_diagnostics.json
  access_diagnostics/outputs/d7_deep_review_diagnostics.md
"""

from __future__ import annotations

import argparse
import csv
import importlib.machinery
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

if importlib.util.find_spec("skimage") is None:
    _sk = types.ModuleType("skimage")
    _sk.__spec__ = importlib.machinery.ModuleSpec("skimage", None)
    _sk_io = types.ModuleType("skimage.io")
    _sk_io.__spec__ = importlib.machinery.ModuleSpec("skimage.io", None)
    _sk_io.imread = lambda p: np.asarray(Image.open(p), dtype=np.uint8)
    _sk.io = _sk_io
    sys.modules["skimage"] = _sk
    sys.modules["skimage.io"] = _sk_io
if importlib.util.find_spec("tqdm") is None:
    _tq = types.ModuleType("tqdm")
    _tq.__spec__ = importlib.machinery.ModuleSpec("tqdm", None)
    _tq.tqdm = lambda it, *a, **kw: it
    sys.modules["tqdm"] = _tq

from skimage import io

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(ROOT / "access_experiments" / "baselines"))
sys.path.insert(0, str(ROOT / "colab_runners"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DB_RANGE, DISTANCE_SCALE, TARGET_THRESHOLD, HybridRadioUNet, load_state_dict_file, split_map_ids  # noqa: E402
from models import CNNOnly, RadioStage  # noqa: E402
from geometry_utils import compute_building_distance_px, compute_los_masks_for_map, extract_tx_coord  # noqa: E402
import train_h100 as th  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
SEEDS = (42, 123, 3407)


def _target_from_u8(arr_u8: np.ndarray) -> np.ndarray:
    g = arr_u8.astype(np.float32) / 255.0
    g = np.maximum(g, TARGET_THRESHOLD)
    return (g - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)


# ---------------------------------------------------------------------------
# Part 1: Quantization Tolerance + Flat-Zero Edge Fraction + Per-Seed Abs Shifts
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_m7_quant_and_flat_audit(data_root: Path, device: torch.device) -> Dict[str, object]:
    """Audit GT monotonicity with quantization tolerances and explicit zero-clipped flat-edge fractions."""
    d2_existing = json.loads((OUT_DIR / "d2_prior_gt_physics.json").read_text(encoding="utf-8"))
    b_dir = data_root / "png" / "buildings_complete"
    tx_dir = data_root / "png" / "antennas"

    ys_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 256)

    flat_summary = {}
    # Group datasets by split phase so building/antenna PNGs and 2D ray-cast LOS masks are computed ONCE per map!
    phase_groups = [
        ("val", [("val_DPM", "DPM")]),
        ("test", [("test_DPM", "DPM"), ("test_IRT2", "IRT2"), ("test_carsDPM", "carsDPM")]),
    ]
    strata_keys = ("outdoor_all", "los", "nlos", "los_open", "los_near_edge", "nlos_open", "nlos_near_edge")
    q1_thr = (100.0 / 255.0) / DB_RANGE  # 1 PNG step = 100/255 = 0.392157 dB -> 0.00490196 normalized
    q2_thr = 2.0 * q1_thr

    for phase, sim_list in phase_groups:
        map_ids = split_map_ids("legacy", phase)
        acc_by_key = {
            key: {
                k: {"total": 0.0, "flat_zero": 0.0, "nonflat": 0.0, "viol_any": 0.0, "viol_gt1q": 0.0, "viol_gt2q": 0.0}
                for k in strata_keys
            }
            for key, _ in sim_list
        }
        g_dirs = {key: data_root / "gain" / sim for key, sim in sim_list}

        for mid in map_ids:
            b_u8 = np.asarray(io.imread(str(b_dir / f"{mid}.png")), dtype=np.uint8)
            b_dist = compute_building_distance_px(b_u8)
            tx_coords = np.zeros((80, 2), dtype=np.int32)
            for ti in range(80):
                tx_u8 = np.asarray(io.imread(str(tx_dir / f"{mid}_{ti}.png")), dtype=np.uint8)
                tx_coords[ti] = extract_tx_coord(tx_u8)

            los_np = compute_los_masks_for_map(b_u8, tx_coords, device=device)
            b_out = torch.from_numpy(b_u8 <= 127).to(device)
            bdist_t = torch.from_numpy(b_dist[:-1, :-1]).to(device).unsqueeze(0).expand(80, -1, -1)
            los_t = torch.from_numpy(los_np).to(device)

            r0 = torch.from_numpy(tx_coords[:, 0]).to(device).float().view(80, 1, 1)
            c0 = torch.from_numpy(tx_coords[:, 1]).to(device).float().view(80, 1, 1)
            d_t = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE
            gd_x = d_t[:, :-1, :-1] - d_t[:, :-1, 1:]
            gd_y = d_t[:, :-1, :-1] - d_t[:, 1:, :-1]
            gn = torch.sqrt(gd_x.square() + gd_y.square()).clamp_min(1e-8)
            ud_x = gd_x / gn
            ud_y = gd_y / gn

            out_mask = b_out[:-1, :-1].unsqueeze(0).expand(80, -1, -1)
            los_m = los_t[:, :-1, :-1] & out_mask
            nlos_m = (~los_t[:, :-1, :-1]) & out_mask
            masks = (
                ("outdoor_all", out_mask),
                ("los", los_m),
                ("nlos", nlos_m),
                ("los_open", los_m & (bdist_t >= 10.5)),
                ("los_near_edge", los_m & (bdist_t < 3.5)),
                ("nlos_open", nlos_m & (bdist_t >= 10.5)),
                ("nlos_near_edge", nlos_m & (bdist_t < 3.5)),
            )

            for key, _ in sim_list:
                g_dir = g_dirs[key]
                gains = np.zeros((80, 256, 256), dtype=np.float32)
                for ti in range(80):
                    gains[ti] = _target_from_u8(np.asarray(io.imread(str(g_dir / f"{mid}_{ti}.png")), dtype=np.uint8))
                y_t = torch.from_numpy(gains).to(device)
                gy_x = y_t[:, :-1, :-1] - y_t[:, :-1, 1:]
                gy_y = y_t[:, :-1, :-1] - y_t[:, 1:, :-1]
                directional = gy_x * ud_x + gy_y * ud_y

                # Clipped zero-floor flat edge: anchor AND both forward neighbors equal 0.0 (below -127 dB floor)
                y00 = y_t[:, :-1, :-1]
                y01 = y_t[:, :-1, 1:]
                y10 = y_t[:, 1:, :-1]
                is_flat_zero = (y00 <= 1e-7) & (y01 <= 1e-7) & (y10 <= 1e-7)
                acc = acc_by_key[key]
                for sname, smask in masks:
                    acc[sname]["total"] += float(smask.sum().item())
                    fz = smask & is_flat_zero
                    nf = smask & (~is_flat_zero)
                    acc[sname]["flat_zero"] += float(fz.sum().item())
                    acc[sname]["nonflat"] += float(nf.sum().item())
                    acc[sname]["viol_any"] += float((smask & (directional > 1e-6)).sum().item())
                    acc[sname]["viol_gt1q"] += float((smask & (directional > q1_thr)).sum().item())
                    acc[sname]["viol_gt2q"] += float((smask & (directional > q2_thr)).sum().item())

        for key, _ in sim_list:
            acc = acc_by_key[key]
            res_ds = {}
            for sname, v in acc.items():
                tot = max(v["total"], 1.0)
                nf = max(v["nonflat"], 1.0)
                res_ds[sname] = {
                    "edge_count": int(v["total"]),
                    "flat_zero_frac": v["flat_zero"] / tot,
                    "viol_any_raw": v["viol_any"] / tot,
                    "viol_gt1q_raw": v["viol_gt1q"] / tot,
                    "viol_gt2q_raw": v["viol_gt2q"] / tot,
                    "viol_any_nonflat": v["viol_any"] / nf,
                    "viol_gt1q_nonflat": v["viol_gt1q"] / nf,
                    "viol_gt2q_nonflat": v["viol_gt2q"] / nf,
                }
            # Preserve backward-compatible near-edge / open >0.4 dB and >0.8 dB fields from d2_existing
            d2s = d2_existing["gt_monotonicity"][key]["strata"]
            for sk in ("los_open", "los_near_edge", "nlos_open", "nlos_near_edge"):
                if res_ds[sk]["edge_count"] != int(d2s[sk]["edge_count"]):
                    raise RuntimeError(
                        f"Edge count mismatch for {key}/{sk}: {res_ds[sk]['edge_count']} vs d2 {d2s[sk]['edge_count']}"
                    )
                if abs(res_ds[sk]["viol_any_raw"] - float(d2s[sk]["viol_rate_any"])) > 1e-5:
                    raise RuntimeError(
                        f"viol_any mismatch for {key}/{sk}: {res_ds[sk]['viol_any_raw']} vs d2 {d2s[sk]['viol_rate_any']}"
                    )
                res_ds[sk]["viol_any"] = d2s[sk]["viol_rate_any"]
                res_ds[sk]["viol_gt_0p4db"] = d2s[sk]["viol_rate_gt_0p4db"]
                res_ds[sk]["viol_gt_0p8db"] = d2s[sk]["viol_rate_gt_0p8db"]
            flat_summary[key] = res_ds

    # Per-seed absolute shifts for lambda 0 -> 0.3 from d3_d4_regional_and_xsim.json
    d3b = json.loads((OUT_DIR / "d3_d4_regional_and_xsim.json").read_text(encoding="utf-8"))
    per_seed_shifts = {}
    for region in ("all", "los", "nlos", "edge_1_3px", "open_gt10px"):
        vals0 = [r["dpm"][region]["rmse_db"] for r in d3b["results"]["reg_lam0"]["per_seed"]]
        vals3 = [r["dpm"][region]["rmse_db"] for r in d3b["results"]["reg_lam0p3"]["per_seed"]]
        diffs = [v3 - v0 for v0, v3 in zip(vals0, vals3)]
        per_seed_shifts[region] = {
            "seeds": list(SEEDS),
            "lam0": [round(x, 4) for x in vals0],
            "lam0p3": [round(x, 4) for x in vals3],
            "delta_per_seed": [round(x, 4) for x in diffs],
            "delta_mean": float(np.mean(diffs)),
            "delta_std": float(np.std(diffs, ddof=1)),
        }

    return {"gt_quant_and_flat": flat_summary, "regularizer_per_seed_abs_shifts": per_seed_shifts}


# ---------------------------------------------------------------------------
# Part 2: Exact Full Output Receptive Field (Impulse Gradient Verification)
# ---------------------------------------------------------------------------
def measure_full_theoretical_rf() -> Dict[str, object]:
    """Measure exact encoder-only AND full encoder+decoder theoretical RF using positive-weight + AvgPool impulse backprop."""
    def _replace_maxpool_with_avgpool(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.MaxPool2d):
                setattr(module, name, nn.AvgPool2d(kernel_size=child.kernel_size, stride=child.stride, padding=child.padding))
            else:
                _replace_maxpool_with_avgpool(child)

    def _measure_module_rf(model: nn.Module, in_ch: int, target_fn) -> Dict[str, int]:
        model = model.eval()
        _replace_maxpool_with_avgpool(model)
        # Replace all conv/convT weights with positive constants and biases with 0 so no cancellation occurs
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.constant_(m.weight, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, 0.001)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        x = torch.ones((1, in_ch, 256, 256), dtype=torch.float32, requires_grad=True)
        out = target_fn(model, x)
        cy, cx = out.shape[2] // 2, out.shape[3] // 2
        out[0, 0, cy, cx].backward()
        grad_nz = (x.grad[0].abs().sum(dim=0) > 0)
        ys_nz, xs_nz = torch.where(grad_nz)
        span_y = int(ys_nz.max().item() - ys_nz.min().item() + 1)
        span_x = int(xs_nz.max().item() - xs_nz.min().item() + 1)
        return {"rf_y_px": span_y, "rf_x_px": span_x, "max_rf_px": max(span_y, span_x), "center_out": [cy, cx]}

    enc_rf = _measure_module_rf(CNNOnly(), 3, lambda m, x: m.layer3(m.layer2(m.layer1(m.layer0(x)))))
    full_cnn_rf = _measure_module_rf(CNNOnly(), 3, lambda m, x: m(x))
    full_hyb_rf = _measure_module_rf(HybridRadioUNet(inputs=3), 3, lambda m, x: m(x))
    full_rad_rf = _measure_module_rf(RadioStage("firstU"), 2, lambda m, x: m(x))
    return {
        "shallow_encoder_bottleneck_rf": enc_rf,
        "cnn_only_full_output_rf": full_cnn_rf,
        "hybrid_full_output_rf": full_hyb_rf,
        "radiownet_firstU_full_output_rf": full_rad_rf,
    }


# ---------------------------------------------------------------------------
# Part 3: Fine-Grained 10-px Tx-Distance Curve + Distance-Controlled Border + Levie Metrics
# ---------------------------------------------------------------------------
def _load_model_for_group(gid: str, seed: int, device: torch.device) -> Tuple[nn.Module, str, int]:
    p_exp = ROOT / "paper_experiments" / "results"
    p_acc = ROOT / "access_experiments" / "results"
    if gid == "hybrid_byte_buggy":
        m = HybridRadioUNet(inputs=3); ck = p_exp / f"factorial/byte_buggy/seed_{seed}/best.pt"; prep, ch = "byte_buggy", 3
    elif gid == "hybrid_unit_buggy":
        m = HybridRadioUNet(inputs=3); ck = p_exp / f"factorial/unit_buggy/seed_{seed}/best.pt"; prep, ch = "unit_buggy", 3
    elif gid == "hybrid_unit_correct":
        m = HybridRadioUNet(inputs=3); ck = p_exp / f"factorial/unit_correct/seed_{seed}/best.pt"; prep, ch = "unit_correct", 3
    elif gid == "hybrid_unit_zero":
        m = HybridRadioUNet(inputs=3); ck = p_acc / f"phase1_zero_distance/factorial/unit_zero/seed_{seed}/best.pt"; prep, ch = "unit_zero", 3
    elif gid == "hybrid_2dpe_unit_zero":
        m = th.HybridRadioUNet(inputs=3, use_2d_pe=True); ck = p_acc / f"phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{seed}/best.pt"; prep, ch = "unit_zero", 3
    elif gid == "cnn_unit_zero":
        m = CNNOnly(); ck = p_acc / f"phase2_cnn/factorial/cnn_identity__unit_zero__single/seed_{seed}/best.pt"; prep, ch = "unit_zero", 3
    elif gid == "cnn_unit_correct":
        m = CNNOnly(); ck = p_acc / f"phase2_cnn/factorial/cnn_identity__unit_correct__single/seed_{seed}/best.pt"; prep, ch = "unit_correct", 3
    elif gid == "radiounet_firstU":
        m = RadioStage("firstU"); ck = p_acc / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__firstU/seed_{seed}/best.pt"; prep, ch = "unit_zero", 2
    elif gid == "radiounet_secondU":
        m = RadioStage("secondU"); ck = p_acc / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{seed}/best.pt"; prep, ch = "unit_zero", 2
    else:
        raise ValueError(gid)
    state = load_state_dict_file(ck, device)
    m.load_state_dict(state, strict=True)
    return m.to(device).eval(), prep, ch


@torch.no_grad()
def run_m8_and_m9_eval(data_root: Path, device: torch.device) -> Dict[str, object]:
    """Run fine-grained 10-px distance curves, distance-controlled border stratification, and Levie NMSE/RMSE."""
    test_mids = split_map_ids("legacy", "test")
    b_dir = data_root / "png" / "buildings_complete"
    tx_dir = data_root / "png" / "antennas"
    g_dir = data_root / "gain" / "DPM"

    # Load all 99 test maps into compact RAM once (~0.52 GB)
    n_maps = len(test_mids)
    buildings = np.zeros((n_maps, 256, 256), dtype=np.uint8)
    tx_coords = np.zeros((n_maps, 80, 2), dtype=np.int16)
    gains_u8 = np.zeros((n_maps, 80, 256, 256), dtype=np.uint8)
    for i, mid in enumerate(test_mids):
        buildings[i] = np.asarray(io.imread(str(b_dir / f"{mid}.png")), dtype=np.uint8)
        for ti in range(80):
            tx_u8 = np.asarray(io.imread(str(tx_dir / f"{mid}_{ti}.png")), dtype=np.uint8)
            tx_coords[i, ti] = extract_tx_coord(tx_u8)
            gains_u8[i, ti] = np.asarray(io.imread(str(g_dir / f"{mid}_{ti}.png")), dtype=np.uint8)

    # Compute exact Tx border distance & quartiles across all 7,920 samples (matching d3_d4)
    r_all = tx_coords[:, :, 0].reshape(-1)
    c_all = tx_coords[:, :, 1].reshape(-1)
    bdist_all = np.minimum.reduce([r_all, 255 - r_all, c_all, 255 - c_all]).astype(np.float32)
    q25, q50, q75 = [float(x) for x in np.quantile(bdist_all, [0.25, 0.50, 0.75])]
    # Quartile index 0=Q1(Edge), 1=Q2, 2=Q3, 3=Q4(Interior)
    q_idx_all = np.digitize(bdist_all, [q25, q50, q75]).reshape(n_maps, 80)

    # Also compute mean pixel-to-Tx distance for outdoor pixels within each Tx-border quartile Q1..Q4!
    ys_np, xs_np = np.meshgrid(np.arange(256, dtype=np.float32), np.arange(256, dtype=np.float32), indexing="ij")
    q_dist_stats = {q: {"sum_d": 0.0, "cnt": 0.0, "gt50": 0.0, "gt100": 0.0} for q in range(4)}
    for i in range(n_maps):
        out_m = buildings[i] <= 127
        oy, ox = ys_np[out_m], xs_np[out_m]
        for ti in range(80):
            q = int(q_idx_all[i, ti])
            d = np.sqrt((oy - tx_coords[i, ti, 0]) ** 2 + (ox - tx_coords[i, ti, 1]) ** 2)
            q_dist_stats[q]["sum_d"] += float(d.sum())
            q_dist_stats[q]["cnt"] += float(len(d))
            q_dist_stats[q]["gt50"] += float((d > 50.0).sum())
            q_dist_stats[q]["gt100"] += float((d > 100.0).sum())
    border_geom_shift = {
        f"Q{q+1}": {
            "mean_outdoor_tx_dist_px": round(q_dist_stats[q]["sum_d"] / q_dist_stats[q]["cnt"], 2),
            "frac_outdoor_gt50px": round(q_dist_stats[q]["gt50"] / q_dist_stats[q]["cnt"], 4),
            "frac_outdoor_gt100px": round(q_dist_stats[q]["gt100"] / q_dist_stats[q]["cnt"], 4),
        }
        for q in range(4)
    }

    # Evaluate selected models (3 seeds each) for:
    #  (a) 26 fine-grained 10-px distance bins [0,10), [10,20), ..., [250,260)
    #  (b) Distance-controlled Tx-border quartiles (Q1..Q4 inside 4 fixed distance bands 0-50, 50-100, 100-150, 150-200 px)
    #  (c) Original Levie et al. (2021) normalized RMSE [0,1] & NMSE
    target_groups = [
        "hybrid_byte_buggy", "hybrid_unit_buggy", "hybrid_unit_zero",
        "hybrid_2dpe_unit_zero", "hybrid_unit_correct",
        "cnn_unit_zero", "cnn_unit_correct",
        "radiounet_firstU", "radiounet_secondU",
    ]
    fine_edges = np.arange(0, 270, 10, dtype=np.float32)  # 26 bins: 0-10 .. 250-260
    ctrl_bands = [(0.0, 50.0, "0-50px"), (50.0, 100.0, "50-100px"), (100.0, 150.0, "100-150px"), (150.0, 200.0, "150-200px")]

    ys_t = torch.arange(256, device=device, dtype=torch.float64).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float64).view(1, 1, 256)
    from scipy.ndimage import distance_transform_edt
    buggy_t = torch.from_numpy((distance_transform_edt(np.ones((256, 256), dtype=np.uint8)) / DISTANCE_SCALE).astype(np.float32)).to(device)

    fine_curves = {}
    dist_controlled_border = {}
    levie_metrics = {}

    for gid in target_groups:
        per_seed_fine = []
        per_seed_ctrl = []
        per_seed_levie = []
        for seed in SEEDS:
            model, prep, ch = _load_model_for_group(gid, seed, device)
            is_byte = prep.startswith("byte_")
            dist_mode = prep.split("_", 1)[1]

            fine_sq = np.zeros(len(fine_edges) - 1, dtype=np.float64)
            fine_cnt = np.zeros(len(fine_edges) - 1, dtype=np.float64)
            ctrl_sq = np.zeros((4, len(ctrl_bands)), dtype=np.float64)
            ctrl_cnt = np.zeros((4, len(ctrl_bands)), dtype=np.float64)

            tot_err_sq = 0.0
            tot_tgt_sq = 0.0
            tot_pix = 0

            for mi in range(n_maps):
                b_u8 = buildings[mi]
                out_mask_t = torch.from_numpy(b_u8 <= 127).to(device)  # (256, 256)
                b_base = torch.from_numpy(b_u8.astype(np.float32)).to(device)
                if not is_byte:
                    b_base = b_base / 255.0

                for s0 in range(0, 80, 16):
                    s1 = min(s0 + 16, 80)
                    B = s1 - s0
                    rc = torch.from_numpy(tx_coords[mi, s0:s1]).to(device).long()
                    g_f = torch.from_numpy(gains_u8[mi, s0:s1].astype(np.float32)).to(device) / 255.0
                    tgt = (torch.clamp(g_f, min=TARGET_THRESHOLD) - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)

                    b_in = b_base.unsqueeze(0).expand(B, 256, 256)
                    tx_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                    tx_in[torch.arange(B, device=device), rc[:, 0], rc[:, 1]] = 255.0 if is_byte else 1.0

                    r0 = rc[:, 0].to(torch.float64).view(B, 1, 1)
                    c0 = rc[:, 1].to(torch.float64).view(B, 1, 1)
                    dist_px = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()).float()

                    if ch == 2:
                        x_in = torch.stack((b_in, tx_in), dim=1)
                    else:
                        if dist_mode == "correct":
                            d_in = (dist_px / DISTANCE_SCALE).float()
                        elif dist_mode == "buggy":
                            d_in = buggy_t.unsqueeze(0).expand(B, 256, 256)
                        else:
                            d_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                        x_in = torch.stack((b_in, tx_in, d_in), dim=1)

                    pred = model(x_in).squeeze(1)
                    sq = (pred - tgt).square()

                    # Levie et al. normalized metrics (all pixels, [0,1] target space)
                    tot_err_sq += float(sq.sum(dtype=torch.float64).item())
                    tot_tgt_sq += float(tgt.square().sum(dtype=torch.float64).item())
                    tot_pix += int(tgt.numel())

                    # Fine 10-px outdoor curve (fast bincount on GPU)
                    om = out_mask_t.unsqueeze(0).expand(B, 256, 256)
                    d_out = dist_px[om]
                    sq_out = sq[om]
                    bin_idx = torch.clamp((d_out / 10.0).long(), 0, len(fine_edges) - 2)
                    bc_cnt = torch.bincount(bin_idx, minlength=len(fine_edges) - 1).cpu().numpy()
                    bc_sq = torch.bincount(bin_idx, weights=sq_out.double(), minlength=len(fine_edges) - 1).cpu().numpy()
                    fine_cnt += bc_cnt
                    fine_sq += bc_sq

                    # Distance-controlled border quartiles
                    qs = q_idx_all[mi, s0:s1]
                    for bi, (lo, hi, _) in enumerate(ctrl_bands):
                        bm = om & (dist_px >= lo) & (dist_px < hi)
                        per_samp_sq = (sq * bm).sum(dim=(1, 2), dtype=torch.float64).cpu().numpy()
                        per_samp_cnt = bm.sum(dim=(1, 2)).cpu().numpy()
                        for k in range(B):
                            q = int(qs[k])
                            ctrl_sq[q, bi] += per_samp_sq[k]
                            ctrl_cnt[q, bi] += per_samp_cnt[k]

            rmse_fine = np.sqrt(fine_sq / np.maximum(fine_cnt, 1.0)) * DB_RANGE
            per_seed_fine.append(rmse_fine)
            per_seed_ctrl.append(np.sqrt(ctrl_sq / np.maximum(ctrl_cnt, 1.0)) * DB_RANGE)

            norm_rmse = math.sqrt(tot_err_sq / tot_pix)
            nmse = tot_err_sq / tot_tgt_sq
            per_seed_levie.append({"seed": seed, "rmse_db": norm_rmse * DB_RANGE, "norm_rmse_01": norm_rmse, "nmse": nmse})

            del model
            torch.cuda.empty_cache()

        arr_f = np.stack(per_seed_fine, axis=0)
        fine_curves[gid] = {
            "bin_centers_px": [float(x + 5.0) for x in fine_edges[:-1]],
            "rmse_mean": [round(float(v), 4) for v in arr_f.mean(axis=0)],
            "rmse_std": [round(float(v), 4) for v in arr_f.std(axis=0, ddof=1)],
        }
        arr_c = np.stack(per_seed_ctrl, axis=0)  # (3, 4, 4)
        ctrl_dict = {}
        for bi, (_, _, bname) in enumerate(ctrl_bands):
            ctrl_dict[bname] = {
                f"Q{q+1}": round(float(arr_c[:, q, bi].mean()), 4) for q in range(4)
            }
            ctrl_dict[bname]["Q1_minus_Q4"] = round(float(arr_c[:, 0, bi].mean() - arr_c[:, 3, bi].mean()), 4)
        dist_controlled_border[gid] = ctrl_dict

        levie_metrics[gid] = {
            "per_seed": per_seed_levie,
            "rmse_db_mean": float(np.mean([x["rmse_db"] for x in per_seed_levie])),
            "norm_rmse_01_mean": float(np.mean([x["norm_rmse_01"] for x in per_seed_levie])),
            "norm_rmse_01_std": float(np.std([x["norm_rmse_01"] for x in per_seed_levie], ddof=1)),
            "nmse_mean": float(np.mean([x["nmse"] for x in per_seed_levie])),
            "nmse_std": float(np.std([x["nmse"] for x in per_seed_levie], ddof=1)),
        }
        print(f"  [Spatial/Levie] {gid:22s} | norm_RMSE={levie_metrics[gid]['norm_rmse_01_mean']:.5f} | NMSE={levie_metrics[gid]['nmse_mean']:.5f} | 0-50px Q1-Q4={ctrl_dict['0-50px']['Q1_minus_Q4']:+.3f} | 50-100px Q1-Q4={ctrl_dict['50-100px']['Q1_minus_Q4']:+.3f}", flush=True)

    return {
        "border_quartiles_cutoffs_px": {"q25": q25, "q50": q50, "q75": q75},
        "border_geometry_tx_dist_shift": border_geom_shift,
        "fine_10px_distance_curves": fine_curves,
        "distance_controlled_border_rmse": dist_controlled_border,
        "levie_2021_original_metrics": levie_metrics,
    }


# ---------------------------------------------------------------------------
# Part 4: Map-Clustered Bootstrap 95% CI for Factorial Interaction & Main Effects
# ---------------------------------------------------------------------------
def run_m5_interaction_bootstrap(n_boot: int = 2000) -> Dict[str, object]:
    """Compute exact 2,000-resample map-clustered bootstrap 95% CIs for factorial interaction & main effects."""
    p_exp = ROOT / "paper_experiments" / "results"
    p_acc = ROOT / "access_experiments" / "results"

    def _load_map_mse(csv_path: Path) -> Tuple[List[int], np.ndarray]:
        by_map: Dict[int, List[float]] = {}
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                mid = int(row["map_id"])
                by_map.setdefault(mid, []).append(float(row["rmse_db_raw"]) ** 2)
        mids = sorted(by_map.keys())
        return mids, np.array([np.mean(by_map[m]) for m in mids], dtype=np.float64)

    def _boot_factorial(paths_by_cell: Dict[str, List[Path]]) -> Dict[str, object]:
        # Load (3, 99) per-map MSE arrays for bb, bc, ub, uc
        cell_mse = {}
        for cname, plist in paths_by_cell.items():
            arrs = [_load_map_mse(p)[1] for p in plist]
            cell_mse[cname] = np.stack(arrs, axis=0)  # (S, 99)
        n_seeds, n_maps = cell_mse["uc"].shape
        rng = np.random.RandomState(2026)
        idx = rng.randint(0, n_maps, size=(n_boot, n_maps))

        def _rmse_boot(mse_mat):
            # Average seed RMSE across maps for each bootstrap draw: (n_boot, S) -> mean across S
            return np.sqrt(mse_mat[:, idx].mean(axis=2)).mean(axis=0)  # (n_boot,)

        bb = _rmse_boot(cell_mse["bb"])
        bc = _rmse_boot(cell_mse["bc"])
        ub = _rmse_boot(cell_mse["ub"])
        uc = _rmse_boot(cell_mse["uc"])

        d_dist_byte = bc - bb
        d_dist_unit = uc - ub
        main_dist = 0.5 * (d_dist_byte + d_dist_unit)
        main_scale = 0.5 * ((ub - bb) + (uc - bc))
        interaction = d_dist_unit - d_dist_byte
        combined = uc - bb

        def _ci(arr):
            return {
                "boot_mean": round(float(arr.mean()), 4),
                "ci95_lo": round(float(np.quantile(arr, 0.025)), 4),
                "ci95_hi": round(float(np.quantile(arr, 0.975)), 4),
            }

        return {
            "n_seeds": n_seeds,
            "n_maps": n_maps,
            "main_distance": _ci(main_dist),
            "main_scaling": _ci(main_scale),
            "interaction": _ci(interaction),
            "combined": _ci(combined),
        }

    hyb_paths = {
        "bb": [p_exp / f"factorial/byte_buggy/seed_{s}/test_per_sample.csv" for s in SEEDS],
        "bc": [p_exp / f"factorial/byte_correct/seed_{s}/test_per_sample.csv" for s in SEEDS],
        "ub": [p_exp / f"factorial/unit_buggy/seed_{s}/test_per_sample.csv" for s in SEEDS],
        "uc": [p_exp / f"factorial/unit_correct/seed_{s}/test_per_sample.csv" for s in SEEDS],
    }
    cnn_paths = {
        "bb": [p_acc / f"phase4_h100/m2_cnn_factorial/cnn_identity__byte_buggy__single/seed_{s}/test_per_sample.csv" for s in SEEDS],
        "bc": [p_acc / f"phase4_h100/m2_cnn_factorial/cnn_identity__byte_correct__single/seed_{s}/test_per_sample.csv" for s in SEEDS],
        "ub": [p_acc / f"phase4_h100/m2_cnn_factorial/cnn_identity__unit_buggy__single/seed_{s}/test_per_sample.csv" for s in SEEDS],
        "uc": [p_acc / f"phase2_cnn/factorial/cnn_identity__unit_correct__single/seed_{s}/test_per_sample.csv" for s in SEEDS],
    }
    return {
        "HybridRadioUNet_2x2_n3": _boot_factorial(hyb_paths),
        "CNNOnly_2x2_n3": _boot_factorial(cnn_paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="D7 Spatial, GT Monotonicity, RF, and Reference-Metric Diagnostics")
    parser.add_argument(
        "--m7-only",
        action="store_true",
        help="Recompute GT quantization/flat-zero audit and update existing d7_deep_review_diagnostics.json/.md.",
    )
    parser.add_argument(
        "--sync-from-d12",
        action="store_true",
        help="Synchronize GT monotonicity audit (strict 3-px wall-free stencil + anchor-only archive) from d12_peer_review_remediation.json.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ROOT / "RadioMapSeer"
    json_path = OUT_DIR / "d7_deep_review_diagnostics.json"

    if args.sync_from_d12 and json_path.is_file():
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        d12 = json.loads((OUT_DIR / "d12_peer_review_remediation.json").read_text(encoding="utf-8"))
        rf_full = existing["m8_full_theoretical_rf"]
        m5_boot = existing["m5_interaction_bootstrap"]
        m8_m9 = existing["m8_m9_spatial_and_levie"]
        m7 = dict(existing["m7_quant_and_flat_audit"])
        b1_gt = d12["block1_gt_monotonicity_and_raycast"]["gt_monotonicity"]
        # Sync primary gt_quant_and_flat to strict 3-pixel wall-free same-stratum stencil while retaining anchor_only!
        synced_gt = {}
        synced_anchor = {}
        synced_artifact = {}
        for ds_k in ("val_DPM", "test_DPM", "test_IRT2", "test_carsDPM"):
            p3 = b1_gt[ds_k]["modes"]["pure3_same_stratum"]
            anc = b1_gt[ds_k]["modes"]["anchor_only"]
            res_ds = {}
            for sk, v in p3.items():
                entry = dict(v)
                if sk in ("los_open", "los_near_edge", "nlos_open", "nlos_near_edge"):
                    entry["viol_any"] = v["viol_any_raw"]
                    entry["viol_gt_0p4db"] = v["viol_gt_0p4db_raw"]
                    entry["viol_gt_0p8db"] = v["viol_gt_0p8db_raw"]
                res_ds[sk] = entry
            synced_gt[ds_k] = res_ds
            synced_anchor[ds_k] = anc
            synced_artifact[ds_k] = b1_gt[ds_k]["wall_crossing_artifact_share"]
        m7["stencil_mode"] = "pure3_same_stratum (strict 3-px wall-free outdoor & same-stratum LOS/NLOS)"
        m7["gt_quant_and_flat"] = synced_gt
        m7["gt_quant_and_flat_anchor_only_legacy"] = synced_anchor
        m7["wall_crossing_artifact_share"] = synced_artifact
        print("[D7] --sync-from-d12: synchronized GT monotonicity (pure 3-px wall-free + anchor-only archive) from D12.", flush=True)
    elif args.m7_only and json_path.is_file():
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        rf_full = existing["m8_full_theoretical_rf"]
        m5_boot = existing["m5_interaction_bootstrap"]
        m8_m9 = existing["m8_m9_spatial_and_levie"]
        print("[D7] --m7-only: reusing existing RF, interaction, and spatial/Levie sections; recomputing GT quant & flat-zero audit...", flush=True)
        m7 = run_m7_quant_and_flat_audit(data_root, device)
    else:
        print("[D7] 1/4 Computing full encoder+decoder theoretical receptive fields...", flush=True)
        rf_full = measure_full_theoretical_rf()
        print("  RF:", json.dumps(rf_full), flush=True)

        print("[D7] 2/4 Computing factorial interaction map-clustered bootstrap 95% CIs...", flush=True)
        m5_boot = run_m5_interaction_bootstrap()
        print("  Interaction:", json.dumps(m5_boot), flush=True)

        print("[D7] 3/4 Running quantization-tolerance & flat-zero edge audit...", flush=True)
        m7 = run_m7_quant_and_flat_audit(data_root, device)

        print("[D7] 4/4 Running fine 10-px distance curves, distance-controlled border, and Levie NMSE/RMSE...", flush=True)
        m8_m9 = run_m8_and_m9_eval(data_root, device)

    payload = {
        "m8_full_theoretical_rf": rf_full,
        "m5_interaction_bootstrap": m5_boot,
        "m7_quant_and_flat_audit": m7,
        "m8_m9_spatial_and_levie": m8_m9,
    }
    (OUT_DIR / "d7_deep_review_diagnostics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write concise markdown summary
    md = [
        "# D7: Spatial, Quantization-Tolerant GT Monotonicity, Receptive-Field & Reference-Metric Diagnostics",
        "",
        "## 1. Full Theoretical Receptive Field (Encoder Bottleneck vs Full U-Net Output)",
        f"- Shallow encoder bottleneck (`layer3`): **{rf_full['shallow_encoder_bottleneck_rf']['max_rf_px']} px**",
        f"- `CNNOnly` full U-Net output RF: **{rf_full['cnn_only_full_output_rf']['max_rf_px']} px**",
        f"- `HybridRadioUNet` full output RF (via global bottleneck attention): **{rf_full['hybrid_full_output_rf']['max_rf_px']} px** (full 256×256 grid)",
        f"- `RadioWNet firstU` full output RF: **{rf_full['radiownet_firstU_full_output_rf']['max_rf_px']} px** (full 256×256 grid)",
        "",
        "## 2. Factorial Interaction Map-Clustered Bootstrap 95% CIs (n=3, 2,000 resamples)",
        f"- `HybridRadioUNet` interaction: **{m5_boot['HybridRadioUNet_2x2_n3']['interaction']['boot_mean']:+.4f} dB**, 95% CI **[{m5_boot['HybridRadioUNet_2x2_n3']['interaction']['ci95_lo']:+.4f}, {m5_boot['HybridRadioUNet_2x2_n3']['interaction']['ci95_hi']:+.4f}]**",
        f"- `CNNOnly` interaction: **{m5_boot['CNNOnly_2x2_n3']['interaction']['boot_mean']:+.4f} dB**, 95% CI **[{m5_boot['CNNOnly_2x2_n3']['interaction']['ci95_lo']:+.4f}, {m5_boot['CNNOnly_2x2_n3']['interaction']['ci95_hi']:+.4f}]**",
        "",
        f"## 3. Quantization-Tolerant (>1q = 0.392 dB, >2q = 0.784 dB) & Flat-Zero Shadow Floor Audit ({m7.get('stencil_mode', 'pure3_same_stratum')})",
        "| Dataset | Outdoor Flat-Zero % | Outdoor Viol (>0 / >1q / >2q) | Non-Flat Outdoor Viol (>0 / >1q) | NLOS Non-Flat Viol (>0 / >1q) | LOS Near-Edge Non-Flat (>1q; Flat-0 %) | NLOS Near-Edge Non-Flat (>1q; Flat-0 %) | NLOS Near-Edge All-Edges (>0 / >0.4dB / >0.8dB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ds_k in ("val_DPM", "test_DPM", "test_IRT2", "test_carsDPM"):
        g = m7["gt_quant_and_flat"][ds_k]
        oa, nl, le, ne = g["outdoor_all"], g["nlos"], g["los_near_edge"], g["nlos_near_edge"]
        md.append(
            f"| `{ds_k}` | {100*oa['flat_zero_frac']:.1f}% | "
            f"{100*oa['viol_any_raw']:.2f}% / {100*oa['viol_gt1q_raw']:.2f}% / {100*oa['viol_gt2q_raw']:.2f}% | "
            f"{100*oa['viol_any_nonflat']:.2f}% / {100*oa['viol_gt1q_nonflat']:.2f}% | "
            f"{100*nl['viol_any_nonflat']:.2f}% / {100*nl['viol_gt1q_nonflat']:.2f}% | "
            f"{100*le['viol_gt1q_nonflat']:.2f}% ({100*le['flat_zero_frac']:.2f}%) | "
            f"{100*ne['viol_gt1q_nonflat']:.2f}% ({100*ne['flat_zero_frac']:.2f}%) | "
            f"{100*ne['viol_any']:.2f}% / {100*ne['viol_gt_0p4db']:.2f}% / {100*ne['viol_gt_0p8db']:.2f}% |"
        )

    md += [
        "",
        "## 4. Tx-Border Geometry Shift & Distance-Controlled Border Penalty (Q1 Edge minus Q4 Center, dB)",
        f"- Mean outdoor pixel-to-Tx distance: Q1 Edge = **{m8_m9['border_geometry_tx_dist_shift']['Q1']['mean_outdoor_tx_dist_px']} px** vs Q4 Center = **{m8_m9['border_geometry_tx_dist_shift']['Q4']['mean_outdoor_tx_dist_px']} px**",
        f"- Fraction outdoor pixels >100 px from Tx: Q1 = **{100*m8_m9['border_geometry_tx_dist_shift']['Q1']['frac_outdoor_gt100px']:.1f}%** vs Q4 = **{100*m8_m9['border_geometry_tx_dist_shift']['Q4']['frac_outdoor_gt100px']:.1f}%**",
        "",
        "| Model | 0-50px (Q1-Q4) | 50-100px (Q1-Q4) | 100-150px (Q1-Q4) | 150-200px (Q1-Q4) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for gid in ("hybrid_byte_buggy", "hybrid_unit_buggy", "hybrid_2dpe_unit_zero", "hybrid_unit_correct", "radiounet_secondU"):
        c = m8_m9["distance_controlled_border_rmse"][gid]
        md.append(
            f"| `{gid}` | {c['0-50px']['Q1_minus_Q4']:+.3f} | {c['50-100px']['Q1_minus_Q4']:+.3f} | "
            f"{c['100-150px']['Q1_minus_Q4']:+.3f} | {c['150-200px']['Q1_minus_Q4']:+.3f} |"
        )

    md += [
        "",
        "## 5. Original RadioUNet (Levie et al., IEEE TWC 2021) Normalized Metric Benchmark",
        "| Model | Test RMSE (dB) | Normalized RMSE ([0,1]) | NMSE (Levie et al.) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for gid in ("radiounet_firstU", "radiounet_secondU", "hybrid_unit_correct"):
        lm = m8_m9["levie_2021_original_metrics"][gid]
        md.append(f"| `{gid}` | {lm['rmse_db_mean']:.4f} | {lm['norm_rmse_01_mean']:.5f}±{lm['norm_rmse_01_std']:.5f} | {lm['nmse_mean']:.5f}±{lm['nmse_std']:.5f} |")

    (OUT_DIR / "d7_deep_review_diagnostics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[D7 ALL COMPLETE] Saved d7_deep_review_diagnostics.json & .md!", flush=True)


if __name__ == "__main__":
    main()
