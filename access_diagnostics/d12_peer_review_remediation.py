"""D12: Unified Statistical, Physical, Mechanistic, Robustness, and Network-KPI Diagnostics.

Strictly inference-only and read-only with respect to all saved checkpoints, CSVs,
and RadioMapSeer data (zero model retraining).

Blocks:
  1) Strict 3-Pixel Wall-Free GT Monotonicity Audit & Full-Test (99-Map) Ray-Cast / Dataset Audit
  2) Gold-Standard Statistical Re-Analysis (Crossed Seed+Map CIs, Paired vs Welch t-Tests,
     Welch TOST 3v3 & 5v3, Holm-Bonferroni Multiplicity Control, Unrounded Rounding/FP32 Verification)
  3) Full Mechanistic Scaling Probe (Unified 200-Sample Step-0 MSE, Layer-0, Pre-LN Residual
     Swamping, and dec0 Raw-Skip Ratios on Hybrid and Local CNN)
  4) Unified Protocol-2 Evaluation (Strict-FP32 & AMP Parity) and Validation Gradient Probe
  5) Zero-Retraining Deployment-Time Auxiliary-Channel Fault Tolerance & Coherent Tx-Localization Jitter
  6) Wireless Coverage / Outage-Zone Network KPIs (F1, Accuracy, Missed-Outage, Outdoor P95 Error)

Outputs:
  access_diagnostics/outputs/d12_peer_review_remediation.json
  access_diagnostics/outputs/d12_peer_review_remediation.md
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.machinery
import importlib.util
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import stats as sp_stats
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(ROOT / "colab_runners"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _imread_u8(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img, dtype=np.uint8)


if importlib.util.find_spec("skimage") is None:
    _sk = types.ModuleType("skimage")
    _sk.__spec__ = importlib.machinery.ModuleSpec("skimage", None)
    _sk_io = types.ModuleType("skimage.io")
    _sk_io.__spec__ = importlib.machinery.ModuleSpec("skimage.io", None)
    _sk_io.imread = lambda p: _imread_u8(Path(p))
    _sk.io = _sk_io
    sys.modules["skimage"] = _sk
    sys.modules["skimage.io"] = _sk_io
if importlib.util.find_spec("tqdm") is None:
    _tq = types.ModuleType("tqdm")
    _tq.__spec__ = importlib.machinery.ModuleSpec("tqdm", None)
    _tq.tqdm = lambda it, *a, **kw: it
    sys.modules["tqdm"] = _tq

from common import (  # noqa: E402
    DB_RANGE,
    DISTANCE_SCALE,
    TARGET_THRESHOLD,
    ControlledRadioMapDataset,
    HybridRadioUNet,
    load_state_dict_file,
    set_reproducibility,
    split_map_ids,
)
from geometry_utils import (  # noqa: E402
    compute_building_distance_px,
    compute_los_masks_for_map,
    extract_tx_coord,
)
import train_phase5_planC as p5  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
CACHE_DIR = OUT_DIR / "_d12_cache"
D8_CACHE_DIR = OUT_DIR / "_d8_phase5_cache"
DATA_ROOT = ROOT / "RadioMapSeer"
P_EXP = ROOT / "paper_experiments" / "results"
P_ACC = ROOT / "access_experiments" / "results"
P5_ROOT = P_ACC / "phase5_planC" / "results_phase5"
P6_ROOT = P_ACC / "phase6_noise" / "results_phase6_noise"

SEEDS_3 = (42, 123, 3407)
SEEDS_5 = (42, 123, 3407, 7, 2024)
LOG_DISTANCE_DENOM = math.log1p(DISTANCE_SCALE)
Q1_THR = (100.0 / 255.0) / DB_RANGE  # 1 PNG quantization step = 0.392157 dB/px
Q2_THR = 2.0 * Q1_THR


class LocalCNNModel(HybridRadioUNet):
    """Exact Local CNN baseline (shallow U-Net with Transformer bottleneck replaced by Identity)."""

    def __init__(self) -> None:
        super().__init__(inputs=3, output_sigmoid=False)
        self.transformer = nn.Identity()


def _target_from_u8_np(arr_u8: np.ndarray) -> np.ndarray:
    g = arr_u8.astype(np.float32) / 255.0
    g = np.maximum(g, TARGET_THRESHOLD)
    return (g - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)


def _target_from_u8_torch(arr_u8: torch.Tensor) -> torch.Tensor:
    g = arr_u8.float() / 255.0
    return (torch.clamp(g, min=TARGET_THRESHOLD) - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)


def _clopper_pearson_ci95(k: int, n: int) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(sp_stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def _build_model_and_load(arch: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    if arch == "hybrid":
        model = HybridRadioUNet(inputs=3, output_sigmoid=False)
    elif arch == "hybrid_2dpe":
        model = p5.build_model_verified("hybrid_2dpe")
    elif arch == "cnn":
        model = LocalCNNModel()
    elif arch == "radiounet_2ch_secondU":
        model = p5.RadioStage(inputs=2, stage="secondU")
    elif arch == "radiounet_3ch_firstU":
        model = p5.build_model_verified("radiounet_3ch_firstU")
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


class SharedTestCache:
    """Loads all 99 test maps (buildings, Tx coords, LOS masks, building distances, and 3-solver gains) once."""

    def __init__(self, data_root: Path, device: torch.device) -> None:
        self.test_mids = split_map_ids("legacy", "test")
        n = len(self.test_mids)
        t0 = time.time()
        npy_dir = CACHE_DIR / "_test_cache_npy"
        npy_dir.mkdir(parents=True, exist_ok=True)
        req_files = [
            npy_dir / "buildings.npy",
            npy_dir / "tx_coords.npy",
            npy_dir / "bdist_px.npy",
            npy_dir / "gains_dpm.npy",
            npy_dir / "gains_irt2.npy",
            npy_dir / "gains_carsDPM.npy",
        ]
        if all(p.is_file() for p in req_files):
            print(f"[D12] Loading {n} test maps from fast binary cache...", flush=True)
            self.buildings = np.load(str(npy_dir / "buildings.npy"))
            self.tx_coords = np.load(str(npy_dir / "tx_coords.npy"))
            self.bdist_px = np.load(str(npy_dir / "bdist_px.npy"))
            self.gains = {
                "dpm": np.load(str(npy_dir / "gains_dpm.npy")),
                "irt2": np.load(str(npy_dir / "gains_irt2.npy")),
                "carsDPM": np.load(str(npy_dir / "gains_carsDPM.npy")),
            }
        else:
            b_dir = data_root / "png" / "buildings_complete"
            tx_dir = data_root / "png" / "antennas"
            sim_dirs = {
                "dpm": data_root / "gain" / "DPM",
                "irt2": data_root / "gain" / "IRT2",
                "carsDPM": data_root / "gain" / "carsDPM",
            }
            print(f"[D12] Loading {n} test maps from PNGs and building fast binary cache...", flush=True)
            self.buildings = np.zeros((n, 256, 256), dtype=np.uint8)
            self.tx_coords = np.zeros((n, 80, 2), dtype=np.int16)
            self.bdist_px = np.zeros((n, 256, 256), dtype=np.float32)
            self.gains: Dict[str, np.ndarray] = {
                dom: np.zeros((n, 80, 256, 256), dtype=np.uint8) for dom in ("dpm", "irt2", "carsDPM")
            }
            for i, mid in enumerate(self.test_mids):
                b = _imread_u8(b_dir / f"{mid}.png")
                self.buildings[i] = b
                self.bdist_px[i] = compute_building_distance_px(b)
                for ti in range(80):
                    tx_u8 = _imread_u8(tx_dir / f"{mid}_{ti}.png")
                    self.tx_coords[i, ti] = extract_tx_coord(tx_u8)
                    for dom, gdir in sim_dirs.items():
                        self.gains[dom][i, ti] = _imread_u8(gdir / f"{mid}_{ti}.png")
            np.save(str(npy_dir / "buildings.npy"), self.buildings)
            np.save(str(npy_dir / "tx_coords.npy"), self.tx_coords)
            np.save(str(npy_dir / "bdist_px.npy"), self.bdist_px)
            np.save(str(npy_dir / "gains_dpm.npy"), self.gains["dpm"])
            np.save(str(npy_dir / "gains_irt2.npy"), self.gains["irt2"])
            np.save(str(npy_dir / "gains_carsDPM.npy"), self.gains["carsDPM"])

        los_cache_file = D8_CACHE_DIR / "_test_los_99_packed.npy"
        if los_cache_file.is_file():
            packed = np.load(str(los_cache_file))
            self.los_masks = np.unpackbits(packed, axis=-1, bitorder="big").astype(bool)
        else:
            self.los_masks = np.zeros((n, 80, 256, 256), dtype=bool)
            for i in range(n):
                self.los_masks[i] = compute_los_masks_for_map(self.buildings[i], self.tx_coords[i], device=device)
            D8_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(str(los_cache_file), np.packbits(self.los_masks, axis=-1, bitorder="big"))

        self.buggy_dist = (
            distance_transform_edt(np.ones((256, 256), dtype=np.uint8)) / DISTANCE_SCALE
        ).astype(np.float32)
        print(f"[D12] Test cache ready in {time.time() - t0:.1f}s.", flush=True)


# ===========================================================================
# BLOCK 1: Pure 3-Pixel Wall-Free GT Monotonicity + Full-Test Ray-Cast Audit
# ===========================================================================
def _bresenham_is_los(b_mask: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    if b_mask[r1, c1]:
        return False
    x0, y0, x1, y1 = int(c0), int(r0), int(c1), int(r1)
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    cx, cy = x0, y0
    while True:
        if (cy != r0 or cx != c0) and (cy != r1 or cx != c1):
            if b_mask[cy, cx]:
                return False
        if cx == x1 and cy == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
    return True


def _dda_is_los(b_mask: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    """Exact continuous Amanatides-Woo grid traversal from pixel center (r0+0.5, c0+0.5) to (r1+0.5, c1+0.5)."""
    if b_mask[r1, c1]:
        return False
    dr = r1 - r0
    dc = c1 - c0
    if dr == 0 and dc == 0:
        return True
    r, c = r0, c0
    step_r = 1 if dr > 0 else (-1 if dr < 0 else 0)
    step_c = 1 if dc > 0 else (-1 if dc < 0 else 0)
    t_delta_r = abs(1.0 / dr) if dr != 0 else float("inf")
    t_delta_c = abs(1.0 / dc) if dc != 0 else float("inf")
    t_max_r = 0.5 * t_delta_r if dr != 0 else float("inf")
    t_max_c = 0.5 * t_delta_c if dc != 0 else float("inf")
    while r != r1 or c != c1:
        if abs(t_max_r - t_max_c) < 1e-12:
            r += step_r
            c += step_c
            t_max_r += t_delta_r
            t_max_c += t_delta_c
        elif t_max_r < t_max_c:
            r += step_r
            t_max_r += t_delta_r
        else:
            c += step_c
            t_max_c += t_delta_c
        if (r != r0 or c != c0) and (r != r1 or c != c1):
            if 0 <= r < 256 and 0 <= c < 256 and b_mask[r, c]:
                return False
    return True


@torch.no_grad()
def run_block1_gt_monotonicity_and_raycast(tcache: SharedTestCache, device: torch.device) -> Dict[str, object]:
    print("\n[Block 1] Strict 3-pixel wall-free GT monotonicity + 99-map ray-cast & dataset audit...", flush=True)
    t0 = time.time()
    b_dir = DATA_ROOT / "png" / "buildings_complete"
    tx_dir = DATA_ROOT / "png" / "antennas"

    ys_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 256)

    strata_keys = ("outdoor_all", "los", "nlos", "los_open", "los_near_edge", "nlos_open", "nlos_near_edge")
    mask_modes = ("pure3_same_stratum", "pure3_outdoor_anchor_stratum", "anchor_only")

    def _empty_acc():
        return {
            mm: {
                sk: {
                    "total": 0.0,
                    "flat_zero": 0.0,
                    "nonflat": 0.0,
                    "viol_any": 0.0,
                    "viol_gt1q": 0.0,
                    "viol_gt_0p4db": 0.0,
                    "viol_gt2q": 0.0,
                    "viol_gt_0p8db": 0.0,
                    "pos_sum": 0.0,
                    "weighted_num": 0.0,
                    "weighted_den": 0.0,
                }
                for sk in strata_keys
            }
            for mm in mask_modes
        }

    # Build/load val_DPM cache (100 maps)
    val_mids = split_map_ids("legacy", "val")
    val_los_cache = CACHE_DIR / "_val_los_100_packed.npy"
    val_buildings = np.zeros((len(val_mids), 256, 256), dtype=np.uint8)
    val_tx_coords = np.zeros((len(val_mids), 80, 2), dtype=np.int16)
    val_bdist_px = np.zeros((len(val_mids), 256, 256), dtype=np.float32)
    val_dpm_gains = np.zeros((len(val_mids), 80, 256, 256), dtype=np.uint8)
    for i, mid in enumerate(val_mids):
        b = _imread_u8(b_dir / f"{mid}.png")
        val_buildings[i] = b
        val_bdist_px[i] = compute_building_distance_px(b)
        for ti in range(80):
            val_tx_coords[i, ti] = extract_tx_coord(_imread_u8(tx_dir / f"{mid}_{ti}.png"))
            val_dpm_gains[i, ti] = _imread_u8(DATA_ROOT / "gain" / "DPM" / f"{mid}_{ti}.png")
    if val_los_cache.is_file():
        val_los_masks = np.unpackbits(np.load(str(val_los_cache)), axis=-1, bitorder="big").astype(bool)
    else:
        val_los_masks = np.zeros((len(val_mids), 80, 256, 256), dtype=bool)
        for i in range(len(val_mids)):
            val_los_masks[i] = compute_los_masks_for_map(val_buildings[i], val_tx_coords[i], device=device)
        np.save(str(val_los_cache), np.packbits(val_los_masks, axis=-1, bitorder="big"))

    datasets = [
        ("val_DPM", val_buildings, val_tx_coords, val_bdist_px, val_los_masks, val_dpm_gains),
        ("test_DPM", tcache.buildings, tcache.tx_coords, tcache.bdist_px, tcache.los_masks, tcache.gains["dpm"]),
        ("test_IRT2", tcache.buildings, tcache.tx_coords, tcache.bdist_px, tcache.los_masks, tcache.gains["irt2"]),
        ("test_carsDPM", tcache.buildings, tcache.tx_coords, tcache.bdist_px, tcache.los_masks, tcache.gains["carsDPM"]),
    ]

    gt_audit = {}
    bldg_gain_stats = {}
    eq11_asymmetry_stats = {}

    for ds_name, b_arr, tx_arr, bd_arr, los_arr, g_arr in datasets:
        acc = _empty_acc()
        n_maps = len(b_arr)
        r_rad_legacy_list: List[float] = []
        r_rad_pure3_out_list: List[float] = []
        r_rad_los3_list: List[float] = []
        legacy_num_total = 0.0
        legacy_den_total = 0.0
        pure3_num_total = 0.0
        pure3_den_total = 0.0
        los3_num_total = 0.0
        los3_den_total = 0.0
        boundary_cross_cnt = 0.0
        out3_total_cnt = 0.0

        # Building interior gain audit (full dataset)
        bldg_pix_total = 0
        bldg_pix_gt0_y = 0
        bldg_pix_gt0_u8 = 0
        bldg_max_u8 = 0
        bldg_y_sum = 0.0

        # Eq. (11) asymmetric boundary weighting diagnostic (computed once on test_DPM)
        asym_right_or_down_only = 0
        asym_left_or_up_only = 0
        asym_both = 0
        asym_out_near1 = 0

        for mi in range(n_maps):
            b_u8 = b_arr[mi]
            b_out_2d = torch.from_numpy(b_u8 <= 127).to(device)  # (256, 256)
            b_f = torch.from_numpy(b_u8.astype(np.float32) / 255.0).to(device)
            gb_x = b_f[:-1, :-1] - b_f[:-1, 1:]
            gb_y = b_f[:-1, :-1] - b_f[1:, :-1]
            w_bound_2d = torch.exp(-10.0 * torch.sqrt(gb_x.square() + gb_y.square() + 1e-8))  # (255, 255)

            if ds_name == "test_DPM":
                b_in_np = b_u8 > 127
                out_np = ~b_in_np
                # Check 4-neighbor wall adjacency for interior grid (1..254, 1..254)
                out_c = out_np[1:-1, 1:-1]
                w_rd = b_in_np[1:-1, 2:] | b_in_np[2:, 1:-1]   # right or down wall -> damped by forward diff
                w_lu = b_in_np[1:-1, :-2] | b_in_np[:-2, 1:-1] # left or up wall -> NOT damped by forward diff!
                asym_out_near1 += int((out_c & (w_rd | w_lu)).sum())
                asym_right_or_down_only += int((out_c & w_rd & (~w_lu)).sum())
                asym_left_or_up_only += int((out_c & w_lu & (~w_rd)).sum())
                asym_both += int((out_c & w_rd & w_lu).sum())

            bdist_2d = torch.from_numpy(bd_arr[mi][:-1, :-1]).to(device)  # (255, 255)
            is_open_2d = (bdist_2d >= 10.5).unsqueeze(0).expand(80, -1, -1)
            is_edge_2d = (bdist_2d < 3.5).unsqueeze(0).expand(80, -1, -1)

            anchor_out = b_out_2d[:-1, :-1].unsqueeze(0).expand(80, -1, -1)
            out3 = (b_out_2d[:-1, :-1] & b_out_2d[:-1, 1:] & b_out_2d[1:, :-1]).unsqueeze(0).expand(80, -1, -1)

            los_t = torch.from_numpy(los_arr[mi]).to(device)  # (80, 256, 256)
            los_a = los_t[:, :-1, :-1]
            los_r = los_t[:, :-1, 1:]
            los_d = los_t[:, 1:, :-1]

            # 1) Strict 3-pixel wall-free + same-stratum LOS/NLOS masks (matching train_phase5_planC.py L519-520)
            los3 = los_a & los_r & los_d & out3
            nlos3 = (~los_a) & (~los_r) & (~los_d) & out3
            boundary_cross_cnt += float((out3 & (~los3) & (~nlos3)).sum().item())
            out3_total_cnt += float(out3.sum().item())

            # 2) Pure 3-pixel wall-free outdoor, anchor-pixel LOS/NLOS stratum
            p3_los = out3 & los_a
            p3_nlos = out3 & (~los_a)

            # 3) Legacy anchor-only masks
            anc_los = anchor_out & los_a
            anc_nlos = anchor_out & (~los_a)

            r0 = torch.from_numpy(tx_arr[mi, :, 0].astype(np.float32)).to(device).view(80, 1, 1)
            c0 = torch.from_numpy(tx_arr[mi, :, 1].astype(np.float32)).to(device).view(80, 1, 1)
            d_t = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE
            gd_x = d_t[:, :-1, :-1] - d_t[:, :-1, 1:]
            gd_y = d_t[:, :-1, :-1] - d_t[:, 1:, :-1]
            gn = torch.sqrt(gd_x.square() + gd_y.square()).clamp_min(1e-8)
            ud_x = gd_x / gn
            ud_y = gd_y / gn

            g_u8_t = torch.from_numpy(g_arr[mi]).to(device)  # (80, 256, 256) uint8
            y_t = _target_from_u8_torch(g_u8_t)

            # Building interior gain statistics
            b_in_mask = (~b_out_2d).unsqueeze(0).expand(80, -1, -1)
            b_u8_vals = g_u8_t[b_in_mask]
            b_y_vals = y_t[b_in_mask]
            bldg_pix_total += int(b_u8_vals.numel())
            bldg_pix_gt0_u8 += int((b_u8_vals > 0).sum().item())
            bldg_pix_gt0_y += int((b_y_vals > 1e-7).sum().item())
            if b_u8_vals.numel() > 0:
                bldg_max_u8 = max(bldg_max_u8, int(b_u8_vals.max().item()))
                bldg_y_sum += float(b_y_vals.sum(dtype=torch.float64).item())

            gy_x = y_t[:, :-1, :-1] - y_t[:, :-1, 1:]
            gy_y = y_t[:, :-1, :-1] - y_t[:, 1:, :-1]
            directional = gy_x * ud_x + gy_y * ud_y
            pos = F.relu(directional)

            w_b = w_bound_2d.unsqueeze(0).expand(80, -1, -1)
            w_leg = w_b * anchor_out.float()
            num_leg = (w_leg * pos).sum(dim=(1, 2), dtype=torch.float64)
            den_leg = w_leg.sum(dim=(1, 2), dtype=torch.float64).clamp_min(1.0)
            r_rad_legacy_list.extend((num_leg / den_leg).cpu().tolist())
            legacy_num_total += float(num_leg.sum().item())
            legacy_den_total += float(den_leg.sum().item())

            w_p3 = out3.float()
            num_p3 = (w_p3 * pos).sum(dim=(1, 2), dtype=torch.float64)
            den_p3 = w_p3.sum(dim=(1, 2), dtype=torch.float64).clamp_min(1.0)
            r_rad_pure3_out_list.extend((num_p3 / den_p3).cpu().tolist())
            pure3_num_total += float(num_p3.sum().item())
            pure3_den_total += float(den_p3.sum().item())

            w_l3 = w_leg * los3.float()
            num_l3 = (w_l3 * pos).sum(dim=(1, 2), dtype=torch.float64)
            den_l3 = w_l3.sum(dim=(1, 2), dtype=torch.float64).clamp_min(1.0)
            r_rad_los3_list.extend((num_l3 / den_l3).cpu().tolist())
            los3_num_total += float(num_l3.sum().item())
            los3_den_total += float(den_l3.sum().item())

            is_flat_zero = (y_t[:, :-1, :-1] <= 1e-7) & (y_t[:, :-1, 1:] <= 1e-7) & (y_t[:, 1:, :-1] <= 1e-7)
            gt_any = directional > 1e-6
            gt_1q = directional > Q1_THR
            gt_0p4 = directional > 0.005
            gt_2q = directional > Q2_THR
            gt_0p8 = directional > 0.01

            mode_masks = {
                "pure3_same_stratum": {
                    "outdoor_all": out3,
                    "los": los3,
                    "nlos": nlos3,
                    "los_open": los3 & is_open_2d,
                    "los_near_edge": los3 & is_edge_2d,
                    "nlos_open": nlos3 & is_open_2d,
                    "nlos_near_edge": nlos3 & is_edge_2d,
                },
                "pure3_outdoor_anchor_stratum": {
                    "outdoor_all": out3,
                    "los": p3_los,
                    "nlos": p3_nlos,
                    "los_open": p3_los & is_open_2d,
                    "los_near_edge": p3_los & is_edge_2d,
                    "nlos_open": p3_nlos & is_open_2d,
                    "nlos_near_edge": p3_nlos & is_edge_2d,
                },
                "anchor_only": {
                    "outdoor_all": anchor_out,
                    "los": anc_los,
                    "nlos": anc_nlos,
                    "los_open": anc_los & is_open_2d,
                    "los_near_edge": anc_los & is_edge_2d,
                    "nlos_open": anc_nlos & is_open_2d,
                    "nlos_near_edge": anc_nlos & is_edge_2d,
                },
            }

            # Vectorized reduction via matrix multiply on GPU for maximum throughput!
            pos_flat = pos.reshape(-1)
            wpos_flat = (w_b * pos).reshape(-1)
            wb_flat = w_b.reshape(-1)
            fz_flat = is_flat_zero.reshape(-1).float()
            gt_any_f = gt_any.reshape(-1).float()
            gt_1q_f = gt_1q.reshape(-1).float()
            gt_0p4_f = gt_0p4.reshape(-1).float()
            gt_2q_f = gt_2q.reshape(-1).float()
            gt_0p8_f = gt_0p8.reshape(-1).float()
            # Feature matrix F_mat: (Npix, 9)
            F_mat = torch.stack(
                [
                    torch.ones_like(pos_flat),
                    fz_flat,
                    gt_any_f,
                    gt_1q_f,
                    gt_0p4_f,
                    gt_2q_f,
                    gt_0p8_f,
                    pos_flat,
                    wpos_flat,
                    wb_flat,
                ],
                dim=1,
            )  # (Npix, 10)

            all_m_list = []
            all_keys = []
            for mm in mask_modes:
                for sk in strata_keys:
                    all_m_list.append(mode_masks[mm][sk].reshape(-1).float())
                    all_keys.append((mm, sk))
            M_all = torch.stack(all_m_list, dim=0)  # (21, Npix)
            sums = (M_all @ F_mat).double().cpu().numpy()  # (21, 10)

            for idx_k, (mm, sk) in enumerate(all_keys):
                row = sums[idx_k]
                a = acc[mm][sk]
                a["total"] += float(row[0])
                a["flat_zero"] += float(row[1])
                a["nonflat"] += float(row[0] - row[1])
                a["viol_any"] += float(row[2])
                a["viol_gt1q"] += float(row[3])
                a["viol_gt_0p4db"] += float(row[4])
                a["viol_gt2q"] += float(row[5])
                a["viol_gt_0p8db"] += float(row[6])
                a["pos_sum"] += float(row[7])
                a["weighted_num"] += float(row[8])
                a["weighted_den"] += float(row[9])

        ds_res = {
            "samples": int(n_maps * 80),
            "maps": int(n_maps),
            "los_nlos_boundary_frac_of_pure3_out": float(boundary_cross_cnt / max(out3_total_cnt, 1.0)),
            "gt_r_rad": {
                "legacy_per_sample_mean": float(np.mean(r_rad_legacy_list)),
                "legacy_per_sample_std": float(np.std(r_rad_legacy_list, ddof=1)),
                "legacy_pooled": float(legacy_num_total / max(legacy_den_total, 1.0)),
                "pure3_out_per_sample_mean": float(np.mean(r_rad_pure3_out_list)),
                "pure3_out_pooled": float(pure3_num_total / max(pure3_den_total, 1.0)),
                "los3_gated_per_sample_mean": float(np.mean(r_rad_los3_list)),
                "los3_gated_pooled": float(los3_num_total / max(los3_den_total, 1.0)),
            },
            "modes": {},
            "wall_crossing_artifact_share": {},
        }
        for mm in mask_modes:
            ds_res["modes"][mm] = {}
            for sk in strata_keys:
                v = acc[mm][sk]
                tot = max(v["total"], 1.0)
                nf = max(v["nonflat"], 1.0)
                vc = max(v["viol_any"], 1.0)
                ds_res["modes"][mm][sk] = {
                    "edge_count": int(round(v["total"])),
                    "flat_zero_frac": v["flat_zero"] / tot,
                    "viol_any_raw": v["viol_any"] / tot,
                    "viol_gt1q_raw": v["viol_gt1q"] / tot,
                    "viol_gt_0p4db_raw": v["viol_gt_0p4db"] / tot,
                    "viol_gt2q_raw": v["viol_gt2q"] / tot,
                    "viol_gt_0p8db_raw": v["viol_gt_0p8db"] / tot,
                    "viol_any_nonflat": v["viol_any"] / nf,
                    "viol_gt1q_nonflat": v["viol_gt1q"] / nf,
                    "viol_gt2q_nonflat": v["viol_gt2q"] / nf,
                    "mean_pos_db_per_px": (v["pos_sum"] / tot) * DB_RANGE,
                    "mean_pos_db_given_viol": (v["pos_sum"] / vc) * DB_RANGE,
                    "weighted_r_rad": v["weighted_num"] / max(v["weighted_den"], 1.0),
                }

        # Wall-crossing artifact share: fraction of anchor-only violations that disappear when requiring 3 wall-free pixels!
        for sk in ("outdoor_all", "los", "nlos", "los_near_edge", "nlos_near_edge"):
            anc_v1 = acc["anchor_only"][sk]["viol_gt1q"]
            p3o_v1 = acc["pure3_outdoor_anchor_stratum"][sk]["viol_gt1q"]
            p3s_v1 = acc["pure3_same_stratum"][sk]["viol_gt1q"]
            anc_va = acc["anchor_only"][sk]["viol_any"]
            p3o_va = acc["pure3_outdoor_anchor_stratum"][sk]["viol_any"]
            p3s_va = acc["pure3_same_stratum"][sk]["viol_any"]
            ds_res["wall_crossing_artifact_share"][sk] = {
                "gt1q_wall_crossing_frac": float((anc_v1 - p3o_v1) / max(anc_v1, 1.0)),
                "gt1q_wall_plus_los_boundary_frac": float((anc_v1 - p3s_v1) / max(anc_v1, 1.0)),
                "any_wall_crossing_frac": float((anc_va - p3o_va) / max(anc_va, 1.0)),
                "any_wall_plus_los_boundary_frac": float((anc_va - p3s_va) / max(anc_va, 1.0)),
            }

        gt_audit[ds_name] = ds_res
        bldg_gain_stats[ds_name] = {
            "building_pixels_total": bldg_pix_total,
            "building_pixels_gt0_y": bldg_pix_gt0_y,
            "building_pixels_gt0_y_frac": bldg_pix_gt0_y / max(bldg_pix_total, 1),
            "building_pixels_gt0_u8": bldg_pix_gt0_u8,
            "building_pixels_gt0_u8_frac": bldg_pix_gt0_u8 / max(bldg_pix_total, 1),
            "building_max_u8": bldg_max_u8,
            "building_mean_y": bldg_y_sum / max(bldg_pix_total, 1),
        }
        if ds_name == "test_DPM":
            eq11_asymmetry_stats = {
                "outdoor_1px_wall_adjacent_pixels_99maps": asym_out_near1,
                "damped_right_or_down_only": asym_right_or_down_only,
                "undamped_left_or_up_only": asym_left_or_up_only,
                "both_sides_adjacent": asym_both,
                "undamped_left_or_up_only_frac": asym_left_or_up_only / max(asym_out_near1, 1),
                "note": "Forward one-sided diff in Eq. (11) damps walls on right/down (w=4.5e-5) but leaves walls strictly on left/up undamped (w=0.999).",
            }

        p3s = ds_res["modes"]["pure3_same_stratum"]
        anc = ds_res["modes"]["anchor_only"]
        print(
            f"  [GT] {ds_name:12s} | Pure3 Out NF>1q={100*p3s['outdoor_all']['viol_gt1q_nonflat']:.2f}% (anc {100*anc['outdoor_all']['viol_gt1q_nonflat']:.2f}%) "
            f"| LOS-Edge={100*p3s['los_near_edge']['viol_gt1q_nonflat']:.2f}% (anc {100*anc['los_near_edge']['viol_gt1q_nonflat']:.2f}%) "
            f"| NLOS-Edge={100*p3s['nlos_near_edge']['viol_gt1q_nonflat']:.2f}% (anc {100*anc['nlos_near_edge']['viol_gt1q_nonflat']:.2f}%)",
            flush=True,
        )

    # Full-test (99 maps) & val (100 maps) building-interior transmitter audit
    def _count_bldg_tx(b_arr: np.ndarray, tx_arr: np.ndarray, mids: Sequence[int]) -> Dict[str, object]:
        cnt = 0
        examples = []
        for mi in range(len(b_arr)):
            for ti in range(80):
                r, c = int(tx_arr[mi, ti, 0]), int(tx_arr[mi, ti, 1])
                if b_arr[mi, r, c] > 127:
                    cnt += 1
                    if len(examples) < 10:
                        examples.append({"map_id": int(mids[mi]), "tx_index": ti, "r": r, "c": c})
        tot = int(len(b_arr) * 80)
        return {"count": cnt, "total": tot, "frac": cnt / tot, "examples": examples}

    bldg_tx_test = _count_bldg_tx(tcache.buildings, tcache.tx_coords, tcache.test_mids)
    bldg_tx_val = _count_bldg_tx(val_buildings, val_tx_coords, val_mids)

    # Full 99-test-map 512-step ray-caster vs integer Bresenham (99,000 rays) + exact DDA (9,900 rays)
    print("  [Block 1] Auditing 512-step ray-caster vs Bresenham across ALL 99 test maps (99,000 rays)...", flush=True)
    rng = np.random.RandomState(20261231)
    bres_agree = 0
    bres_total = 0
    bres_per_map = []
    dda_agree = 0
    dda_total = 0
    dda_vs_bres_agree = 0

    for mi in range(len(tcache.test_mids)):
        b_mask = tcache.buildings[mi] > 127
        out_pts = np.argwhere(~b_mask)
        n_out = len(out_pts)
        # 20 strided Tx x 50 random outdoor pixels = 1,000 rays per map -> 99,000 rays total across all 99 test maps!
        map_agree = 0
        map_tot = 0
        for ti_idx, ti in enumerate(range(0, 80, 4)):
            r0, c0 = int(tcache.tx_coords[mi, ti, 0]), int(tcache.tx_coords[mi, ti, 1])
            los_gpu = tcache.los_masks[mi, ti]
            sel = out_pts[rng.choice(n_out, size=min(50, n_out), replace=False)]
            for k_pt, (r1, c1) in enumerate(sel):
                r1_i, c1_i = int(r1), int(c1)
                g_val = bool(los_gpu[r1_i, c1_i])
                b_val = _bresenham_is_los(b_mask, r0, c0, r1_i, c1_i)
                if g_val == b_val:
                    bres_agree += 1
                    map_agree += 1
                bres_total += 1
                map_tot += 1
                if k_pt < 5:  # 20 Tx x 5 = 100 rays/map -> 9,900 rays across all 99 maps for exact DDA!
                    d_val = _dda_is_los(b_mask, r0, c0, r1_i, c1_i)
                    if g_val == d_val:
                        dda_agree += 1
                    if d_val == b_val:
                        dda_vs_bres_agree += 1
                    dda_total += 1
        bres_per_map.append(map_agree / max(map_tot, 1))

    bres_lo, bres_hi = _clopper_pearson_ci95(bres_agree, bres_total)
    dda_lo, dda_hi = _clopper_pearson_ci95(dda_agree, dda_total)
    raycast_audit = {
        "n_maps": int(len(tcache.test_mids)),
        "tx_per_map": 20,
        "rays_per_tx": 50,
        "bresenham_total_rays": bres_total,
        "bresenham_agree_rays": bres_agree,
        "bresenham_agreement": bres_agree / bres_total,
        "bresenham_ci95": [bres_lo, bres_hi],
        "bresenham_per_map_min": float(np.min(bres_per_map)),
        "bresenham_per_map_median": float(np.median(bres_per_map)),
        "bresenham_per_map_max": float(np.max(bres_per_map)),
        "dda_total_rays": dda_total,
        "dda_agree_rays": dda_agree,
        "dda_agreement": dda_agree / dda_total,
        "dda_ci95": [dda_lo, dda_hi],
        "dda_vs_bresenham_agreement": dda_vs_bres_agree / dda_total,
    }
    print(
        f"  [Block 1 Done in {time.time()-t0:.1f}s] Bresenham={100*raycast_audit['bresenham_agreement']:.3f}% "
        f"(95% CI [{100*bres_lo:.3f}%, {100*bres_hi:.3f}%], {bres_agree}/{bres_total}); "
        f"DDA={100*raycast_audit['dda_agreement']:.3f}%; Bldg-Tx={bldg_tx_test['count']}/{bldg_tx_test['total']} ({100*bldg_tx_test['frac']:.3f}%); "
        f"DPM Bldg y>0={100*bldg_gain_stats['test_DPM']['building_pixels_gt0_y_frac']:.3f}%",
        flush=True,
    )
    return {
        "gt_monotonicity": gt_audit,
        "raycast_full_test_audit": raycast_audit,
        "building_interior_tx": {"test": bldg_tx_test, "val": bldg_tx_val},
        "building_interior_nonzero_gain": bldg_gain_stats,
        "eq11_asymmetry_diagnostic": eq11_asymmetry_stats,
    }


# ===========================================================================
# BLOCK 2: Gold-Standard Statistical Re-Analysis (Tables 3, 4, 5 & TOST)
# ===========================================================================
def _load_run_csv_and_metrics(run_dir: Path) -> Dict[str, object]:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    rows = []
    with (run_dir / "test_per_sample.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["sample_index"]), int(r["map_id"]), float(r["rmse_db_raw"]), float(r["mae_db_raw"])))
    rows.sort(key=lambda t: t[0])
    mids = np.array([t[1] for t in rows], dtype=np.int32)
    rmse = np.array([t[2] for t in rows], dtype=np.float64)
    mae = np.array([t[3] for t in rows], dtype=np.float64)
    umaps = np.unique(mids)
    map_mse = np.array([float(np.mean(rmse[mids == u] ** 2)) for u in umaps], dtype=np.float64)
    pooled_rmse = float(math.sqrt(float(np.mean(rmse ** 2))))
    pooled_mae = float(np.mean(mae))
    saved_rmse = float(m["test"]["rmse_db"])
    if abs(pooled_rmse - saved_rmse) > 1e-4:
        raise RuntimeError(f"Canonical CSV vs metrics.json mismatch in {run_dir}: {pooled_rmse} vs {saved_rmse}")
    out = {
        "pooled_rmse": pooled_rmse,
        "pooled_mae": pooled_mae,
        "val_rmse": float(m["val"]["rmse_db"]),
        "best_epoch": int(m["best_epoch"]),
        "map_ids": umaps,
        "map_mse": map_mse,
        "sample_rmse": rmse,
    }
    clean_csv = run_dir / "test_clean_per_sample.csv"
    if clean_csv.is_file():
        crows = []
        with clean_csv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                crows.append((int(r["sample_index"]), int(r["map_id"]), float(r["rmse_db_raw"]), float(r["mae_db_raw"])))
        crows.sort(key=lambda t: t[0])
        cmids = np.array([t[1] for t in crows], dtype=np.int32)
        crmse = np.array([t[2] for t in crows], dtype=np.float64)
        cmae = np.array([t[3] for t in crows], dtype=np.float64)
        out["clean_pooled_rmse"] = float(math.sqrt(float(np.mean(crmse ** 2))))
        out["clean_pooled_mae"] = float(np.mean(cmae))
        out["clean_map_mse"] = np.array([float(np.mean(crmse[cmids == u] ** 2)) for u in umaps], dtype=np.float64)
        out["clean_sample_rmse"] = crmse
    return out


def _welch_two_sample(xa: Sequence[float], xb: Sequence[float]) -> Dict[str, object]:
    a = np.asarray(xa, dtype=np.float64)
    b = np.asarray(xb, dtype=np.float64)
    na, nb = len(a), len(b)
    mu_a, mu_b = float(np.mean(a)), float(np.mean(b))
    va = float(np.var(a, ddof=1)) if na > 1 else 0.0
    vb = float(np.var(b, ddof=1)) if nb > 1 else 0.0
    diff = mu_a - mu_b
    se2 = va / na + vb / nb
    se = math.sqrt(max(se2, 1e-30))
    if va == 0.0 and vb == 0.0:
        df = float(na + nb - 2)
    elif va == 0.0:
        df = float(nb - 1)
    elif vb == 0.0:
        df = float(na - 1)
    else:
        df = (se2 ** 2) / (((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1))
    t_stat = diff / se
    p_val = float(2.0 * (1.0 - sp_stats.t.cdf(abs(t_stat), df)))
    t95 = float(sp_stats.t.ppf(0.975, df))
    t90 = float(sp_stats.t.ppf(0.95, df))
    return {
        "n_a": na,
        "n_b": nb,
        "mean_diff": diff,
        "se": se,
        "df": df,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci95": [diff - t95 * se, diff + t95 * se],
        "ci90": [diff - t90 * se, diff + t90 * se],
        "spans_zero_95": bool((diff - t95 * se) <= 0.0 <= (diff + t95 * se)),
    }


def _paired_t_test(diffs: Sequence[float]) -> Dict[str, object]:
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    t_stat = mu / max(se, 1e-30)
    p_val = float(2.0 * (1.0 - sp_stats.t.cdf(abs(t_stat), df)))
    t95 = float(sp_stats.t.ppf(0.975, df))
    t90 = float(sp_stats.t.ppf(0.95, df))
    return {
        "n": n,
        "mean": mu,
        "sd": sd,
        "se": se,
        "df": df,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci95": [mu - t95 * se, mu + t95 * se],
        "ci90": [mu - t90 * se, mu + t90 * se],
        "spans_zero_95": bool((mu - t95 * se) <= 0.0 <= (mu + t95 * se)),
    }


def _crossed_seed_map_ci(
    mu: float,
    v_seed: float,
    df_seed: float,
    v_map: float,
    df_map: float = 98.0,
) -> Dict[str, object]:
    """Compute both Graybill-Wang/Cochran-Cox (guaranteed >= seed t-CI) and standard Welch-Satterthwaite crossed CIs."""
    t_s = float(sp_stats.t.ppf(0.975, df_seed))
    t_m = float(sp_stats.t.ppf(0.975, df_map))
    hw_seed = t_s * math.sqrt(max(v_seed, 0.0))
    hw_map = t_m * math.sqrt(max(v_map, 0.0))
    # Graybill-Wang / Cochran-Cox root-sum-of-squares t-interval (strictly >= max(hw_seed, hw_map)!)
    hw_gw = math.sqrt(hw_seed ** 2 + hw_map ** 2)
    # Standard Welch-Satterthwaite
    v_tot = v_seed + v_map
    denom = (v_seed ** 2) / max(df_seed, 1e-12) + (v_map ** 2) / max(df_map, 1e-12)
    df_ws = (v_tot ** 2) / max(denom, 1e-30)
    t_ws = float(sp_stats.t.ppf(0.975, df_ws))
    hw_ws = t_ws * math.sqrt(max(v_tot, 0.0))
    return {
        "v_seed": v_seed,
        "v_map": v_map,
        "seed_t_hw": hw_seed,
        "map_t_hw": hw_map,
        "gw_crossed_ci95": [mu - hw_gw, mu + hw_gw],
        "gw_crossed_hw": hw_gw,
        "gw_width_ratio_vs_seed_t": hw_gw / max(hw_seed, 1e-30),
        "ws_df": df_ws,
        "ws_crossed_ci95": [mu - hw_ws, mu + hw_ws],
        "ws_crossed_hw": hw_ws,
        "ws_width_ratio_vs_seed_t": hw_ws / max(hw_seed, 1e-30),
        "ws_ge_seed_t": bool(hw_ws >= hw_seed - 1e-12),
    }


def _holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, Dict[str, object]]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj_list: List[Tuple[str, float, float]] = []
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        p_adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, p_adj)
        adj_list.append((k, p, running_max))

    # Also compute Benjamini-Hochberg FDR q-values
    bh_q: Dict[str, float] = {}
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        k, p = items[rank]
        q = min(1.0, p * m / (rank + 1))
        running_min = min(running_min, q)
        bh_q[k] = running_min

    out = {}
    for k, p, p_holm in adj_list:
        out[k] = {
            "p_raw": p,
            "p_holm": p_holm,
            "sig_holm_0p05": bool(p_holm < 0.05),
            "q_bh": bh_q[k],
            "sig_bh_0p05": bool(bh_q[k] < 0.05),
        }
    return out


def _map_jackknife_var_from_fn(fn_on_maps: Callable[[np.ndarray], float], n_maps: int = 99) -> float:
    """Exact deterministic delete-1 map jackknife variance of a map-level contrast estimator."""
    all_idx = np.arange(n_maps)
    jk = np.empty(n_maps, dtype=np.float64)
    for m in range(n_maps):
        keep = all_idx[all_idx != m]
        jk[m] = fn_on_maps(keep)
    jk_mean = float(np.mean(jk))
    return float(((n_maps - 1.0) / n_maps) * np.sum((jk - jk_mean) ** 2))


def run_block2_gold_standard_stats() -> Dict[str, object]:
    print("\n[Block 2] Gold-standard statistical re-analysis (Table 4, Table 5, TOST, Holm-Bonferroni, MAJ-05/06)...", flush=True)
    t0 = time.time()

    # Load all canonical runs (metrics.json + test_per_sample.csv verified equal)
    def _hyb_dir(cell: str, s: int) -> Path:
        if s in (7, 2024):
            sub = "hybrid_2dpe__unit_zero" if cell == "2dpe_zero" else f"hybrid__{cell}"
            return P5_ROOT / f"m5_seeds_5/{sub}/seed_{s}"
        if cell in ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct"):
            return P_EXP / f"factorial/{cell}/seed_{s}"
        if cell == "unit_zero":
            return P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}"
        if cell == "2dpe_zero":
            return P_ACC / f"phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{s}"
        if cell == "2dpe_correct":
            return P5_ROOT / f"m1_pe_grid/hybrid_2dpe__unit_correct/seed_{s}"
        if cell == "2dpe_buggy":
            return P5_ROOT / f"m1_pe_grid/hybrid_2dpe__unit_buggy/seed_{s}"
        if cell == "qk_zero":
            return P5_ROOT / f"m3_pe_mechanism/hybrid_2dpe_qk__unit_zero/seed_{s}"
        if cell == "coordconv":
            return P5_ROOT / f"m3_pe_mechanism/hybrid_coordconv__4ch/seed_{s}"
        if cell == "byte_bal":
            return P5_ROOT / f"m4_scale_interv/hybrid__byte_balanced_correct/seed_{s}"
        if cell == "logdist":
            return P5_ROOT / f"m9_log_dist/hybrid__unit_logdist/seed_{s}"
        if cell == "lam0":
            return P_EXP / f"regularizer/radial_unit_outdoor_lambda_0/seed_{s}"
        if cell == "lam0p003":
            return P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p003/seed_{s}"
        if cell == "lam0p03":
            return P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p03/seed_{s}"
        if cell == "lam0p3":
            return P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p3/seed_{s}"
        if cell == "los0p3":
            return P5_ROOT / f"m7_los_prior/hybrid__unit_correct__los_gated_lam0p3/seed_{s}"
        raise ValueError(cell)

    def _cnn_dir(cell: str, s: int) -> Path:
        if cell in ("unit_zero", "unit_correct"):
            return P_ACC / f"phase2_cnn/factorial/cnn_identity__{cell}__single/seed_{s}"
        return P_ACC / f"phase4_h100/m2_cnn_factorial/cnn_identity__{cell}__single/seed_{s}"

    def _rad_dir(kind: str, s: int) -> Path:
        if kind == "r2_s1":
            return P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__firstU/seed_{s}"
        if kind == "r2_s2":
            return P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{s}"
        if kind == "r2_s1_byte":
            return P_ACC / f"phase4_h100/m3_radiounet_byte/upstream_radiownet_2ch__byte__firstU/seed_{s}"
        if kind == "r3_cor":
            return P5_ROOT / f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_correct__firstU/seed_{s}"
        if kind == "r3_bug":
            return P5_ROOT / f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_buggy__firstU/seed_{s}"
        raise ValueError(kind)

    runs: Dict[str, List[Dict[str, object]]] = {}
    for c in ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct", "unit_zero", "2dpe_zero"):
        runs[f"hyb_{c}_n5"] = [_load_run_csv_and_metrics(_hyb_dir(c, s)) for s in SEEDS_5]
        runs[f"hyb_{c}_n3"] = runs[f"hyb_{c}_n5"][:3]
    for c in ("2dpe_correct", "2dpe_buggy", "qk_zero", "coordconv", "byte_bal", "logdist", "lam0", "lam0p003", "lam0p03", "lam0p3", "los0p3"):
        runs[f"hyb_{c}"] = [_load_run_csv_and_metrics(_hyb_dir(c, s)) for s in SEEDS_3]
    for c in ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct", "unit_zero"):
        runs[f"cnn_{c}"] = [_load_run_csv_and_metrics(_cnn_dir(c, s)) for s in SEEDS_3]
    for k in ("r2_s1", "r2_s2", "r2_s1_byte", "r3_cor", "r3_bug"):
        runs[k] = [_load_run_csv_and_metrics(_rad_dir(k, s)) for s in SEEDS_3]

    # Phase 6 noise sweep runs
    for sg in (0.05, 0.15, 0.30, 0.50):
        st = f"sigma_{sg:.2f}".replace(".", "p")
        for arch in ("hybrid", "hybrid_2dpe"):
            runs[f"p6_{arch}_{st}"] = [
                _load_run_csv_and_metrics(P6_ROOT / st / f"{arch}__unit_correct_{st}" / f"seed_{s}")
                for s in SEEDS_3
            ]

    # --- Helper for pairwise contrast with strict paired-vs-Welch protocol ---
    rng_boot = np.random.default_rng(20261231)
    boot_idx_99 = rng_boot.integers(0, 99, size=(2000, 99))

    def _eval_pair_contrast(
        key_a: str,
        key_b: str,
        legit_paired: bool,
        reason: str,
        clean_field: bool = False,
    ) -> Dict[str, object]:
        ra_list = runs[key_a]
        rb_list = runs[key_b]
        f_rmse = "clean_pooled_rmse" if clean_field else "pooled_rmse"
        f_map = "clean_map_mse" if clean_field else "map_mse"
        f_samp = "clean_sample_rmse" if clean_field else "sample_rmse"

        xa = np.array([r[f_rmse] for r in ra_list], dtype=np.float64)
        xb = np.array([r[f_rmse] for r in rb_list], dtype=np.float64)
        ma = np.stack([r[f_map] for r in ra_list], axis=0)  # (na, 99)
        mb = np.stack([r[f_map] for r in rb_list], axis=0)  # (nb, 99)

        welch = _welch_two_sample(xa, xb)
        paired = _paired_t_test(xa - xb) if len(xa) == len(xb) else None

        # Aggregate per-map RMSE (valid across BOTH same- and cross-hardware/arch per L359!)
        agg_map_a = np.sqrt(ma).mean(axis=0)  # (99,)
        agg_map_b = np.sqrt(mb).mean(axis=0)  # (99,)
        agg_map_win_pct = float(np.mean(agg_map_a < agg_map_b) * 100.0)

        # Deterministic delete-1 map jackknife variance of seed-averaged pooled RMSE contrast
        v_map_jk = _map_jackknife_var_from_fn(
            lambda idx: float(np.sqrt(ma[:, idx].mean(axis=1)).mean() - np.sqrt(mb[:, idx].mean(axis=1)).mean()),
            n_maps=99,
        )
        # Cross-check with 2,000-resample map bootstrap variance
        b_a = np.sqrt(ma[:, boot_idx_99].mean(axis=2)).mean(axis=0)
        b_b = np.sqrt(mb[:, boot_idx_99].mean(axis=2)).mean(axis=0)
        b_diff = b_a - b_b
        v_map_boot = float(np.var(b_diff, ddof=1))

        if legit_paired and paired is not None:
            v_seed = paired["se"] ** 2
            df_seed = float(paired["df"])
            mu = paired["mean"]
            primary_test = "paired_t"
            primary_p = paired["p_value"]
            primary_ci95 = paired["ci95"]
            primary_spans_zero = paired["spans_zero_95"]
            # Per-seed map win rate (averaged over seeds) & descriptive sample win rate
            per_seed_map_wins = [float(np.mean(ma[i] < mb[i]) * 100.0) for i in range(len(xa))]
            per_seed_samp_wins = [
                float(np.mean(ra_list[i][f_samp] < rb_list[i][f_samp]) * 100.0) for i in range(len(xa))
            ]
            win_info = {
                "map_win_per_seed_mean_pct": float(np.mean(per_seed_map_wins)),
                "map_win_aggregate_99maps_pct": agg_map_win_pct,
                "sample_win_per_seed_mean_pct_descriptive": float(np.mean(per_seed_samp_wins)),
                "sample_win_allowed": True,
            }
        else:
            v_seed = welch["se"] ** 2
            df_seed = float(welch["df"])
            mu = welch["mean_diff"]
            primary_test = "welch_unpaired_t"
            primary_p = welch["p_value"]
            primary_ci95 = welch["ci95"]
            primary_spans_zero = welch["spans_zero_95"]
            win_info = {
                "map_win_aggregate_99maps_pct": agg_map_win_pct,
                "sample_win_allowed": False,
                "note": "Cross-hardware / cross-architecture / cross-channel: no sample-level pairing; aggregate map-level win rate only.",
            }

        crossed = _crossed_seed_map_ci(mu, v_seed, df_seed, v_map_jk, df_map=98.0)
        crossed["v_map_boot_crosscheck"] = v_map_boot
        return {
            "a": key_a,
            "b": key_b,
            "legit_paired": legit_paired,
            "pairing_reason": reason,
            "primary_test": primary_test,
            "mean_diff": mu,
            "primary_p": primary_p,
            "primary_ci95": primary_ci95,
            "primary_spans_zero": primary_spans_zero,
            "crossed_seed_map": crossed,
            "welch": welch,
            "paired_ref": paired,
            "win_rates": win_info,
            "a_per_seed": xa.tolist(),
            "b_per_seed": xb.tolist(),
        }

    # --- Part A: n=5 Core Hybrid (all 11 rows) ---
    def _eval_n5_fn(
        name: str,
        fn_scalar: Callable[[Dict[str, float]], float],
        fn_map_mat: Callable[[Dict[str, np.ndarray]], float],
        legit_paired: bool,
        reason: str,
        pair_keys: Optional[Tuple[str, str]] = None,
    ) -> Dict[str, object]:
        cells = ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct", "unit_zero", "2dpe_zero")
        per_seed = [
            float(fn_scalar({c: runs[f"hyb_{c}_n5"][i]["pooled_rmse"] for c in cells}))
            for i in range(5)
        ]
        map_mats = {c: np.stack([r["map_mse"] for r in runs[f"hyb_{c}_n5"]], axis=0) for c in cells}
        paired = _paired_t_test(per_seed)
        v_map_jk = _map_jackknife_var_from_fn(
            lambda idx: fn_map_mat({c: map_mats[c][:, idx] for c in cells}),
            n_maps=99,
        )
        b_vals = np.array(
            [fn_map_mat({c: map_mats[c][:, boot_idx_99[b]] for c in cells}) for b in range(2000)],
            dtype=np.float64,
        )
        v_map_boot = float(np.var(b_vals, ddof=1))

        welch = None
        if pair_keys is not None:
            ka, kb = pair_keys
            xa = [r["pooled_rmse"] for r in runs[f"hyb_{ka}_n5"]]
            xb = [r["pooled_rmse"] for r in runs[f"hyb_{kb}_n5"]]
            welch = _welch_two_sample(xa, xb)

        if legit_paired:
            v_seed = paired["se"] ** 2
            df_seed = float(paired["df"])
            mu = paired["mean"]
            primary_test = "paired_t"
            primary_p = paired["p_value"]
            primary_ci95 = paired["ci95"]
        else:
            assert welch is not None
            v_seed = welch["se"] ** 2
            df_seed = float(welch["df"])
            mu = welch["mean_diff"]
            primary_test = "welch_unpaired_t"
            primary_p = welch["p_value"]
            primary_ci95 = welch["ci95"]

        crossed = _crossed_seed_map_ci(mu, v_seed, df_seed, v_map_jk, df_map=98.0)
        crossed["v_map_boot_crosscheck"] = v_map_boot
        res: Dict[str, object] = {
            "name": name,
            "n": 5,
            "legit_paired": legit_paired,
            "pairing_reason": reason,
            "primary_test": primary_test,
            "per_seed_paired_diffs": per_seed,
            "mean": mu,
            "sd_paired": paired["sd"],
            "seed_t_ci95_df4": paired["ci95"],
            "seed_t_p_df4": paired["p_value"],
            "welch": welch,
            "primary_p": primary_p,
            "primary_ci95": primary_ci95,
            "crossed_seed_map": crossed,
            "map_boot_ci95_fixed_models": [float(np.percentile(b_vals, 2.5)), float(np.percentile(b_vals, 97.5))],
        }
        if pair_keys is not None:
            ka, kb = pair_keys
            ma = map_mats[ka]
            mb = map_mats[kb]
            agg_map_win = float(np.mean(np.sqrt(ma).mean(axis=0) < np.sqrt(mb).mean(axis=0)) * 100.0)
            if legit_paired:
                per_s_mw = [float(np.mean(ma[i] < mb[i]) * 100.0) for i in range(5)]
                per_s_sw = [
                    float(np.mean(runs[f"hyb_{ka}_n5"][i]["sample_rmse"] < runs[f"hyb_{kb}_n5"][i]["sample_rmse"]) * 100.0)
                    for i in range(5)
                ]
                res["win_rates"] = {
                    "map_win_per_seed_mean_pct": float(np.mean(per_s_mw)),
                    "map_win_aggregate_99maps_pct": agg_map_win,
                    "sample_win_per_seed_mean_pct_descriptive": float(np.mean(per_s_sw)),
                }
            else:
                res["win_rates"] = {
                    "map_win_aggregate_99maps_pct": agg_map_win,
                    "sample_win_allowed": False,
                }
        return res

    def _m_rmse(mat: np.ndarray) -> float:
        return float(np.sqrt(mat.mean(axis=1)).mean())

    part_a_n5 = {
        "dist_at_byte": _eval_n5_fn(
            "Distance fix at Byte",
            lambda d: d["byte_correct"] - d["byte_buggy"],
            lambda m: _m_rmse(m["byte_correct"]) - _m_rmse(m["byte_buggy"]),
            True, "Same arch/ch/hardware/RNG per seed", ("byte_correct", "byte_buggy"),
        ),
        "dist_at_unit": _eval_n5_fn(
            "Distance fix at Unit",
            lambda d: d["unit_correct"] - d["unit_buggy"],
            lambda m: _m_rmse(m["unit_correct"]) - _m_rmse(m["unit_buggy"]),
            True, "Same arch/ch/hardware/RNG per seed", ("unit_correct", "unit_buggy"),
        ),
        "scale_at_buggy": _eval_n5_fn(
            "Scaling fix at Buggy",
            lambda d: d["unit_buggy"] - d["byte_buggy"],
            lambda m: _m_rmse(m["unit_buggy"]) - _m_rmse(m["byte_buggy"]),
            True, "Same arch/ch/hardware/RNG per seed", ("unit_buggy", "byte_buggy"),
        ),
        "scale_at_correct": _eval_n5_fn(
            "Scaling fix at Correct",
            lambda d: d["unit_correct"] - d["byte_correct"],
            lambda m: _m_rmse(m["unit_correct"]) - _m_rmse(m["byte_correct"]),
            True, "Same arch/ch/hardware/RNG per seed", ("unit_correct", "byte_correct"),
        ),
        "main_distance": _eval_n5_fn(
            "Main effect: Distance",
            lambda d: 0.5 * ((d["byte_correct"] - d["byte_buggy"]) + (d["unit_correct"] - d["unit_buggy"])),
            lambda m: 0.5 * ((_m_rmse(m["byte_correct"]) - _m_rmse(m["byte_buggy"])) + (_m_rmse(m["unit_correct"]) - _m_rmse(m["unit_buggy"]))),
            True, "Same arch/ch/hardware/RNG per seed",
        ),
        "main_scaling": _eval_n5_fn(
            "Main effect: Scaling",
            lambda d: 0.5 * ((d["unit_buggy"] - d["byte_buggy"]) + (d["unit_correct"] - d["byte_correct"])),
            lambda m: 0.5 * ((_m_rmse(m["unit_buggy"]) - _m_rmse(m["byte_buggy"])) + (_m_rmse(m["unit_correct"]) - _m_rmse(m["byte_correct"]))),
            True, "Same arch/ch/hardware/RNG per seed",
        ),
        "interaction": _eval_n5_fn(
            "Interaction (Delta_dist_U - Delta_dist_B)",
            lambda d: (d["unit_correct"] - d["unit_buggy"]) - (d["byte_correct"] - d["byte_buggy"]),
            lambda m: (_m_rmse(m["unit_correct"]) - _m_rmse(m["unit_buggy"])) - (_m_rmse(m["byte_correct"]) - _m_rmse(m["byte_buggy"])),
            True, "Same arch/ch/hardware/RNG per seed",
        ),
        "combined": _eval_n5_fn(
            "Combined (Unit+Cor. - Byte+Bug.)",
            lambda d: d["unit_correct"] - d["byte_buggy"],
            lambda m: _m_rmse(m["unit_correct"]) - _m_rmse(m["byte_buggy"]),
            True, "Same arch/ch/hardware/RNG per seed", ("unit_correct", "byte_buggy"),
        ),
        "buggy_minus_zero": _eval_n5_fn(
            "Buggy - Zero",
            lambda d: d["unit_buggy"] - d["unit_zero"],
            lambda m: _m_rmse(m["unit_buggy"]) - _m_rmse(m["unit_zero"]),
            True, "Same arch/ch/hardware/RNG per seed", ("unit_buggy", "unit_zero"),
        ),
        "pe2d_minus_zero": _eval_n5_fn(
            "Full 2D-PE Zero - No-PE Zero",
            lambda d: d["2dpe_zero"] - d["unit_zero"],
            lambda m: _m_rmse(m["2dpe_zero"]) - _m_rmse(m["unit_zero"]),
            False, "Cross-hardware on seeds {42,123,3407} (PRO 6000 vs RTX 4070)", ("2dpe_zero", "unit_zero"),
        ),
        "pe2d_minus_buggy": _eval_n5_fn(
            "Full 2D-PE Zero - No-PE Buggy",
            lambda d: d["2dpe_zero"] - d["unit_buggy"],
            lambda m: _m_rmse(m["2dpe_zero"]) - _m_rmse(m["unit_buggy"]),
            False, "Cross-hardware on seeds {42,123,3407} (PRO 6000 vs RTX 4070)", ("2dpe_zero", "unit_buggy"),
        ),
    }

    # --- Part B & Part C Contrasts (n=3) with strict paired vs Welch classification ---
    part_bc_contrasts = {
        # Part B
        "2dpe_cor_minus_2dpe_zero": _eval_pair_contrast(
            "hyb_2dpe_correct", "hyb_2dpe_zero_n3", False,
            "Same arch/GPU (PRO 6000), different shuffle RNG (phase5 seed*1000+ep vs phase4 persistent)"
        ),
        "2dpe_bug_minus_2dpe_zero": _eval_pair_contrast(
            "hyb_2dpe_buggy", "hyb_2dpe_zero_n3", False,
            "Same arch/GPU (PRO 6000), different shuffle RNG (phase5 vs phase4)"
        ),
        "2dpe_cor_minus_2dpe_bug": _eval_pair_contrast(
            "hyb_2dpe_correct", "hyb_2dpe_buggy", True,
            "Same arch/ch/GPU/script/RNG (phase5 PRO 6000)"
        ),
        "2dpe_cor_minus_nope_cor": _eval_pair_contrast(
            "hyb_2dpe_correct", "hyb_unit_correct_n3", False,
            "Cross-hardware & cross-RNG (PRO 6000 phase5 vs RTX 4070)"
        ),
        "qk_pe_minus_nope_zero": _eval_pair_contrast(
            "hyb_qk_zero", "hyb_unit_zero_n3", False,
            "Cross-hardware & cross-RNG (PRO 6000 phase5 vs RTX 4070)"
        ),
        "coordconv_minus_nope_zero": _eval_pair_contrast(
            "hyb_coordconv", "hyb_unit_zero_n3", False,
            "Cross-channel (4-ch vs 3-ch) + cross-hardware"
        ),
        "coordconv_minus_nope_buggy": _eval_pair_contrast(
            "hyb_coordconv", "hyb_unit_buggy_n3", False,
            "Cross-channel (4-ch vs 3-ch) + cross-hardware"
        ),
        "byte_bal_minus_byte_cor": _eval_pair_contrast(
            "hyb_byte_bal", "hyb_byte_correct_n3", False,
            "Cross-hardware & cross-RNG (PRO 6000 phase5 vs RTX 4070)"
        ),
        "unit_cor_minus_byte_bal": _eval_pair_contrast(
            "hyb_unit_correct_n3", "hyb_byte_bal", False,
            "Cross-hardware & cross-RNG (RTX 4070 vs PRO 6000 phase5)"
        ),
        "logdist_minus_linear_cor": _eval_pair_contrast(
            "hyb_logdist", "hyb_unit_correct_n3", False,
            "Cross-hardware & cross-RNG (PRO 6000 phase5 vs RTX 4070)"
        ),
        "radio3ch_cor_minus_radio2ch_s1": _eval_pair_contrast(
            "r3_cor", "r2_s1", False,
            "Cross-channel (3-ch vs 2-ch) + cross-hardware (PRO 6000 vs RTX 4070)"
        ),
        "radio3ch_bug_minus_radio2ch_s1": _eval_pair_contrast(
            "r3_bug", "r2_s1", False,
            "Cross-channel (3-ch vs 2-ch) + cross-hardware (PRO 6000 vs RTX 4070)"
        ),
        "radio3ch_cor_minus_radio3ch_bug": _eval_pair_contrast(
            "r3_cor", "r3_bug", True,
            "Same arch/3-ch/GPU/script/RNG (phase5 PRO 6000)"
        ),
        "los_lam0p3_minus_uncond_lam0p3": _eval_pair_contrast(
            "hyb_los0p3", "hyb_lam0p3", False,
            "Cross-hardware & cross-RNG (PRO 6000 phase5 vs RTX 4070)"
        ),
        "los_lam0p3_minus_lam0": _eval_pair_contrast(
            "hyb_los0p3", "hyb_lam0", False,
            "Cross-hardware & cross-RNG (PRO 6000 phase5 vs RTX 4070)"
        ),
        # Part C: Local CNN & RadioWNet
        "cnn_dist_at_byte": _eval_pair_contrast(
            "cnn_byte_correct", "cnn_byte_buggy", True,
            "Same arch/ch/GPU/script/RNG (phase4 PRO 6000)"
        ),
        "cnn_dist_at_unit": _eval_pair_contrast(
            "cnn_unit_correct", "cnn_unit_buggy", False,
            "Cross-hardware (RTX 4070 phase2 vs PRO 6000 phase4)"
        ),
        "cnn_scale_at_buggy": _eval_pair_contrast(
            "cnn_unit_buggy", "cnn_byte_buggy", True,
            "Same arch/ch/GPU/script/RNG (phase4 PRO 6000)"
        ),
        "cnn_scale_at_correct": _eval_pair_contrast(
            "cnn_unit_correct", "cnn_byte_correct", False,
            "Cross-hardware (RTX 4070 phase2 vs PRO 6000 phase4)"
        ),
        "cnn_correct_minus_zero": _eval_pair_contrast(
            "cnn_unit_correct", "cnn_unit_zero", True,
            "Same arch/ch/GPU/script/RNG (phase2 RTX 4070)"
        ),
        "cnn_buggy_minus_zero": _eval_pair_contrast(
            "cnn_unit_buggy", "cnn_unit_zero", False,
            "Cross-hardware (PRO 6000 phase4 vs RTX 4070 phase2)"
        ),
        "radio2ch_s1_unit_minus_byte": _eval_pair_contrast(
            "r2_s1", "r2_s1_byte", False,
            "Cross-hardware (RTX 4070 phase3 vs PRO 6000 phase4; byte SD=0)"
        ),
        "hybrid_uc_n3_minus_radiownet_s2": _eval_pair_contrast(
            "hyb_unit_correct_n3", "r2_s2", False,
            "Cross-architecture (Hybrid 3-ch vs RadioWNet 2-ch S2)"
        ),
        "hybrid_uc_n5_minus_radiownet_s2": _eval_pair_contrast(
            "hyb_unit_correct_n5", "r2_s2", False,
            "Cross-architecture (All n=5 Hybrid 3-ch vs n=3 RadioWNet 2-ch S2)"
        ),
    }

    # Local CNN Interaction: {bb, bc, ub} are paired on PRO 6000 while uc is independent on RTX 4070!
    cnn_uc = np.array([r["pooled_rmse"] for r in runs["cnn_unit_correct"]], dtype=np.float64)
    cnn_ub = np.array([r["pooled_rmse"] for r in runs["cnn_unit_buggy"]], dtype=np.float64)
    cnn_bc = np.array([r["pooled_rmse"] for r in runs["cnn_byte_correct"]], dtype=np.float64)
    cnn_bb = np.array([r["pooled_rmse"] for r in runs["cnn_byte_buggy"]], dtype=np.float64)
    # Interaction = uc - (ub + bc - bb), where term2 = (ub + bc - bb) is paired within PRO 6000!
    cnn_term2 = cnn_ub + cnn_bc - cnn_bb
    cnn_int_welch = _welch_two_sample(cnn_uc, cnn_term2)
    cnn_int_paired = _paired_t_test(cnn_uc - cnn_term2)
    part_bc_contrasts["cnn_interaction"] = {
        "a": "cnn_uc (RTX 4070)",
        "b": "cnn_ub + cnn_bc - cnn_bb (PRO 6000 paired)",
        "legit_paired": False,
        "pairing_reason": "Partial cross-hardware: uc on RTX 4070 independent of paired (ub+bc-bb) on PRO 6000",
        "primary_test": "welch_unpaired_t",
        "mean_diff": cnn_int_welch["mean_diff"],
        "primary_p": cnn_int_welch["p_value"],
        "primary_ci95": cnn_int_welch["ci95"],
        "primary_spans_zero": cnn_int_welch["spans_zero_95"],
        "welch": cnn_int_welch,
        "paired_ref": cnn_int_paired,
        "per_seed_naive_paired": (cnn_uc - cnn_term2).tolist(),
    }

    # --- Welch TOST Equivalence Tests (delta = +/- 0.05 dB) ---
    def _run_tost(xa: Sequence[float], xb: Sequence[float], paired_flag: bool, delta_eq: float = 0.05) -> Dict[str, object]:
        a = np.asarray(xa, dtype=np.float64)
        b = np.asarray(xb, dtype=np.float64)
        if paired_flag:
            d = a - b
            mu = float(np.mean(d))
            se = float(np.std(d, ddof=1) / math.sqrt(len(d)))
            df = float(len(d) - 1)
        else:
            w = _welch_two_sample(a, b)
            mu, se, df = w["mean_diff"], w["se"], w["df"]
        t_lo = (mu - (-delta_eq)) / se
        t_hi = (mu - (+delta_eq)) / se
        p_lo = float(1.0 - sp_stats.t.cdf(t_lo, df))
        p_hi = float(sp_stats.t.cdf(t_hi, df))
        p_tost = max(p_lo, p_hi)
        t90 = float(sp_stats.t.ppf(0.95, df))
        return {
            "method": "paired_tost" if paired_flag else "welch_unpaired_tost",
            "n_a": len(a),
            "n_b": len(b),
            "delta_eq_dB": delta_eq,
            "mean_diff_dB": mu,
            "se_dB": se,
            "df": df,
            "ci90_dB": [mu - t90 * se, mu + t90 * se],
            "p_lower": p_lo,
            "p_upper": p_hi,
            "p_tost": p_tost,
            "equivalent_at_0p05": bool(p_tost < 0.05),
        }

    hyb3_vals = [r["pooled_rmse"] for r in runs["hyb_unit_correct_n3"]]
    hyb5_vals = [r["pooled_rmse"] for r in runs["hyb_unit_correct_n5"]]
    rad3_vals = [r["pooled_rmse"] for r in runs["r2_s2"]]
    r_cross_seed = float(sp_stats.pearsonr(hyb3_vals, rad3_vals).statistic)

    tost_results = {
        "cross_seed_pearson_r_3v3": r_cross_seed,
        "welch_tost_3v3": _run_tost(hyb3_vals, rad3_vals, paired_flag=False),
        "welch_tost_5v3": _run_tost(hyb5_vals, rad3_vals, paired_flag=False),
        "legacy_paired_tost_3v3_ref": _run_tost(hyb3_vals, rad3_vals, paired_flag=True),
    }

    # --- Table 5 (Phase 6 Noise Sweep) Gold-Standard Re-Analysis ---
    table5_matched = {}
    table5_clean = {}
    table5_matched["0.00"] = _eval_pair_contrast(
        "hyb_2dpe_correct", "hyb_unit_correct_n3", False,
        "Cross-hardware & cross-RNG at sigma=0.00 (PRO 6000 phase5 vs RTX 4070)"
    )
    table5_clean["0.00"] = table5_matched["0.00"]
    for sg in (0.05, 0.15, 0.30, 0.50):
        k = f"{sg:.2f}"
        st = f"sigma_{k}".replace(".", "p")
        table5_matched[k] = _eval_pair_contrast(
            f"p6_hybrid_2dpe_{st}", f"p6_hybrid_{st}", True,
            f"Same GPU/script/RNG/noise at sigma={k} (PRO 6000 phase6)", clean_field=False
        )
        table5_clean[k] = _eval_pair_contrast(
            f"p6_hybrid_2dpe_{st}", f"p6_hybrid_{st}", True,
            f"Same GPU/script/RNG at sigma={k}, clean eval (PRO 6000 phase6)", clean_field=True
        )

    # Degradation 0.00 -> 0.50 (No-PE is cross-hardware -> Welch; 2D-PE is same GPU PRO 6000 -> Welch & paired)
    deg_nope_welch = _welch_two_sample(
        [r["pooled_rmse"] for r in runs["p6_hybrid_sigma_0p50"]],
        [r["pooled_rmse"] for r in runs["hyb_unit_correct_n3"]],
    )
    deg_pe_welch = _welch_two_sample(
        [r["pooled_rmse"] for r in runs["p6_hybrid_2dpe_sigma_0p50"]],
        [r["pooled_rmse"] for r in runs["hyb_2dpe_correct"]],
    )
    deg_pe_paired = _paired_t_test(
        np.array([r["pooled_rmse"] for r in runs["p6_hybrid_2dpe_sigma_0p50"]])
        - np.array([r["pooled_rmse"] for r in runs["hyb_2dpe_correct"]])
    )
    pe050_vs_pezero = _eval_pair_contrast(
        "p6_hybrid_2dpe_sigma_0p50", "hyb_2dpe_zero_n3", False,
        "Same GPU (PRO 6000), different shuffle RNG (phase6 vs phase4)"
    )

    # --- Holm-Bonferroni & BH-FDR Multiplicity Control (MAJ-12) ---
    primary_family_p = {
        f"PartA_{k}": part_a_n5[k]["primary_p"] for k in part_a_n5
    }
    primary_holm = _holm_bonferroni(primary_family_p)

    # Secondary contrasts (all Table 4 Parts B & C n=3 contrasts that appear in the manuscript, 18+ core rows)
    secondary_keys_19 = [
        "2dpe_cor_minus_2dpe_zero",
        "2dpe_bug_minus_2dpe_zero",
        "2dpe_cor_minus_nope_cor",
        "qk_pe_minus_nope_zero",
        "coordconv_minus_nope_zero",
        "coordconv_minus_nope_buggy",
        "byte_bal_minus_byte_cor",
        "unit_cor_minus_byte_bal",
        "logdist_minus_linear_cor",
        "radio3ch_cor_minus_radio2ch_s1",
        "radio3ch_bug_minus_radio2ch_s1",
        "los_lam0p3_minus_uncond_lam0p3",
        "los_lam0p3_minus_lam0",
        "cnn_dist_at_byte",
        "cnn_dist_at_unit",
        "cnn_scale_at_buggy",
        "cnn_scale_at_correct",
        "cnn_interaction",
        "cnn_correct_minus_zero",
    ]
    sec_p_gold = {k: part_bc_contrasts[k]["primary_p"] for k in secondary_keys_19}
    sec_holm_gold = _holm_bonferroni(sec_p_gold)
    sec_p_legacy_paired = {
        k: part_bc_contrasts[k]["paired_ref"]["p_value"]
        for k in secondary_keys_19
        if part_bc_contrasts[k].get("paired_ref") is not None
    }
    sec_holm_legacy_paired = _holm_bonferroni(sec_p_legacy_paired)

    # Phase 6 noise sweep 4 non-zero levels multiplicity
    p6_matched_holm = _holm_bonferroni({k: table5_matched[k]["primary_p"] for k in ("0.05", "0.15", "0.30", "0.50")})
    p6_clean_holm = _holm_bonferroni({k: table5_clean[k]["primary_p"] for k in ("0.05", "0.15", "0.30", "0.50")})

    # --- Exact Unrounded Verification of ALL MAJ-05, MAJ-06, MAJ-04 Numbers ---
    d3b = json.loads((OUT_DIR / "d3_d4_regional_and_xsim.json").read_text(encoding="utf-8"))
    d8 = json.loads((OUT_DIR / "d8_phase5_master_eval.json").read_text(encoding="utf-8"))
    d11 = json.loads((OUT_DIR / "d11_efficiency_benchmark.json").read_text(encoding="utf-8"))

    def _combine_n5_xsim(d3_gid: str, d8_gid: str, dom: str) -> Dict[str, object]:
        v3 = [r[dom]["all"]["rmse_db"] for r in d3b["results"][d3_gid]["per_seed"]]
        v2 = [r[dom]["all"]["rmse_db"] for r in d8["phase5_eval"][d8_gid]["per_seed"]]
        v5 = v3 + v2
        return {
            "per_seed": v5,
            "mean": float(np.mean(v5)),
            "sd": float(np.std(v5, ddof=1)),
            "rounded_3dec": f"{float(np.mean(v5)):.3f} ± {float(np.std(v5, ddof=1)):.3f}",
        }

    # Exact FP32 vs training-parity RMSE & MAE drifts on byte-scaled models
    bbal_par_rmse = float(np.mean([r["pooled_rmse"] for r in runs["hyb_byte_bal"]]))
    bbal_par_mae = float(np.mean([r["pooled_mae"] for r in runs["hyb_byte_bal"]]))
    bbal_fp32_rmse = float(d8["eval_runtime_contract"]["byte_balanced_strict_fp32_crosscheck"]["strict_fp32_rmse_mean_sd"][0])
    bbal_fp32_mae = float(d8["eval_runtime_contract"]["byte_balanced_strict_fp32_crosscheck"]["strict_fp32_mae_mean"])

    cnn_bc_csv_rmse = float(np.mean([r["pooled_rmse"] for r in runs["cnn_byte_correct"]]))
    cnn_bc_csv_mae = float(np.mean([r["pooled_mae"] for r in runs["cnn_byte_correct"]]))
    cnn_bc_d3b_rmse = float(d3b["results"]["cnn_byte_correct"]["summary"]["dpm"]["all"]["rmse_mean"])
    cnn_bc_d3b_mae = float(d3b["results"]["cnn_byte_correct"]["summary"]["dpm"]["all"]["mae_mean"])

    cnn_bb_csv_mae = float(np.mean([r["pooled_mae"] for r in runs["cnn_byte_buggy"]]))
    cnn_bb_d3b_mae = float(d3b["results"]["cnn_byte_buggy"]["summary"]["dpm"]["all"]["mae_mean"])

    uc_minus_bbal_p = part_bc_contrasts["unit_cor_minus_byte_bal"]["paired_ref"]
    uc_minus_bbal_w = part_bc_contrasts["unit_cor_minus_byte_bal"]["welch"]

    unrounded_audit = {
        "maj05_n5_xsim": {
            "byte_buggy_irt2": _combine_n5_xsim("hybrid_byte_buggy", "p5_extra_hybrid_byte_buggy", "irt2"),
            "byte_buggy_carsDPM": _combine_n5_xsim("hybrid_byte_buggy", "p5_extra_hybrid_byte_buggy", "carsDPM"),
            "byte_correct_irt2": _combine_n5_xsim("hybrid_byte_correct", "p5_extra_hybrid_byte_correct", "irt2"),
            "byte_correct_carsDPM": _combine_n5_xsim("hybrid_byte_correct", "p5_extra_hybrid_byte_correct", "carsDPM"),
        },
        "maj06_rounding_fixes": {
            "unit_cor_minus_byte_bal_mean": uc_minus_bbal_p["mean"],
            "unit_cor_minus_byte_bal_paired_ci95": uc_minus_bbal_p["ci95"],
            "unit_cor_minus_byte_bal_welch_ci95": uc_minus_bbal_w["ci95"],
            "byte_bal_minus_byte_cor_mean": part_bc_contrasts["byte_bal_minus_byte_cor"]["paired_ref"]["mean"],
            "scaling_gap_n3_total": float(
                np.mean([r["pooled_rmse"] for r in runs["hyb_unit_correct_n3"]])
                - np.mean([r["pooled_rmse"] for r in runs["hyb_byte_correct_n3"]])
            ),
            "byte_correct_n5_dpm_rmse": float(np.mean([r["pooled_rmse"] for r in runs["hyb_byte_correct_n5"]])),
            "byte_correct_n5_dpm_sd": float(np.std([r["pooled_rmse"] for r in runs["hyb_byte_correct_n5"]], ddof=1)),
            "main_effect_scaling_n5": part_a_n5["main_scaling"]["mean"],
            "pe2d_zero_minus_nope_buggy_n5_sd": part_a_n5["pe2d_minus_buggy"]["sd_paired"],
            "radiownet_3ch_s1_b15_ms_per_map": float(
                next(m for m in d11["models"] if m["key"] == "radiownet_3ch_s1")["batch_15"]["ms_per_map_mean"]
            ),
        },
        "maj04_byte_fp32_drift": {
            "byte_balanced_correct_rmse_shift_db": bbal_fp32_rmse - bbal_par_rmse,
            "byte_balanced_correct_mae_shift_db": bbal_fp32_mae - bbal_par_mae,
            "cnn_byte_correct_rmse_shift_db": cnn_bc_d3b_rmse - cnn_bc_csv_rmse,
            "cnn_byte_correct_mae_shift_db": cnn_bc_d3b_mae - cnn_bc_csv_mae,
            "cnn_byte_buggy_mae_shift_db": cnn_bb_d3b_mae - cnn_bb_csv_mae,
        },
    }

    r3_vs_r2 = part_bc_contrasts["radio3ch_cor_minus_radio2ch_s1"]
    print(
        f"  [Block 2 Done in {time.time()-t0:.1f}s] RadioWNet 3ch-2ch: Welch p={r3_vs_r2['welch']['p_value']:.4f} "
        f"(CI {r3_vs_r2['welch']['ci95'][0]:+.4f}..{r3_vs_r2['welch']['ci95'][1]:+.4f}) vs paired p={r3_vs_r2['paired_ref']['p_value']:.4f}; "
        f"TOST Welch 3v3 p={tost_results['welch_tost_3v3']['p_tost']:.4f}, 5v3 p={tost_results['welch_tost_5v3']['p_tost']:.4f}",
        flush=True,
    )
    return {
        "part_a_n5": part_a_n5,
        "part_bc_contrasts": part_bc_contrasts,
        "tost_hybrid_vs_radiownet_s2": tost_results,
        "table5_phase6_noise": {
            "matched_sigma": table5_matched,
            "clean_eval": table5_clean,
            "degradation_0_to_0p50_nope_welch": deg_nope_welch,
            "degradation_0_to_0p50_2dpe_welch": deg_pe_welch,
            "degradation_0_to_0p50_2dpe_paired": deg_pe_paired,
            "ratio_nope_over_2dpe": float(deg_nope_welch["mean_diff"] / deg_pe_welch["mean_diff"]),
            "pe_sigma0p50_minus_pe_zero": pe050_vs_pezero,
        },
        "multiplicity_holm_bonferroni": {
            "primary_part_a_n5": primary_holm,
            "secondary_part_bc_19_gold": sec_holm_gold,
            "secondary_part_bc_19_legacy_paired": sec_holm_legacy_paired,
            "phase6_matched_4levels": p6_matched_holm,
            "phase6_clean_4levels": p6_clean_holm,
        },
        "unrounded_verification": unrounded_audit,
    }


# ===========================================================================
# BLOCK 3: Full Mechanistic Scaling Probe (Unified 200-Sample Subset)
# ===========================================================================
def run_block3_mechanistic_scaling_probe(device: torch.device) -> Dict[str, object]:
    print("\n[Block 3] Full mechanistic scaling probe (Step-0 MSE, Layer-0, Pre-LN residual, dec0 raw-skip)...", flush=True)
    t0 = time.time()

    # Single unified 200-sample validation subset spanning ALL 100 validation maps!
    base_ds = ControlledRadioMapDataset(DATA_ROOT, phase="val", preprocess="unit_correct", split_mode="legacy")
    idxs_200 = np.linspace(0, len(base_ds) - 1, num=200, dtype=int).tolist()

    # Also build exact D1 15-sample first training batch for backward traceability
    train_ds = ControlledRadioMapDataset(DATA_ROOT, phase="train", preprocess="unit_correct", split_mode="legacy")
    rng_d1 = np.random.RandomState(2026)
    d1_idxs_15 = rng_d1.choice(len(train_ds), size=300, replace=False)[:15].tolist()

    buggy_np = (distance_transform_edt(np.ones((256, 256), dtype=np.uint8)) / DISTANCE_SCALE).astype(np.float32)

    def _build_tensor_set(ds_ref: ControlledRadioMapDataset, idxs: List[int]) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        # Extract raw unit (b, tx, d_cor) and y once, then derive all 5 regimes identically!
        bs, txs, dcs, ys = [], [], [], []
        for idx in idxs:
            x, y, _, _, _ = ds_ref[int(idx)]
            bs.append(x[0].numpy())
            txs.append(x[1].numpy())
            dcs.append(x[2].numpy())
            ys.append(y.numpy())
        B_u = np.stack(bs, axis=0)   # (N, 256, 256) in [0, 1]
        T_u = np.stack(txs, axis=0)
        D_c = np.stack(dcs, axis=0)
        D_b = np.broadcast_to(buggy_np[None, :, :], D_c.shape).copy()
        Y = torch.from_numpy(np.stack(ys, axis=0)).float()  # (N, 1, 256, 256)

        X_by_regime = {
            "byte_buggy": torch.from_numpy(np.stack([B_u * 255.0, T_u * 255.0, D_b], axis=1)).float(),
            "byte_correct": torch.from_numpy(np.stack([B_u * 255.0, T_u * 255.0, D_c], axis=1)).float(),
            "byte_balanced_correct": torch.from_numpy(np.stack([B_u * 255.0, T_u * 255.0, D_c * 255.0], axis=1)).float(),
            "unit_buggy": torch.from_numpy(np.stack([B_u, T_u, D_b], axis=1)).float(),
            "unit_correct": torch.from_numpy(np.stack([B_u, T_u, D_c], axis=1)).float(),
        }
        return X_by_regime, Y

    X_val200, Y_val200 = _build_tensor_set(base_ds, idxs_200)
    X_tr15, Y_tr15 = _build_tensor_set(train_ds, d1_idxs_15)

    # Exact input channel stats on the unified 200-sample val subset
    input_stats_200 = {}
    for reg, X in X_val200.items():
        arr = X.numpy().astype(np.float64)
        rms = [float(np.sqrt(np.mean(arr[:, c] ** 2))) for c in range(3)]
        mx = [float(np.max(arr[:, c])) for c in range(3)]
        input_stats_200[reg] = {
            "rms": {"building": rms[0], "tx": rms[1], "distance": rms[2]},
            "max": {"building": mx[0], "tx": mx[1], "distance": mx[2]},
            "rms_ratio_b_over_d": rms[0] / rms[2],
            "peak_ratio_b_over_d": mx[0] / mx[2],
        }

    def _probe_model_state(
        model: nn.Module,
        X_all: torch.Tensor,
        Y_all: torch.Tensor,
        is_hybrid: bool,
        compute_step0_grad: bool = False,
        X_grad_batch: Optional[torch.Tensor] = None,
        Y_grad_batch: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        model.eval()
        conv0 = model.layer0[0]
        w0 = conv0.weight.detach().float()
        b0 = conv0.bias.detach().float()
        w0_l2 = [float(w0[:, c].norm(2).item()) for c in range(3)]

        dec0_conv = model.dec0[0]
        w_dec0 = dec0_conv.weight.detach().float()  # (32, 35, 3, 3): first 32 = up0, last 3 = raw x

        pa_sq = [0.0, 0.0, 0.0]
        zero_act_cnt = 0.0
        tot_act_cnt = 0.0
        filter_ever_pos = torch.zeros(64, dtype=torch.bool, device=device)
        n_elem_l0 = 0

        # Deep internal stream RMS accumulators
        x_sq = 0.0
        x_n = 0
        x3_sq = 0.0
        att_sq = 0.0
        z1_sq = 0.0
        mlp_sq = 0.0
        tok_n = 0
        up0_sq = 0.0
        up0_n = 0
        dec0_up_pa_sq = 0.0
        dec0_raw_pa_sq = 0.0
        dec0_pa_n = 0
        mse_sum = 0.0
        mse_n = 0

        with torch.no_grad():
            for i0 in range(0, len(X_all), 20):
                xb = X_all[i0:i0 + 20].to(device)
                yb = Y_all[i0:i0 + 20].to(device)
                # Layer 0 exact decomposition
                full_pre0 = F.conv2d(xb, w0, bias=b0, padding=1)
                zero_act_cnt += float((full_pre0 <= 0.0).sum().item())
                tot_act_cnt += float(full_pre0.numel())
                filter_ever_pos |= (full_pre0 > 0.0).any(dim=(0, 2, 3))
                for c in range(3):
                    pa_c = F.conv2d(xb[:, c:c + 1], w0[:, c:c + 1], bias=None, padding=1)
                    pa_sq[c] += float(pa_c.square().sum(dtype=torch.float64).item())
                n_elem_l0 += int(full_pre0.numel())

                # Full manual forward trace to capture Pre-LN residual & dec0 skip ratios cleanly
                x0 = model.layer0(xb)
                x1 = model.layer1(x0)
                x2 = model.layer2(x1)
                x3 = model.layer3(x2)

                if is_hybrid:
                    tb = model.transformer
                    B_sz, C_sz, H_sz, W_sz = x3.shape
                    flat = x3.flatten(2).transpose(1, 2)
                    n1 = tb.norm1(flat)
                    attended, _ = tb.attention(n1, n1, n1)
                    z1 = flat + attended
                    mlp_out = tb.mlp(tb.norm2(z1))
                    z2 = z1 + mlp_out
                    transformed = z2.transpose(1, 2).reshape(B_sz, C_sz, H_sz, W_sz)

                    x3_sq += float(flat.square().sum(dtype=torch.float64).item())
                    att_sq += float(attended.square().sum(dtype=torch.float64).item())
                    z1_sq += float(z1.square().sum(dtype=torch.float64).item())
                    mlp_sq += float(mlp_out.square().sum(dtype=torch.float64).item())
                    tok_n += int(flat.numel())
                else:
                    transformed = model.transformer(x3)

                u3 = model.dec3(torch.cat((model.conv_up3(transformed), x2), dim=1))
                u2 = model.dec2(torch.cat((model.conv_up2(u3), x1), dim=1))
                u1 = model.dec1(torch.cat((model.conv_up1(u2), x0), dim=1))
                up0 = model.conv_up0(u1)

                x_sq += float(xb.square().sum(dtype=torch.float64).item())
                x_n += int(xb.numel())
                up0_sq += float(up0.square().sum(dtype=torch.float64).item())
                up0_n += int(up0.numel())

                dec0_up_pa = F.conv2d(up0, w_dec0[:, :32], bias=None, padding=1)
                dec0_raw_pa = F.conv2d(xb, w_dec0[:, 32:], bias=None, padding=1)
                dec0_up_pa_sq += float(dec0_up_pa.square().sum(dtype=torch.float64).item())
                dec0_raw_pa_sq += float(dec0_raw_pa.square().sum(dtype=torch.float64).item())
                dec0_pa_n += int(dec0_up_pa.numel())

                u0 = model.dec0(torch.cat((up0, xb), dim=1))
                pred = model.final_conv(u0)
                mse_sum += float((pred - yb).square().sum(dtype=torch.float64).item())
                mse_n += int(yb.numel())

        pa_rms = [math.sqrt(sq / n_elem_l0) for sq in pa_sq]
        e_tot3 = pa_rms[0] ** 2 + pa_rms[1] ** 2 + pa_rms[2] ** 2
        e_bd = pa_rms[0] ** 2 + pa_rms[2] ** 2
        rms_x = math.sqrt(x_sq / x_n)
        rms_up0 = math.sqrt(up0_sq / up0_n)
        rms_dec0_up = math.sqrt(dec0_up_pa_sq / dec0_pa_n)
        rms_dec0_raw = math.sqrt(dec0_raw_pa_sq / dec0_pa_n)
        mse_val200 = mse_sum / mse_n

        out: Dict[str, object] = {
            "mse_val200": mse_val200,
            "rmse_db_val200": math.sqrt(mse_val200) * DB_RANGE,
            "layer0": {
                "weight_l2": {"building": w0_l2[0], "tx": w0_l2[1], "distance": w0_l2[2]},
                "weight_ratio_d_over_b": w0_l2[2] / w0_l2[0],
                "preact_rms": {"building": pa_rms[0], "tx": pa_rms[1], "distance": pa_rms[2]},
                "preact_ratio_b_over_d": pa_rms[0] / pa_rms[2],
                "energy_share_3ch": {
                    "building": (pa_rms[0] ** 2) / e_tot3,
                    "tx": (pa_rms[1] ** 2) / e_tot3,
                    "distance": (pa_rms[2] ** 2) / e_tot3,
                },
                "energy_share_bd": {
                    "building": (pa_rms[0] ** 2) / e_bd,
                    "distance": (pa_rms[2] ** 2) / e_bd,
                },
                "zero_act_sparsity": zero_act_cnt / tot_act_cnt,
                "permanently_dead_filters_of_64": int((~filter_ever_pos).sum().item()),
            },
            "dec0_skip": {
                "rms_x_raw": rms_x,
                "rms_up0": rms_up0,
                "ratio_x_raw_over_up0": rms_x / max(rms_up0, 1e-12),
                "dec0_conv_preact_rms_raw": rms_dec0_raw,
                "dec0_conv_preact_rms_up0": rms_dec0_up,
                "dec0_conv_preact_ratio_raw_over_up0": rms_dec0_raw / max(rms_dec0_up, 1e-12),
            },
        }
        if is_hybrid:
            rms_x3 = math.sqrt(x3_sq / tok_n)
            rms_att = math.sqrt(att_sq / tok_n)
            rms_z1 = math.sqrt(z1_sq / tok_n)
            rms_mlp = math.sqrt(mlp_sq / tok_n)
            out["transformer_preln"] = {
                "rms_x3": rms_x3,
                "rms_mhsa": rms_att,
                "ratio_x3_over_mhsa": rms_x3 / max(rms_att, 1e-12),
                "rms_z1": rms_z1,
                "rms_mlp": rms_mlp,
                "ratio_z1_over_mlp": rms_z1 / max(rms_mlp, 1e-12),
            }

        if compute_step0_grad and X_grad_batch is not None and Y_grad_batch is not None:
            model.zero_grad(set_to_none=True)
            xb_g = X_grad_batch.to(device)
            yb_g = Y_grad_batch.to(device)
            pred_g = model(xb_g)
            loss_g = F.mse_loss(pred_g, yb_g)
            loss_g.backward()
            tot_gn = math.sqrt(sum(float(p.grad.square().sum().item()) for p in model.parameters() if p.grad is not None))
            g0 = model.layer0[0].weight.grad
            g0_l2 = [float(g0[:, c].norm(2).item()) for c in range(3)]
            out["step0_d1_batch15"] = {
                "mse": float(loss_g.item()),
                "rmse_db": math.sqrt(float(loss_g.item())) * DB_RANGE,
                "total_grad_norm": tot_gn,
                "layer0_grad_b_over_d": g0_l2[0] / max(g0_l2[2], 1e-12),
            }
            model.zero_grad(set_to_none=True)
        return out

    def _agg_probe(per_seed: List[Dict[str, object]], is_hybrid: bool, has_step0_g: bool) -> Dict[str, object]:
        def _ms(vals):
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}

        mses_200 = [r["mse_val200"] for r in per_seed]
        rmses_200 = [r["rmse_db_val200"] for r in per_seed]
        agg = {
            "mse_val200_per_seed": mses_200,
            "mse_val200_mean": float(np.mean(mses_200)),
            "rmse_db_val200_pooled": math.sqrt(float(np.mean(mses_200))) * DB_RANGE,
            "rmse_db_val200_arith_mean": float(np.mean(rmses_200)),
            "layer0_weight_ratio_d_over_b": _ms([r["layer0"]["weight_ratio_d_over_b"] for r in per_seed]),
            "layer0_preact_ratio_b_over_d": _ms([r["layer0"]["preact_ratio_b_over_d"] for r in per_seed]),
            "layer0_energy_share_3ch_b": _ms([r["layer0"]["energy_share_3ch"]["building"] for r in per_seed]),
            "layer0_energy_share_3ch_d": _ms([r["layer0"]["energy_share_3ch"]["distance"] for r in per_seed]),
            "layer0_energy_share_bd_b": _ms([r["layer0"]["energy_share_bd"]["building"] for r in per_seed]),
            "layer0_energy_share_bd_d": _ms([r["layer0"]["energy_share_bd"]["distance"] for r in per_seed]),
            "layer0_zero_act_sparsity": _ms([r["layer0"]["zero_act_sparsity"] for r in per_seed]),
            "layer0_dead_filters_per_seed": [r["layer0"]["permanently_dead_filters_of_64"] for r in per_seed],
            "dec0_ratio_x_raw_over_up0": _ms([r["dec0_skip"]["ratio_x_raw_over_up0"] for r in per_seed]),
            "dec0_conv_preact_ratio_raw_over_up0": _ms([r["dec0_skip"]["dec0_conv_preact_ratio_raw_over_up0"] for r in per_seed]),
        }
        if is_hybrid:
            agg["preln_ratio_x3_over_mhsa"] = _ms([r["transformer_preln"]["ratio_x3_over_mhsa"] for r in per_seed])
            agg["preln_ratio_z1_over_mlp"] = _ms([r["transformer_preln"]["ratio_z1_over_mlp"] for r in per_seed])
        if has_step0_g:
            m15 = [r["step0_d1_batch15"]["mse"] for r in per_seed]
            agg["step0_d1_batch15_mse_per_seed"] = m15
            agg["step0_d1_batch15_rmse_db_pooled"] = math.sqrt(float(np.mean(m15))) * DB_RANGE
            agg["step0_d1_batch15_grad_norm_per_seed"] = [r["step0_d1_batch15"]["total_grad_norm"] for r in per_seed]
        return agg

    hybrid_regimes = [
        ("byte_buggy", lambda s: P_EXP / f"factorial/byte_buggy/seed_{s}/best.pt"),
        ("byte_correct", lambda s: P_EXP / f"factorial/byte_correct/seed_{s}/best.pt"),
        ("byte_balanced_correct", lambda s: P5_ROOT / f"m4_scale_interv/hybrid__byte_balanced_correct/seed_{s}/best.pt"),
        ("unit_buggy", lambda s: P_EXP / f"factorial/unit_buggy/seed_{s}/best.pt"),
        ("unit_correct", lambda s: P_EXP / f"factorial/unit_correct/seed_{s}/best.pt"),
    ]
    cnn_regimes = [
        ("byte_buggy", lambda s: P_ACC / f"phase4_h100/m2_cnn_factorial/cnn_identity__byte_buggy__single/seed_{s}/best.pt"),
        ("byte_correct", lambda s: P_ACC / f"phase4_h100/m2_cnn_factorial/cnn_identity__byte_correct__single/seed_{s}/best.pt"),
        ("unit_buggy", lambda s: P_ACC / f"phase4_h100/m2_cnn_factorial/cnn_identity__unit_buggy__single/seed_{s}/best.pt"),
        ("unit_correct", lambda s: P_ACC / f"phase2_cnn/factorial/cnn_identity__unit_correct__single/seed_{s}/best.pt"),
    ]

    hybrid_res = {}
    for reg, ck_fn in hybrid_regimes:
        init_list, conv_list = [], []
        for s in SEEDS_3:
            set_reproducibility(s, allow_nondeterministic=False)
            m_init = HybridRadioUNet(inputs=3, output_sigmoid=False).to(device)
            r_init = _probe_model_state(
                m_init, X_val200[reg], Y_val200, True,
                compute_step0_grad=True, X_grad_batch=X_tr15[reg], Y_grad_batch=Y_tr15,
            )
            r_init["seed"] = s
            init_list.append(r_init)
            del m_init

            m_conv = _build_model_and_load("hybrid", ck_fn(s), device)
            r_conv = _probe_model_state(m_conv, X_val200[reg], Y_val200, True)
            r_conv["seed"] = s
            conv_list.append(r_conv)
            del m_conv
            torch.cuda.empty_cache()

        hybrid_res[reg] = {
            "init": {"per_seed": init_list, "summary": _agg_probe(init_list, True, True)},
            "converged": {"per_seed": conv_list, "summary": _agg_probe(conv_list, True, False)},
        }
        si = hybrid_res[reg]["init"]["summary"]
        sc = hybrid_res[reg]["converged"]["summary"]
        print(
            f"  [Hyb] {reg:22s} | Step0={si['rmse_db_val200_pooled']:.1f} dB (D1-b15={si['step0_d1_batch15_rmse_db_pooled']:.1f}) "
            f"| L0 b/d: {si['layer0_preact_ratio_b_over_d']['mean']:.2f}->{sc['layer0_preact_ratio_b_over_d']['mean']:.2f}x "
            f"| PreLN x3/att: {si['preln_ratio_x3_over_mhsa']['mean']:.2f}->{sc['preln_ratio_x3_over_mhsa']['mean']:.2f}x "
            f"| dec0 x/up0: {si['dec0_ratio_x_raw_over_up0']['mean']:.2f}->{sc['dec0_ratio_x_raw_over_up0']['mean']:.2f}x",
            flush=True,
        )

    cnn_res = {}
    for reg, ck_fn in cnn_regimes:
        init_list, conv_list = [], []
        for s in SEEDS_3:
            set_reproducibility(s, allow_nondeterministic=False)
            m_init = LocalCNNModel().to(device)
            r_init = _probe_model_state(
                m_init, X_val200[reg], Y_val200, False,
                compute_step0_grad=True, X_grad_batch=X_tr15[reg], Y_grad_batch=Y_tr15,
            )
            r_init["seed"] = s
            init_list.append(r_init)
            del m_init

            m_conv = _build_model_and_load("cnn", ck_fn(s), device)
            r_conv = _probe_model_state(m_conv, X_val200[reg], Y_val200, False)
            r_conv["seed"] = s
            conv_list.append(r_conv)
            del m_conv
            torch.cuda.empty_cache()

        cnn_res[reg] = {
            "init": {"per_seed": init_list, "summary": _agg_probe(init_list, False, True)},
            "converged": {"per_seed": conv_list, "summary": _agg_probe(conv_list, False, False)},
        }
        si = cnn_res[reg]["init"]["summary"]
        sc = cnn_res[reg]["converged"]["summary"]
        print(
            f"  [CNN] {reg:22s} | Step0={si['rmse_db_val200_pooled']:.1f} dB "
            f"| L0 b/d: {si['layer0_preact_ratio_b_over_d']['mean']:.2f}->{sc['layer0_preact_ratio_b_over_d']['mean']:.2f}x "
            f"| dec0 x/up0: {si['dec0_ratio_x_raw_over_up0']['mean']:.2f}->{sc['dec0_ratio_x_raw_over_up0']['mean']:.2f}x "
            f"(conv preact: {sc['dec0_conv_preact_ratio_raw_over_up0']['mean']:.2f}x)",
            flush=True,
        )

    print(f"  [Block 3 Done in {time.time()-t0:.1f}s]", flush=True)
    return {
        "probe_subset": "200 strided validation samples spanning all 100 val maps (np.linspace(0, 7999, 200))",
        "input_stats_200": input_stats_200,
        "hybrid": hybrid_res,
        "local_cnn": cnn_res,
    }


# ===========================================================================
# BLOCK 4: Unified Protocol-2 Evaluation (Strict-FP32 & AMP) + Unified Val Grad Probe
# ===========================================================================
@torch.inference_mode()
def _eval_p2_checkpoint_full(
    model: nn.Module,
    tcache: SharedTestCache,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, object]:
    ys_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 256)
    domains = ("dpm", "irt2", "carsDPM")
    strata_keys = ("all", "outdoor", "building", "los", "nlos", "edge_1_3px", "open_gt10px")
    acc_sq = torch.zeros((3, len(strata_keys)), device=device, dtype=torch.float64)
    acc_ab = torch.zeros((3, len(strata_keys)), device=device, dtype=torch.float64)
    acc_cnt = torch.zeros((3, len(strata_keys)), device=device, dtype=torch.float64)

    eval_bs = 20
    for mi in range(len(tcache.test_mids)):
        b_u8 = tcache.buildings[mi]
        b_out = torch.from_numpy(b_u8 <= 127).to(device)
        b_in_m = ~b_out
        ed = torch.from_numpy(tcache.bdist_px[mi]).to(device)
        m_edge = (b_out & (ed <= 3.5)).unsqueeze(0)
        m_open = (b_out & (ed > 10.5)).unsqueeze(0)
        b_base = torch.from_numpy(b_u8.astype(np.float32) / 255.0).to(device)

        for s0 in range(0, 80, eval_bs):
            s1 = min(s0 + eval_bs, 80)
            B = s1 - s0
            rc = torch.from_numpy(tcache.tx_coords[mi, s0:s1]).to(device).long()
            b_in = b_base.unsqueeze(0).expand(B, 256, 256)
            tx_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
            tx_in[torch.arange(B, device=device), rc[:, 0], rc[:, 1]] = 1.0
            r0 = rc[:, 0].float().view(B, 1, 1)
            c0 = rc[:, 1].float().view(B, 1, 1)
            d_in = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE
            x_in = torch.stack((b_in, tx_in, d_in), dim=1)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(x_in).squeeze(1)
            pred = pred.float()

            los_m = torch.from_numpy(tcache.los_masks[mi, s0:s1]).to(device)
            out_b = b_out.unsqueeze(0).expand(B, 256, 256)
            bld_b = b_in_m.unsqueeze(0).expand(B, 256, 256)
            nlos_m = out_b & (~los_m)
            M = torch.stack(
                [
                    torch.ones((B, 256, 256), device=device, dtype=torch.bool).reshape(-1),
                    out_b.reshape(-1),
                    bld_b.reshape(-1),
                    los_m.reshape(-1),
                    nlos_m.reshape(-1),
                    m_edge.expand(B, 256, 256).reshape(-1),
                    m_open.expand(B, 256, 256).reshape(-1),
                ],
                dim=0,
            ).float()
            cnt_vec = M.sum(dim=1, dtype=torch.float64)

            for di, dom in enumerate(domains):
                tgt = _target_from_u8_torch(torch.from_numpy(tcache.gains[dom][mi, s0:s1]).to(device))
                diff = pred - tgt
                acc_sq[di] += (M @ diff.square().reshape(-1)).double()
                acc_ab[di] += (M @ diff.abs().reshape(-1)).double()
                acc_cnt[di] += cnt_vec

    sq_np = acc_sq.cpu().numpy()
    ab_np = acc_ab.cpu().numpy()
    cnt_np = acc_cnt.cpu().numpy()
    out: Dict[str, object] = {}
    for di, dom in enumerate(domains):
        out[dom] = {}
        for si, sk in enumerate(strata_keys):
            c = max(float(cnt_np[di, si]), 1.0)
            out[dom][sk] = {
                "rmse_db": math.sqrt(float(sq_np[di, si]) / c) * DB_RANGE,
                "mae_db": (float(ab_np[di, si]) / c) * DB_RANGE,
            }
    return out


def run_block4_unified_table9(tcache: SharedTestCache, device: torch.device) -> Dict[str, object]:
    print("\n[Block 4] Unified Protocol-2 Table 9 evaluation (Strict-FP32 + AMP) & unified 100-map val gradient probe...", flush=True)
    t0 = time.time()

    p2_settings = [
        ("lam0", 0.0, "radial_unit_outdoor", False, lambda s: P_EXP / f"regularizer/radial_unit_outdoor_lambda_0/seed_{s}/best.pt"),
        ("lam0p003", 0.003, "radial_unit_outdoor", False, lambda s: P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p003/seed_{s}/best.pt"),
        ("lam0p03", 0.03, "radial_unit_outdoor", False, lambda s: P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p03/seed_{s}/best.pt"),
        ("lam0p3_uncond", 0.3, "radial_unit_outdoor", False, lambda s: P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p3/seed_{s}/best.pt"),
        ("lam0p3_los_gated", 0.3, "radial_los_gated", True, lambda s: P5_ROOT / f"m7_los_prior/hybrid__unit_correct__los_gated_lam0p3/seed_{s}/best.pt"),
    ]

    # Build unified 100-map strided validation set reusing cached _val_los_100_packed.npy (instant!)
    val_mids = split_map_ids("legacy", "val")
    mid_to_val_slot = {int(m): i for i, m in enumerate(val_mids)}
    val_los_cache = CACHE_DIR / "_val_los_100_packed.npy"
    val_los_all = (
        np.unpackbits(np.load(str(val_los_cache)), axis=-1, bitorder="big").astype(bool)
        if val_los_cache.is_file()
        else None
    )
    b_dir = DATA_ROOT / "png" / "buildings_complete"
    tx_dir = DATA_ROOT / "png" / "antennas"
    g_dir = DATA_ROOT / "gain" / "DPM"
    ys_np = np.arange(256, dtype=np.float64)[:, None]
    xs_np = np.arange(256, dtype=np.float64)[None, :]

    def _build_val_batches_with_los(n_samples: int, batch_size: int) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        idxs = np.linspace(0, len(val_mids) * 80 - 1, num=n_samples, dtype=int).tolist()
        b_cache: Dict[int, np.ndarray] = {}
        xs_list, ys_list, ls_list = [], [], []
        for ds_idx in idxs:
            slot = ds_idx // 80
            ti = ds_idx % 80
            mid = int(val_mids[slot])
            if mid not in b_cache:
                b_cache[mid] = _imread_u8(b_dir / f"{mid}.png")
            b_u8 = b_cache[mid]
            tx_u8 = _imread_u8(tx_dir / f"{mid}_{ti}.png")
            g_u8 = _imread_u8(g_dir / f"{mid}_{ti}.png")
            r0, c0 = extract_tx_coord(tx_u8)
            d_f = (np.sqrt((ys_np - r0) ** 2 + (xs_np - c0) ** 2) / DISTANCE_SCALE).astype(np.float32)
            x_np = np.stack((b_u8.astype(np.float32) / 255.0, tx_u8.astype(np.float32) / 255.0, d_f), axis=0)
            y_np = _target_from_u8_np(g_u8)[None, :, :]
            if val_los_all is not None:
                los_m = val_los_all[slot, ti]
            else:
                los_m = compute_los_masks_for_map(b_u8, np.array([[r0, c0]], dtype=np.int32), device=device)[0]
            xs_list.append(torch.from_numpy(x_np))
            ys_list.append(torch.from_numpy(y_np))
            ls_list.append(torch.from_numpy(los_m[None, :, :]))

        batches = []
        n_full = (len(idxs) // batch_size) * batch_size
        for b0 in range(0, n_full, batch_size):
            batches.append((
                torch.stack(xs_list[b0:b0 + batch_size], dim=0),
                torch.stack(ys_list[b0:b0 + batch_size], dim=0),
                torch.stack(ls_list[b0:b0 + batch_size], dim=0),
            ))
        return batches

    t_vb = time.time()
    val_batches_b15 = _build_val_batches_with_los(255, 15)  # 17 exact batches of 15 across all 100 val maps
    val_batches_b16 = _build_val_batches_with_los(256, 16)  # 16 exact batches of 16 across all 100 val maps
    print(f"  [Block 4] Built unified 100-map val batches (bs=15 & bs=16) in {time.time() - t_vb:.1f}s.", flush=True)

    def _run_grad_probe(model: nn.Module, lam_val: float, reg_mode: str, batches) -> Dict[str, object]:
        model.eval()
        params = [p for p in model.parameters() if p.requires_grad]
        mse_norms, raw_reg_norms, w_reg_norms, batch_ratios, cos_sims = [], [], [], [], []
        r_out_vals, r_los_vals = [], []
        for xb, yb, lb in batches:
            xb, yb, lb = xb.to(device), yb.to(device), lb.to(device)
            pred = model(xb)
            mse = F.mse_loss(pred, yb)
            reg_active = p5.compute_radial_regularizer(pred, xb, reg_mode, lb if reg_mode == "radial_los_gated" else None)
            with torch.no_grad():
                r_out = p5.compute_radial_regularizer(pred, xb, "radial_unit_outdoor", None)
                r_los = p5.compute_radial_regularizer(pred, xb, "radial_los_gated", lb)
            g_mse = torch.autograd.grad(mse, params, retain_graph=True)
            g_reg = torch.autograd.grad(reg_active, params, retain_graph=False)
            dot = sum(float((a * b).sum(dtype=torch.float64).item()) for a, b in zip(g_mse, g_reg))
            n_m = math.sqrt(sum(float(a.square().sum(dtype=torch.float64).item()) for a in g_mse))
            n_r = math.sqrt(sum(float(b.square().sum(dtype=torch.float64).item()) for b in g_reg))
            cos = dot / max(n_m * n_r, 1e-12)
            mse_norms.append(n_m)
            raw_reg_norms.append(n_r)
            w_reg_norms.append(lam_val * n_r)
            batch_ratios.append((lam_val * n_r) / max(n_m, 1e-12))
            cos_sims.append(cos)
            r_out_vals.append(float(r_out.item()))
            r_los_vals.append(float(r_los.item()))
        return {
            "val_r_rad_outdoor": float(np.mean(r_out_vals)),
            "val_r_rad_los": float(np.mean(r_los_vals)),
            "grad_norm_mse_mean": float(np.mean(mse_norms)),
            "grad_norm_reg_weighted_mean": float(np.mean(w_reg_norms)),
            "grad_ratio_of_means": float(np.mean(w_reg_norms) / max(np.mean(mse_norms), 1e-12)),
            "grad_mean_of_ratios": float(np.mean(batch_ratios)),
            "grad_cos_mean": float(np.mean(cos_sims)),
            "grad_cos_batch_sd": float(np.std(cos_sims, ddof=1)),
            "conflict_batch_frac": float(np.mean([c < 0.0 for c in cos_sims])),
        }

    eval_fp32: Dict[str, dict] = {}
    eval_amp: Dict[str, dict] = {}
    grad_b15: Dict[str, dict] = {}
    grad_b16: Dict[str, dict] = {}

    for tag, lam_val, reg_mode, is_los, ck_fn in p2_settings:
        fp32_seeds, amp_seeds, g15_seeds, g16_seeds = [], [], [], []
        for s in SEEDS_3:
            model = _build_model_and_load("hybrid", ck_fn(s), device)
            r_fp = _eval_p2_checkpoint_full(model, tcache, device, use_amp=False)
            r_fp["seed"] = s
            fp32_seeds.append(r_fp)

            r_am = _eval_p2_checkpoint_full(model, tcache, device, use_amp=True)
            r_am["seed"] = s
            amp_seeds.append(r_am)

            g15 = _run_grad_probe(model, lam_val, reg_mode, val_batches_b15)
            g15["seed"] = s
            g15_seeds.append(g15)

            g16 = _run_grad_probe(model, lam_val, reg_mode, val_batches_b16)
            g16["seed"] = s
            g16_seeds.append(g16)

            del model
            torch.cuda.empty_cache()

        def _agg_eval(seeds_list):
            summ = {}
            for dom in ("dpm", "irt2", "carsDPM"):
                summ[dom] = {}
                for sk in seeds_list[0][dom]:
                    rv = [x[dom][sk]["rmse_db"] for x in seeds_list]
                    mv = [x[dom][sk]["mae_db"] for x in seeds_list]
                    summ[dom][sk] = {
                        "rmse_mean": float(np.mean(rv)),
                        "rmse_sd": float(np.std(rv, ddof=1)),
                        "rmse_per_seed": rv,
                        "mae_mean": float(np.mean(mv)),
                        "mae_sd": float(np.std(mv, ddof=1)),
                        "mae_per_seed": mv,
                    }
            return {"per_seed": seeds_list, "summary": summ}

        def _agg_grad(g_list):
            cos_ps = [x["grad_cos_mean"] for x in g_list]
            t_vs0 = _paired_t_test(cos_ps)
            return {
                "per_seed": g_list,
                "val_r_rad_outdoor_mean": float(np.mean([x["val_r_rad_outdoor"] for x in g_list])),
                "val_r_rad_los_mean": float(np.mean([x["val_r_rad_los"] for x in g_list])),
                "grad_ratio_of_means_mean": float(np.mean([x["grad_ratio_of_means"] for x in g_list])),
                "grad_ratio_of_means_sd": float(np.std([x["grad_ratio_of_means"] for x in g_list], ddof=1)),
                "grad_mean_of_ratios_mean": float(np.mean([x["grad_mean_of_ratios"] for x in g_list])),
                "grad_cos_per_seed": cos_ps,
                "grad_cos_signs": [("+" if c > 0 else "-") for c in cos_ps],
                "grad_cos_mean": float(np.mean(cos_ps)),
                "grad_cos_sd": float(np.std(cos_ps, ddof=1)),
                "grad_cos_t_vs_0_p": t_vs0["p_value"],
                "conflict_batch_frac_mean": float(np.mean([x["conflict_batch_frac"] for x in g_list])),
                "conflict_batch_frac_sd": float(np.std([x["conflict_batch_frac"] for x in g_list], ddof=1)),
            }

        eval_fp32[tag] = _agg_eval(fp32_seeds)
        eval_amp[tag] = _agg_eval(amp_seeds)
        grad_b15[tag] = _agg_grad(g15_seeds)
        grad_b16[tag] = _agg_grad(g16_seeds)

        sf = eval_fp32[tag]["summary"]["dpm"]
        g15a = grad_b15[tag]
        print(
            f"  [P2 FP32] {tag:16s} | All={sf['all']['rmse_mean']:.4f} MAE={sf['all']['mae_mean']:.4f} "
            f"| LOS={sf['los']['rmse_mean']:.3f} NLOS={sf['nlos']['rmse_mean']:.3f} Edge={sf['edge_1_3px']['rmse_mean']:.3f} "
            f"| R_out={g15a['val_r_rad_outdoor_mean']:.5f} R_los={g15a['val_r_rad_los_mean']:.5f} "
            f"| gRatio={100*g15a['grad_ratio_of_means_mean']:.1f}% cos={g15a['grad_cos_mean']:+.3f}±{g15a['grad_cos_sd']:.3f} ({g15a['grad_cos_signs']}) conf={100*g15a['conflict_batch_frac_mean']:.1f}%",
            flush=True,
        )

    # Contrasts vs lam=0 under strict-FP32 AND AMP
    contrasts_vs_lam0 = {"strict_fp32": {}, "amp": {}}
    for prec_name, ev_dict in (("strict_fp32", eval_fp32), ("amp", eval_amp)):
        base_v = np.array(ev_dict["lam0"]["summary"]["dpm"]["all"]["rmse_per_seed"], dtype=np.float64)
        for tag in ("lam0p003", "lam0p03", "lam0p3_uncond", "lam0p3_los_gated"):
            v = np.array(ev_dict[tag]["summary"]["dpm"]["all"]["rmse_per_seed"], dtype=np.float64)
            is_cross_hw = (tag == "lam0p3_los_gated")
            contrasts_vs_lam0[prec_name][tag] = {
                "paired_t": _paired_t_test(v - base_v),
                "welch_t": _welch_two_sample(v, base_v),
                "primary_test": "welch_t" if is_cross_hw else "paired_t",
            }
        # Also LOS-gated vs uncond lam=0.3
        v_los = np.array(ev_dict["lam0p3_los_gated"]["summary"]["dpm"]["all"]["rmse_per_seed"], dtype=np.float64)
        v_unc = np.array(ev_dict["lam0p3_uncond"]["summary"]["dpm"]["all"]["rmse_per_seed"], dtype=np.float64)
        contrasts_vs_lam0[prec_name]["los_gated_minus_uncond_0p3"] = {
            "paired_t": _paired_t_test(v_los - v_unc),
            "welch_t": _welch_two_sample(v_los, v_unc),
            "primary_test": "welch_t",
        }

    # Also cross-check against saved training-time AMP metrics.json for lam=0.03
    saved_lam0 = np.array([json.loads((P_EXP / f"regularizer/radial_unit_outdoor_lambda_0/seed_{s}/metrics.json").read_text())["test"]["rmse_db"] for s in SEEDS_3])
    saved_lam003 = np.array([json.loads((P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p03/seed_{s}/metrics.json").read_text())["test"]["rmse_db"] for s in SEEDS_3])
    contrasts_vs_lam0["saved_training_amp_metrics_json_lam0p03"] = _paired_t_test(saved_lam003 - saved_lam0)

    print(
        f"  [Block 4 Done in {time.time()-t0:.1f}s] lam=0.03 vs lam=0: "
        f"FP32 t-CI={contrasts_vs_lam0['strict_fp32']['lam0p03']['paired_t']['ci95']}, "
        f"Saved-AMP t-CI={contrasts_vs_lam0['saved_training_amp_metrics_json_lam0p03']['ci95']}",
        flush=True,
    )
    return {
        "eval_strict_fp32": eval_fp32,
        "eval_amp_parity": eval_amp,
        "contrasts_vs_lam0": contrasts_vs_lam0,
        "unified_grad_probe_bs15_17batches_255samples": grad_b15,
        "unified_grad_probe_bs16_16batches_256samples": grad_b16,
    }


# ===========================================================================
# BLOCK 5: Zero-Retraining Deployment-Time Fault Tolerance & Coherent Tx Jitter
# ===========================================================================
def _precompute_coherent_tx_shifts(tcache: SharedTestCache, shifts_px: Sequence[int]) -> Tuple[Dict[int, np.ndarray], Dict[int, dict]]:
    """Deterministically shift every test Tx by R in {2, 5, 10} px onto a valid outdoor pixel."""
    n_maps = len(tcache.test_mids)
    shifted_coords: Dict[int, np.ndarray] = {}
    shift_stats: Dict[int, dict] = {}
    # Precompute angle offsets to search deterministically if first angle hits a building/border
    n_cand = 72
    cand_offsets = np.linspace(0.0, 2.0 * math.pi, n_cand, endpoint=False)

    for R in shifts_px:
        coords_out = np.zeros((n_maps, 80, 2), dtype=np.int16)
        realized_dists = []
        exact_ring_hits = 0
        for mi in range(n_maps):
            b_out = tcache.buildings[mi] <= 127
            mid = int(tcache.test_mids[mi])
            for ti in range(80):
                r0, c0 = int(tcache.tx_coords[mi, ti, 0]), int(tcache.tx_coords[mi, ti, 1])
                rng = np.random.RandomState((20261231 + mid * 1009 + ti * 37 + R * 7919) & 0x7FFFFFFF)
                theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
                found = False
                for dth in cand_offsets:
                    th = theta0 + dth
                    rr = int(round(r0 + R * math.sin(th)))
                    cc = int(round(c0 + R * math.cos(th)))
                    if 0 <= rr < 256 and 0 <= cc < 256 and b_out[rr, cc]:
                        d_real = math.hypot(rr - r0, cc - c0)
                        if abs(d_real - R) <= 0.65:
                            coords_out[mi, ti, 0] = rr
                            coords_out[mi, ti, 1] = cc
                            realized_dists.append(d_real)
                            exact_ring_hits += 1
                            found = True
                            break
                if not found:
                    # Fallback: search expanding radius window around R for closest valid outdoor pixel
                    best_rc = (r0, c0)
                    best_err = 1e9
                    r_lo, r_hi = max(0, r0 - R - 4), min(255, r0 + R + 4)
                    c_lo, c_hi = max(0, c0 - R - 4), min(255, c0 + R + 4)
                    for rr in range(r_lo, r_hi + 1):
                        for cc in range(c_lo, c_hi + 1):
                            if b_out[rr, cc]:
                                d_real = math.hypot(rr - r0, cc - c0)
                                err = abs(d_real - R)
                                if err < best_err:
                                    best_err = err
                                    best_rc = (rr, cc)
                    coords_out[mi, ti, 0] = best_rc[0]
                    coords_out[mi, ti, 1] = best_rc[1]
                    realized_dists.append(math.hypot(best_rc[0] - r0, best_rc[1] - c0))
        shifted_coords[R] = coords_out
        arr_d = np.array(realized_dists, dtype=np.float64)
        shift_stats[R] = {
            "target_shift_px": int(R),
            "exact_ring_hit_rate": exact_ring_hits / len(arr_d),
            "realized_mean_px": float(arr_d.mean()),
            "realized_std_px": float(arr_d.std(ddof=1)),
            "realized_min_px": float(arr_d.min()),
            "realized_max_px": float(arr_d.max()),
        }
    return shifted_coords, shift_stats


@torch.inference_mode()
def run_block5_zero_retrain_fault_and_jitter(tcache: SharedTestCache, device: torch.device) -> Dict[str, object]:
    print("\n[Block 5] Zero-retraining deployment fault tolerance & coherent Tx-localization jitter...", flush=True)
    t0 = time.time()

    models_spec = [
        ("hybrid_nope_unit_correct", "hybrid", 3, lambda s: P_EXP / f"factorial/unit_correct/seed_{s}/best.pt"),
        ("hybrid_2dpe_unit_correct", "hybrid_2dpe", 3, lambda s: P5_ROOT / f"m1_pe_grid/hybrid_2dpe__unit_correct/seed_{s}/best.pt"),
        ("radiownet_2ch_s2", "radiounet_2ch_secondU", 2, lambda s: P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{s}/best.pt"),
        ("radiownet_3ch_s1_correct", "radiounet_3ch_firstU", 3, lambda s: P5_ROOT / f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_correct__firstU/seed_{s}/best.pt"),
    ]

    shifts_px = (2, 5, 10)
    shifted_coords, shift_stats = _precompute_coherent_tx_shifts(tcache, shifts_px)
    aux_sigmas = (0.05, 0.15, 0.30, 0.50)

    ys_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 256)
    buggy_t = torch.from_numpy(tcache.buggy_dist).to(device)

    aux_conditions = [
        ("clean", "clean", None),
        ("zero", "aux_zero", None),
        ("buggy", "aux_buggy", None),
    ] + [(f"gauss_{sg:.2f}", "aux_gauss", sg) for sg in aux_sigmas]
    shift_conditions = [(f"shift_{R}px", "coherent_shift", float(R)) for R in shifts_px]

    def _eval_model_all_conditions(
        model: nn.Module,
        channels: int,
        use_fp16: bool = True,
        cond_subset: Optional[List[Tuple[str, str, Optional[float]]]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate all selected conditions in a single map-resident loop (transfers buildings & GT once per map)."""
        conds = cond_subset if cond_subset is not None else (
            (aux_conditions + shift_conditions) if channels == 3 else ([aux_conditions[0]] + shift_conditions)
        )
        n_c = len(conds)
        tot_sq = torch.zeros(n_c, device=device, dtype=torch.float64)
        tot_ab = torch.zeros(n_c, device=device, dtype=torch.float64)
        out_sq = torch.zeros(n_c, device=device, dtype=torch.float64)
        out_cnt = torch.zeros((), device=device, dtype=torch.float64)
        tot_cnt = 0

        eval_bs = 40
        ar_b = torch.arange(eval_bs, device=device)
        for mi in range(len(tcache.test_mids)):
            b_u8 = tcache.buildings[mi]
            b_out = torch.from_numpy(b_u8 <= 127).to(device)
            b_base = torch.from_numpy(b_u8.astype(np.float32) / 255.0).to(device)
            mid = int(tcache.test_mids[mi])

            for s0 in range(0, 80, eval_bs):
                s1 = min(s0 + eval_bs, 80)
                B = s1 - s0
                idx_b = ar_b[:B]
                tgt = _target_from_u8_torch(torch.from_numpy(tcache.gains["dpm"][mi, s0:s1]).to(device))
                out_b = b_out.unsqueeze(0).expand(B, 256, 256)
                out_cnt += out_b.sum(dtype=torch.float64)
                tot_cnt += int(tgt.numel())

                b_in = b_base.unsqueeze(0).expand(B, 256, 256)
                rc_clean = torch.from_numpy(tcache.tx_coords[mi, s0:s1]).to(device).long()
                tx_clean = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                tx_clean[idx_b, rc_clean[:, 0], rc_clean[:, 1]] = 1.0
                d_clean = None
                if channels == 3:
                    r0 = rc_clean[:, 0].float().view(B, 1, 1)
                    c0 = rc_clean[:, 1].float().view(B, 1, 1)
                    d_clean = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE

                for ci, (cname, cmode, cparam) in enumerate(conds):
                    if cmode == "coherent_shift":
                        R = int(cparam)
                        rc_sh = torch.from_numpy(shifted_coords[R][mi, s0:s1]).to(device).long()
                        tx_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                        tx_in[idx_b, rc_sh[:, 0], rc_sh[:, 1]] = 1.0
                        if channels == 2:
                            x_in = torch.stack((b_in, tx_in), dim=1)
                        else:
                            r0s = rc_sh[:, 0].float().view(B, 1, 1)
                            c0s = rc_sh[:, 1].float().view(B, 1, 1)
                            d_in = torch.sqrt((ys_t - r0s).square() + (xs_t - c0s).square()) / DISTANCE_SCALE
                            x_in = torch.stack((b_in, tx_in, d_in), dim=1)
                    else:
                        if channels == 2:
                            x_in = torch.stack((b_in, tx_clean), dim=1)
                        else:
                            if cmode == "clean":
                                d_in = d_clean
                            elif cmode == "aux_zero":
                                d_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                            elif cmode == "aux_buggy":
                                d_in = buggy_t.unsqueeze(0).expand(B, 256, 256)
                            elif cmode == "aux_gauss":
                                sg = float(cparam)
                                gen = torch.Generator(device=device)
                                gen.manual_seed((20261231 + mid * 10007 + s0 * 97 + int(round(sg * 1000)) * 7919) & 0x7FFFFFFF)
                                noise = torch.randn((B, 256, 256), generator=gen, device=device, dtype=torch.float32) * sg
                                d_in = torch.clamp(d_clean + noise, 0.0, 1.0)
                            else:
                                raise ValueError(cmode)
                            x_in = torch.stack((b_in, tx_clean, d_in), dim=1)

                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                        pred = model(x_in).squeeze(1)
                    pred = pred.float()
                    diff = pred - tgt
                    sq = diff.square()
                    tot_sq[ci] += sq.sum(dtype=torch.float64)
                    tot_ab[ci] += diff.abs().sum(dtype=torch.float64)
                    out_sq[ci] += sq[out_b].sum(dtype=torch.float64)

        sq_np = tot_sq.cpu().numpy()
        ab_np = tot_ab.cpu().numpy()
        osq_np = out_sq.cpu().numpy()
        ocnt = float(out_cnt.item())
        out_d = {}
        for ci, (cname, _, _) in enumerate(conds):
            out_d[cname] = {
                "all_rmse_db": math.sqrt(float(sq_np[ci]) / tot_cnt) * DB_RANGE,
                "all_mae_db": (float(ab_np[ci]) / tot_cnt) * DB_RANGE,
                "outdoor_rmse_db": math.sqrt(float(osq_np[ci]) / ocnt) * DB_RANGE,
            }
        return out_d

    # Explicit strict-FP32 vs FP16 parity verification on Hybrid Unit+Correct Seed 42
    parity_conds = [("clean", "clean", None), ("gauss_0.50", "aux_gauss", 0.50), ("shift_5px", "coherent_shift", 5.0)]
    m_par = _build_model_and_load("hybrid", P_EXP / "factorial/unit_correct/seed_42/best.pt", device)
    par_fp32 = _eval_model_all_conditions(m_par, 3, use_fp16=False, cond_subset=parity_conds)
    par_fp16 = _eval_model_all_conditions(m_par, 3, use_fp16=True, cond_subset=parity_conds)
    fp16_parity_check = {
        cname: {
            "fp32_rmse_db": par_fp32[cname]["all_rmse_db"],
            "fp16_rmse_db": par_fp16[cname]["all_rmse_db"],
            "abs_diff_db": abs(par_fp16[cname]["all_rmse_db"] - par_fp32[cname]["all_rmse_db"]),
        }
        for cname, _, _ in parity_conds
    }
    print(f"  [B5 FP16 parity check] max |FP16 - FP32| = {max(v['abs_diff_db'] for v in fp16_parity_check.values()):.6f} dB", flush=True)
    del m_par
    torch.cuda.empty_cache()

    results_aux: Dict[str, Dict[str, object]] = {}
    results_shift: Dict[str, Dict[str, object]] = {}

    for mname, arch, ch, ck_fn in models_spec:
        aux_per_cond: Dict[str, List[dict]] = {cname: [] for cname, _, _ in aux_conditions}
        shift_per_cond: Dict[str, List[dict]] = {cname: [] for cname, _, _ in shift_conditions}

        for s in SEEDS_3:
            ts = time.time()
            model = _build_model_and_load(arch, ck_fn(s), device)
            all_res = _eval_model_all_conditions(model, ch, use_fp16=True)
            for cname, _, _ in aux_conditions:
                r = dict(all_res[cname] if ch == 3 else all_res["clean"])
                r["seed"] = s
                aux_per_cond[cname].append(r)
            for cname, _, _ in shift_conditions:
                r = dict(all_res[cname])
                r["seed"] = s
                shift_per_cond[cname].append(r)
            print(f"    [B5] {mname} seed {s} done in {time.time() - ts:.1f}s", flush=True)
            del model
            torch.cuda.empty_cache()

        def _summarize_conds(per_cond: Dict[str, List[dict]], clean_list: List[dict]) -> Dict[str, object]:
            clean_v = np.array([x["all_rmse_db"] for x in clean_list], dtype=np.float64)
            out = {}
            for cname, lst in per_cond.items():
                rv = np.array([x["all_rmse_db"] for x in lst], dtype=np.float64)
                mv = np.array([x["all_mae_db"] for x in lst], dtype=np.float64)
                ov = np.array([x["outdoor_rmse_db"] for x in lst], dtype=np.float64)
                deg = rv - clean_v
                out[cname] = {
                    "per_seed": lst,
                    "all_rmse_mean": float(rv.mean()),
                    "all_rmse_sd": float(rv.std(ddof=1)),
                    "all_mae_mean": float(mv.mean()),
                    "outdoor_rmse_mean": float(ov.mean()),
                    "delta_vs_clean_mean": float(deg.mean()),
                    "delta_vs_clean_sd": float(deg.std(ddof=1)),
                }
            return out

        results_aux[mname] = _summarize_conds(aux_per_cond, aux_per_cond["clean"])
        results_shift[mname] = _summarize_conds(shift_per_cond, aux_per_cond["clean"])

        a = results_aux[mname]
        sh = results_shift[mname]
        print(
            f"  [B5] {mname:25s} | clean={a['clean']['all_rmse_mean']:.3f} zero={a['zero']['all_rmse_mean']:.3f} "
            f"bug={a['buggy']['all_rmse_mean']:.3f} s0.05={a['gauss_0.05']['all_rmse_mean']:.3f} s0.50={a['gauss_0.50']['all_rmse_mean']:.3f} "
            f"| shift 2/5/10px={sh['shift_2px']['all_rmse_mean']:.3f}/{sh['shift_5px']['all_rmse_mean']:.3f}/{sh['shift_10px']['all_rmse_mean']:.3f}",
            flush=True,
        )

    # Welch statistical contrasts: 2D-PE vs No-PE under zero-retrain faults & shifts
    welch_aux_pe_vs_nope = {}
    for cname, _, _ in aux_conditions:
        va = [x["all_rmse_db"] for x in results_aux["hybrid_2dpe_unit_correct"][cname]["per_seed"]]
        vb = [x["all_rmse_db"] for x in results_aux["hybrid_nope_unit_correct"][cname]["per_seed"]]
        welch_aux_pe_vs_nope[cname] = _welch_two_sample(va, vb)

    welch_shift_comparisons = {}
    for cname, _, _ in shift_conditions:
        v_pe = [x["all_rmse_db"] for x in results_shift["hybrid_2dpe_unit_correct"][cname]["per_seed"]]
        v_np = [x["all_rmse_db"] for x in results_shift["hybrid_nope_unit_correct"][cname]["per_seed"]]
        v_r2 = [x["all_rmse_db"] for x in results_shift["radiownet_2ch_s2"][cname]["per_seed"]]
        v_r3 = [x["all_rmse_db"] for x in results_shift["radiownet_3ch_s1_correct"][cname]["per_seed"]]
        welch_shift_comparisons[cname] = {
            "2dpe_minus_nope": _welch_two_sample(v_pe, v_np),
            "nope_minus_radiownet_s2": _welch_two_sample(v_np, v_r2),
            "2dpe_minus_radiownet_s2": _welch_two_sample(v_pe, v_r2),
            "radiownet_3ch_minus_2ch_s2": _welch_two_sample(v_r3, v_r2),
        }

    print(f"  [Block 5 Done in {time.time()-t0:.1f}s]", flush=True)
    return {
        "fp16_vs_strict_fp32_parity_check": fp16_parity_check,
        "coherent_shift_realized_geometry": shift_stats,
        "aux_channel_faults_zero_retrain": results_aux,
        "coherent_tx_jitter_zero_retrain": results_shift,
        "welch_aux_2dpe_minus_nope": welch_aux_pe_vs_nope,
        "welch_coherent_shift_comparisons": welch_shift_comparisons,
    }


# ===========================================================================
# BLOCK 6: Wireless Coverage / Outage-Zone Network KPIs (DPM, IRT2, carsDPM)
# ===========================================================================
@torch.inference_mode()
def run_block6_wireless_network_kpis(tcache: SharedTestCache, device: torch.device) -> Dict[str, object]:
    print("\n[Block 6] Wireless coverage / outage-zone network KPIs (F1, Acc, Missed-Outage, Outdoor P95)...", flush=True)
    t0 = time.time()

    # Exact thresholds: G_dB = -127 + 80*y  =>  -100 dB -> y=27/80=0.3375; -115 dB -> y=12/80=0.1500
    thresholds = [
        ("neg100dB", -100.0, 27.0 / 80.0),
        ("neg115dB", -115.0, 12.0 / 80.0),
    ]
    domains = ("dpm", "irt2", "carsDPM")

    kpi_models = [
        ("hybrid_byte_buggy", "hybrid", "byte_buggy", 3, lambda s: P_EXP / f"factorial/byte_buggy/seed_{s}/best.pt"),
        ("hybrid_unit_zero", "hybrid", "unit_zero", 3, lambda s: P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}/best.pt"),
        ("hybrid_unit_buggy", "hybrid", "unit_buggy", 3, lambda s: P_EXP / f"factorial/unit_buggy/seed_{s}/best.pt"),
        ("hybrid_2dpe_unit_zero", "hybrid_2dpe", "unit_zero", 3, lambda s: P_ACC / f"phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{s}/best.pt"),
        ("hybrid_byte_bal_correct", "hybrid", "byte_balanced_correct", 3, lambda s: P5_ROOT / f"m4_scale_interv/hybrid__byte_balanced_correct/seed_{s}/best.pt"),
        ("hybrid_unit_correct", "hybrid", "unit_correct", 3, lambda s: P_EXP / f"factorial/unit_correct/seed_{s}/best.pt"),
        ("hybrid_2dpe_unit_correct", "hybrid_2dpe", "unit_correct", 3, lambda s: P5_ROOT / f"m1_pe_grid/hybrid_2dpe__unit_correct/seed_{s}/best.pt"),
        ("radiownet_3ch_s1_correct", "radiounet_3ch_firstU", "unit_correct", 3, lambda s: P5_ROOT / f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_correct__firstU/seed_{s}/best.pt"),
        ("radiownet_2ch_s2", "radiounet_2ch_secondU", "unit_zero", 2, lambda s: P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{s}/best.pt"),
        ("p2_lam0", "hybrid", "unit_correct", 3, lambda s: P_EXP / f"regularizer/radial_unit_outdoor_lambda_0/seed_{s}/best.pt"),
        ("p2_lam0p3_uncond", "hybrid", "unit_correct", 3, lambda s: P_EXP / f"regularizer/radial_unit_outdoor_lambda_0p3/seed_{s}/best.pt"),
        ("p2_lam0p3_los_gated", "hybrid", "unit_correct", 3, lambda s: P5_ROOT / f"m7_los_prior/hybrid__unit_correct__los_gated_lam0p3/seed_{s}/best.pt"),
    ]

    ys_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 256)
    buggy_t = torch.from_numpy(tcache.buggy_dist).to(device)
    n_bins = 80001  # 0.000 .. 80.000 dB at 0.001 dB resolution!

    def _quantiles_from_hist(hist_np: np.ndarray) -> Dict[str, float]:
        csum = np.cumsum(hist_np)
        tot = float(csum[-1])
        out = {}
        for qname, q in (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99)):
            idx = int(np.searchsorted(csum, q * tot))
            out[f"{qname}_abs_err_db"] = min(idx, n_bins - 1) / 1000.0
        return out

    # Precompute exact GT outdoor coverage fractions on DPM, IRT2, carsDPM
    gt_cov_fracs: Dict[str, Dict[str, float]] = {dom: {} for dom in domains}
    for dom in domains:
        tot_out = 0
        cov_cnt = {tname: 0 for tname, _, _ in thresholds}
        for mi in range(len(tcache.test_mids)):
            out_m = tcache.buildings[mi] <= 127
            g_u8 = tcache.gains[dom][mi]
            g_out = g_u8[:, out_m]
            tot_out += int(g_out.size)
            for tname, _, y_th in thresholds:
                g_th_f = TARGET_THRESHOLD + (1.0 - TARGET_THRESHOLD) * y_th
                cov_cnt[tname] += int((g_out.astype(np.float32) / 255.0 >= g_th_f - 1e-7).sum())
        for tname, _, _ in thresholds:
            gt_cov_fracs[dom][tname] = cov_cnt[tname] / max(tot_out, 1)

    kpi_results = {}
    eval_bs = 40

    for mname, arch, prep, ch, ck_fn in kpi_models:
        is_byte = prep.startswith("byte_")
        use_fp16 = not is_byte  # FP16 Tensor Cores on unit-scaled models (<0.0005 dB diff); strict FP32 on [0,255] byte models
        per_seed_list = []

        for s in SEEDS_3:
            model = _build_model_and_load(arch, ck_fn(s), device)
            conf = torch.zeros((3, 2, 4), device=device, dtype=torch.int64)
            hists = torch.zeros((3, n_bins), device=device, dtype=torch.int64)
            out_sq = torch.zeros(3, device=device, dtype=torch.float64)
            out_ab = torch.zeros(3, device=device, dtype=torch.float64)
            out_n = torch.zeros(3, device=device, dtype=torch.float64)

            for mi in range(len(tcache.test_mids)):
                b_u8 = tcache.buildings[mi]
                b_out = torch.from_numpy(b_u8 <= 127).to(device)
                b_base = torch.from_numpy(b_u8.astype(np.float32)).to(device)
                if not is_byte:
                    b_base = b_base / 255.0

                for s0 in range(0, 80, eval_bs):
                    s1 = min(s0 + eval_bs, 80)
                    B = s1 - s0
                    rc = torch.from_numpy(tcache.tx_coords[mi, s0:s1]).to(device).long()
                    b_in = b_base.unsqueeze(0).expand(B, 256, 256)
                    tx_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                    tx_in[torch.arange(B, device=device), rc[:, 0], rc[:, 1]] = 255.0 if is_byte else 1.0

                    if ch == 2:
                        x_in = torch.stack((b_in, tx_in), dim=1)
                    else:
                        if prep in ("unit_correct", "byte_correct", "byte_balanced_correct"):
                            r0 = rc[:, 0].float().view(B, 1, 1)
                            c0 = rc[:, 1].float().view(B, 1, 1)
                            d_in = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE
                            if prep == "byte_balanced_correct":
                                d_in = d_in * 255.0
                        elif prep in ("unit_buggy", "byte_buggy"):
                            d_in = buggy_t.unsqueeze(0).expand(B, 256, 256)
                        else:
                            d_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                        x_in = torch.stack((b_in, tx_in, d_in), dim=1)

                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                        pred = model(x_in).squeeze(1)
                    pred = pred.float()
                    out_b = b_out.unsqueeze(0).expand(B, 256, 256)
                    pred_out = pred[out_b]

                    for di, dom in enumerate(domains):
                        tgt = _target_from_u8_torch(torch.from_numpy(tcache.gains[dom][mi, s0:s1]).to(device))
                        tgt_out = tgt[out_b]
                        diff = pred_out - tgt_out
                        ab_db = diff.abs() * DB_RANGE
                        out_sq[di] += diff.square().sum(dtype=torch.float64)
                        out_ab[di] += diff.abs().sum(dtype=torch.float64)
                        out_n[di] += float(pred_out.numel())
                        bins = torch.clamp((ab_db * 1000.0).long(), 0, n_bins - 1)
                        hists[di] += torch.bincount(bins, minlength=n_bins)

                        for ti_th, (_, _, y_th) in enumerate(thresholds):
                            p_cov = pred_out >= y_th
                            t_cov = tgt_out >= y_th
                            tp = (p_cov & t_cov).sum(dtype=torch.int64)
                            fp = (p_cov & (~t_cov)).sum(dtype=torch.int64)
                            fn = ((~p_cov) & t_cov).sum(dtype=torch.int64)
                            tn = ((~p_cov) & (~t_cov)).sum(dtype=torch.int64)
                            conf[di, ti_th, 0] += tp
                            conf[di, ti_th, 1] += fp
                            conf[di, ti_th, 2] += fn
                            conf[di, ti_th, 3] += tn

            conf_np = conf.cpu().numpy()
            hists_np = hists.cpu().numpy()
            sq_np = out_sq.cpu().numpy()
            ab_np = out_ab.cpu().numpy()
            n_np = out_n.cpu().numpy()

            seed_rec: Dict[str, object] = {"seed": s}
            for di, dom in enumerate(domains):
                dom_rec: Dict[str, object] = {
                    "outdoor_rmse_db": math.sqrt(float(sq_np[di]) / float(n_np[di])) * DB_RANGE,
                    "outdoor_mae_db": (float(ab_np[di]) / float(n_np[di])) * DB_RANGE,
                }
                dom_rec.update(_quantiles_from_hist(hists_np[di]))
                for ti_th, (tname, _, _) in enumerate(thresholds):
                    tp, fp, fn, tn = [float(x) for x in conf_np[di, ti_th]]
                    tot = max(tp + fp + fn + tn, 1.0)
                    cov_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                    out_f1 = (2.0 * tn) / max(2.0 * tn + fp + fn, 1.0)
                    acc = (tp + tn) / tot
                    false_cov = fp / max(fp + tn, 1.0)
                    dom_rec[tname] = {
                        "coverage_f1": cov_f1,
                        "outage_f1": out_f1,
                        "accuracy": acc,
                        "false_coverage_rate": false_cov,
                    }
                seed_rec[dom] = dom_rec
            per_seed_list.append(seed_rec)
            del model
            torch.cuda.empty_cache()

        summary: Dict[str, object] = {}
        for dom in domains:
            ds = {}
            for k in ("outdoor_rmse_db", "outdoor_mae_db", "p50_abs_err_db", "p90_abs_err_db", "p95_abs_err_db", "p99_abs_err_db"):
                vals = [x[dom][k] for x in per_seed_list]
                ds[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
            for tname, _, _ in thresholds:
                ds[tname] = {}
                for mk in ("coverage_f1", "outage_f1", "accuracy", "false_coverage_rate"):
                    vals = [x[dom][tname][mk] for x in per_seed_list]
                    ds[tname][mk] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
            summary[dom] = ds
        kpi_results[mname] = {"per_seed": per_seed_list, "summary": summary}

        sd = summary["dpm"]
        si = summary["irt2"]
        sc = summary["carsDPM"]
        print(
            f"  [KPI] {mname:25s} | DPM: F1(-100)={100*sd['neg100dB']['coverage_f1']['mean']:.2f}% F1(-115)={100*sd['neg115dB']['coverage_f1']['mean']:.2f}% "
            f"OutF1(-115)={100*sd['neg115dB']['outage_f1']['mean']:.2f}% P95={sd['p95_abs_err_db']['mean']:.2f} dB "
            f"| IRT2 P95={si['p95_abs_err_db']['mean']:.2f} | carsDPM P95={sc['p95_abs_err_db']['mean']:.2f}",
            flush=True,
        )

    print(f"  [Block 6 Done in {time.time()-t0:.1f}s]", flush=True)
    return {
        "thresholds": {
            "neg100dB": {"gain_db": -100.0, "y_threshold": 27.0 / 80.0},
            "neg115dB": {"gain_db": -115.0, "y_threshold": 12.0 / 80.0},
        },
        "gt_outdoor_coverage_fractions": gt_cov_fracs,
        "models": kpi_results,
    }


# ===========================================================================
# Markdown Summary Writer
# ===========================================================================
def write_markdown_report(payload: Dict[str, object], md_path: Path) -> None:
    md: List[str] = [
        "# D12: Comprehensive Peer-Review Statistical, Physical, Mechanistic & Network-KPI Remediation",
        "",
        f"Runtime contract: strict 23-bit IEEE FP32 (`matmul_tf32=False`, `cudnn_tf32=False`, `deterministic=True`), PyTorch `{payload['runtime']['torch_version']}`.",
        "",
    ]

    if "block1_gt_monotonicity_and_raycast" in payload:
        b1 = payload["block1_gt_monotonicity_and_raycast"]
        md += [
            "## Block 1: Strict 3-Pixel Wall-Free GT Monotonicity & Full-Test Ray-Cast Audit",
            "",
            "### 1A. Pure 3-Pixel Wall-Free Same-Stratum GT Monotonicity (Matching `train_phase5_planC.py` L519–520)",
            "| Dataset (Samples) | Out. Flat-0 | Out. Any | Out. NF >1q | NLOS NF >1q | LOS Open (Raw) | LOS Edge (Raw / NF >1q) | NLOS Open (Raw / NF >1q) | NLOS Edge (Raw / >0.4 dB / NF >1q) | GT `R_rad` (Legacy / Pure3-Out / LOS3) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ds in ("val_DPM", "test_DPM", "test_IRT2", "test_carsDPM"):
            d = b1["gt_monotonicity"][ds]
            m = d["modes"]["pure3_same_stratum"]
            r = d["gt_r_rad"]
            md.append(
                f"| `{ds}` ({d['samples']:,}) | {100*m['outdoor_all']['flat_zero_frac']:.1f}% | "
                f"{100*m['outdoor_all']['viol_any_raw']:.2f}% | {100*m['outdoor_all']['viol_gt1q_nonflat']:.2f}% | "
                f"{100*m['nlos']['viol_gt1q_nonflat']:.2f}% | {100*m['los_open']['viol_any_raw']:.2f}% | "
                f"{100*m['los_near_edge']['viol_any_raw']:.2f}% / {100*m['los_near_edge']['viol_gt1q_nonflat']:.2f}% | "
                f"{100*m['nlos_open']['viol_any_raw']:.2f}% / {100*m['nlos_open']['viol_gt1q_nonflat']:.2f}% | "
                f"{100*m['nlos_near_edge']['viol_any_raw']:.2f}% / {100*m['nlos_near_edge']['viol_gt_0p4db_raw']:.2f}% / {100*m['nlos_near_edge']['viol_gt1q_nonflat']:.2f}% | "
                f"{r['legacy_per_sample_mean']:.5f} / {r['pure3_out_per_sample_mean']:.5f} / {r['los3_gated_per_sample_mean']:.5f} |"
            )
        md += [
            "",
            "### 1B. Wall-Crossing Artifact Fraction (Anchor-Only vs Pure-3px Outdoor / Same-Stratum, >1q Violations)",
            "| Dataset | Out. Wall-Cross % | LOS-Edge Wall-Cross % (Wall+LOS-Bdry %) | NLOS-Edge Wall-Cross % (Wall+LOS-Bdry %) | LOS-Edge Cond. Mean Viol (Anc -> Pure3 dB/px) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for ds in ("val_DPM", "test_DPM", "test_IRT2", "test_carsDPM"):
            d = b1["gt_monotonicity"][ds]
            w = d["wall_crossing_artifact_share"]
            anc_le = d["modes"]["anchor_only"]["los_near_edge"]["mean_pos_db_given_viol"]
            p3_le = d["modes"]["pure3_same_stratum"]["los_near_edge"]["mean_pos_db_given_viol"]
            md.append(
                f"| `{ds}` | {100*w['outdoor_all']['gt1q_wall_crossing_frac']:.1f}% | "
                f"{100*w['los_near_edge']['gt1q_wall_crossing_frac']:.1f}% ({100*w['los_near_edge']['gt1q_wall_plus_los_boundary_frac']:.1f}%) | "
                f"{100*w['nlos_near_edge']['gt1q_wall_crossing_frac']:.1f}% ({100*w['nlos_near_edge']['gt1q_wall_plus_los_boundary_frac']:.1f}%) | "
                f"{anc_le:.2f} -> {p3_le:.2f} |"
            )
        rc = b1["raycast_full_test_audit"]
        bt = b1["building_interior_tx"]["test"]
        bg = b1["building_interior_nonzero_gain"]
        eq = b1["eq11_asymmetry_diagnostic"]
        md += [
            "",
            "### 1C. Full 99-Test-Map Ray-Caster & Dataset Edge-Case Audit",
            f"- 512-step vs integer Bresenham across all 99 test maps ({rc['bresenham_total_rays']:,} rays): **{100*rc['bresenham_agreement']:.3f}%** (95% Clopper–Pearson CI `[{100*rc['bresenham_ci95'][0]:.3f}%, {100*rc['bresenham_ci95'][1]:.3f}%]`, map range `{100*rc['bresenham_per_map_min']:.2f}%–{100*rc['bresenham_per_map_max']:.2f}%`).",
            f"- 512-step vs exact continuous DDA ({rc['dda_total_rays']:,} rays): **{100*rc['dda_agreement']:.3f}%** (95% CI `[{100*rc['dda_ci95'][0]:.3f}%, {100*rc['dda_ci95'][1]:.3f}%]`).",
            f"- Building-interior transmitters (`B(p_tx)=1`): Test = **{bt['count']} / {bt['total']} ({100*bt['frac']:.3f}%)**; Val = **{b1['building_interior_tx']['val']['count']} / {b1['building_interior_tx']['val']['total']} ({100*b1['building_interior_tx']['val']['frac']:.3f}%)**.",
            f"- Building-interior pixels with `y_GT > 0`: DPM Test = **{100*bg['test_DPM']['building_pixels_gt0_y_frac']:.3f}%** (max u8 `{bg['test_DPM']['building_max_u8']}`), IRT2 Test = **{100*bg['test_IRT2']['building_pixels_gt0_y_frac']:.3f}%**, carsDPM Test = **{100*bg['test_carsDPM']['building_pixels_gt0_y_frac']:.3f}%**.",
            f"- Eq. (11) forward-diff wall-damping asymmetry (1-px wall-adjacent outdoor pixels across 99 test maps): **{100*eq['undamped_left_or_up_only_frac']:.1f}%** touch walls strictly on the left/top (`w=0.999`, undamped).",
            "",
        ]

    if "block2_gold_standard_stats" in payload:
        b2 = payload["block2_gold_standard_stats"]
        md += [
            "## Block 2: Gold-Standard Statistical Re-Analysis",
            "",
            "### 2A. Table 4 Part A (n=5 Core Hybrid): Seed t-CI vs Crossed (Seed+Map) 95% CIs",
            "| Contrast | Test | Mean ± SD | Seed t 95% CI | Graybill–Wang Crossed 95% CI (Ratio vs Seed) | Welch–Satterthwaite 95% CI (Ratio) | p (Holm) | Map Win % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        ph_a = b2["multiplicity_holm_bonferroni"]["primary_part_a_n5"]
        for k, v in b2["part_a_n5"].items():
            cs = v["crossed_seed_map"]
            c_t = v["primary_ci95"]
            gw = cs["gw_crossed_ci95"]
            ws = cs["ws_crossed_ci95"]
            mw = f"{v['win_rates']['map_win_aggregate_99maps_pct']:.1f}%" if "win_rates" in v else "—"
            p_raw = v["primary_p"]
            p_h = ph_a[f"PartA_{k}"]["p_holm"]
            md.append(
                f"| `{k}` | {v['primary_test']} | {v['mean']:+.4f} ± {v['sd_paired']:.4f} | "
                f"[{c_t[0]:+.4f}, {c_t[1]:+.4f}] | [{gw[0]:+.4f}, {gw[1]:+.4f}] ({cs['gw_width_ratio_vs_seed_t']:.2f}×) | "
                f"[{ws[0]:+.4f}, {ws[1]:+.4f}] ({cs['ws_width_ratio_vs_seed_t']:.2f}×) | "
                f"{p_raw:.2e} ({p_h:.2e}) | {mw} |"
            )

        md += [
            "",
            "### 2B. Table 4 Parts B & C Contrasts: Paired (Same-Arch/HW) vs Unpaired Welch + Holm–Bonferroni",
            "| Contrast | Primary Test | Mean Diff | Primary 95% CI | p_raw | p_Holm (19) | Legacy Paired p | Agg. Map Win % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        sh = b2["multiplicity_holm_bonferroni"]["secondary_part_bc_19_gold"]
        for k, v in b2["part_bc_contrasts"].items():
            ci = v["primary_ci95"]
            p_h_str = f"{sh[k]['p_holm']:.4f}{'*' if sh[k]['sig_holm_0p05'] else ''}" if k in sh else "—"
            p_leg = f"{v['paired_ref']['p_value']:.4f}" if v.get("paired_ref") else "—"
            mw = f"{v['win_rates']['map_win_aggregate_99maps_pct']:.1f}%" if "win_rates" in v else "—"
            md.append(
                f"| `{k}` | {v['primary_test']} | {v['mean_diff']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                f"{v['primary_p']:.4f} | {p_h_str} | {p_leg} | {mw} |"
            )

        tost = b2["tost_hybrid_vs_radiownet_s2"]
        md += [
            "",
            "### 2C. Welch TOST Equivalence (`Hybrid Unit+Correct` vs `RadioWNet S2`, bound ±0.05 dB)",
            f"- Cross-seed Pearson correlation (3v3): `r = {tost['cross_seed_pearson_r_3v3']:+.4f}`",
            f"- **Welch TOST (3v3)**: diff = `{tost['welch_tost_3v3']['mean_diff_dB']:+.4f} dB`, df = `{tost['welch_tost_3v3']['df']:.2f}`, 90% CI = `[{tost['welch_tost_3v3']['ci90_dB'][0]:+.4f}, {tost['welch_tost_3v3']['ci90_dB'][1]:+.4f}]`, `p_TOST = {tost['welch_tost_3v3']['p_tost']:.4f}`",
            f"- **Welch TOST (5v3, all Hybrid seeds)**: diff = `{tost['welch_tost_5v3']['mean_diff_dB']:+.4f} dB`, df = `{tost['welch_tost_5v3']['df']:.2f}`, 90% CI = `[{tost['welch_tost_5v3']['ci90_dB'][0]:+.4f}, {tost['welch_tost_5v3']['ci90_dB'][1]:+.4f}]`, `p_TOST = {tost['welch_tost_5v3']['p_tost']:.4f}`",
            f"- Legacy paired TOST (3v3, ref): 90% CI = `[{tost['legacy_paired_tost_3v3_ref']['ci90_dB'][0]:+.4f}, {tost['legacy_paired_tost_3v3_ref']['ci90_dB'][1]:+.4f}]`, `p_TOST = {tost['legacy_paired_tost_3v3_ref']['p_tost']:.4f}`",
            "",
            "### 2D. Table 5 (Phase 6 Noise Sweep): Welch at σ=0.00, Paired at σ>0 + Holm–Bonferroni",
            "| Sigma | Primary Test | Matched Diff | Matched 95% CI | p_raw (p_Holm) | Clean Eval Diff | Clean 95% CI | Clean p (p_Holm) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        p6m_h = b2["multiplicity_holm_bonferroni"]["phase6_matched_4levels"]
        p6c_h = b2["multiplicity_holm_bonferroni"]["phase6_clean_4levels"]
        for sg in ("0.00", "0.05", "0.15", "0.30", "0.50"):
            cm = b2["table5_phase6_noise"]["matched_sigma"][sg]
            cc = b2["table5_phase6_noise"]["clean_eval"][sg]
            phm = f"{p6m_h[sg]['p_holm']:.4f}" if sg in p6m_h else "—"
            phc = f"{p6c_h[sg]['p_holm']:.4f}" if sg in p6c_h else "—"
            md.append(
                f"| `{sg}` | {cm['primary_test']} | {cm['mean_diff']:+.4f} | [{cm['primary_ci95'][0]:+.4f}, {cm['primary_ci95'][1]:+.4f}] | "
                f"{cm['primary_p']:.4f} ({phm}) | {cc['mean_diff']:+.4f} | [{cc['primary_ci95'][0]:+.4f}, {cc['primary_ci95'][1]:+.4f}] | {cc['primary_p']:.4f} ({phc}) |"
            )

        uv = b2["unrounded_verification"]
        md += [
            "",
            "### 2E. Unrounded Verification of MAJ-05, MAJ-06 & Byte FP32 Drift",
            f"- `Byte+Buggy` n=5 IRT2 = `{uv['maj05_n5_xsim']['byte_buggy_irt2']['rounded_3dec']}`, carsDPM = `{uv['maj05_n5_xsim']['byte_buggy_carsDPM']['rounded_3dec']}`",
            f"- `Byte+Correct` n=5 IRT2 = `{uv['maj05_n5_xsim']['byte_correct_irt2']['rounded_3dec']}`, carsDPM = `{uv['maj05_n5_xsim']['byte_correct_carsDPM']['rounded_3dec']}`",
            f"- `Unit+Cor. - Byte-Bal.+Cor.` mean = `{uv['maj06_rounding_fixes']['unit_cor_minus_byte_bal_mean']:+.6f}` (`-0.175`), paired t-CI = `[{uv['maj06_rounding_fixes']['unit_cor_minus_byte_bal_paired_ci95'][0]:+.6f}, {uv['maj06_rounding_fixes']['unit_cor_minus_byte_bal_paired_ci95'][1]:+.6f}]` (`[-0.297, -0.052]`), Welch t-CI = `[{uv['maj06_rounding_fixes']['unit_cor_minus_byte_bal_welch_ci95'][0]:+.4f}, {uv['maj06_rounding_fixes']['unit_cor_minus_byte_bal_welch_ci95'][1]:+.4f}]`",
            f"- `Byte+Correct (n=5)` DPM RMSE = `{uv['maj06_rounding_fixes']['byte_correct_n5_dpm_rmse']:.6f}` (`2.133`), `Main effect: Scaling` = `{uv['maj06_rounding_fixes']['main_effect_scaling_n5']:+.6f}` (`-0.998`), `Full 2D-PE Zero - No-PE Buggy` SD = `{uv['maj06_rounding_fixes']['pe2d_zero_minus_nope_buggy_n5_sd']:.6f}` (`0.027`), `RadioWNet 3ch S1 B=15` (refreshed D11) = `{uv['maj06_rounding_fixes']['radiownet_3ch_s1_b15_ms_per_map']:.4f}` (`{uv['maj06_rounding_fixes']['radiownet_3ch_s1_b15_ms_per_map']:.2f}`)",
            f"- Byte-model FP32 drift: `Byte-Bal.+Cor.` RMSE `{uv['maj04_byte_fp32_drift']['byte_balanced_correct_rmse_shift_db']:+.4f} dB`, MAE `{uv['maj04_byte_fp32_drift']['byte_balanced_correct_mae_shift_db']:+.4f} dB`; `CNN Byte+Cor.` MAE `{uv['maj04_byte_fp32_drift']['cnn_byte_correct_mae_shift_db']:+.4f} dB`; `CNN Byte+Buggy` MAE `{uv['maj04_byte_fp32_drift']['cnn_byte_buggy_mae_shift_db']:+.4f} dB`.",
            "",
        ]

    if "block3_mechanistic_scaling" in payload:
        b3 = payload["block3_mechanistic_scaling"]
        md += [
            "## Block 3: Full Mechanistic Scaling Probe (Unified 200-Sample Validation Subset, n=3 Seeds)",
            "",
            "| Backbone / Regime | Step-0 MSE (Val200 Pooled dB / D1-b15 dB) | L0 Pre-Act `b/d` (Init -> Conv) | L0 `W_d/W_b` | L0 Energy 3ch (`b`/`d`) | L0 Zero-Act % (Dead/64) | Pre-LN `x3/MHSA` (Init -> Conv) | `dec0` `x_raw/up0` (Init -> Conv; Conv Pre-Act) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for reg, d in b3["hybrid"].items():
            si, sc = d["init"]["summary"], d["converged"]["summary"]
            md.append(
                f"| Hybrid `{reg}` | {si['mse_val200_mean']:.3f} ({si['rmse_db_val200_pooled']:.1f} / {si['step0_d1_batch15_rmse_db_pooled']:.1f}) | "
                f"{si['layer0_preact_ratio_b_over_d']['mean']:.2f}× -> {sc['layer0_preact_ratio_b_over_d']['mean']:.2f}× | "
                f"{sc['layer0_weight_ratio_d_over_b']['mean']:.2f}× | "
                f"{100*sc['layer0_energy_share_3ch_b']['mean']:.1f}% / {100*sc['layer0_energy_share_3ch_d']['mean']:.1f}% | "
                f"{100*sc['layer0_zero_act_sparsity']['mean']:.1f}% ({sc['layer0_dead_filters_per_seed']}) | "
                f"{si['preln_ratio_x3_over_mhsa']['mean']:.2f}× -> {sc['preln_ratio_x3_over_mhsa']['mean']:.2f}× | "
                f"{si['dec0_ratio_x_raw_over_up0']['mean']:.2f}× -> {sc['dec0_ratio_x_raw_over_up0']['mean']:.2f}× ({sc['dec0_conv_preact_ratio_raw_over_up0']['mean']:.2f}×) |"
            )
        for reg, d in b3["local_cnn"].items():
            si, sc = d["init"]["summary"], d["converged"]["summary"]
            md.append(
                f"| Local CNN `{reg}` | {si['mse_val200_mean']:.3f} ({si['rmse_db_val200_pooled']:.1f} / {si['step0_d1_batch15_rmse_db_pooled']:.1f}) | "
                f"{si['layer0_preact_ratio_b_over_d']['mean']:.2f}× -> {sc['layer0_preact_ratio_b_over_d']['mean']:.2f}× | "
                f"{sc['layer0_weight_ratio_d_over_b']['mean']:.2f}× | "
                f"{100*sc['layer0_energy_share_3ch_b']['mean']:.1f}% / {100*sc['layer0_energy_share_3ch_d']['mean']:.1f}% | "
                f"{100*sc['layer0_zero_act_sparsity']['mean']:.1f}% ({sc['layer0_dead_filters_per_seed']}) | "
                f"— (No LN) | "
                f"{si['dec0_ratio_x_raw_over_up0']['mean']:.2f}× -> {sc['dec0_ratio_x_raw_over_up0']['mean']:.2f}× ({sc['dec0_conv_preact_ratio_raw_over_up0']['mean']:.2f}×) |"
            )
        md.append("")

    if "block4_unified_table9" in payload:
        b4 = payload["block4_unified_table9"]
        md += [
            "## Block 4: Unified Table 9 (Strict-FP32 Evaluation + Unified 100-Map Val Gradient Probe, bs=15)",
            "",
            "| Setting | FP32 All RMSE (AMP) | FP32 MAE | Open | LOS | NLOS | Edge | IRT2 | carsDPM | Val `R_out` / `R_los` | `||g_reg||/||g_mse||` | `cos` (Per-Seed Signs) | Conf. % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for tag in ("lam0", "lam0p003", "lam0p03", "lam0p3_uncond", "lam0p3_los_gated"):
            sf = b4["eval_strict_fp32"][tag]["summary"]
            sa = b4["eval_amp_parity"][tag]["summary"]
            g = b4["unified_grad_probe_bs15_17batches_255samples"][tag]
            md.append(
                f"| `{tag}` | {sf['dpm']['all']['rmse_mean']:.4f} ({sa['dpm']['all']['rmse_mean']:.4f}) | "
                f"{sf['dpm']['all']['mae_mean']:.4f} | {sf['dpm']['open_gt10px']['rmse_mean']:.3f} | "
                f"{sf['dpm']['los']['rmse_mean']:.3f} | {sf['dpm']['nlos']['rmse_mean']:.3f} | "
                f"{sf['dpm']['edge_1_3px']['rmse_mean']:.3f} | {sf['irt2']['all']['rmse_mean']:.3f} | "
                f"{sf['carsDPM']['all']['rmse_mean']:.3f} | {g['val_r_rad_outdoor_mean']:.5f} / {g['val_r_rad_los_mean']:.5f} | "
                f"{100*g['grad_ratio_of_means_mean']:.1f}% | {g['grad_cos_mean']:+.3f}±{g['grad_cos_sd']:.3f} ({''.join(g['grad_cos_signs'])}) | "
                f"{100*g['conflict_batch_frac_mean']:.1f}% |"
            )
        c_fp = b4["contrasts_vs_lam0"]["strict_fp32"]
        c_sv = b4["contrasts_vs_lam0"]["saved_training_amp_metrics_json_lam0p03"]
        md += [
            "",
            f"- `λ=0.03 vs λ=0` **Strict-FP32** paired t-CI: `[{c_fp['lam0p03']['paired_t']['ci95'][0]:+.5f}, {c_fp['lam0p03']['paired_t']['ci95'][1]:+.5f}]` (`p={c_fp['lam0p03']['paired_t']['p_value']:.4f}`, spans zero: `{c_fp['lam0p03']['paired_t']['spans_zero_95']}`).",
            f"- `λ=0.03 vs λ=0` **Saved Training-AMP** paired t-CI: `[{c_sv['ci95'][0]:+.5f}, {c_sv['ci95'][1]:+.5f}]` (`p={c_sv['p_value']:.4f}`, spans zero: `{c_sv['spans_zero_95']}`).",
            f"- `λ=0.3 LOS-Gated vs λ=0` Strict-FP32 Welch t-CI: `[{c_fp['lam0p3_los_gated']['welch_t']['ci95'][0]:+.4f}, {c_fp['lam0p3_los_gated']['welch_t']['ci95'][1]:+.4f}]` (`p={c_fp['lam0p3_los_gated']['welch_t']['p_value']:.4f}`).",
            "",
        ]

    if "block5_zero_retrain_fault_and_jitter" in payload:
        b5 = payload["block5_zero_retrain_fault_and_jitter"]
        md += [
            "## Block 5: Zero-Retraining Deployment-Time Fault Tolerance & Coherent Tx-Localization Jitter (Clean Checkpoints, n=3)",
            "",
            "### 5A. Deployment-Time Auxiliary-Channel Faults (Clean `(B, T)`, Corrupted `d`)",
            "| Model (Clean-Trained) | Clean | Zero `d` | Buggy Ramp | `σ=0.05` | `σ=0.15` | `σ=0.30` | `σ=0.50` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mname, d in b5["aux_channel_faults_zero_retrain"].items():
            md.append(
                f"| `{mname}` | {d['clean']['all_rmse_mean']:.3f} | {d['zero']['all_rmse_mean']:.3f} | "
                f"{d['buggy']['all_rmse_mean']:.3f} | {d['gauss_0.05']['all_rmse_mean']:.3f} | "
                f"{d['gauss_0.15']['all_rmse_mean']:.3f} | {d['gauss_0.30']['all_rmse_mean']:.3f} | "
                f"{d['gauss_0.50']['all_rmse_mean']:.3f} |"
            )
        md += [
            "",
            "### 5B. Physically Coherent Tx-Localization Offset (Both `T` and `d` Shifted Together on Valid Outdoor Pixels)",
            "| Model (Clean-Trained) | Clean (0 m) | 2 m Shift (Δ) | 5 m Shift (Δ) | 10 m Shift (Δ) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for mname, d in b5["coherent_tx_jitter_zero_retrain"].items():
            c0 = b5["aux_channel_faults_zero_retrain"][mname]["clean"]["all_rmse_mean"]
            md.append(
                f"| `{mname}` | {c0:.3f} | {d['shift_2px']['all_rmse_mean']:.3f} ({d['shift_2px']['delta_vs_clean_mean']:+.3f}) | "
                f"{d['shift_5px']['all_rmse_mean']:.3f} ({d['shift_5px']['delta_vs_clean_mean']:+.3f}) | "
                f"{d['shift_10px']['all_rmse_mean']:.3f} ({d['shift_10px']['delta_vs_clean_mean']:+.3f}) |"
            )
        md.append("")

    if "block6_wireless_network_kpis" in payload:
        b6 = payload["block6_wireless_network_kpis"]
        gt = b6["gt_outdoor_coverage_fractions"]
        md += [
            "## Block 6: Wireless Coverage / Outage-Zone Network KPIs (Outdoor Pixels, 99 Test Maps, n=3)",
            f"GT Outdoor Coverage Fraction: DPM (`-100 dB`: {100*gt['dpm']['neg100dB']:.1f}%, `-115 dB`: {100*gt['dpm']['neg115dB']:.1f}%); "
            f"IRT2 (`-100 dB`: {100*gt['irt2']['neg100dB']:.1f}%, `-115 dB`: {100*gt['irt2']['neg115dB']:.1f}%); "
            f"carsDPM (`-100 dB`: {100*gt['carsDPM']['neg100dB']:.1f}%, `-115 dB`: {100*gt['carsDPM']['neg115dB']:.1f}%).",
            "",
            "### 6A. DPM Test Outdoor Network KPIs",
            "| Model | Out. RMSE | P95 |Err| (dB) | Cov. F1 (-100 dB) | Acc (-100 dB) | Cov. F1 (-115 dB) | Outage F1 (-115 dB) | Acc (-115 dB) | Missed-Outage (-115 dB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mname, d in b6["models"].items():
            s = d["summary"]["dpm"]
            md.append(
                f"| `{mname}` | {s['outdoor_rmse_db']['mean']:.3f} | {s['p95_abs_err_db']['mean']:.2f} | "
                f"{100*s['neg100dB']['coverage_f1']['mean']:.2f}% | {100*s['neg100dB']['accuracy']['mean']:.2f}% | "
                f"{100*s['neg115dB']['coverage_f1']['mean']:.2f}% | {100*s['neg115dB']['outage_f1']['mean']:.2f}% | "
                f"{100*s['neg115dB']['accuracy']['mean']:.2f}% | {100*s['neg115dB']['false_coverage_rate']['mean']:.2f}% |"
            )
        md += [
            "",
            "### 6B. Zero-Shot IRT2 & carsDPM Outdoor Network KPIs",
            "| Model | IRT2 Cov. F1 (-100 / -115) | IRT2 Out. F1 (-115) | IRT2 P95 (dB) | carsDPM Cov. F1 (-100 / -115) | carsDPM Out. F1 (-115) | carsDPM P95 (dB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mname, d in b6["models"].items():
            si = d["summary"]["irt2"]
            sc = d["summary"]["carsDPM"]
            md.append(
                f"| `{mname}` | {100*si['neg100dB']['coverage_f1']['mean']:.2f}% / {100*si['neg115dB']['coverage_f1']['mean']:.2f}% | "
                f"{100*si['neg115dB']['outage_f1']['mean']:.2f}% | {si['p95_abs_err_db']['mean']:.2f} | "
                f"{100*sc['neg100dB']['coverage_f1']['mean']:.2f}% / {100*sc['neg115dB']['coverage_f1']['mean']:.2f}% | "
                f"{100*sc['neg115dB']['outage_f1']['mean']:.2f}% | {sc['p95_abs_err_db']['mean']:.2f} |"
            )
        md.append("")

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="D12 Peer-Review Remediation Diagnostics")
    parser.add_argument(
        "--blocks",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5, 6],
        help="Subset of blocks (1..6) to run; cached blocks are reused unless --force is passed.",
    )
    parser.add_argument("--force", action="store_true", help="Recompute selected blocks even if cached.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Strict 23-bit IEEE FP32 deterministic contract
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[D12] Device={device}, PyTorch={torch.__version__}, strict_fp32=True", flush=True)

    block_meta = {
        1: ("block1_gt_monotonicity_and_raycast", "block1.json"),
        2: ("block2_gold_standard_stats", "block2.json"),
        3: ("block3_mechanistic_scaling", "block3.json"),
        4: ("block4_unified_table9", "block4.json"),
        5: ("block5_zero_retrain_fault_and_jitter", "block5.json"),
        6: ("block6_wireless_network_kpis", "block6.json"),
    }

    payload: Dict[str, object] = {
        "runtime": {
            "torch_version": torch.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "cudnn_deterministic": True,
        }
    }

    # Check if SharedTestCache is needed by any uncached selected block in {1, 4, 5, 6}
    need_tcache = any(
        b in args.blocks and (args.force or not (CACHE_DIR / block_meta[b][1]).is_file())
        for b in (1, 4, 5, 6)
    )
    tcache = SharedTestCache(DATA_ROOT, device) if need_tcache else None

    for b in sorted(block_meta.keys()):
        key, fname = block_meta[b]
        cpath = CACHE_DIR / fname
        if b in args.blocks and (args.force or not cpath.is_file()):
            if b == 1:
                res = run_block1_gt_monotonicity_and_raycast(tcache, device)
            elif b == 2:
                res = run_block2_gold_standard_stats()
            elif b == 3:
                res = run_block3_mechanistic_scaling_probe(device)
            elif b == 4:
                res = run_block4_unified_table9(tcache, device)
            elif b == 5:
                res = run_block5_zero_retrain_fault_and_jitter(tcache, device)
            elif b == 6:
                res = run_block6_wireless_network_kpis(tcache, device)
            else:
                raise ValueError(b)
            cpath.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            payload[key] = res
            gc.collect()
            torch.cuda.empty_cache()
        elif cpath.is_file():
            payload[key] = json.loads(cpath.read_text(encoding="utf-8"))
            print(f"[D12] Loaded cached {fname}", flush=True)

    json_path = OUT_DIR / "d12_peer_review_remediation.json"
    md_path = OUT_DIR / "d12_peer_review_remediation.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(payload, md_path)
    print(f"\n[D12 COMPLETE] Saved {json_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
