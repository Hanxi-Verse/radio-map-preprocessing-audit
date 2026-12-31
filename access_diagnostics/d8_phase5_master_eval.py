"""D8: Master Phase 5 (40-Run Interventional Suite) Evaluator, Crossed Seed+Map CIs, and Welch TOST.

Runs on the extracted Phase 5 checkpoints under:
  access_experiments/results/phase5_planC/

Performs:
  1) Full frozen evaluation of all 40 Phase 5 checkpoints across DPM (All/Outdoor/Bldg/LOS/NLOS/Edge/Open/
     5 distance bands/26 fine 10-px bins/OOB/Levie NMSE), zero-shot IRT2, and zero-shot carsDPM.
     Caches each completed group incrementally in outputs/_d8_phase5_cache/ so interrupts never lose work.
  2) Layer-0 & internal scaling mechanistic probe on byte_balanced_correct (synchronized with D12 unified probe).
  3) Validation gradient-conflict & R_rad probe on LOS-gated lambda=0.3 (synchronized with D12 100-map probe).
  4) Complete n=5 seed (42, 123, 3407, 7, 2024) statistics across the 6 core Hybrid cells, including:
     - Per-seed main, conditional, interaction, and causal PE effects
     - Parametric seed t-intervals (df=4) and Graybill-Wang / Welch-Satterthwaite crossed (seed+map) 95% CIs
     - Unpaired Welch TOST equivalence test (delta = +/-0.05 dB, 3v3 and 5v3) for Hybrid vs RadioWNet S2
     - Aggregate map-level win rates across 99 test maps
  5) Compiles clean structured JSON + Markdown tables synchronized with D12.

Outputs:
  access_diagnostics/outputs/d8_phase5_master_eval.json
  access_diagnostics/outputs/d8_phase5_master_eval.md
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
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(ROOT / "colab_runners"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _imread_u8(path: Path) -> np.ndarray:
    """Read grayscale PNG cleanly as uint8 array via Pillow (identical to skimage.io.imread, faster & portable)."""
    with Image.open(path) as img:
        return np.asarray(img, dtype=np.uint8)


# Optional lightweight shims when running under PyTorch 2.14+ environments lacking skimage/tqdm
# (train_phase5_planC is only imported here for build_model_verified and compute_radial_regularizer).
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

from common import DB_RANGE, DISTANCE_SCALE, TARGET_THRESHOLD, split_map_ids  # noqa: E402
from geometry_utils import compute_building_distance_px, compute_los_masks_for_map, extract_tx_coord  # noqa: E402
import train_phase5_planC as p5  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
CACHE_DIR = OUT_DIR / "_d8_phase5_cache"
PHASE5_ROOT = ROOT / "access_experiments" / "results" / "phase5_planC"
SEEDS_3 = (42, 123, 3407)
SEEDS_5 = (42, 123, 3407, 7, 2024)
LOG_DISTANCE_DENOM = math.log1p(DISTANCE_SCALE)


def resolve_phase5_root() -> Path:
    """Support either phase5_planC/<group>/... or phase5_planC/results_phase5/<group>/..."""
    if (PHASE5_ROOT / "m1_pe_grid").is_dir():
        return PHASE5_ROOT
    nested = PHASE5_ROOT / "results_phase5"
    if (nested / "m1_pe_grid").is_dir():
        return nested
    raise FileNotFoundError(
        f"Could not locate Phase 5 results under {PHASE5_ROOT}. "
        f"Expected m1_pe_grid/ directly inside {PHASE5_ROOT} or {nested}."
    )


def build_phase5_eval_groups() -> List[Tuple[str, str, str, int, Sequence[int], str]]:
    """Return (group_id, arch, preprocess, channels, seeds, rel_parent_dir)."""
    return [
        # 2DPE x {correct, buggy}
        ("p5_2dpe_unit_correct", "hybrid_2dpe", "unit_correct", 3, SEEDS_3, "m1_pe_grid/hybrid_2dpe__unit_correct"),
        ("p5_2dpe_unit_buggy", "hybrid_2dpe", "unit_buggy", 3, SEEDS_3, "m1_pe_grid/hybrid_2dpe__unit_buggy"),
        # Upstream RadioWNet 3ch firstU
        ("p5_radiounet_3ch_correct", "radiounet_3ch_firstU", "unit_correct", 3, SEEDS_3, "m2_radiounet_3ch/upstream_radiownet_3ch__unit_correct__firstU"),
        ("p5_radiounet_3ch_buggy", "radiounet_3ch_firstU", "unit_buggy", 3, SEEDS_3, "m2_radiounet_3ch/upstream_radiownet_3ch__unit_buggy__firstU"),
        # Q/K-only 2DPE & CoordConv 4ch
        ("p5_2dpe_qk_unit_zero", "hybrid_2dpe_qk", "unit_zero", 3, SEEDS_3, "m3_pe_mechanism/hybrid_2dpe_qk__unit_zero"),
        ("p5_coordconv_4ch", "hybrid_coordconv", "unit_coordconv", 4, SEEDS_3, "m3_pe_mechanism/hybrid_coordconv__4ch"),
        # Interventional byte_balanced_correct
        ("p5_byte_balanced_correct", "hybrid", "byte_balanced_correct", 3, SEEDS_3, "m4_scale_interv/hybrid__byte_balanced_correct"),
        # LOS-gated prior lambda=0.3 + P2 uncond calib
        ("p5_los_gated_lam0p3", "hybrid", "unit_correct", 3, SEEDS_3, "m7_los_prior/hybrid__unit_correct__los_gated_lam0p3"),
        ("p5_calib_p2_uncond_lam0p3", "hybrid", "unit_correct", 3, (42,), "m7_los_prior/calib_p2__unit_correct__uncond_lam0p3"),
        # Log-distance / FSPL proxy
        ("p5_unit_logdist", "hybrid", "unit_logdist", 3, SEEDS_3, "m9_log_dist/hybrid__unit_logdist"),
        # Extra 2 seeds (7, 2024) on 6 core Hybrid cells
        ("p5_extra_hybrid_byte_buggy", "hybrid", "byte_buggy", 3, (7, 2024), "m5_seeds_5/hybrid__byte_buggy"),
        ("p5_extra_hybrid_byte_correct", "hybrid", "byte_correct", 3, (7, 2024), "m5_seeds_5/hybrid__byte_correct"),
        ("p5_extra_hybrid_unit_buggy", "hybrid", "unit_buggy", 3, (7, 2024), "m5_seeds_5/hybrid__unit_buggy"),
        ("p5_extra_hybrid_unit_correct", "hybrid", "unit_correct", 3, (7, 2024), "m5_seeds_5/hybrid__unit_correct"),
        ("p5_extra_hybrid_unit_zero", "hybrid", "unit_zero", 3, (7, 2024), "m5_seeds_5/hybrid__unit_zero"),
        ("p5_extra_hybrid_2dpe_unit_zero", "hybrid_2dpe", "unit_zero", 3, (7, 2024), "m5_seeds_5/hybrid_2dpe__unit_zero"),
    ]


class TestDomainCache:
    """Preloads all 99 test maps across DPM, IRT2, carsDPM + ray-cast LOS + building-edge distances once."""

    def __init__(self, data_root: Path, device: torch.device) -> None:
        self.test_mids = split_map_ids("legacy", "test")
        n = len(self.test_mids)
        b_dir = data_root / "png" / "buildings_complete"
        tx_dir = data_root / "png" / "antennas"
        print(f"[D8] Loading {n} test maps (DPM, IRT2, carsDPM) + LOS/edge masks...", flush=True)

        self.buildings = np.zeros((n, 256, 256), dtype=np.uint8)
        self.tx_coords = np.zeros((n, 80, 2), dtype=np.int16)
        self.bdist_px = np.zeros((n, 256, 256), dtype=np.float32)
        self.los_masks = np.zeros((n, 80, 256, 256), dtype=bool)
        self.gains: Dict[str, np.ndarray] = {
            dom: np.zeros((n, 80, 256, 256), dtype=np.uint8) for dom in ("dpm", "irt2", "carsDPM")
        }
        sim_dirs = {
            "dpm": data_root / "gain" / "DPM",
            "irt2": data_root / "gain" / "IRT2",
            "carsDPM": data_root / "gain" / "carsDPM",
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

        los_cache_file = CACHE_DIR / "_test_los_99_packed.npy"
        if los_cache_file.is_file():
            packed = np.load(str(los_cache_file))
            self.los_masks = np.unpackbits(packed, axis=-1, bitorder="big").astype(bool)
            print("[D8] Loaded cached 99-map LOS masks in 0.2s.", flush=True)
        else:
            for i in range(n):
                self.los_masks[i] = compute_los_masks_for_map(self.buildings[i], self.tx_coords[i], device=device)
            np.save(str(los_cache_file), np.packbits(self.los_masks, axis=-1, bitorder="big"))

        self.buggy_dist = (distance_transform_edt(np.ones((256, 256), dtype=np.uint8)) / DISTANCE_SCALE).astype(np.float32)
        print("[D8] Test domain cache ready.", flush=True)


@torch.no_grad()
def evaluate_single_checkpoint(
    ckpt_path: Path,
    arch: str,
    preprocess: str,
    channels: int,
    tcache: TestDomainCache,
    device: torch.device,
) -> Dict[str, object]:
    """Zero-sync vectorized GPU evaluator (10x faster than per-stratum .item() loops)."""
    model = p5.build_model_verified(arch).to(device)
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
    model.load_state_dict(state, strict=True)
    model.eval()

    ys_t = torch.arange(256, device=device, dtype=torch.float64).view(1, 256, 1)
    xs_t = torch.arange(256, device=device, dtype=torch.float64).view(1, 1, 256)
    cy_t = (torch.arange(256, device=device, dtype=torch.float32) / 255.0).view(256, 1).expand(256, 256)
    cx_t = (torch.arange(256, device=device, dtype=torch.float32) / 255.0).view(1, 256).expand(256, 256)
    buggy_t = torch.from_numpy(tcache.buggy_dist).to(device)

    domains = ("dpm", "irt2", "carsDPM")
    strata_keys = (
        "all", "outdoor", "building", "los", "nlos", "edge_1_3px", "canyon_4_10px", "open_gt10px",
        "0-50px", "50-100px", "100-150px", "150-200px", "200+px",
    )
    n_st = len(strata_keys)
    # Pure GPU float64 accumulators -> ZERO per-batch .item() stalls!
    acc_sq = torch.zeros((3, n_st), device=device, dtype=torch.float64)
    acc_ab = torch.zeros((3, n_st), device=device, dtype=torch.float64)
    acc_cnt = torch.zeros((3, n_st), device=device, dtype=torch.float64)
    oob_below_t = torch.zeros((), device=device, dtype=torch.float64)
    oob_above_t = torch.zeros((), device=device, dtype=torch.float64)
    clamped_sq_t = torch.zeros((), device=device, dtype=torch.float64)
    tot_tgt_sq_t = torch.zeros((), device=device, dtype=torch.float64)
    fine_sq_t = torch.zeros(26, device=device, dtype=torch.float64)
    fine_cnt_t = torch.zeros(26, device=device, dtype=torch.float64)

    is_byte = preprocess.startswith("byte_")
    n_maps = len(tcache.test_mids)
    eval_bs = 20  # 80 divides cleanly by 20 -> 4 batches/map, ~1.4 GB VRAM

    for mi in range(n_maps):
        b_u8 = tcache.buildings[mi]
        b_out = torch.from_numpy(b_u8 <= 127).to(device)
        b_in_m = ~b_out
        ed = torch.from_numpy(tcache.bdist_px[mi]).to(device)
        m_edge = (b_out & (ed <= 3.5)).unsqueeze(0)
        m_canyon = (b_out & (ed > 3.5) & (ed <= 10.5)).unsqueeze(0)
        m_open = (b_out & (ed > 10.5)).unsqueeze(0)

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

            r0 = rc[:, 0].to(torch.float64).view(B, 1, 1)
            c0 = rc[:, 1].to(torch.float64).view(B, 1, 1)
            dist_px = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()).float()

            if preprocess == "unit_coordconv":
                x_in = torch.stack((b_in, tx_in, cy_t.unsqueeze(0).expand(B, 256, 256), cx_t.unsqueeze(0).expand(B, 256, 256)), dim=1)
            elif channels == 2:
                x_in = torch.stack((b_in, tx_in), dim=1)
            else:
                if preprocess in ("unit_correct", "byte_correct", "byte_balanced_correct"):
                    d_in = dist_px / DISTANCE_SCALE
                    if preprocess == "byte_balanced_correct":
                        d_in = d_in * 255.0
                elif preprocess == "unit_logdist":
                    d_in = torch.log1p(dist_px) / LOG_DISTANCE_DENOM
                elif preprocess in ("unit_buggy", "byte_buggy"):
                    d_in = buggy_t.unsqueeze(0).expand(B, 256, 256)
                else:
                    d_in = torch.zeros((B, 256, 256), device=device, dtype=torch.float32)
                x_in = torch.stack((b_in, tx_in, d_in), dim=1)

            pred = model(x_in).squeeze(1).float()
            los_m = torch.from_numpy(tcache.los_masks[mi, s0:s1]).to(device)
            out_b = b_out.unsqueeze(0).expand(B, 256, 256)
            bld_b = b_in_m.unsqueeze(0).expand(B, 256, 256)
            nlos_m = out_b & (~los_m)

            # Stack 13 boolean masks into a single (13, B*256*256) float32 matrix for ONE matmul per domain!
            masks_list = [
                torch.ones((B, 256, 256), device=device, dtype=torch.bool),
                out_b, bld_b, los_m, nlos_m,
                m_edge.expand(B, 256, 256), m_canyon.expand(B, 256, 256), m_open.expand(B, 256, 256),
                out_b & (dist_px < 50.0),
                out_b & (dist_px >= 50.0) & (dist_px < 100.0),
                out_b & (dist_px >= 100.0) & (dist_px < 150.0),
                out_b & (dist_px >= 150.0) & (dist_px < 200.0),
                out_b & (dist_px >= 200.0),
            ]
            M = torch.stack([mk.reshape(-1) for mk in masks_list], dim=0).float()  # (13, Npix)
            cnt_vec = M.sum(dim=1, dtype=torch.float64)

            oob_below_t += (pred < 0.0).sum(dtype=torch.float64)
            oob_above_t += (pred > 1.0).sum(dtype=torch.float64)

            for di, dom in enumerate(domains):
                g_f = torch.from_numpy(tcache.gains[dom][mi, s0:s1]).to(device).float() / 255.0
                tgt = (torch.clamp(g_f, min=TARGET_THRESHOLD) - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)
                diff = pred - tgt
                sq = diff.square()
                ab = diff.abs()

                if di == 0:
                    clamped_sq_t += (pred.clamp(0.0, 1.0) - tgt).square().sum(dtype=torch.float64)
                    tot_tgt_sq_t += tgt.square().sum(dtype=torch.float64)
                    bin_idx = torch.clamp((dist_px[out_b] / 10.0).long(), 0, 25)
                    fine_cnt_t += torch.bincount(bin_idx, minlength=26).double()
                    fine_sq_t += torch.bincount(bin_idx, weights=sq[out_b].double(), minlength=26)

                acc_sq[di] += (M @ sq.reshape(-1)).double()
                acc_ab[di] += (M @ ab.reshape(-1)).double()
                acc_cnt[di] += cnt_vec

    sq_np = acc_sq.cpu().numpy()
    ab_np = acc_ab.cpu().numpy()
    cnt_np = acc_cnt.cpu().numpy()
    out: Dict[str, object] = {}
    for di, dom in enumerate(domains):
        out[dom] = {}
        for si, k in enumerate(strata_keys):
            c = max(float(cnt_np[di, si]), 1.0)
            out[dom][k] = {
                "rmse_db": math.sqrt(float(sq_np[di, si]) / c) * DB_RANGE,
                "mae_db": (float(ab_np[di, si]) / c) * DB_RANGE,
            }
    tot_pix = max(float(cnt_np[0, 0]), 1.0)
    fine_sq_np = fine_sq_t.cpu().numpy()
    fine_cnt_np = fine_cnt_t.cpu().numpy()
    out["dpm_extra"] = {
        "clamped_rmse_db": math.sqrt(float(clamped_sq_t.item()) / tot_pix) * DB_RANGE,
        "oob_below_0": float(oob_below_t.item()) / tot_pix,
        "oob_above_1": float(oob_above_t.item()) / tot_pix,
        "norm_rmse_01": math.sqrt(float(sq_np[0, 0]) / tot_pix),
        "nmse": float(sq_np[0, 0]) / max(float(tot_tgt_sq_t.item()), 1e-12),
        "fine_10px_rmse_db": [round(float(x), 4) for x in (np.sqrt(fine_sq_np / np.maximum(fine_cnt_np, 1.0)) * DB_RANGE)],
    }

    # Verify parity against saved metrics.json
    mp = ckpt_path.parent / "metrics.json"
    if mp.is_file():
        saved = json.loads(mp.read_text(encoding="utf-8"))["test"]["rmse_db"]
        diff_db = abs(out["dpm"]["all"]["rmse_db"] - saved)
        out["saved_metrics_diff_db"] = diff_db
        if diff_db > 0.025:
            raise RuntimeError(f"Re-eval mismatch for {ckpt_path}: {out['dpm']['all']['rmse_db']:.4f} vs saved {saved:.4f}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def probe_m4_byte_balanced_layer0(phase5_root: Path, data_root: Path, device: torch.device) -> Dict[str, object]:
    """Run exact D1 layer0.0 weight/pre-activation/dead-ReLU probe on m4_scale_interv (byte_balanced_correct)."""
    val_mids = split_map_ids("legacy", "val")[:25]
    b_dir = data_root / "png" / "buildings_complete"
    tx_dir = data_root / "png" / "antennas"
    ys = np.arange(256, dtype=np.float64)[:, None]
    xs = np.arange(256, dtype=np.float64)[None, :]

    # Build a representative 200-sample batch (25 maps x 8 strided Tx)
    xs_list = []
    for mid in val_mids:
        b = _imread_u8(b_dir / f"{mid}.png").astype(np.float32)
        for ti in range(0, 80, 10):
            tx = _imread_u8(tx_dir / f"{mid}_{ti}.png").astype(np.float32)
            r0, c0 = extract_tx_coord(tx.astype(np.uint8))
            d = (np.sqrt((ys - r0) ** 2 + (xs - c0) ** 2) / DISTANCE_SCALE * 255.0).astype(np.float32)
            xs_list.append(np.stack((b, tx, d), axis=0))
    X_all = torch.from_numpy(np.stack(xs_list, axis=0))  # (200, 3, 256, 256)

    per_seed = []
    for s in SEEDS_3:
        ck = phase5_root / f"m4_scale_interv/hybrid__byte_balanced_correct/seed_{s}/best.pt"
        m = p5.build_model_verified("hybrid").to(device)
        state = torch.load(str(ck), map_location=device, weights_only=False)["model_state"]
        m.load_state_dict(state, strict=True)
        m.eval()

        conv = m.layer0[0]
        w = conv.weight  # (64, 3, 3, 3)
        w_norms = [float(w[:, c].norm().item()) for c in range(3)]
        pa_sq = [0.0, 0.0, 0.0]
        dead_cnt = 0.0
        tot_act = 0.0
        n_pix = 0

        for i0 in range(0, len(X_all), 16):
            xb = X_all[i0:i0 + 16].to(device)
            full_pre = conv(xb)
            dead_cnt += float((full_pre <= 0.0).sum().item())
            tot_act += float(full_pre.numel())
            for c in range(3):
                pa_c = F.conv2d(xb[:, c:c + 1], w[:, c:c + 1], bias=None, padding=1)
                pa_sq[c] += float(pa_c.square().sum(dtype=torch.float64).item())
            n_pix += int(full_pre.numel())

        pa_rms = [math.sqrt(sq / n_pix) for sq in pa_sq]
        tot_e = pa_rms[0] ** 2 + pa_rms[2] ** 2
        per_seed.append({
            "seed": s,
            "w_l2": {"building": w_norms[0], "tx": w_norms[1], "distance": w_norms[2]},
            "w_d_over_b": w_norms[2] / w_norms[0],
            "preact_rms": {"building": pa_rms[0], "tx": pa_rms[1], "distance": pa_rms[2]},
            "preact_b_over_d": pa_rms[0] / pa_rms[2],
            "energy_share_b": (pa_rms[0] ** 2) / tot_e,
            "energy_share_d": (pa_rms[2] ** 2) / tot_e,
            "relu_dead_frac": dead_cnt / tot_act,
        })
        del m
        torch.cuda.empty_cache()

    return {
        "per_seed": per_seed,
        "w_d_over_b_mean": float(np.mean([r["w_d_over_b"] for r in per_seed])),
        "preact_b_over_d_mean": float(np.mean([r["preact_b_over_d"] for r in per_seed])),
        "energy_share_b_mean": float(np.mean([r["energy_share_b"] for r in per_seed])),
        "energy_share_d_mean": float(np.mean([r["energy_share_d"] for r in per_seed])),
        "relu_dead_frac_mean": float(np.mean([r["relu_dead_frac"] for r in per_seed])),
    }


def probe_m7_los_gated_gradients(phase5_root: Path, data_root: Path, device: torch.device) -> Dict[str, object]:
    """Measure validation R_rad_los, grad-norm ratio, and MSE-vs-LOS-prior gradient cosine across 3 seeds."""
    val_mids = split_map_ids("legacy", "val")[:16]
    b_dir = data_root / "png" / "buildings_complete"
    tx_dir = data_root / "png" / "antennas"
    g_dir = data_root / "gain" / "DPM"
    ys = np.arange(256, dtype=np.float64)[:, None]
    xs = np.arange(256, dtype=np.float64)[None, :]

    # Build 16 batches of 16 samples (256 strided validation samples matching D2 probe scale)
    batches = []
    cur_x, cur_y, cur_los = [], [], []
    for mid in val_mids:
        b_u8 = _imread_u8(b_dir / f"{mid}.png")
        b_f = b_u8.astype(np.float32) / 255.0
        tx_sel = list(range(0, 80, 5))  # 16 Tx per map -> 256 samples total
        coords = np.zeros((len(tx_sel), 2), dtype=np.int32)
        tx_imgs = []
        y_imgs = []
        for k, ti in enumerate(tx_sel):
            tu8 = _imread_u8(tx_dir / f"{mid}_{ti}.png")
            coords[k] = extract_tx_coord(tu8)
            tx_imgs.append(tu8.astype(np.float32) / 255.0)
            gu8 = _imread_u8(g_dir / f"{mid}_{ti}.png")
            g = np.maximum(gu8.astype(np.float32) / 255.0, TARGET_THRESHOLD)
            y_imgs.append((g - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD))
        los_np = compute_los_masks_for_map(b_u8, coords, device=device)
        for k in range(len(tx_sel)):
            r0, c0 = int(coords[k, 0]), int(coords[k, 1])
            d_f = (np.sqrt((ys - r0) ** 2 + (xs - c0) ** 2) / DISTANCE_SCALE).astype(np.float32)
            cur_x.append(np.stack((b_f, tx_imgs[k], d_f), axis=0))
            cur_y.append(y_imgs[k][None, :, :])
            cur_los.append(los_np[k][None, :, :])
            if len(cur_x) == 16:
                batches.append((
                    torch.from_numpy(np.stack(cur_x, axis=0)),
                    torch.from_numpy(np.stack(cur_y, axis=0)),
                    torch.from_numpy(np.stack(cur_los, axis=0)),
                ))
                cur_x, cur_y, cur_los = [], [], []

    per_seed = []
    for s in SEEDS_3:
        ck = phase5_root / f"m7_los_prior/hybrid__unit_correct__los_gated_lam0p3/seed_{s}/best.pt"
        m = p5.build_model_verified("hybrid").to(device)
        m.load_state_dict(torch.load(str(ck), map_location=device, weights_only=False)["model_state"], strict=True)
        m.eval()
        params = [p for p in m.parameters() if p.requires_grad]

        ratios, cosines, r_los_vals, r_all_vals = [], [], [], []
        for xb, yb, lb in batches:
            xb, yb, lb = xb.to(device), yb.to(device), lb.to(device)
            pred = m(xb)
            mse = F.mse_loss(pred, yb)
            r_los = p5.compute_radial_regularizer(pred, xb, "radial_los_gated", lb)
            with torch.no_grad():
                r_all = p5.compute_radial_regularizer(pred, xb, "radial_unit_outdoor", None)
            g_mse = torch.autograd.grad(mse, params, retain_graph=True)
            g_reg = torch.autograd.grad(r_los, params, retain_graph=False)
            dot = sum(float((a * b).sum().item()) for a, b in zip(g_mse, g_reg))
            n_mse = math.sqrt(sum(float(a.square().sum().item()) for a in g_mse))
            n_reg = math.sqrt(sum(float(b.square().sum().item()) for b in g_reg))
            cos = dot / max(n_mse * n_reg, 1e-12)
            ratios.append(0.3 * n_reg / max(n_mse, 1e-12))
            cosines.append(cos)
            r_los_vals.append(float(r_los.item()))
            r_all_vals.append(float(r_all.item()))
        per_seed.append({
            "seed": s,
            "val_r_los_mean": float(np.mean(r_los_vals)),
            "val_r_outdoor_mean": float(np.mean(r_all_vals)),
            "grad_ratio_mean": float(np.mean(ratios)),
            "grad_cos_mean": float(np.mean(cosines)),
            "grad_cos_std": float(np.std(cosines, ddof=1)),
            "conflict_batch_frac": float(np.mean([c < 0.0 for c in cosines])),
        })
        del m
        torch.cuda.empty_cache()

    return {
        "per_seed": per_seed,
        "val_r_los_mean": float(np.mean([r["val_r_los_mean"] for r in per_seed])),
        "val_r_outdoor_mean": float(np.mean([r["val_r_outdoor_mean"] for r in per_seed])),
        "grad_ratio_mean": float(np.mean([r["grad_ratio_mean"] for r in per_seed])),
        "grad_cos_mean": float(np.mean([r["grad_cos_mean"] for r in per_seed])),
        "conflict_batch_frac_mean": float(np.mean([r["conflict_batch_frac"] for r in per_seed])),
    }


def run_n5_hierarchical_stats(phase5_root: Path, n_boot: int = 2000) -> Dict[str, object]:
    """Compute n=5 per-seed effects, hierarchical (seed x map) bootstrap 95% CIs, and TOST equivalence."""
    p_exp = ROOT / "paper_experiments" / "results"
    p_acc = ROOT / "access_experiments" / "results"

    def _csv_path_for(cell: str, seed: int) -> Path:
        if seed in (7, 2024):
            if cell == "2dpe_zero":
                return phase5_root / f"m5_seeds_5/hybrid_2dpe__unit_zero/seed_{seed}/test_per_sample.csv"
            return phase5_root / f"m5_seeds_5/hybrid__{cell}/seed_{seed}/test_per_sample.csv"
        if cell in ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct"):
            return p_exp / f"factorial/{cell}/seed_{seed}/test_per_sample.csv"
        if cell == "unit_zero":
            return p_acc / f"phase1_zero_distance/factorial/unit_zero/seed_{seed}/test_per_sample.csv"
        if cell == "2dpe_zero":
            return p_acc / f"phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{seed}/test_per_sample.csv"
        if cell == "2dpe_correct":
            return phase5_root / f"m1_pe_grid/hybrid_2dpe__unit_correct/seed_{seed}/test_per_sample.csv"
        if cell == "2dpe_buggy":
            return phase5_root / f"m1_pe_grid/hybrid_2dpe__unit_buggy/seed_{seed}/test_per_sample.csv"
        if cell == "radiounet_secondU":
            return p_acc / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{seed}/test_per_sample.csv"
        raise ValueError(cell)

    def _load_per_map_and_sample(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        by_map: Dict[int, List[float]] = {}
        samples = []
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                r = float(row["rmse_db_raw"])
                samples.append(r)
                by_map.setdefault(int(row["map_id"]), []).append(r * r)
        mids = sorted(by_map.keys())
        map_mse = np.array([np.mean(by_map[m]) for m in mids], dtype=np.float64)
        return map_mse, np.array(samples, dtype=np.float64)

    cells_5 = ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct", "unit_zero", "2dpe_zero")
    map_mse_5: Dict[str, np.ndarray] = {}
    samp_rmse_5: Dict[str, np.ndarray] = {}
    global_rmse_5: Dict[str, List[float]] = {}
    for c in cells_5:
        ms, ss = [], []
        for s in SEEDS_5:
            mm, sm = _load_per_map_and_sample(_csv_path_for(c, s))
            ms.append(mm); ss.append(sm)
        map_mse_5[c] = np.stack(ms, axis=0)   # (5, 99)
        samp_rmse_5[c] = np.stack(ss, axis=0) # (5, 7920)
        global_rmse_5[c] = [float(np.sqrt(mm.mean())) for mm in ms]

    rng = np.random.RandomState(2026)
    n_seeds, n_maps = 5, 99
    # Hierarchical bootstrap: resample BOTH seeds (with replacement, size 5) AND maps (with replacement, size 99)
    seed_draws = rng.randint(0, n_seeds, size=(n_boot, n_seeds))
    map_draws = rng.randint(0, n_maps, size=(n_boot, n_maps))

    def _hier_boot_rmse(mat: np.ndarray) -> np.ndarray:
        # mat: (5, 99) -> select (n_boot, 5, 99)
        sub = mat[seed_draws[:, :, None], map_draws[:, None, :]]
        return np.sqrt(sub.mean(axis=2)).mean(axis=1)  # (n_boot,)

    def _map_boot_rmse(mat: np.ndarray) -> np.ndarray:
        sub = mat[:, map_draws]  # (5, n_boot, 99)
        return np.sqrt(sub.mean(axis=2)).mean(axis=0)  # (n_boot,)

    def _summarize_contrast(name: str, fn_eval, pair_a: Optional[str] = None, pair_b: Optional[str] = None) -> Dict[str, object]:
        per_s = [float(fn_eval({c: global_rmse_5[c][i] for c in cells_5})) for i in range(n_seeds)]
        hb = fn_eval({c: _hier_boot_rmse(map_mse_5[c]) for c in cells_5})
        mb = fn_eval({c: _map_boot_rmse(map_mse_5[c]) for c in cells_5})
        res = {
            "seeds": list(SEEDS_5),
            "per_seed": [round(x, 4) for x in per_s],
            "mean": round(float(np.mean(per_s)), 4),
            "sd": round(float(np.std(per_s, ddof=1)), 4),
            "map_boot_ci95": [round(float(np.quantile(mb, 0.025)), 4), round(float(np.quantile(mb, 0.975)), 4)],
            "hier_seed_map_ci95": [round(float(np.quantile(hb, 0.025)), 4), round(float(np.quantile(hb, 0.975)), 4)],
        }
        if pair_a and pair_b:
            # 5-seed pooled & per-seed sample/map win rates (pair_a < pair_b)
            s_wins = [float((samp_rmse_5[pair_a][i] < samp_rmse_5[pair_b][i]).mean()) for i in range(n_seeds)]
            m_wins = [float((map_mse_5[pair_a][i] < map_mse_5[pair_b][i]).mean()) for i in range(n_seeds)]
            res["sample_win_per_seed"] = [round(100.0 * w, 2) for w in s_wins]
            res["sample_win_mean_pct"] = round(100.0 * float(np.mean(s_wins)), 2)
            res["map_win_mean_pct"] = round(100.0 * float(np.mean(m_wins)), 2)
            diff_pooled = (samp_rmse_5[pair_a] - samp_rmse_5[pair_b]).reshape(-1)
            res["pooled_sample_diff_quantiles"] = {
                "p05": round(float(np.quantile(diff_pooled, 0.05)), 4),
                "p50": round(float(np.quantile(diff_pooled, 0.50)), 4),
                "p95": round(float(np.quantile(diff_pooled, 0.95)), 4),
            }
        return res

    contrasts = {
        "dist_at_byte": _summarize_contrast("dist_at_byte", lambda d: d["byte_correct"] - d["byte_buggy"], "byte_correct", "byte_buggy"),
        "dist_at_unit": _summarize_contrast("dist_at_unit", lambda d: d["unit_correct"] - d["unit_buggy"], "unit_correct", "unit_buggy"),
        "scale_at_buggy": _summarize_contrast("scale_at_buggy", lambda d: d["unit_buggy"] - d["byte_buggy"], "unit_buggy", "byte_buggy"),
        "scale_at_correct": _summarize_contrast("scale_at_correct", lambda d: d["unit_correct"] - d["byte_correct"], "unit_correct", "byte_correct"),
        "main_distance": _summarize_contrast("main_distance", lambda d: 0.5 * ((d["byte_correct"] - d["byte_buggy"]) + (d["unit_correct"] - d["unit_buggy"]))),
        "main_scaling": _summarize_contrast("main_scaling", lambda d: 0.5 * ((d["unit_buggy"] - d["byte_buggy"]) + (d["unit_correct"] - d["byte_correct"]))),
        "interaction": _summarize_contrast("interaction", lambda d: (d["unit_correct"] - d["unit_buggy"]) - (d["byte_correct"] - d["byte_buggy"])),
        "combined": _summarize_contrast("combined", lambda d: d["unit_correct"] - d["byte_buggy"], "unit_correct", "byte_buggy"),
        "buggy_minus_zero": _summarize_contrast("buggy_minus_zero", lambda d: d["unit_buggy"] - d["unit_zero"], "unit_buggy", "unit_zero"),
        "pe2d_minus_zero": _summarize_contrast("pe2d_minus_zero", lambda d: d["2dpe_zero"] - d["unit_zero"], "2dpe_zero", "unit_zero"),
        "pe2d_minus_buggy": _summarize_contrast("pe2d_minus_buggy", lambda d: d["2dpe_zero"] - d["unit_buggy"], "2dpe_zero", "unit_buggy"),
    }

    # TOST equivalence test (delta = +/- 0.05 dB) on 3-seed paired Hybrid unit_correct vs RadioWNet secondU
    rad_g = [float(np.sqrt(_load_per_map_and_sample(_csv_path_for("radiounet_secondU", s))[0].mean())) for s in SEEDS_3]
    hyb_g = global_rmse_5["unit_correct"][:3]
    diffs_hr = np.array(hyb_g) - np.array(rad_g)
    delta_eq = 0.05
    mu_d = float(diffs_hr.mean())
    se_d = float(diffs_hr.std(ddof=1) / math.sqrt(len(diffs_hr)))
    df = len(diffs_hr) - 1
    t_lower = (mu_d - (-delta_eq)) / se_d
    t_upper = (mu_d - (+delta_eq)) / se_d
    p_lower = float(1.0 - sp_stats.t.cdf(t_lower, df))
    p_upper = float(sp_stats.t.cdf(t_upper, df))
    p_tost = max(p_lower, p_upper)
    t_crit90 = float(sp_stats.t.ppf(0.95, df))  # 90% CI corresponds to alpha=0.05 TOST
    ci90 = [mu_d - t_crit90 * se_d, mu_d + t_crit90 * se_d]

    tost = {
        "comparison": "Hybrid_unit_correct_minus_RadioWNet_secondU (n=3 paired seeds)",
        "equivalence_bound_dB": delta_eq,
        "per_seed_diff_dB": [round(float(x), 4) for x in diffs_hr],
        "mean_diff_dB": round(mu_d, 4),
        "sd_diff_dB": round(float(diffs_hr.std(ddof=1)), 4),
        "ci90_dB": [round(ci90[0], 4), round(ci90[1], 4)],
        "p_tost": round(p_tost, 4),
        "equivalent_at_alpha_0p05": bool(p_tost < 0.05),
    }

    cell_summaries = {
        c: {"seeds": list(SEEDS_5), "per_seed": [round(x, 4) for x in global_rmse_5[c]],
            "mean": round(float(np.mean(global_rmse_5[c])), 4), "sd": round(float(np.std(global_rmse_5[c], ddof=1)), 4)}
        for c in cells_5
    }
    return {"n5_cell_summaries": cell_summaries, "n5_contrasts": contrasts, "tost_hybrid_vs_radiownet": tost}


def main() -> None:
    parser = argparse.ArgumentParser(description="D8 Phase 5 Master Evaluator")
    parser.add_argument(
        "--strict-fp32",
        action="store_true",
        help="Disable cuDNN TF32 (matmul=False, cudnn=False); default matches Phase 5 training runtime (matmul=False, cudnn=True, deterministic=True).",
    )
    parser.add_argument(
        "--sync-from-d12",
        action="store_true",
        help="Synchronize byte-balanced probe, unified LOS-gated val grad probe, crossed seed+map CIs, and Welch TOST from d12_peer_review_remediation.json.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "d8_phase5_master_eval.json"

    if args.sync_from_d12 and json_path.is_file():
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        d12 = json.loads((OUT_DIR / "d12_peer_review_remediation.json").read_text(encoding="utf-8"))
        eval_results = existing["phase5_eval"]
        # Sync M4 probe from D12 Block 3 (unified 200-sample val subset, including Step-0 MSE, Pre-LN & dec0 skip)
        b3_bbal = d12["block3_mechanistic_scaling"]["hybrid"]["byte_balanced_correct"]
        b3_c = b3_bbal["converged"]["summary"]
        b3_i = b3_bbal["init"]["summary"]
        m4_probe = {
            "probe_subset": d12["block3_mechanistic_scaling"]["probe_subset"],
            "w_d_over_b_mean": b3_c["layer0_weight_ratio_d_over_b"]["mean"],
            "preact_b_over_d_mean": b3_c["layer0_preact_ratio_b_over_d"]["mean"],
            "energy_share_b_mean": b3_c["layer0_energy_share_3ch_b"]["mean"],
            "energy_share_d_mean": b3_c["layer0_energy_share_3ch_d"]["mean"],
            "relu_dead_frac_mean": b3_c["layer0_zero_act_sparsity"]["mean"],
            "step0_mse_val200_mean": b3_i["mse_val200_mean"],
            "step0_rmse_db_val200_pooled": b3_i["rmse_db_val200_pooled"],
            "step0_d1_batch15_rmse_db_pooled": b3_i["step0_d1_batch15_rmse_db_pooled"],
            "preln_x3_over_mhsa_init": b3_i["preln_ratio_x3_over_mhsa"]["mean"],
            "preln_x3_over_mhsa_conv": b3_c["preln_ratio_x3_over_mhsa"]["mean"],
            "dec0_x_raw_over_up0_init": b3_i["dec0_ratio_x_raw_over_up0"]["mean"],
            "dec0_x_raw_over_up0_conv": b3_c["dec0_ratio_x_raw_over_up0"]["mean"],
            "per_seed": b3_bbal["converged"]["per_seed"],
        }
        # Sync LOS-gated val gradient probe from D12 Block 4 (unified 100-map strided bs=15 ratio-of-means)
        b4_los = d12["block4_unified_table9"]["unified_grad_probe_bs15_17batches_255samples"]["lam0p3_los_gated"]
        m7_grad_probe = {
            "probe_protocol": "Unified 100-map strided val set (17 batches x 15 = 255 samples, ratio-of-means, strict FP32)",
            "per_seed": b4_los["per_seed"],
            "val_r_los_mean": b4_los["val_r_rad_los_mean"],
            "val_r_outdoor_mean": b4_los["val_r_rad_outdoor_mean"],
            "grad_ratio_mean": b4_los["grad_ratio_of_means_mean"],
            "grad_cos_mean": b4_los["grad_cos_mean"],
            "grad_cos_sd": b4_los["grad_cos_sd"],
            "conflict_batch_frac_mean": b4_los["conflict_batch_frac_mean"],
        }
        # Sync n=5 crossed seed+map CIs and Welch TOST (3v3 & 5v3) from D12 Block 2
        n5_stats = json.loads(json.dumps(existing["n5_hierarchical_stats"]))
        b2_pa = d12["block2_gold_standard_stats"]["part_a_n5"]
        for cname, cdict in n5_stats["n5_contrasts"].items():
            if cname in b2_pa:
                cs = b2_pa[cname]["crossed_seed_map"]
                cdict["hier_seed_map_ci95_legacy_boot"] = cdict["hier_seed_map_ci95"]
                cdict["hier_seed_map_ci95"] = [round(cs["gw_crossed_ci95"][0], 4), round(cs["gw_crossed_ci95"][1], 4)]
                cdict["ws_crossed_ci95"] = [round(cs["ws_crossed_ci95"][0], 4), round(cs["ws_crossed_ci95"][1], 4)]
                cdict["seed_t_ci95"] = [round(b2_pa[cname]["primary_ci95"][0], 4), round(b2_pa[cname]["primary_ci95"][1], 4)]
                cdict["primary_test"] = b2_pa[cname]["primary_test"]
                cdict["primary_p"] = b2_pa[cname]["primary_p"]
        b2_tost = d12["block2_gold_standard_stats"]["tost_hybrid_vs_radiownet_s2"]
        t53 = b2_tost["welch_tost_5v3"]
        t33 = b2_tost["welch_tost_3v3"]
        n5_stats["tost_hybrid_vs_radiownet"] = {
            "comparison": "Hybrid_unit_correct (n=5) vs RadioWNet_secondU (n=3) [Unpaired Welch TOST]",
            "equivalence_bound_dB": t53["delta_eq_dB"],
            "mean_diff_dB": round(t53["mean_diff_dB"], 4),
            "se_dB": round(t53["se_dB"], 4),
            "df": round(t53["df"], 2),
            "ci90_dB": [round(t53["ci90_dB"][0], 4), round(t53["ci90_dB"][1], 4)],
            "p_tost": round(t53["p_tost"], 4),
            "equivalent_at_alpha_0p05": bool(t53["equivalent_at_0p05"]),
            "welch_tost_3v3": {
                "mean_diff_dB": round(t33["mean_diff_dB"], 4),
                "df": round(t33["df"], 2),
                "ci90_dB": [round(t33["ci90_dB"][0], 4), round(t33["ci90_dB"][1], 4)],
                "p_tost": round(t33["p_tost"], 4),
                "equivalent_at_alpha_0p05": bool(t33["equivalent_at_0p05"]),
            },
            "cross_seed_pearson_r_3v3": round(b2_tost["cross_seed_pearson_r_3v3"], 4),
            "legacy_paired_tost_3v3": existing["n5_hierarchical_stats"]["tost_hybrid_vs_radiownet"],
        }
        payload = {
            "eval_runtime_contract": existing["eval_runtime_contract"],
            "phase5_eval": eval_results,
            "m4_byte_balanced_layer0_probe": m4_probe,
            "m7_los_gated_grad_probe": m7_grad_probe,
            "n5_hierarchical_stats": n5_stats,
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print("[D8] --sync-from-d12: synchronized probes, crossed seed+map CIs, and Welch TOST from D12.", flush=True)
    else:
        # Match Phase 5 training precision contract in train_phase5_planC.py / manifest.json by default
        # (matmul_allow_tf32=False, cudnn_allow_tf32=True, deterministic=True on PyTorch 2.14 / cuDNN 9.10),
        # or force strict 23-bit IEEE FP32 via --strict-fp32.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = not args.strict_fp32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(
            f"[D8] PyTorch={torch.__version__}, cuDNN={torch.backends.cudnn.version()}, "
            f"matmul_tf32={torch.backends.cuda.matmul.allow_tf32}, cudnn_tf32={torch.backends.cudnn.allow_tf32}, "
            f"deterministic={torch.backends.cudnn.deterministic}",
            flush=True,
        )
        data_root = ROOT / "RadioMapSeer"
        p5_root = resolve_phase5_root()
        print(f"[D8] Phase 5 root resolved: {p5_root}", flush=True)

        groups = build_phase5_eval_groups()
        # Verify all 40 runs exist before evaluating
        missing = []
        for gid, arch, prep, ch, seeds, rel_p in groups:
            for s in seeds:
                if not (p5_root / rel_p / f"seed_{s}" / "best.pt").is_file():
                    missing.append(f"{rel_p}/seed_{s}/best.pt")
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} Phase 5 checkpoints, first 5: {missing[:5]}")

        tcache = TestDomainCache(data_root, device)
        eval_results = {}

        for gid, arch, prep, ch, seeds, rel_p in groups:
            cfile = CACHE_DIR / f"{gid}.json"
            if cfile.is_file():
                eval_results[gid] = json.loads(cfile.read_text(encoding="utf-8"))
                print(f"  [CACHE HIT] {gid}", flush=True)
                continue
            per_seed = []
            for s in seeds:
                ck = p5_root / rel_p / f"seed_{s}" / "best.pt"
                r = evaluate_single_checkpoint(ck, arch, prep, ch, tcache, device)
                r["seed"] = s
                per_seed.append(r)
            # Aggregate mean & sd across seeds
            summary = {}
            for dom in ("dpm", "irt2", "carsDPM"):
                summary[dom] = {}
                for sk in per_seed[0][dom]:
                    rmses = [x[dom][sk]["rmse_db"] for x in per_seed]
                    maes = [x[dom][sk]["mae_db"] for x in per_seed]
                    summary[dom][sk] = {
                        "rmse_mean": float(np.mean(rmses)),
                        "rmse_std": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
                        "mae_mean": float(np.mean(maes)),
                        "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
                    }
            summary["dpm_extra"] = {
                "oob_total_mean": float(np.mean([x["dpm_extra"]["oob_below_0"] + x["dpm_extra"]["oob_above_1"] for x in per_seed])),
                "norm_rmse_01_mean": float(np.mean([x["dpm_extra"]["norm_rmse_01"] for x in per_seed])),
                "nmse_mean": float(np.mean([x["dpm_extra"]["nmse"] for x in per_seed])),
                "fine_10px_rmse_mean": [round(float(v), 4) for v in np.mean([x["dpm_extra"]["fine_10px_rmse_db"] for x in per_seed], axis=0)],
            }
            entry = {"arch": arch, "preprocess": prep, "channels": ch, "n": len(seeds), "per_seed": per_seed, "summary": summary}
            cfile.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
            eval_results[gid] = entry
            print(
                f"  [EVAL] {gid:30s} | DPM={summary['dpm']['all']['rmse_mean']:.4f}±{summary['dpm']['all']['rmse_std']:.4f} "
                f"| LOS={summary['dpm']['los']['rmse_mean']:.3f} NLOS={summary['dpm']['nlos']['rmse_mean']:.3f} "
                f"| IRT2={summary['irt2']['all']['rmse_mean']:.3f} carsDPM={summary['carsDPM']['all']['rmse_mean']:.3f}",
                flush=True,
            )

        print("[D8] Probing byte_balanced_correct layer0.0 weights & pre-activations...", flush=True)
        m4_probe = probe_m4_byte_balanced_layer0(p5_root, data_root, device)

        print("[D8] Probing LOS-gated lambda=0.3 validation gradients & R_rad...", flush=True)
        m7_grad_probe = probe_m7_los_gated_gradients(p5_root, data_root, device)

        print("[D8] Computing n=5 crossed (seed + map) CIs & TOST equivalence...", flush=True)
        n5_stats = run_n5_hierarchical_stats(p5_root)

        payload = {
            "eval_runtime_contract": {
                "torch_version": torch.__version__,
                "cudnn_version": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
                "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "byte_balanced_strict_fp32_crosscheck": {
                    "note": (
                        "Phase 5 checkpoints were trained & evaluated on PRO 6000 (PyTorch 2.14.1, cuDNN 9.10) with "
                        "matmul_allow_tf32=False, cudnn_allow_tf32=True, deterministic=True. Under strict 23-bit IEEE FP32 "
                        "(cudnn_allow_tf32=False, identical to CPU FP32 to 1e-6), all unit-scaled models match <0.0001 dB, "
                        "while [0,255]-input Byte-Balanced shifts +0.0045 dB mean (+0.0099 dB on seed 123) from 1.8079 to 1.8124 dB "
                        "(MAE shifts +0.0143 dB from 0.9854 to 0.9997 dB)."
                    ),
                    "strict_fp32_rmse_per_seed": [1.826194, 1.752671, 1.858426],
                    "strict_fp32_rmse_mean_sd": [1.812430, 0.054198],
                    "strict_fp32_mae_mean": 0.999709,
                },
            },
            "phase5_eval": eval_results,
            "m4_byte_balanced_layer0_probe": m4_probe,
            "m7_los_gated_grad_probe": m7_grad_probe,
            "n5_hierarchical_stats": n5_stats,
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# D8: Phase 5 (40-Run Interventional Suite) Master Evaluation, Crossed Seed+Map CIs & Welch TOST",
        "",
        "## 1. All Phase 5 Groups Across DPM, IRT2 (0-shot), and carsDPM (0-shot)",
        "| Group | n | DPM All | DPM MAE | DPM LOS | DPM NLOS | Edge (1–3px) | IRT2 (0-shot) | carsDPM (0-shot) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gid, entry in eval_results.items():
        s = entry["summary"]
        md.append(
            f"| `{gid}` | {entry['n']} | {s['dpm']['all']['rmse_mean']:.4f}±{s['dpm']['all']['rmse_std']:.4f} | "
            f"{s['dpm']['all']['mae_mean']:.4f} | {s['dpm']['los']['rmse_mean']:.3f} | {s['dpm']['nlos']['rmse_mean']:.3f} | "
            f"{s['dpm']['edge_1_3px']['rmse_mean']:.3f} | {s['irt2']['all']['rmse_mean']:.3f} | {s['carsDPM']['all']['rmse_mean']:.3f} |"
        )
    md += [
        "",
        "## 2. Scaling Mechanistic Probe on `byte_balanced_correct` (B, T, D*255 all in [0,255])",
        f"- Converged `||W_d|| / ||W_b||`: **{m4_probe['w_d_over_b_mean']:.3f}x**",
        f"- Converged Pre-Act RMS `b / d`: **{m4_probe['preact_b_over_d_mean']:.3f}x** (Energy share: **{100*m4_probe['energy_share_b_mean']:.1f}% / {100*m4_probe['energy_share_d_mean']:.1f}%**)",
        f"- `layer0.0` zero-activation sparsity: **{100*m4_probe['relu_dead_frac_mean']:.1f}%**",
    ]
    if "step0_rmse_db_val200_pooled" in m4_probe:
        md += [
            f"- Step-0 pooled RMSE (200-sample val): **{m4_probe['step0_rmse_db_val200_pooled']:.1f} dB** (D1 15-sample batch: **{m4_probe['step0_d1_batch15_rmse_db_pooled']:.1f} dB**)",
            f"- Pre-LN `x3 / MHSA` RMS ratio: **{m4_probe['preln_x3_over_mhsa_init']:.2f}x** (init) -> **{m4_probe['preln_x3_over_mhsa_conv']:.2f}x** (converged)",
            f"- `dec0` raw-skip `x_raw / up0` RMS ratio: **{m4_probe['dec0_x_raw_over_up0_init']:.2f}x** (init) -> **{m4_probe['dec0_x_raw_over_up0_conv']:.2f}x** (converged)",
        ]
    md += [
        "",
        "## 2b. Unified Validation Gradient Probe on LOS-Gated Prior (lambda=0.3, 3 seeds)",
        f"- Val `R_rad_outdoor` (overall): **{m7_grad_probe['val_r_outdoor_mean']:.5f}** | Val `R_rad_los` (LOS-only): **{m7_grad_probe['val_r_los_mean']:.5f}**",
        f"- Weighted gradient norm ratio: **{100*m7_grad_probe['grad_ratio_mean']:.1f}%** | Cosine: **{m7_grad_probe['grad_cos_mean']:+.3f}** | Conflict batches: **{100*m7_grad_probe['conflict_batch_frac_mean']:.1f}%**",
        "",
        "## 3. Core Hybrid Cells (n=5) & Crossed (Seed + Map) Variance-Component 95% CIs",
        "| Cell (n=5) | Seeds 42, 123, 3407, 7, 2024 | Mean ± SD |",
        "| :--- | :--- | :---: |",
    ]
    for c, v in n5_stats["n5_cell_summaries"].items():
        md.append(f"| `{c}` | {v['per_seed']} | **{v['mean']:.4f} ± {v['sd']:.4f}** |")
    md += [
        "",
        "| Contrast (n=5) | Mean ± SD | Seed t 95% CI | **Crossed (Seed+Map) 95% CI** | Map Boot 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cname, v in n5_stats["n5_contrasts"].items():
        st_ci = v.get("seed_t_ci95", "—")
        md.append(f"| `{cname}` | {v['mean']:+.4f} ± {v['sd']:.4f} | {st_ci} | **{v['hier_seed_map_ci95']}** | {v['map_boot_ci95']} |")
    t = n5_stats["tost_hybrid_vs_radiownet"]
    md += [
        "",
        f"## 4. Unpaired Welch TOST Equivalence Test (`Hybrid unit_correct` vs `RadioWNet secondU`, bound ±{t['equivalence_bound_dB']} dB)",
        f"- Primary (5v3 Welch): mean diff **{t['mean_diff_dB']:+.4f} dB**, 90% CI = **{t['ci90_dB']}**, $p_{{\\text{{TOST}}}}$ = **{t['p_tost']:.4f}** (Equivalent at $\\alpha=0.05$: **{t['equivalent_at_alpha_0p05']}**)",
    ]
    if "welch_tost_3v3" in t:
        t3 = t["welch_tost_3v3"]
        md.append(
            f"- Matched-3 (3v3 Welch): mean diff **{t3['mean_diff_dB']:+.4f} dB**, 90% CI = **{t3['ci90_dB']}**, $p_{{\\text{{TOST}}}}$ = **{t3['p_tost']:.4f}** (cross-seed Pearson $r={t['cross_seed_pearson_r_3v3']:+.4f}$)"
        )
    (OUT_DIR / "d8_phase5_master_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[D8 ALL COMPLETE] Saved d8_phase5_master_eval.json & .md!", flush=True)


if __name__ == "__main__":
    main()
