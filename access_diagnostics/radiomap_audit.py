"""Pre-Training Geometric, Scale, Spatial-Grounding, and Prior Audit Suite (D5).

Single-source-of-truth implementation of the five-check pre-training audit suite
(C1-C5) for radio-map prediction pipelines:
  - C1: Numerical finiteness, valid one-hot Tx mask, Tx-sensitivity, and geometric
        consistency in either strict canonical /362 EDT mode ("strict_edt") or
        general monotonic-channel mode ("general_monotonic", supporting linear EDT,
        log-distance, FSPL, sqrt(d), etc.).
  - C2: Cross-channel dynamic-range parity, unit-range check relative to [0, 1]
        targets, binary mask upper-bound check ([0, 1.05]), and negative-value check.
  - C3: Target finiteness and [0, 1] calibration check.
  - C4: Declarative architectural spatial-grounding check (analytic encoder RF vs
        grid width, global attention, positional encoding, and coordinate inputs).
  - C5: Ground-truth radial monotonicity prior compatibility pre-check using a
        canonical pure 3-pixel outdoor finite-difference stencil (free of
        wall-crossing artifacts), alongside anchor-only comparison metrics.

Outputs:
  access_diagnostics/outputs/d5_audit_report.json
  access_diagnostics/outputs/d5_audit_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(ROOT / "access_experiments" / "baselines"))

from common import ControlledRadioMapDataset, DISTANCE_SCALE  # noqa: E402
from models import BaselineDataset  # noqa: E402
from protocol import UPSTREAM_AST_SHA256, UPSTREAM_COMMIT, verify_upstream_source  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"

H = W = 256
YS, XS = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
GRID_DIAGONAL_PX = math.sqrt((H - 1) ** 2 + (W - 1) ** 2)

SHALLOW_ENCODER_SPEC: List[Tuple[str, int, int]] = [
    ("l0_c", 3, 1), ("l0_p", 2, 2),
    ("l1_c", 3, 1), ("l1_p", 2, 2),
    ("l2_c", 3, 1), ("l2_p", 2, 2),
    ("l3_c", 3, 1), ("l3_p", 2, 2),
]

RADIOWNET_ENCODER_SPEC: List[Tuple[str, int, int]] = [
    ("l00_c", 3, 1),
    ("l0_c", 5, 1), ("l0_p", 2, 2),
    ("l1_c", 5, 1), ("l1_p", 2, 2),
    ("l10_c", 5, 1),
    ("l2_c", 5, 1), ("l2_p", 2, 2),
    ("l20_c", 3, 1),
    ("l3_c", 5, 1), ("l3_p", 2, 2),
    ("l4_c", 5, 1), ("l4_p", 2, 2),
    ("l5_c", 5, 1), ("l5_p", 2, 2),
]

_DISTANCE_MODE_ALIASES = {
    "strict_edt": "strict_edt",
    "linear_edt": "strict_edt",
    "general_monotonic": "general_monotonic",
    "radial_monotonic": "general_monotonic",
    "none": "none",
}


def normalize_distance_mode(distance_mode: str) -> str:
    """Normalize distance-check mode names to canonical identifiers."""
    key = str(distance_mode).strip().lower()
    if key not in _DISTANCE_MODE_ALIASES:
        valid = ", ".join(sorted(_DISTANCE_MODE_ALIASES))
        raise ValueError(f"Unknown distance_mode '{distance_mode}'. Valid options: {valid}")
    return _DISTANCE_MODE_ALIASES[key]


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def compute_encoder_receptive_field(conv_pool_spec: Sequence[Tuple[str, int, int]]) -> Dict[str, int]:
    """Analytically compute theoretical encoder receptive field and output stride."""
    rf, stride = 1, 1
    for _, kernel, s in conv_pool_spec:
        rf = rf + (kernel - 1) * stride
        stride = stride * s
    return {"receptive_field_px": rf, "bottleneck_stride": stride}


def _to_numpy(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def audit_sample_pairs(
    sample_fn: Callable[[int, int], Tuple[np.ndarray, np.ndarray]],
    n_pairs: int = 16,
    has_distance_channel: bool = True,
    distance_mode: str = "strict_edt",
    distance_channel_idx: int = 2,
    tx_channel_idx: int = 1,
    building_channel_idx: int = 0,
    scale_ratio_threshold: float = 10.0,
    mask_upper_bound: float = 1.05,
) -> Dict[str, object]:
    """Unified C1-C3 pre-training audit engine over paired (same-map, two-Tx) samples.

    Supports both:
      - distance_mode="strict_edt" (canonical /362.0 linear EDT contract)
      - distance_mode="general_monotonic" (linear EDT, log-distance, FSPL, sqrt(d), etc.)
      - distance_mode="none" (when has_distance_channel=False)
    """
    dmode = "none" if not has_distance_channel else normalize_distance_mode(distance_mode)

    ch_maxes: Optional[np.ndarray] = None
    ch_mins: Optional[np.ndarray] = None
    ch_rms_sq: Optional[np.ndarray] = None
    has_nonfinite = False
    target_nonfinite = False
    invalid_tx_count = 0

    tx_diffs: List[float] = []
    zero_seed_errors: List[float] = []
    tx_min_errs: List[float] = []
    analytic_errs: List[float] = []
    radial_corr_list: List[float] = []
    target_min, target_max = float("inf"), float("-inf")
    n_checked = 0

    ys_cache: Optional[np.ndarray] = None
    xs_cache: Optional[np.ndarray] = None
    grid_h = grid_w = H

    for pair_idx in range(n_pairs):
        xa_raw, ya_raw = sample_fn(pair_idx, 0)
        xb_raw, yb_raw = sample_fn(pair_idx, 1)
        xa = _to_numpy(xa_raw)
        ya = _to_numpy(ya_raw)
        xb = _to_numpy(xb_raw)
        yb = _to_numpy(yb_raw)

        if ys_cache is None:
            grid_h, grid_w = int(xa.shape[-2]), int(xa.shape[-1])
            if grid_h == H and grid_w == W:
                ys_cache, xs_cache = YS, XS
            else:
                ys_cache, xs_cache = np.meshgrid(
                    np.arange(grid_h, dtype=np.float64),
                    np.arange(grid_w, dtype=np.float64),
                    indexing="ij",
                )

        if ch_maxes is None:
            n_ch = int(xa.shape[0])
            ch_maxes = np.zeros(n_ch, dtype=np.float64)
            ch_mins = np.full(n_ch, np.inf, dtype=np.float64)
            ch_rms_sq = np.zeros(n_ch, dtype=np.float64)

        for arr, tgt in ((xa, ya), (xb, yb)):
            if not np.isfinite(arr).all():
                has_nonfinite = True
            if not np.isfinite(tgt).all():
                target_nonfinite = True

            arr_clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            tgt_clean = np.nan_to_num(tgt, nan=0.0, posinf=0.0, neginf=0.0)

            for c in range(arr.shape[0]):
                ch_maxes[c] = max(ch_maxes[c], float(np.max(np.abs(arr_clean[c]))))
                ch_mins[c] = min(ch_mins[c], float(np.min(arr_clean[c])))
                ch_rms_sq[c] += float(np.mean(np.square(arr_clean[c].astype(np.float64))))
            target_min = min(target_min, float(tgt_clean.min()))
            target_max = max(target_max, float(tgt_clean.max()))
            n_checked += 1

            # Verify valid non-empty single-pixel one-hot Tx mask on all finite Tx inputs
            tx = arr[tx_channel_idx]
            if np.isfinite(tx).all():
                nz = np.argwhere(tx > 0)
                if len(nz) != 1:
                    invalid_tx_count += 1

        if has_distance_channel:
            da, db = xa[distance_channel_idx], xb[distance_channel_idx]
            if np.isfinite(da).all() and np.isfinite(db).all():
                tx_diffs.append(float(np.max(np.abs(da - db))))
                for arr in (xa, xb):
                    tx = arr[tx_channel_idx]
                    dist = arr[distance_channel_idx]
                    if not (np.isfinite(tx).all() and np.isfinite(dist).all()):
                        continue
                    nz = np.argwhere(tx > 0)
                    if len(nz) != 1:
                        continue
                    r_tx, c_tx = int(nz[0, 0]), int(nz[0, 1])
                    d_true = np.sqrt((ys_cache - r_tx) ** 2 + (xs_cache - c_tx) ** 2)
                    d_at_tx = float(dist[r_tx, c_tx])
                    d_min = float(dist.min())
                    zero_seed_errors.append(abs(d_at_tx))
                    tx_min_errs.append(abs(d_at_tx - d_min))
                    if float(np.std(dist)) > 1e-8:
                        corr = float(np.corrcoef(dist.ravel(), d_true.ravel())[0, 1])
                        radial_corr_list.append(corr)
                    if dmode == "strict_edt":
                        expected = d_true / DISTANCE_SCALE
                        analytic_errs.append(float(np.max(np.abs(dist - expected))))

    assert ch_maxes is not None and ch_mins is not None and ch_rms_sq is not None
    ch_rms = np.sqrt(ch_rms_sq / max(n_checked, 1))
    nonzero_maxes = [float(m) for m in ch_maxes if m > 0.0]
    peak_scale_ratio = float(max(nonzero_maxes) / min(nonzero_maxes)) if len(nonzero_maxes) >= 2 else 1.0
    nonzero_rms = [float(r) for r in ch_rms if r > 0.0]
    rms_scale_ratio = float(max(nonzero_rms) / min(nonzero_rms)) if len(nonzero_rms) >= 2 else 1.0
    bd_peak_ratio = (
        float(ch_maxes[building_channel_idx] / ch_maxes[distance_channel_idx])
        if (has_distance_channel and ch_maxes[distance_channel_idx] > 0.0)
        else None
    )
    bd_rms_ratio = (
        float(ch_rms[building_channel_idx] / ch_rms[distance_channel_idx])
        if (has_distance_channel and ch_rms[distance_channel_idx] > 0.0)
        else None
    )

    # --- Check 1: Numerical validity, Tx-mask integrity & Tx-aligned geometry ---
    c1_flags: List[str] = []
    c1_warnings: List[str] = []
    if has_nonfinite:
        c1_flags.append("C1_NONFINITE_INPUT")
    if invalid_tx_count > 0:
        c1_flags.append("C1_INVALID_TX_MASK")
    if has_distance_channel:
        if (not has_nonfinite) and float(ch_maxes[distance_channel_idx]) == 0.0:
            c1_warnings.append("C1_ALL_ZERO_DISTANCE")
        elif tx_diffs and max(tx_diffs) < 1e-6:
            c1_flags.append("C1_TX_INDEPENDENT_DISTANCE")
        elif tx_diffs:
            if radial_corr_list and min(radial_corr_list) < 0.85:
                c1_flags.append("C1_NON_MONOTONIC_OR_INVERTED_GEOMETRY")
            if tx_min_errs and max(tx_min_errs) > 1e-4:
                c1_flags.append("C1_TX_ZERO_SEED_MISALIGNED")
            if dmode == "strict_edt" and analytic_errs and max(analytic_errs) > 1e-3:
                c1_flags.append("C1_ANALYTIC_EDT_MISMATCH")
            if float(ch_mins[distance_channel_idx]) < -1e-6 or float(ch_maxes[distance_channel_idx]) > 1.05:
                if float(ch_maxes[distance_channel_idx]) <= 2.0:
                    c1_flags.append("C1_DISTANCE_NORM_OUT_OF_RANGE")

    max_tx_change = float(max(tx_diffs)) if tx_diffs else None
    max_seed_err = float(max(zero_seed_errors)) if zero_seed_errors else None
    max_tx_min_err = float(max(tx_min_errs)) if tx_min_errs else None
    max_ana_err = float(max(analytic_errs)) if analytic_errs else None
    min_radial_corr = float(min(radial_corr_list)) if radial_corr_list else None

    if "C1_NONFINITE_INPUT" in c1_flags:
        geom_status = "FAIL (NONFINITE_INPUT)"
        geom_detail = "Non-finite (NaN or Inf) values detected in input tensor(s)."
    elif "C1_INVALID_TX_MASK" in c1_flags:
        geom_status = "FAIL (INVALID_TX_MASK)"
        geom_detail = f"Invalid Tx indicator mask (expected 1 nonzero pixel per sample; failed on {invalid_tx_count}/{n_checked} samples)."
    elif "C1_TX_INDEPENDENT_DISTANCE" in c1_flags:
        geom_status = "FAIL (TX_INDEPENDENT)"
        geom_detail = (
            f"Distance field is invariant to Tx relocation (max |d_a - d_b| = {max_tx_change:.2e}) "
            f"with max Tx-min error {max_tx_min_err if max_tx_min_err is not None else float('nan'):.4f}."
        )
    elif c1_flags:
        geom_status = "FAIL (MISALIGNED)"
        geom_detail = (
            f"Geometry check failed ({', '.join(c1_flags)}); min radial corr={min_radial_corr}, "
            f"max Tx-min err={max_tx_min_err}, max analytic err={max_ana_err}."
        )
    elif "C1_ALL_ZERO_DISTANCE" in c1_warnings:
        geom_status = "WARN (ALL_ZERO)"
        geom_detail = "Distance channel is identically zero across all tested samples."
    elif not has_distance_channel:
        geom_status = "N/A (2-ch no distance)"
        geom_detail = "Canonical 2-channel input omits explicit distance channel (finite values & one-hot Tx verified)."
    else:
        geom_status = "PASS"
        if dmode == "strict_edt":
            geom_detail = (
                f"Strict /362 EDT verified: Tx-sensitive (max diff={max_tx_change:.3f}), "
                f"zero at Tx (err={max_seed_err:.1e}), analytic err={max_ana_err:.1e}."
            )
        else:
            geom_detail = (
                f"General monotonic distance verified: Tx-sensitive (max diff={max_tx_change:.3f}), "
                f"min radial corr={min_radial_corr:.4f}, Tx-min err={max_tx_min_err:.1e}."
            )

    # --- Check 2: Dynamic-range parity, unit range, mask upper bound & sign ---
    c2_flags: List[str] = []
    if peak_scale_ratio > scale_ratio_threshold:
        c2_flags.append("C2_CROSS_CHANNEL_SCALE_DISPARITY")
    if any(float(m) > 2.0 for m in ch_maxes):
        c2_flags.append("C2_UNNORMALIZED_BYTE_INPUT")
    elif (
        float(ch_maxes[building_channel_idx]) > mask_upper_bound
        or float(ch_maxes[tx_channel_idx]) > mask_upper_bound
    ):
        c2_flags.append("C2_MASK_EXCEEDS_UNIT_BOUND")
    if any(float(mn) < -1e-6 for mn in ch_mins):
        c2_flags.append("C2_NEGATIVE_MASK_OR_OVERFLOW")

    if "C2_CROSS_CHANNEL_SCALE_DISPARITY" in c2_flags:
        scale_status = "FAIL (SCALE_DISPARITY)"
        scale_detail = (
            f"Cross-channel peak ratio {peak_scale_ratio:.1f}x exceeds {scale_ratio_threshold:.0f}x threshold "
            f"(maxes={np.round(ch_maxes, 3).tolist()})."
        )
    elif "C2_UNNORMALIZED_BYTE_INPUT" in c2_flags:
        scale_status = "FAIL (UNNORMALIZED_BYTE)"
        scale_detail = (
            f"Unnormalized byte-scale input channels (maxes={np.round(ch_maxes, 3).tolist()}, "
            f"peak ratio={peak_scale_ratio:.2f}x) relative to unit [0, 1] target."
        )
    elif "C2_MASK_EXCEEDS_UNIT_BOUND" in c2_flags:
        scale_status = "FAIL (MASK_EXCEEDS_UNIT_BOUND)"
        scale_detail = (
            f"Binary building/Tx mask exceeds [0, {mask_upper_bound:.2f}] bound "
            f"(maxes={np.round(ch_maxes, 3).tolist()})."
        )
    elif "C2_NEGATIVE_MASK_OR_OVERFLOW" in c2_flags:
        scale_status = "FAIL (NEGATIVE_MASK_OR_OVERFLOW)"
        scale_detail = f"Negative input channel values detected (mins={np.round(ch_mins, 4).tolist()})."
    else:
        scale_status = "PASS"
        scale_detail = f"Unit-scaled channels (maxes={np.round(ch_maxes, 3).tolist()}, peak ratio={peak_scale_ratio:.2f}x)."

    # --- Check 3: Target finiteness & [0, 1] calibration ---
    c3_flags: List[str] = []
    if target_nonfinite or target_min < -1e-6 or target_max > 1.0 + 1e-6:
        c3_flags.append("C3_TARGET_OUT_OF_UNIT_RANGE")
        target_status = "FAIL (NONFINITE_TARGET)" if target_nonfinite else "FAIL (TARGET_OUT_OF_UNIT_RANGE)"
    else:
        target_status = "PASS"

    all_flags = sorted(set(c1_flags + c2_flags + c3_flags))
    all_warnings = sorted(set(c1_warnings))

    return {
        "check1_geometry": {
            "status": geom_status,
            "detail": geom_detail,
            "distance_mode": dmode,
            "has_nonfinite_input": has_nonfinite,
            "invalid_tx_samples": invalid_tx_count,
            "max_tx_relocation_diff": max_tx_change,
            "max_tx_zero_seed_error": max_seed_err,
            "max_tx_min_error": max_tx_min_err,
            "min_radial_corr": min_radial_corr,
            "max_analytic_edt_error": max_ana_err,
            "grid_diagonal_px": math.sqrt((grid_h - 1) ** 2 + (grid_w - 1) ** 2),
            "flags": sorted(set(c1_flags)),
            "warnings": sorted(set(c1_warnings)),
        },
        "check2_scale": {
            "status": scale_status,
            "detail": scale_detail,
            "channel_max": [float(v) for v in ch_maxes],
            "channel_min": [float(v) for v in ch_mins],
            "channel_rms": [float(v) for v in ch_rms],
            "peak_scale_ratio": peak_scale_ratio,
            "bd_peak_ratio": bd_peak_ratio,
            "bd_rms_ratio": bd_rms_ratio,
            "rms_scale_ratio": rms_scale_ratio,
            "mask_upper_bound": mask_upper_bound,
            "flags": sorted(set(c2_flags)),
        },
        "check3_target": {
            "status": target_status,
            "has_nonfinite_target": target_nonfinite,
            "target_min": target_min,
            "target_max": target_max,
            "flags": sorted(set(c3_flags)),
        },
        "flags": all_flags,
        "warnings": all_warnings,
        "flagged": len(all_flags) > 0,
    }


def audit_dataset_geometry_and_scale(
    dataset,
    has_distance_channel: bool,
    distance_channel_idx: int = 2,
    tx_channel_idx: int = 1,
    building_channel_idx: int = 0,
    n_pairs: int = 16,
    scale_ratio_threshold: float = 10.0,
    distance_mode: str = "strict_edt",
    mask_upper_bound: float = 1.05,
    tx_pair: Tuple[int, int] = (0, 40),
    map_start: int = 0,
) -> Dict[str, object]:
    """Run unified C1-C3 checks directly on a PyTorch Dataset returning (x, y, ...)."""
    avail_maps = len(dataset.map_ids) - map_start
    actual_n_pairs = max(0, min(n_pairs, avail_maps))
    tx_a, tx_b = int(tx_pair[0]), int(tx_pair[1])

    def _sample_fn(pair_idx: int, which: int) -> Tuple[np.ndarray, np.ndarray]:
        map_offset = map_start + pair_idx
        tx_idx = tx_a if which == 0 else tx_b
        idx = map_offset * dataset.num_tx + tx_idx
        x, y = dataset[idx][0], dataset[idx][1]
        return _to_numpy(x), _to_numpy(y)

    result = audit_sample_pairs(
        sample_fn=_sample_fn,
        n_pairs=actual_n_pairs,
        has_distance_channel=has_distance_channel,
        distance_mode=distance_mode,
        distance_channel_idx=distance_channel_idx,
        tx_channel_idx=tx_channel_idx,
        building_channel_idx=building_channel_idx,
        scale_ratio_threshold=scale_ratio_threshold,
        mask_upper_bound=mask_upper_bound,
    )
    result["audited_slice_indices"] = list(range(map_start, map_start + actual_n_pairs))
    result["audited_map_ids"] = [int(m) for m in dataset.map_ids[map_start : map_start + actual_n_pairs]]
    result["audited_tx_pair"] = [tx_a, tx_b]
    return result


def audit_spatial_grounding(
    name: str,
    encoder_spec: Sequence[Tuple[str, int, int]],
    has_global_attention: bool,
    has_positional_encoding: bool,
    has_explicit_coord_or_dist: bool,
    grid_size: int = 256,
) -> Dict[str, object]:
    """Check 4: Declarative architectural spatial-grounding check (RF vs attention PE / coordinates)."""
    rf_info = compute_encoder_receptive_field(encoder_spec)
    rf = rf_info["receptive_field_px"]
    full_coverage = rf >= grid_size
    c4_flags: List[str] = []
    c4_warnings: List[str] = []

    if full_coverage:
        status = "PASS (FULL_RF)"
        detail = f"Encoder bottleneck RF ({rf} px) spans grid ({grid_size} px); explicit coordinates optional."
    elif has_global_attention and not has_positional_encoding and not has_explicit_coord_or_dist:
        status = "FAIL (UNGROUNDED_ATTENTION)"
        c4_flags.append("C4_UNGROUNDED_ATTENTION")
        detail = (
            f"Shallow encoder RF ({rf} px < {grid_size} px) paired with PE-free permutation-equivariant "
            f"self-attention and no explicit spatial coordinate/distance input."
        )
    elif has_global_attention and not has_positional_encoding and has_explicit_coord_or_dist:
        status = "WARN (INPUT_DEPENDENT_GROUNDING)"
        c4_warnings.append("C4_INPUT_DEPENDENT_GROUNDING")
        detail = (
            f"Shallow encoder RF ({rf} px < {grid_size} px) with PE-free attention relies on input channel "
            f"for spatial grounding; vulnerable to silent failure if distance channel is corrupted."
        )
    elif not has_global_attention and not full_coverage:
        status = "WARN (SUB_GLOBAL_RF)"
        c4_warnings.append("C4_SUB_GLOBAL_RF")
        detail = f"Pure local CNN encoder RF ({rf} px < {grid_size} px) cannot observe distant Tx/obstacles without explicit distance."
    else:
        status = "PASS (PE_GROUNDED)"
        detail = f"Global attention carries explicit positional encoding (RF={rf} px)."

    return {
        "model": name,
        "status": status,
        "detail": detail,
        "encoder_rf_px": rf,
        "bottleneck_stride": rf_info["bottleneck_stride"],
        "has_global_attention": has_global_attention,
        "has_positional_encoding": has_positional_encoding,
        "has_explicit_coord_or_dist": has_explicit_coord_or_dist,
        "flags": c4_flags,
        "warnings": c4_warnings,
    }


def audit_pipeline(
    sample_fn: Callable[[int, int], Tuple[np.ndarray, np.ndarray]],
    n_pairs: int,
    has_distance_channel: bool,
    distance_mode: str,
    encoder_spec: Sequence[Tuple[str, int, int]],
    has_global_attention: bool,
    has_positional_encoding: bool,
    scale_ratio_threshold: float = 10.0,
    mask_upper_bound: float = 1.05,
    pipeline_name: str = "pipeline",
    distance_channel_idx: int = 2,
    tx_channel_idx: int = 1,
    building_channel_idx: int = 0,
    grid_size: int = 256,
) -> Dict[str, object]:
    """Unified C1-C4 pre-training audit over sample pairs + declarative architecture spec."""
    data_res = audit_sample_pairs(
        sample_fn=sample_fn,
        n_pairs=n_pairs,
        has_distance_channel=has_distance_channel,
        distance_mode=distance_mode,
        distance_channel_idx=distance_channel_idx,
        tx_channel_idx=tx_channel_idx,
        building_channel_idx=building_channel_idx,
        scale_ratio_threshold=scale_ratio_threshold,
        mask_upper_bound=mask_upper_bound,
    )
    ch_maxes = data_res["check2_scale"]["channel_max"]
    has_coord = has_distance_channel and (float(ch_maxes[distance_channel_idx]) > 0.0)
    arch_res = audit_spatial_grounding(
        name=pipeline_name,
        encoder_spec=encoder_spec,
        has_global_attention=has_global_attention,
        has_positional_encoding=has_positional_encoding,
        has_explicit_coord_or_dist=has_coord,
        grid_size=grid_size,
    )
    # In mutation/pipeline summary flags, only C4_UNGROUNDED_ATTENTION is a hard flag;
    # C4_INPUT_DEPENDENT_GROUNDING and C4_SUB_GLOBAL_RF are advisory warnings.
    all_flags = sorted(set(data_res["flags"] + arch_res["flags"]))
    all_warnings = sorted(set(data_res["warnings"] + [w for w in arch_res["warnings"] if w != "C4_SUB_GLOBAL_RF"]))
    c1 = data_res["check1_geometry"]
    c2 = data_res["check2_scale"]
    return {
        "flags": all_flags,
        "warnings": all_warnings,
        "flagged": len(all_flags) > 0,
        "peak_ratio": round(float(c2["peak_scale_ratio"]), 3),
        "bd_peak_ratio": round(float(c2["bd_peak_ratio"]), 3) if c2["bd_peak_ratio"] is not None else None,
        "channel_max": [round(float(v), 4) for v in c2["channel_max"]],
        "min_radial_corr": round(float(c1["min_radial_corr"]), 4) if c1["min_radial_corr"] is not None else None,
        "max_tx_min_err": round(float(c1["max_tx_min_error"]), 5) if c1["max_tx_min_error"] is not None else None,
        "max_analytic_err": round(float(c1["max_analytic_edt_error"]), 5) if c1["max_analytic_edt_error"] is not None else None,
        "encoder_rf_px": arch_res["encoder_rf_px"],
        "check1_geometry": c1,
        "check2_scale": c2,
        "check3_target": data_res["check3_target"],
        "check4_spatial_grounding": arch_res,
    }


def audit_gt_prior_compatibility(
    data_root: Path,
    n_samples: int = 200,
) -> Dict[str, object]:
    """Check 5: Pre-training ground-truth compatibility audit for radial monotonicity prior.

    Uses exact strided sampling (stride = len(ds) // n_samples = 40 for 200 DPM val samples).
    Canonical primary metrics use the pure 3-pixel outdoor stencil
    (b[r,c]<0.5 & b[r,c+1]<0.5 & b[r+1,c]<0.5) so forward finite differences never cross
    building walls; legacy anchor-only stencil metrics (b[r,c]<0.5) are archived alongside
    for transparent comparison of wall-crossing boundary artifacts.
    """
    ds = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")
    stride = max(len(ds) // n_samples, 1)
    idxs = list(range(0, len(ds), stride))[:n_samples]

    acc = {
        "pure_3px": {"out": 0, "flat0": 0, "viol_any": 0, "viol_gt1q": 0, "r_sum": 0.0},
        "anchor_only": {"out": 0, "flat0": 0, "viol_any": 0, "viol_gt1q": 0, "r_sum": 0.0},
    }
    eps = 1e-8
    q_step_norm = (100.0 / 255.0) / 80.0  # 1 PNG quantization step in [0,1] target units (~0.004902)
    audited_map_ids = set()

    for i in idxs:
        x, y, _, mid, _ = ds[int(i)]
        audited_map_ids.add(int(mid))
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
        bw = np.exp(-10.0 * np.sqrt(dx_b ** 2 + dy_b ** 2 + eps))

        out_anchor = b[:-1, :-1] < 0.5
        out_3px = out_anchor & (b[:-1, 1:] < 0.5) & (b[1:, :-1] < 0.5)
        all_zero_stencil = (yt[:-1, :-1] == 0.0) & (yt[:-1, 1:] == 0.0) & (yt[1:, :-1] == 0.0)

        for key, mask in (("pure_3px", out_3px), ("anchor_only", out_anchor)):
            is_flat0 = mask & all_zero_stencil
            acc[key]["out"] += int(mask.sum())
            acc[key]["flat0"] += int(is_flat0.sum())
            acc[key]["viol_any"] += int((mask & (proj > 0.0)).sum())
            acc[key]["viol_gt1q"] += int((mask & (~is_flat0) & (proj > q_step_norm)).sum())
            w = mask.astype(np.float64) * bw
            acc[key]["r_sum"] += float(np.sum(w * np.maximum(proj, 0.0)) / max(float(np.sum(w)), 1.0))

    def _summarize(bucket: Dict[str, float]) -> Dict[str, float]:
        tot = max(int(bucket["out"]), 1)
        f0 = int(bucket["flat0"])
        nf = max(tot - f0, 1)
        return {
            "outdoor_edges": int(bucket["out"]),
            "flat_zero_frac": float(f0 / tot),
            "gt_mean_regularizer_value": float(bucket["r_sum"] / max(len(idxs), 1)),
            "gt_outdoor_violation_frac": float(bucket["viol_any"] / tot),
            "gt_outdoor_gt1q_all_frac": float(bucket["viol_gt1q"] / tot),
            "gt_outdoor_gt1q_nonflat_frac": float(bucket["viol_gt1q"] / nf),
        }

    pure = _summarize(acc["pure_3px"])
    anc = _summarize(acc["anchor_only"])
    wall_artifact_gt1q_share = (
        float((acc["anchor_only"]["viol_gt1q"] - acc["pure_3px"]["viol_gt1q"]) / max(acc["anchor_only"]["viol_gt1q"], 1))
    )
    status = "WARN (NONZERO_GT_VIOLATION)" if pure["gt_outdoor_violation_frac"] > 0.05 else "PASS"

    return {
        "prior": "radial_unit_outdoor",
        "stencil_mode": "pure_3px_outdoor",
        "status": status,
        "val_samples_checked": len(idxs),
        "unique_val_maps_checked": len(audited_map_ids),
        "stride": stride,
        # Canonical pure 3-pixel outdoor stencil metrics
        **pure,
        # Anchor-only comparison & quantified wall-crossing artifact share
        "anchor_only_comparison": anc,
        "wall_crossing_artifact_gt1q_share": wall_artifact_gt1q_share,
        "detail": (
            f"Canonical pure 3-px outdoor stencil: GT DPM violates outward radial monotonicity on "
            f"{100*pure['gt_outdoor_violation_frac']:.2f}% of all pure-outdoor stencils "
            f"({100*pure['flat_zero_frac']:.1f}% flat-zero shadow floor; "
            f"{100*pure['gt_outdoor_gt1q_nonflat_frac']:.2f}% of non-flat pure-outdoor stencils exceeding 1 PNG step, "
            f"0.392 dB/px; mean R_rad(y_GT)={pure['gt_mean_regularizer_value']:.5f}). "
            f"Anchor-only stencil inflates >1q non-flat violations to {100*anc['gt_outdoor_gt1q_nonflat_frac']:.2f}% "
            f"({100*wall_artifact_gt1q_share:.1f}% wall-crossing artifact share)."
        ),
    }


class _TransformedDataset:
    """Lightweight dataset view applying a deterministic input transform for live auditing."""

    def __init__(self, base_ds: ControlledRadioMapDataset, transform_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self.base_ds = base_ds
        self.transform_fn = transform_fn
        self.map_ids = base_ds.map_ids
        self.num_tx = base_ds.num_tx

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, index: int):
        x, y, idx, mid, tx_idx = self.base_ds[index]
        x_new = torch.from_numpy(self.transform_fn(x.numpy().copy()))
        return x_new, y, idx, mid, tx_idx


def compute_table1_peak_ratio_comparison(data_root: Path) -> Dict[str, object]:
    """Compute exact max(b)/max(d) and RMS(b)/RMS(d) ratios on BOTH consistent sample sets.

    1) Live 16-pair audit set (val slice 0..15, Tx 0 & 40 = 32 samples)
    2) Strided 400-sample validation set (np.linspace(0, 7999, 400, dtype=int))
    """
    ds_bb = ControlledRadioMapDataset(data_root, phase="val", preprocess="byte_buggy", split_mode="legacy")
    ds_bc = ControlledRadioMapDataset(data_root, phase="val", preprocess="byte_correct", split_mode="legacy")
    ds_ub = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_buggy", split_mode="legacy")
    ds_uc = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")

    def _to_byte_bal(x: np.ndarray) -> np.ndarray:
        return (x * 255.0).astype(np.float32)

    def _to_logdist(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        d_px = out[2] * DISTANCE_SCALE
        out[2] = (np.log1p(d_px) / math.log1p(DISTANCE_SCALE)).astype(np.float32)
        return out

    datasets = {
        "byte_buggy": ds_bb,
        "byte_correct": ds_bc,
        "byte_balanced_correct": _TransformedDataset(ds_uc, _to_byte_bal),
        "unit_buggy": ds_ub,
        "unit_correct": ds_uc,
        "unit_logdist": _TransformedDataset(ds_uc, _to_logdist),
    }

    idx_16pair = [m * ds_uc.num_tx + tx for m in range(16) for tx in (0, 40)]
    idx_400 = [int(i) for i in np.linspace(0, len(ds_uc) - 1, num=400, dtype=int)]

    def _eval_set(indices: List[int]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for name, ds in datasets.items():
            b_max = d_max = 0.0
            b_sq = d_sq = 0.0
            for idx in indices:
                x = ds[idx][0].numpy().astype(np.float64)
                b_max = max(b_max, float(x[0].max()))
                d_max = max(d_max, float(x[2].max()))
                b_sq += float(np.mean(x[0] ** 2))
                d_sq += float(np.mean(x[2] ** 2))
            b_rms = math.sqrt(b_sq / len(indices))
            d_rms = math.sqrt(d_sq / len(indices))
            out[name] = {
                "b_max": round(b_max, 4),
                "d_max": round(d_max, 4),
                "bd_peak_ratio": round(b_max / d_max, 3),
                "bd_rms_ratio": round(b_rms / d_rms, 3),
            }
        return out

    return {
        "live_16pair_val_slice_0_15_tx_0_40": {
            "n_samples": len(idx_16pair),
            "val_slice_indices": list(range(16)),
            "actual_map_ids": [int(m) for m in ds_uc.map_ids[:16]],
            "tx_pair": [0, 40],
            "metrics": _eval_set(idx_16pair),
        },
        "strided_400_val_samples": {
            "n_samples": len(idx_400),
            "metrics": _eval_set(idx_400),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the unified five-check pre-training audit suite (C1-C5) across live pipelines."
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "RadioMapSeer", help="Path to RadioMapSeer dataset.")
    parser.add_argument("--n-pairs", type=int, default=16, help="Number of validation map pairs for C1-C3.")
    parser.add_argument("--c5-samples", type=int, default=200, help="Number of strided DPM val samples for C5.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root
    verify_upstream_source()

    ds_uc = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")
    ds_byte_bal = _TransformedDataset(ds_uc, lambda x: (x * 255.0).astype(np.float32))
    ds_logdist = _TransformedDataset(
        ds_uc,
        lambda x: np.stack(
            [x[0], x[1], (np.log1p(x[2] * DISTANCE_SCALE) / math.log1p(DISTANCE_SCALE)).astype(np.float32)],
            axis=0,
        ),
    )

    pipelines = []

    # 1. Local HybridRadioUNet pipelines (including Byte-Bal.+Cor., Unit+Log-Dist, and 2D-PE)
    hybrid_specs = [
        ("HybridRadioUNet__byte_buggy", ControlledRadioMapDataset(data_root, phase="val", preprocess="byte_buggy", split_mode="legacy"), "strict_edt", False, True),
        ("HybridRadioUNet__byte_correct", ControlledRadioMapDataset(data_root, phase="val", preprocess="byte_correct", split_mode="legacy"), "strict_edt", False, True),
        ("HybridRadioUNet__byte_balanced_correct", ds_byte_bal, "general_monotonic", False, True),
        ("HybridRadioUNet__unit_buggy", ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_buggy", split_mode="legacy"), "strict_edt", False, True),
        ("HybridRadioUNet__unit_zero", ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_zero", split_mode="legacy"), "strict_edt", False, False),
        ("HybridRadioUNet__unit_correct", ds_uc, "strict_edt", False, True),
        ("HybridRadioUNet__unit_logdist", ds_logdist, "general_monotonic", False, True),
        ("HybridRadioUNet_2DPE__unit_correct", ds_uc, "strict_edt", True, True),
        ("HybridRadioUNet_2DPE__unit_zero", ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_zero", split_mode="legacy"), "strict_edt", True, False),
    ]
    for pid, ds, dmode, has_pe, has_coord in hybrid_specs:
        data_audit = audit_dataset_geometry_and_scale(ds, has_distance_channel=True, distance_mode=dmode, n_pairs=args.n_pairs)
        arch_audit = audit_spatial_grounding(
            name=pid,
            encoder_spec=SHALLOW_ENCODER_SPEC,
            has_global_attention=True,
            has_positional_encoding=has_pe,
            has_explicit_coord_or_dist=has_coord,
        )
        pipelines.append({
            "pipeline_id": pid,
            "origin": "Local hybrid pipeline",
            "channels": 3,
            **data_audit,
            "check4_spatial_grounding": arch_audit,
        })

    # 2. Local CNNOnly pipelines
    for cell in ("unit_zero", "unit_correct"):
        ds = ControlledRadioMapDataset(data_root, phase="val", preprocess=cell, split_mode="legacy")
        data_audit = audit_dataset_geometry_and_scale(ds, has_distance_channel=True, distance_mode="strict_edt", n_pairs=args.n_pairs)
        arch_audit = audit_spatial_grounding(
            name=f"CNNOnly ({cell})",
            encoder_spec=SHALLOW_ENCODER_SPEC,
            has_global_attention=False,
            has_positional_encoding=False,
            has_explicit_coord_or_dist=(cell == "unit_correct"),
        )
        pipelines.append({
            "pipeline_id": f"CNNOnly__{cell}",
            "origin": "Local CNN ablation",
            "channels": 3,
            **data_audit,
            "check4_spatial_grounding": arch_audit,
        })

    # 3. Independent Public Implementation: Upstream RadioWNet (2-ch unit, 2-ch byte stress, 3-ch cor/bug)
    arch_audit_up = audit_spatial_grounding(
        name="Upstream RadioWNet (full-RF)",
        encoder_spec=RADIOWNET_ENCODER_SPEC,
        has_global_attention=False,
        has_positional_encoding=False,
        has_explicit_coord_or_dist=False,
    )
    ds_up_unit = BaselineDataset(data_root, phase="val", preprocess="unit_zero", split_mode="legacy", channels=2)
    pipelines.append({
        "pipeline_id": "Upstream_RadioWNet__2ch_unit",
        "origin": f"Public upstream RadioUNet (commit {UPSTREAM_COMMIT[:8]}, AST SHA {UPSTREAM_AST_SHA256[:12]})",
        "channels": 2,
        **audit_dataset_geometry_and_scale(ds_up_unit, has_distance_channel=False, distance_mode="none", n_pairs=args.n_pairs),
        "check4_spatial_grounding": arch_audit_up,
    })

    ds_up_byte = BaselineDataset(data_root, phase="val", preprocess="byte_buggy", split_mode="legacy", channels=2)
    pipelines.append({
        "pipeline_id": "Upstream_RadioWNet__2ch_byte",
        "origin": "Public upstream RadioUNet under byte-scale stress test",
        "channels": 2,
        **audit_dataset_geometry_and_scale(ds_up_byte, has_distance_channel=False, distance_mode="none", n_pairs=args.n_pairs),
        "check4_spatial_grounding": arch_audit_up,
    })

    for cell in ("unit_correct", "unit_buggy"):
        ds_r3 = ControlledRadioMapDataset(data_root, phase="val", preprocess=cell, split_mode="legacy")
        pipelines.append({
            "pipeline_id": f"Upstream_RadioWNet__3ch_{cell}",
            "origin": "Upstream RadioWNet 3-ch extension",
            "channels": 3,
            **audit_dataset_geometry_and_scale(ds_r3, has_distance_channel=True, distance_mode="strict_edt", n_pairs=args.n_pairs),
            "check4_spatial_grounding": audit_spatial_grounding(
                name=f"Upstream RadioWNet 3-ch ({cell})",
                encoder_spec=RADIOWNET_ENCODER_SPEC,
                has_global_attention=False,
                has_positional_encoding=False,
                has_explicit_coord_or_dist=True,
            ),
        })

    prior_audit = audit_gt_prior_compatibility(data_root, n_samples=args.c5_samples)
    peak_ratio_comparison = compute_table1_peak_ratio_comparison(data_root)

    report = {
        "upstream_verified_commit": UPSTREAM_COMMIT,
        "upstream_ast_sha256": UPSTREAM_AST_SHA256,
        "audited_val_slice_indices": list(range(args.n_pairs)),
        "audited_actual_map_ids": [int(m) for m in ds_uc.map_ids[: args.n_pairs]],
        "audited_tx_pair": [0, 40],
        "pipelines": pipelines,
        "table1_peak_ratio_comparison": peak_ratio_comparison,
        "check5_gt_prior": prior_audit,
    }
    json_path = OUT_DIR / "d5_audit_report.json"
    md_path = OUT_DIR / "d5_audit_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# D5: Pre-Training Geometric, Scale, Spatial-Grounding & Prior Audit Report",
        "",
        f"Verified independent public implementation: `RonLevie/RadioUNet` commit `{UPSTREAM_COMMIT}` (AST SHA `{UPSTREAM_AST_SHA256[:16]}...`).",
        f"Live audit scope: validation slice indices `0..{args.n_pairs - 1}` -> actual RadioMapSeer map IDs `{report['audited_actual_map_ids']}`, Tx pair `(0, 40)`.",
        "",
        "| Pipeline | Origin | Ch | C1: Geometry / Tx-Align | C2: Channel Scale (b/d peak) | C3: Target | C4: Spatial Grounding (RF) |",
        "| --- | --- | :---: | --- | --- | :---: | --- |",
    ]
    for p in pipelines:
        bd_r = p["check2_scale"]["bd_peak_ratio"]
        ratio_txt = f" ({bd_r:.2f}x)" if bd_r is not None else ""
        lines.append(
            f"| `{p['pipeline_id']}` | {p['origin']} | {p['channels']} | "
            f"{p['check1_geometry']['status']} | {p['check2_scale']['status']}{ratio_txt} | "
            f"{p['check3_target']['status']} | {p['check4_spatial_grounding']['status']} ({p['check4_spatial_grounding']['encoder_rf_px']} px) |"
        )

    lines += [
        "",
        "## Consistent Peak Ratio Comparison (max(b)/max(d))",
        "| Condition | 16-Pair Live Audit (32 samples) | 400-Sample Strided Val (D1 set) |",
        "| :--- | :---: | :---: |",
    ]
    m16 = peak_ratio_comparison["live_16pair_val_slice_0_15_tx_0_40"]["metrics"]
    m400 = peak_ratio_comparison["strided_400_val_samples"]["metrics"]
    for key in m16:
        lines.append(
            f"| `{key}` | {m16[key]['bd_peak_ratio']:.2f}x (RMS {m16[key]['bd_rms_ratio']:.2f}x) | "
            f"{m400[key]['bd_peak_ratio']:.2f}x (RMS {m400[key]['bd_rms_ratio']:.2f}x) |"
        )

    anc = prior_audit["anchor_only_comparison"]
    lines += [
        "",
        "## C5: Ground-Truth Prior Compatibility Pre-Check (200 Strided DPM Val Samples)",
        f"- **Status**: **{prior_audit['status']}**",
        f"- **Canonical pure 3-px outdoor stencil**: raw viol `{100*prior_audit['gt_outdoor_violation_frac']:.2f}%`, "
        f"flat-zero `{100*prior_audit['flat_zero_frac']:.1f}%`, "
        f">1q non-flat `{100*prior_audit['gt_outdoor_gt1q_nonflat_frac']:.2f}%` "
        f"(all-outdoor `{100*prior_audit['gt_outdoor_gt1q_all_frac']:.2f}%`), "
        f"mean R_rad `{prior_audit['gt_mean_regularizer_value']:.5f}`",
        f"- **Anchor-only comparison**: raw viol `{100*anc['gt_outdoor_violation_frac']:.2f}%`, "
        f"flat-zero `{100*anc['flat_zero_frac']:.1f}%`, "
        f">1q non-flat `{100*anc['gt_outdoor_gt1q_nonflat_frac']:.2f}%` "
        f"(all-outdoor `{100*anc['gt_outdoor_gt1q_all_frac']:.2f}%`), "
        f"mean R_rad `{anc['gt_mean_regularizer_value']:.5f}` "
        f"(wall-crossing artifact share of >1q count: `{100*prior_audit['wall_crossing_artifact_gt1q_share']:.1f}%`)",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[D5] Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
