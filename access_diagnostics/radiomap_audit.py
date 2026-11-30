"""D5: Reusable Pre-Training Geometric, Scale, Spatial-Grounding, and Prior Audit Suite (R1.1 / R2.1).

Demonstrates a model-agnostic, executable pre-training audit protocol on BOTH:
  1) Local hybrid TransRadioUNet across all preprocessing specs + radial prior
  2) Independent upstream RadioWNet (official RadioUNet commit 36ab70663443af615c37051ce97da14d04925c7a)

Outputs:
  access_diagnostics/outputs/d5_audit_report.json
  access_diagnostics/outputs/d5_audit_report.md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(ROOT / "access_experiments" / "baselines"))

from common import (  # noqa: E402
    ControlledRadioMapDataset,
    RegularizedMSE,
    TransRadioUNet,
)
from models import BaselineDataset, CNNOnly, RadioStage  # noqa: E402
from protocol import UPSTREAM_AST_SHA256, UPSTREAM_COMMIT, verify_upstream_source  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def compute_encoder_receptive_field(conv_pool_spec: List[Tuple[str, int, int]]) -> Dict[str, int]:
    """Analytically compute theoretical encoder receptive field and output stride."""
    rf, stride = 1, 1
    for _, kernel, s in conv_pool_spec:
        rf = rf + (kernel - 1) * stride
        stride = stride * s
    return {"receptive_field_px": rf, "bottleneck_stride": stride}


def audit_dataset_geometry_and_scale(
    dataset,
    has_distance_channel: bool,
    distance_channel_idx: int = 2,
    tx_channel_idx: int = 1,
    building_channel_idx: int = 0,
    n_pairs: int = 16,
    scale_ratio_threshold: float = 10.0,
) -> Dict[str, object]:
    """Check 1 (Tx-sensitivity & zero-seed alignment) + Check 2 (Dynamic-range parity) + Check 3 (Target calibration)."""
    # Sample multiple Tx indices on the same map to verify Tx-dependence
    tx_diffs = []
    zero_seed_errors = []
    analytic_max_errors = []
    ch_maxes = None
    ch_rms_sq = None
    target_min, target_max = float("inf"), float("-inf")
    n_checked = 0

    H = W = 256
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    diag = math.sqrt((H - 1) ** 2 + (W - 1) ** 2)

    for map_offset in range(min(n_pairs, len(dataset.map_ids))):
        idx_a = map_offset * dataset.num_tx + 0
        idx_b = map_offset * dataset.num_tx + 40
        xa, ya, _, _, _ = dataset[idx_a]
        xb, yb, _, _, _ = dataset[idx_b]
        xa_np, xb_np = xa.numpy(), xb.numpy()

        if ch_maxes is None:
            C = xa_np.shape[0]
            ch_maxes = np.zeros(C, dtype=np.float64)
            ch_rms_sq = np.zeros(C, dtype=np.float64)

        for arr, tgt in ((xa_np, ya.numpy()), (xb_np, yb.numpy())):
            for c in range(arr.shape[0]):
                ch_maxes[c] = max(ch_maxes[c], float(np.max(np.abs(arr[c]))))
                ch_rms_sq[c] += float(np.mean(np.square(arr[c].astype(np.float64))))
            target_min = min(target_min, float(tgt.min()))
            target_max = max(target_max, float(tgt.max()))
            n_checked += 1

        if has_distance_channel:
            da, db = xa_np[distance_channel_idx], xb_np[distance_channel_idx]
            tx_diffs.append(float(np.max(np.abs(da - db))))

            for arr in (xa_np, xb_np):
                tx = arr[tx_channel_idx]
                dist = arr[distance_channel_idx]
                nz = np.argwhere(tx > 0)
                if len(nz) == 1:
                    r_tx, c_tx = int(nz[0, 0]), int(nz[0, 1])
                    zero_seed_errors.append(float(abs(dist[r_tx, c_tx])))
                    expected = np.sqrt((ys - r_tx) ** 2 + (xs - c_tx) ** 2) / 362.0
                    analytic_max_errors.append(float(np.max(np.abs(dist - expected))))

    ch_rms = np.sqrt(ch_rms_sq / max(n_checked, 1))
    nonzero_maxes = [m for m in ch_maxes if m > 0]
    max_scale_ratio = float(max(nonzero_maxes) / min(nonzero_maxes)) if len(nonzero_maxes) >= 2 else 1.0
    nonzero_rms = [r for r in ch_rms if r > 0]
    rms_scale_ratio = float(max(nonzero_rms) / min(nonzero_rms)) if len(nonzero_rms) >= 2 else 1.0

    # Check 1 verdict
    if not has_distance_channel:
        geom_status = "N/A (2-ch no distance)"
        geom_detail = "Canonical 2-channel input omits explicit distance channel."
    else:
        max_tx_change = float(np.max(tx_diffs))
        max_seed_err = float(np.max(zero_seed_errors)) if zero_seed_errors else float("nan")
        max_ana_err = float(np.max(analytic_max_errors)) if analytic_max_errors else float("nan")
        if ch_maxes[distance_channel_idx] == 0.0:
            geom_status = "WARN (ALL_ZERO)"
            geom_detail = "Distance channel is identically zero across all tested samples."
        elif max_tx_change < 1e-6:
            geom_status = "FAIL (TX_INDEPENDENT)"
            geom_detail = (
                f"Distance field is invariant to Tx relocation (max |d_a - d_b| = {max_tx_change:.2e}) "
                f"with nonzero value at Tx ({max_seed_err:.4f})."
            )
        elif max_seed_err > 1e-5 or max_ana_err > 1e-3:
            geom_status = "FAIL (MISALIGNED)"
            geom_detail = f"Zero-seed error={max_seed_err:.4f}, analytic max error={max_ana_err:.4f}."
        else:
            geom_status = "PASS"
            geom_detail = f"Tx-sensitive (max diff={max_tx_change:.3f}), zero at Tx (err={max_seed_err:.1e}), analytic err={max_ana_err:.1e}."

    # Check 2 verdict
    if max_scale_ratio > scale_ratio_threshold:
        scale_status = "FAIL (SCALE_DISPARITY)"
        scale_detail = f"Cross-channel peak ratio {max_scale_ratio:.1f}x exceeds {scale_ratio_threshold:.0f}x threshold (maxes={np.round(ch_maxes, 3).tolist()})."
    elif float(ch_maxes[building_channel_idx]) > 2.0:
        scale_status = "WARN (UNNORMALIZED_BYTE)"
        scale_detail = f"Input channels are byte-scaled (peak={ch_maxes[building_channel_idx]:.1f}) relative to unit target [0,1]."
    else:
        scale_status = "PASS"
        scale_detail = f"Unit-scaled channels (maxes={np.round(ch_maxes, 3).tolist()}, peak ratio={max_scale_ratio:.2f}x)."

    # Check 3 verdict
    target_ok = (0.0 <= target_min <= target_max <= 1.0 + 1e-6)
    target_status = "PASS" if target_ok else "FAIL"

    return {
        "check1_geometry": {
            "status": geom_status,
            "detail": geom_detail,
            "max_tx_relocation_diff": float(np.max(tx_diffs)) if tx_diffs else None,
            "max_tx_zero_seed_error": float(np.max(zero_seed_errors)) if zero_seed_errors else None,
            "max_analytic_edt_error": float(np.max(analytic_max_errors)) if analytic_max_errors else None,
            "grid_diagonal_px": diag,
        },
        "check2_scale": {
            "status": scale_status,
            "detail": scale_detail,
            "channel_max": [float(v) for v in ch_maxes],
            "channel_rms": [float(v) for v in ch_rms],
            "peak_scale_ratio": max_scale_ratio,
            "rms_scale_ratio": rms_scale_ratio,
        },
        "check3_target": {
            "status": target_status,
            "target_min": target_min,
            "target_max": target_max,
        },
    }


def audit_spatial_grounding(
    name: str,
    encoder_spec: List[Tuple[str, int, int]],
    has_global_attention: bool,
    has_positional_encoding: bool,
    has_explicit_coord_or_dist: bool,
    grid_size: int = 256,
) -> Dict[str, object]:
    """Check 4: Architectural spatial grounding (RF coverage vs attention PE / explicit coordinates)."""
    rf_info = compute_encoder_receptive_field(encoder_spec)
    rf = rf_info["receptive_field_px"]
    full_coverage = rf >= grid_size
    if full_coverage:
        status = "PASS (FULL_RF)"
        detail = f"Encoder bottleneck RF ({rf} px) spans grid ({grid_size} px); explicit coordinates optional."
    elif has_global_attention and not has_positional_encoding and not has_explicit_coord_or_dist:
        status = "FAIL (UNGROUNDED_ATTENTION)"
        detail = (
            f"Shallow encoder RF ({rf} px < {grid_size} px) paired with PE-free permutation-equivariant "
            f"self-attention and no explicit spatial coordinate/distance input."
        )
    elif has_global_attention and not has_positional_encoding and has_explicit_coord_or_dist:
        status = "WARN (INPUT_DEPENDENT_GROUNDING)"
        detail = (
            f"Shallow encoder RF ({rf} px < {grid_size} px) with PE-free attention relies on input channel "
            f"for spatial grounding; vulnerable to silent failure if distance channel is corrupted."
        )
    elif not has_global_attention and not full_coverage:
        status = "WARN (SUB_GLOBAL_RF)"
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
    }


def audit_gt_prior_compatibility(data_root: Path, n_samples: int = 200) -> Dict[str, object]:
    """Check 5: Pre-training ground-truth compatibility audit for radial monotonicity prior."""
    ds = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")
    idxs = np.linspace(0, len(ds) - 1, num=n_samples, dtype=int)
    reg_fn = RegularizedMSE(kind="radial_unit_outdoor", weight=1.0)

    vals = []
    viol_fracs = []
    for i in idxs:
        x, y, _, _, _ = ds[int(i)]
        x_b, y_b = x.unsqueeze(0), y.unsqueeze(0)
        r_val = float(reg_fn.regularizer(y_b, x_b).item())
        vals.append(r_val)
        # Violation fraction on outdoor pixels
        b = x_b[:, 0:1]
        d = x_b[:, 2:3]
        gy_x, gy_y = y_b[:, :, :-1, :-1] - y_b[:, :, :-1, 1:], y_b[:, :, :-1, :-1] - y_b[:, :, 1:, :-1]
        gd_x, gd_y = d[:, :, :-1, :-1] - d[:, :, :-1, 1:], d[:, :, :-1, :-1] - d[:, :, 1:, :-1]
        gn = torch.sqrt(gd_x.square() + gd_y.square()).clamp_min(1e-8)
        directional = gy_x * (gd_x / gn) + gy_y * (gd_y / gn)
        outdoor = b[:, :, :-1, :-1] < 0.5
        viol_fracs.append(float((directional[outdoor] > 1e-4).float().mean().item()))

    mean_r = float(np.mean(vals))
    mean_vf = float(np.mean(viol_fracs))
    status = "WARN (NONZERO_GT_VIOLATION)" if mean_vf > 0.05 else "PASS"
    return {
        "prior": "radial_unit_outdoor",
        "status": status,
        "val_samples_checked": n_samples,
        "gt_mean_regularizer_value": mean_r,
        "gt_outdoor_violation_frac": mean_vf,
        "detail": (
            f"Ground-truth DPM violates outward radial monotonicity on {100*mean_vf:.2f}% of outdoor aligned edges "
            f"(mean R_rad(y_GT)={mean_r:.5f}); heavy penalty weights will conflict with diffraction/NLOS targets."
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / "RadioMapSeer"
    verify_upstream_source()

    shallow_enc = [
        ("l0_c", 3, 1), ("l0_p", 2, 2),
        ("l1_c", 3, 1), ("l1_p", 2, 2),
        ("l2_c", 3, 1), ("l2_p", 2, 2),
        ("l3_c", 3, 1), ("l3_p", 2, 2),
    ]
    radiownet_enc = [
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

    pipelines = []
    # 1. Local TransRadioUNet pipelines
    for cell in ("byte_buggy", "byte_correct", "unit_buggy", "unit_zero", "unit_correct"):
        ds = ControlledRadioMapDataset(data_root, phase="val", preprocess=cell, split_mode="legacy")
        data_audit = audit_dataset_geometry_and_scale(ds, has_distance_channel=True)
        has_coord = cell != "unit_zero"
        arch_audit = audit_spatial_grounding(
            name=f"TransRadioUNet ({cell})",
            encoder_spec=shallow_enc,
            has_global_attention=True,
            has_positional_encoding=False,
            has_explicit_coord_or_dist=has_coord,
        )
        pipelines.append({
            "pipeline_id": f"TransRadioUNet__{cell}",
            "origin": "Local hybrid pipeline",
            "channels": 3,
            **data_audit,
            "check4_spatial_grounding": arch_audit,
        })

    # 2. Local CNNOnly pipelines
    for cell in ("unit_zero", "unit_correct"):
        ds = ControlledRadioMapDataset(data_root, phase="val", preprocess=cell, split_mode="legacy")
        data_audit = audit_dataset_geometry_and_scale(ds, has_distance_channel=True)
        arch_audit = audit_spatial_grounding(
            name=f"CNNOnly ({cell})",
            encoder_spec=shallow_enc,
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

    # 3. Independent Public Implementation: Upstream RadioWNet (official commit 36ab7066)
    ds_up_unit = BaselineDataset(data_root, phase="val", preprocess="unit_zero", split_mode="legacy", channels=2)
    data_audit_up = audit_dataset_geometry_and_scale(ds_up_unit, has_distance_channel=False)
    arch_audit_up = audit_spatial_grounding(
        name="Upstream RadioWNet (2ch, unit)",
        encoder_spec=radiownet_enc,
        has_global_attention=False,
        has_positional_encoding=False,
        has_explicit_coord_or_dist=False,
    )
    pipelines.append({
        "pipeline_id": "Upstream_RadioWNet__2ch_unit",
        "origin": f"Public upstream RadioUNet (commit {UPSTREAM_COMMIT[:8]}, AST SHA {UPSTREAM_AST_SHA256[:12]})",
        "channels": 2,
        **data_audit_up,
        "check4_spatial_grounding": arch_audit_up,
    })

    # Also test Upstream RadioWNet under hypothetical byte-scale mistake
    ds_up_byte = BaselineDataset(data_root, phase="val", preprocess="byte_buggy", split_mode="legacy", channels=2)
    data_audit_up_b = audit_dataset_geometry_and_scale(ds_up_byte, has_distance_channel=False)
    pipelines.append({
        "pipeline_id": "Upstream_RadioWNet__2ch_byte",
        "origin": f"Public upstream RadioUNet under byte-scale stress test",
        "channels": 2,
        **data_audit_up_b,
        "check4_spatial_grounding": arch_audit_up,
    })

    prior_audit = audit_gt_prior_compatibility(data_root, n_samples=200)

    report = {
        "upstream_verified_commit": UPSTREAM_COMMIT,
        "upstream_ast_sha256": UPSTREAM_AST_SHA256,
        "pipelines": pipelines,
        "check5_gt_prior": prior_audit,
    }
    json_path = OUT_DIR / "d5_audit_report.json"
    md_path = OUT_DIR / "d5_audit_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# D5: Pre-Training Geometric, Scale, Spatial-Grounding & Prior Audit Report (R1.1 / R2.1)",
        "",
        f"Verified independent public implementation: `RonLevie/RadioUNet` commit `{UPSTREAM_COMMIT}` (AST SHA `{UPSTREAM_AST_SHA256[:16]}...`).",
        "",
        "| Pipeline | Origin | Ch | C1: Geometry / Tx-Align | C2: Channel Scale | C3: Target | C4: Spatial Grounding (RF) |",
        "| --- | --- | :---: | --- | --- | :---: | --- |",
    ]
    for p in pipelines:
        lines.append(
            f"| `{p['pipeline_id']}` | {p['origin']} | {p['channels']} | "
            f"{p['check1_geometry']['status']} | {p['check2_scale']['status']} | "
            f"{p['check3_target']['status']} | {p['check4_spatial_grounding']['status']} ({p['check4_spatial_grounding']['encoder_rf_px']} px) |"
        )
    lines += [
        "",
        "## C5: Ground-Truth Prior Compatibility Pre-Check",
        f"- Status: **{prior_audit['status']}**",
        f"- Detail: {prior_audit['detail']}",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[D5] Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
