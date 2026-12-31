"""Inference Efficiency, Training Wall-Clock Time & Pre-Training Audit Runtime Benchmark (D11).

Measures cleanly in strict IEEE FP32 (allow_tf32=False) across all three architectural
families (all 8 architectural configurations in Table 2, with RadioWNet 2-ch Stage 1
and Stage 2 separated):
  1) Exact total, trainable, and active-inference parameter counts
  2) Exact theoretical MACs / GMACs and FLOPs / GFLOPs per 256x256 map, cross-verified
     to the single MAC between an analytical module hook counter and PyTorch FlopCounterMode
  3) Warmed-up synchronized CUDA inference latency (ms/batch, ms/map, maps/s) and true
     physical peak GPU VRAM (MiB) at batch=1 and batch=15 — using a pure Stage-1-only
     wrapper (RadioWNetFirstUOnly) holding ONLY the active Stage-1 parameters (zero unused
     W* Stage-2 weights resident on GPU)
  4) CPU wall-clock runtime (s) of the unified radiomap_audit suite (C1-C4 strict EDT,
     C1-C4 general monotonic, C1-C4 2-ch, C5 200-sample pure 3-px outdoor GT prior check,
     and combined single-pipeline C1-C5)
  5) Empirical 50-epoch (Protocol 1) and 80-epoch (Protocol 2) wall-clock training time
     summaries parsed directly from saved run logs and history CSVs across all 119 runs
     on RTX 4070 Laptop GPU and RTX PRO 6000 Blackwell.

Outputs:
  access_diagnostics/outputs/d11_efficiency_benchmark.json
  access_diagnostics/outputs/d11_efficiency_benchmark.md
"""

from __future__ import annotations

import argparse
import copy
import csv
from collections import defaultdict
from datetime import datetime
import gc
import json
import math
import platform
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))
sys.path.insert(0, str(ROOT / "access_experiments" / "baselines"))
sys.path.insert(0, str(ROOT / "colab_runners"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ControlledRadioMapDataset, DISTANCE_SCALE  # noqa: E402
from models import BaselineDataset, CNNOnly, RadioStage  # noqa: E402
import train_phase5_planC as p5  # noqa: E402
import radiomap_audit as ra  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"


class RadioWNetFirstUOnly(nn.Module):
    """Pure Stage-1-only deployment wrapper for RadioWNet.

    Copies ONLY the 19 Stage-1 encoder/decoder submodules (10.92M params; ~41.66 MiB FP32)
    and omits all unused Stage-2 W* layers (2.35M params; ~8.97 MiB FP32) so GPU peak VRAM
    measurements reflect true deployed Stage-1 memory footprint.
    """

    FIRST_U_ATTRS = (
        "layer00", "layer0", "layer1", "layer10", "layer2", "layer20", "layer3", "layer4", "layer5",
        "conv_up5", "conv_up4", "conv_up3", "conv_up20", "conv_up2", "conv_up10", "conv_up1",
        "conv_up0", "conv_up00", "conv_up000",
    )

    def __init__(self, radio_stage: nn.Module) -> None:
        super().__init__()
        net = radio_stage.network
        self.inputs = int(net.inputs)
        self.full_radiownet_total_params = sum(p.numel() for p in net.parameters())
        for attr in self.FIRST_U_ATTRS:
            setattr(self, attr, copy.deepcopy(getattr(net, attr)))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        input0 = inp[:, 0:self.inputs, :, :]
        layer00 = self.layer00(input0)
        layer0 = self.layer0(layer00)
        layer1 = self.layer1(layer0)
        layer10 = self.layer10(layer1)
        layer2 = self.layer2(layer10)
        layer20 = self.layer20(layer2)
        layer3 = self.layer3(layer20)
        layer4 = self.layer4(layer3)
        layer5 = self.layer5(layer4)
        layer4u = torch.cat([self.conv_up5(layer5), layer4], dim=1)
        layer3u = torch.cat([self.conv_up4(layer4u), layer3], dim=1)
        layer20u = torch.cat([self.conv_up3(layer3u), layer20], dim=1)
        layer2u = torch.cat([self.conv_up20(layer20u), layer2], dim=1)
        layer10u = torch.cat([self.conv_up2(layer2u), layer10], dim=1)
        layer1u = torch.cat([self.conv_up10(layer10u), layer1], dim=1)
        layer0u = torch.cat([self.conv_up1(layer1u), layer0], dim=1)
        layer00u = torch.cat([self.conv_up0(layer0u), layer00, input0], dim=1)
        layer000u = torch.cat([self.conv_up00(layer00u), input0], dim=1)
        return self.conv_up000(layer000u)


def count_analytical_macs(model: nn.Module, x: torch.Tensor) -> int:
    """Exact analytical MAC counter for Conv2d, ConvTranspose2d, Linear, and MultiheadAttention."""
    total_macs = 0
    hooks = []

    def conv2d_hook(mod: nn.Conv2d, inp, out):
        nonlocal total_macs
        b, c_out, h_out, w_out = out.shape
        c_in = mod.in_channels // mod.groups
        kh, kw = mod.kernel_size
        total_macs += int(b) * int(c_out) * int(h_out) * int(w_out) * int(c_in) * int(kh) * int(kw)

    def convt2d_hook(mod: nn.ConvTranspose2d, inp, out):
        nonlocal total_macs
        b, c_in_tot, h_in, w_in = inp[0].shape
        c_out = mod.out_channels // mod.groups
        kh, kw = mod.kernel_size
        total_macs += int(b) * int(c_in_tot) * int(h_in) * int(w_in) * int(c_out) * int(kh) * int(kw)

    def linear_hook(mod: nn.Linear, inp, out):
        nonlocal total_macs
        n_vecs = out.numel() // mod.out_features
        total_macs += int(n_vecs) * int(mod.in_features) * int(mod.out_features)

    def mha_hook(mod: nn.MultiheadAttention, inp, out):
        nonlocal total_macs
        q, k = inp[0], inp[1]
        b, l_q, e = q.shape
        l_k = k.shape[1]
        total_macs += int(b) * (int(l_q) * int(e) * int(e) + 2 * int(l_k) * int(e) * int(e) + int(l_q) * int(e) * int(e))
        total_macs += int(b) * (2 * int(l_q) * int(l_k) * int(e))

    mha_children = set()
    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            for c in m.modules():
                if c is not m:
                    mha_children.add(c)

    for m in model.modules():
        if m in mha_children:
            continue
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.ConvTranspose2d):
            hooks.append(m.register_forward_hook(convt2d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.MultiheadAttention):
            hooks.append(m.register_forward_hook(mha_hook))

    with torch.no_grad():
        _ = model(x)
    for h in hooks:
        h.remove()
    return total_macs


def count_verified_macs_and_flops(model: nn.Module, channels: int) -> Dict[str, object]:
    """Compute exact MACs/FLOPs per 256x256 map, cross-verifying analytical hooks vs PyTorch FlopCounterMode."""
    model_cpu = model.cpu().eval()
    x = torch.randn(1, channels, 256, 256, dtype=torch.float32)

    prev_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        ana_macs = count_analytical_macs(model_cpu, x)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model_cpu(x)
        fc_flops = int(fc.get_total_flops())
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fastpath)

    if fc_flops != 2 * ana_macs:
        raise RuntimeError(f"FLOP/MAC mismatch: FlopCounterMode={fc_flops} vs 2*analytical={2*ana_macs}")

    return {
        "macs_per_map": ana_macs,
        "gmacs_per_map": round(ana_macs / 1e9, 4),
        "flops_per_map": fc_flops,
        "gflops_per_map": round(fc_flops / 1e9, 4),
        "verified_exact_match": True,
    }


def benchmark_gpu_inference(
    model: nn.Module,
    channels: int,
    batch_size: int,
    device: torch.device,
    n_warmup: int = 30,
    n_iters: int = 100,
) -> Dict[str, float]:
    """Measure strict-FP32 warmed-up synchronized CUDA latency and peak inference VRAM."""
    gc.collect()
    torch.cuda.empty_cache()

    model = model.to(device).eval()
    x = torch.randn(batch_size, channels, 256, 256, device=device, dtype=torch.float32)
    weights_mib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    with torch.inference_mode():
        for _ in range(n_warmup):
            _ = model(x)
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    base_alloc_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
    with torch.inference_mode():
        y = model(x)
    torch.cuda.synchronize(device)
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    del y
    torch.cuda.synchronize(device)

    times_ms = []
    with torch.inference_mode():
        for _ in range(n_iters):
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            _ = model(x)
            ev_end.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(ev_start.elapsed_time(ev_end)))

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_batch_ms = float(arr.mean())
    std_batch_ms = float(arr.std(ddof=1))
    med_batch_ms = float(np.median(arr))

    del x
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "batch_size": batch_size,
        "n_warmup": n_warmup,
        "n_iters": n_iters,
        "ms_per_batch_mean": round(mean_batch_ms, 4),
        "ms_per_batch_std": round(std_batch_ms, 4),
        "ms_per_batch_median": round(med_batch_ms, 4),
        "ms_per_map_mean": round(mean_batch_ms / batch_size, 4),
        "ms_per_map_std": round(std_batch_ms / batch_size, 4),
        "ms_per_map_median": round(med_batch_ms / batch_size, 4),
        "throughput_maps_per_s": round(1000.0 * batch_size / mean_batch_ms, 2),
        "weights_mib": round(weights_mib, 2),
        "base_alloc_mib": round(base_alloc_mib, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "peak_vram_mb_decimal": round(peak_vram_mib * (1024 ** 2) / 1e6, 2),
    }


def benchmark_radiomap_audit_cpu(data_root: Path, n_repeats: int = 5) -> Dict[str, object]:
    """Measure CPU wall-clock runtime of the unified radiomap_audit suite (C1-C4, C5, total C1-C5)."""
    ds_hyb = ControlledRadioMapDataset(data_root, phase="val", preprocess="unit_correct", split_mode="legacy")
    ds_log = ra._TransformedDataset(
        ds_hyb,
        lambda x: np.stack(
            [x[0], x[1], (np.log1p(x[2] * DISTANCE_SCALE) / math.log1p(DISTANCE_SCALE)).astype(np.float32)],
            axis=0,
        ),
    )
    ds_rwn = BaselineDataset(data_root, phase="val", preprocess="unit_zero", split_mode="legacy", channels=2)

    # Warmup 1 pass to warm OS filesystem cache consistently across repeats
    _ = ra.audit_dataset_geometry_and_scale(ds_hyb, has_distance_channel=True, distance_mode="strict_edt")
    _ = ra.audit_dataset_geometry_and_scale(ds_log, has_distance_channel=True, distance_mode="general_monotonic")
    _ = ra.audit_dataset_geometry_and_scale(ds_rwn, has_distance_channel=False, distance_mode="none")
    _ = ra.audit_gt_prior_compatibility(data_root, n_samples=200)

    t_c14_hyb = []
    t_c14_log = []
    t_c14_rwn = []
    t_c5 = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = ra.audit_dataset_geometry_and_scale(ds_hyb, has_distance_channel=True, distance_mode="strict_edt")
        _ = ra.audit_spatial_grounding("Hybrid (unit_correct)", ra.SHALLOW_ENCODER_SPEC, True, False, True)
        t_c14_hyb.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = ra.audit_dataset_geometry_and_scale(ds_log, has_distance_channel=True, distance_mode="general_monotonic")
        _ = ra.audit_spatial_grounding("Hybrid (unit_logdist)", ra.SHALLOW_ENCODER_SPEC, True, False, True)
        t_c14_log.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = ra.audit_dataset_geometry_and_scale(ds_rwn, has_distance_channel=False, distance_mode="none")
        _ = ra.audit_spatial_grounding("RadioWNet (2ch, unit)", ra.RADIOWNET_ENCODER_SPEC, False, False, False)
        t_c14_rwn.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = ra.audit_gt_prior_compatibility(data_root, n_samples=200)
        t_c5.append(time.perf_counter() - t0)

    t_total_single = [a + b for a, b in zip(t_c14_hyb, t_c5)]

    def _stats(vals: List[float]) -> Dict[str, object]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "runs_s": [round(float(v), 4) for v in vals],
            "mean_s": round(float(arr.mean()), 4),
            "std_s": round(float(arr.std(ddof=1)), 4),
            "median_s": round(float(np.median(arr)), 4),
        }

    return {
        "n_repeats": n_repeats,
        "audit_engine": "unified radiomap_audit (C1-C4 finiteness+Tx+radial_corr + C5 pure 3-px outdoor + anchor comparison)",
        "c1_to_c4_hybrid_3ch_16pairs": _stats(t_c14_hyb),
        "c1_to_c4_hybrid_logdist_general_16pairs": _stats(t_c14_log),
        "c1_to_c4_radiownet_2ch_16pairs": _stats(t_c14_rwn),
        "c5_gt_prior_200_strided_val": _stats(t_c5),
        "single_pipeline_c1_to_c5_total": _stats(t_total_single),
    }


def extract_training_wall_clock_summary(root: Path) -> Dict[str, object]:
    """Scan saved manifest.json / history.csv / run.log across all 119 runs (read-only) to report training times."""
    ts_re = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*(.*)$")
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for base in (root / "paper_experiments" / "results", root / "access_experiments" / "results"):
        if not base.is_dir():
            continue
        for mpath in sorted(base.rglob("metrics.json")):
            d = mpath.parent
            rel = str(d.relative_to(root)).replace("\\", "/")
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            env = manifest.get("environment", {})
            gpu = env.get("gpu_name") or (
                env.get("gpu_names", ["unknown"])[0] if isinstance(env.get("gpu_names"), list) else "unknown"
            )
            hpath = d / "history.csv"
            hrows = list(csv.DictReader(hpath.open(encoding="utf-8"))) if hpath.exists() else []
            n_ep = len(hrows)
            if not n_ep:
                continue

            if "epoch_seconds" in hrows[0]:
                ep_secs = [float(r["epoch_seconds"]) for r in hrows]
                total_s = float(sum(ep_secs))
                source = "history.csv:epoch_seconds"
            else:
                # Parse per-epoch timestamps from run.log (resilient to pause/resume gaps)
                lines = (d / "run.log").read_text(encoding="utf-8", errors="ignore").splitlines()
                ep_dts: Dict[int, float] = {}
                prev_ts = None
                prev_ok = False
                for ln in lines:
                    m = ts_re.match(ln)
                    if not m:
                        continue
                    t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                    msg = m.group(2)
                    if msg.startswith("Starting "):
                        prev_ts = t
                        prev_ok = True
                    elif msg.startswith("epoch="):
                        ep = int(msg.split()[0].split("=")[1])
                        if prev_ts is not None and prev_ok:
                            dt = (t - prev_ts).total_seconds()
                            # Exclude laptop sleep/hibernation discontinuities (>30 min for a single epoch)
                            if 0.0 < dt < 1800.0:
                                ep_dts[ep] = dt
                        prev_ts = t
                        prev_ok = True
                    else:
                        prev_ok = False
                ep_secs = list(ep_dts.values())
                total_s = (float(sum(ep_secs)) / len(ep_secs) * n_ep) if ep_secs else 0.0
                source = "run.log:timestamps"

            is_4070 = "4070" in gpu
            if is_4070:
                if "phase2_cnn" in rel:
                    gkey = "rtx4070__local_cnn__p1_50ep"
                elif "phase3_radiounet_50x2" in rel:
                    gkey = "rtx4070__radiownet_2ch_s1__p1_50ep" if "firstU" in rel else "rtx4070__radiownet_2ch_s2__p1_50ep"
                elif "regularizer" in rel:
                    gkey = "rtx4070__hybrid__p2_80ep_amp"
                elif "phase1_zero_distance" in rel:
                    gkey = "rtx4070__hybrid__p1_50ep_workers4"
                else:
                    gkey = "rtx4070__hybrid__p1_50ep_orig"
            else:
                # RTX PRO 6000 Blackwell (dedicated 1-job vs 3-way parallel shared-GPU runs)
                is_parallel_3 = any(tag in rel for tag in ("m4_scale_interv", "m5_seeds_5", "m7_los_prior", "m9_log_dist", "phase6_noise"))
                if "m2_cnn_factorial" in rel:
                    gkey = "pro6000__local_cnn__p1_50ep_dedicated"
                elif "m3_radiounet_byte" in rel:
                    gkey = "pro6000__radiownet_2ch_s1__p1_50ep_dedicated"
                elif "m2_radiounet_3ch" in rel:
                    gkey = "pro6000__radiownet_3ch_s1__p1_50ep_dedicated"
                elif "m7_los_prior" in rel:
                    gkey = "pro6000__hybrid__p2_80ep_amp_parallel3"
                elif "phase6_noise" in rel:
                    gkey = "pro6000__hybrid__p6_noise_50ep_parallel3"
                elif is_parallel_3:
                    gkey = "pro6000__hybrid__p1_50ep_parallel3"
                else:
                    gkey = "pro6000__hybrid__p1_50ep_dedicated"

            groups[gkey].append({
                "run": rel,
                "gpu": gpu,
                "epochs": n_ep,
                "epochs_observed": len(ep_secs),
                "total_seconds": total_s,
                "total_minutes": total_s / 60.0,
                "sec_per_epoch": total_s / n_ep,
                "source": source,
            })

    def _agg(items: List[Dict[str, object]]) -> Dict[str, object]:
        mins = np.asarray([float(it["total_minutes"]) for it in items], dtype=np.float64)
        spe = np.asarray([float(it["sec_per_epoch"]) for it in items], dtype=np.float64)
        return {
            "n_runs": len(items),
            "epochs": int(items[0]["epochs"]),
            "gpu": str(items[0]["gpu"]),
            "source": str(items[0]["source"]),
            "mean_minutes": round(float(mins.mean()), 2),
            "sd_minutes": round(float(mins.std(ddof=1)), 2) if len(mins) > 1 else 0.0,
            "min_minutes": round(float(mins.min()), 2),
            "max_minutes": round(float(mins.max()), 2),
            "mean_hours": round(float(mins.mean() / 60.0), 2),
            "mean_sec_per_epoch": round(float(spe.mean()), 1),
        }

    summary = {k: _agg(v) for k, v in sorted(groups.items())}

    # Add convenient combined rollups
    all_4070_hyb_p1 = groups.get("rtx4070__hybrid__p1_50ep_orig", []) + groups.get("rtx4070__hybrid__p1_50ep_workers4", [])
    if all_4070_hyb_p1:
        summary["rtx4070__hybrid__p1_50ep_all"] = _agg(all_4070_hyb_p1)
    all_pro_rwn_s1 = groups.get("pro6000__radiownet_2ch_s1__p1_50ep_dedicated", []) + groups.get("pro6000__radiownet_3ch_s1__p1_50ep_dedicated", [])
    if all_pro_rwn_s1:
        summary["pro6000__radiownet_s1_all__p1_50ep_dedicated"] = _agg(all_pro_rwn_s1)

    if "rtx4070__radiownet_2ch_s1__p1_50ep" in groups and "rtx4070__radiownet_2ch_s2__p1_50ep" in groups:
        s1_items = groups["rtx4070__radiownet_2ch_s1__p1_50ep"]
        s2_items = groups["rtx4070__radiownet_2ch_s2__p1_50ep"]
        if len(s1_items) == len(s2_items):
            comb_mins = np.asarray([float(a["total_minutes"]) + float(b["total_minutes"]) for a, b in zip(s1_items, s2_items)], dtype=np.float64)
            summary["rtx4070__radiownet_2ch_s1_plus_s2__100ep_total"] = {
                "n_runs": len(comb_mins),
                "epochs": 100,
                "gpu": str(s1_items[0]["gpu"]),
                "source": "run.log:timestamps (S1+S2 paired per seed)",
                "mean_minutes": round(float(comb_mins.mean()), 2),
                "sd_minutes": round(float(comb_mins.std(ddof=1)), 2) if len(comb_mins) > 1 else 0.0,
                "min_minutes": round(float(comb_mins.min()), 2),
                "max_minutes": round(float(comb_mins.max()), 2),
                "mean_hours": round(float(comb_mins.mean() / 60.0), 2),
                "mean_sec_per_epoch": round(float(comb_mins.mean() * 60.0 / 100.0), 1),
            }

    total_runs_scanned = sum(len(v) for v in groups.values())
    return {
        "total_runs_scanned": total_runs_scanned,
        "notes": (
            "RTX 4070 runs read PNGs from disk (phase1/phase2/phase3 used workers=4; initial paper_experiments "
            "factorial runs computed SciPy EDT online with fewer workers). RTX PRO 6000 runs used lossless GPU-VRAM "
            "caching; dedicated 1-job runs reflect uncontended GPU time, whereas parallel-3 runs shared one PRO 6000 "
            "across 3 concurrent processes (~1/3 wall-clock amortized GPU time per run). Upstream RadioWNet S1 training "
            "invokes the full unpruned RadioWNet.forward(phase='firstU'), which executes the detached Stage-2 branch."
        ),
        "groups": summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark strict-FP32 GPU inference efficiency, unified radiomap_audit CPU runtime, and empirical training times."
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "RadioMapSeer", help="Path to RadioMapSeer dataset.")
    parser.add_argument("--audit-repeats", type=int, default=5, help="Number of timed CPU repeats for radiomap_audit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for D11 GPU inference efficiency benchmark.")
    device = torch.device("cuda")
    data_root = args.data_root

    gpu_name = torch.cuda.get_device_name(device)
    gpu_total_mib = round(torch.cuda.get_device_properties(device).total_memory / (1024 ** 2), 1)
    print(f"[D11] Benchmarking on {gpu_name} ({gpu_total_mib} MiB) | PyTorch {torch.__version__} | strict FP32", flush=True)

    rw_2ch_s1_full = RadioStage("firstU")
    rw_2ch_s2 = RadioStage("secondU")
    rw_3ch_s1_full = p5.build_model_verified("radiounet_3ch_firstU")

    specs = [
        ("local_cnn", "Local CNN", "Local CNN", 3, CNNOnly(), 5895617, 5895617, 5895617, "Single-stage U-Net (identity bottleneck)"),
        ("hybrid_nope", "Hybrid (No-PE)", "Hybrid", 3, p5.build_model_verified("hybrid"), 9048001, 9048001, 9048001, "Single-stage Hybrid (8-head 512-d MHSA, no PE)"),
        ("hybrid_full_2dpe", "Hybrid + Full 2D-PE", "Hybrid", 3, p5.build_model_verified("hybrid_2dpe"), 9048001, 9048001, 9048001, "Zero-param fixed 2D sinusoidal PE (QKV+MLP)"),
        ("hybrid_qk_2dpe", "Hybrid + Q/K-PE", "Hybrid", 3, p5.build_model_verified("hybrid_2dpe_qk"), 9048001, 9048001, 9048001, "Zero-param fixed 2D sinusoidal PE (Q/K-only)"),
        ("hybrid_coordconv", "Hybrid + CoordConv", "Hybrid", 4, p5.build_model_verified("hybrid_coordconv"), 9048865, 9048865, 9048865, "4-ch static (r/255, c/255) CoordConv, no PE"),
        ("radiownet_2ch_s1", "RadioWNet 2-ch S1", "RadioWNet", 2, RadioWNetFirstUOnly(rw_2ch_s1_full), 13274031, 10921405, 10921405, "Pure Stage-1 U-Net only (holds ONLY 10.92M S1 weights; zero W* Stage-2 params on GPU)"),
        ("radiownet_2ch_s2", "RadioWNet 2-ch S2 (S1+S2)", "RadioWNet", 2, rw_2ch_s2, 13274031, 2352626, 13274031, "Full cascaded S1+S2 end-to-end (S1 frozen during S2 training)"),
        ("radiownet_3ch_s1", "RadioWNet 3-ch S1", "RadioWNet", 3, RadioWNetFirstUOnly(rw_3ch_s1_full), 13275315, 10921984, 10921984, "Pure 3-ch Stage-1 U-Net only (holds ONLY 10.92M S1 weights; zero W* Stage-2 params on GPU)"),
    ]

    model_results = []
    for key, label, family, ch, mod, exp_total, exp_train, exp_active, note in specs:
        if isinstance(mod, RadioWNetFirstUOnly):
            actual_active = sum(p.numel() for p in mod.parameters())
            actual_train = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            actual_total = mod.full_radiownet_total_params
        else:
            actual_total = sum(p.numel() for p in mod.parameters())
            actual_active = actual_total
            actual_train = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        if (actual_total, actual_train, actual_active) != (exp_total, exp_train, exp_active):
            raise RuntimeError(f"Param mismatch for {key}: {(actual_total, actual_train, actual_active)} != {(exp_total, exp_train, exp_active)}")

        flops_info = count_verified_macs_and_flops(mod, ch)
        b1 = benchmark_gpu_inference(mod, ch, batch_size=1, device=device, n_warmup=30, n_iters=100)
        b15 = benchmark_gpu_inference(mod, ch, batch_size=15, device=device, n_warmup=30, n_iters=50)

        entry = {
            "key": key,
            "label": label,
            "family": family,
            "channels": ch,
            "total_params": actual_total,
            "trainable_params": actual_train,
            "active_inference_params": actual_active,
            "compute": flops_info,
            "batch_1": b1,
            "batch_15": b15,
            "note": note,
        }
        model_results.append(entry)
        print(
            f"  [{key:18s}] params(act/tot)={actual_active:,}/{actual_total:,} (wt={b1['weights_mib']:.2f} MiB) | "
            f"{flops_info['gmacs_per_map']:7.4f} GMACs | "
            f"b1={b1['ms_per_map_mean']:.3f}±{b1['ms_per_map_std']:.3f} ms/map ({b1['peak_vram_mib']:.1f} MiB) | "
            f"b15={b15['ms_per_map_mean']:.3f}±{b15['ms_per_map_std']:.3f} ms/map ({b15['peak_vram_mib']:.1f} MiB)",
            flush=True,
        )

    unpruned_2ch_s1_flops = count_verified_macs_and_flops(rw_2ch_s1_full, 2)
    unpruned_2ch_s1_b1 = benchmark_gpu_inference(rw_2ch_s1_full, 2, batch_size=1, device=device, n_warmup=30, n_iters=100)
    unpruned_2ch_s1_b15 = benchmark_gpu_inference(rw_2ch_s1_full, 2, batch_size=15, device=device, n_warmup=30, n_iters=50)

    print(f"[D11] Measuring unified radiomap_audit CPU wall-clock runtimes ({args.audit_repeats} repeats after warmup)...", flush=True)
    audit_timing = benchmark_radiomap_audit_cpu(data_root, n_repeats=args.audit_repeats)
    print(
        f"  [radiomap_audit CPU] C1-C4 (3ch strict): {audit_timing['c1_to_c4_hybrid_3ch_16pairs']['mean_s']:.3f}s | "
        f"C1-C4 (3ch general/log): {audit_timing['c1_to_c4_hybrid_logdist_general_16pairs']['mean_s']:.3f}s | "
        f"C1-C4 (2ch RWN): {audit_timing['c1_to_c4_radiownet_2ch_16pairs']['mean_s']:.3f}s | "
        f"C5 (200 val): {audit_timing['c5_gt_prior_200_strided_val']['mean_s']:.3f}s | "
        f"Total C1-C5: {audit_timing['single_pipeline_c1_to_c5_total']['mean_s']:.3f}s",
        flush=True,
    )

    print("[D11] Extracting empirical training wall-clock times across all saved runs...", flush=True)
    training_times = extract_training_wall_clock_summary(ROOT)
    print(f"  [Training times] Scanned {training_times['total_runs_scanned']} completed runs.", flush=True)

    payload = {
        "environment": {
            "gpu_name": gpu_name,
            "gpu_total_mib": gpu_total_mib,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "cpu_platform": platform.processor(),
            "precision": "strict_fp32 (allow_tf32=False)",
            "input_resolution": "256x256",
        },
        "models": model_results,
        "upstream_unpruned_firstU_wrapper_note": {
            "explanation": (
                "Upstream RonLevie/RadioUNet RadioWNet.forward(phase='firstU') holds and executes the detached Stage-2 "
                "W* branch internally even when returning outputs[0]; RadioWNetFirstUOnly isolates true deployed Stage-1 "
                "compute and VRAM (only 10.92M Stage-1 weights resident on GPU), while unpruned wrapper measurements "
                "are archived here for completeness."
            ),
            "compute": unpruned_2ch_s1_flops,
            "batch_1": unpruned_2ch_s1_b1,
            "batch_15": unpruned_2ch_s1_b15,
        },
        "radiomap_audit_cpu_runtime": audit_timing,
        "training_wall_clock_summary": training_times,
    }
    json_path = OUT_DIR / "d11_efficiency_benchmark.json"
    md_path = OUT_DIR / "d11_efficiency_benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# D11: Computational Efficiency, Training Wall-Clock Time & Pre-Training Audit Runtime Benchmark",
        "",
        f"- **Inference Hardware**: `{gpu_name}` ({gpu_total_mib} MiB VRAM), strict IEEE FP32 (`allow_tf32=False`), PyTorch `{torch.__version__}`, Python `{platform.python_version()}`",
        "- **FLOPs / MACs**: Exact per `256×256` map, cross-verified to the single MAC between analytical hooks and `torch.utils.flop_counter.FlopCounterMode` (`1 MAC = 2 FLOPs`).",
        "- **Latency / VRAM**: Synchronized CUDA events (30 warmup + 100 timed iters at batch=1; 30 warmup + 50 timed iters at batch=15); peak VRAM is `torch.cuda.max_memory_allocated()` in MiB. Stage-1 rows use a pure Stage-1-only module holding zero Stage-2 `W*` weights on GPU.",
        "",
        "## 1. Per-Architecture Parameter Count, Compute (GMACs), Latency (ms/map), and Peak VRAM (MiB)",
        "| Architecture | Ch | Active / Total Params | Weights (MiB) | GMACs / map | Batch=1 Latency (ms/map) | Batch=1 Peak VRAM (MiB) | Batch=15 Latency (ms/map) | Batch=15 Peak VRAM (MiB) |",
        "| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |",
    ]
    for r in model_results:
        c, b1, b15 = r["compute"], r["batch_1"], r["batch_15"]
        md.append(
            f"| `{r['label']}` | {r['channels']} | {r['active_inference_params']:,} / {r['total_params']:,} | "
            f"{b1['weights_mib']:.2f} | {c['gmacs_per_map']:.4f} | "
            f"{b1['ms_per_map_mean']:.3f} ± {b1['ms_per_map_std']:.3f} | {b1['peak_vram_mib']:.1f} | "
            f"{b15['ms_per_map_mean']:.3f} ± {b15['ms_per_map_std']:.3f} | {b15['peak_vram_mib']:.1f} |"
        )

    md += [
        "",
        f"> **Upstream `RadioWNet(phase='firstU')` unpruned wrapper note**: Unpruned upstream `forward()` holds and executes detached `W*` Stage-2 layers internally ({unpruned_2ch_s1_flops['gmacs_per_map']:.4f} GMACs, weights `{unpruned_2ch_s1_b1['weights_mib']:.2f}` MiB, batch=1 `{unpruned_2ch_s1_b1['ms_per_map_mean']:.3f}` ms/map / `{unpruned_2ch_s1_b1['peak_vram_mib']:.1f}` MiB, batch=15 `{unpruned_2ch_s1_b15['ms_per_map_mean']:.3f}` ms/map / `{unpruned_2ch_s1_b15['peak_vram_mib']:.1f}` MiB). Table rows for `RadioWNet 2-ch S1` and `3-ch S1` report true deployed Stage-1-only inference cost.",
        "",
        f"## 2. Unified `radiomap_audit` CPU Wall-Clock Runtime ({args.audit_repeats} Repeats after Warmup)",
        "| Audit Stage | Scope | Mean ± SD (s) | Median (s) |",
        "| :--- | :--- | :---: | ---: |",
        f"| **C1–C4 (3-ch Hybrid, strict EDT)** | 16 map pairs (32 samples) + analytical RF | {audit_timing['c1_to_c4_hybrid_3ch_16pairs']['mean_s']:.3f} ± {audit_timing['c1_to_c4_hybrid_3ch_16pairs']['std_s']:.3f} | {audit_timing['c1_to_c4_hybrid_3ch_16pairs']['median_s']:.3f} |",
        f"| **C1–C4 (3-ch Hybrid, general monotonic)** | 16 map pairs (Unit+Log-Dist) + analytical RF | {audit_timing['c1_to_c4_hybrid_logdist_general_16pairs']['mean_s']:.3f} ± {audit_timing['c1_to_c4_hybrid_logdist_general_16pairs']['std_s']:.3f} | {audit_timing['c1_to_c4_hybrid_logdist_general_16pairs']['median_s']:.3f} |",
        f"| **C1–C4 (2-ch RadioWNet)** | 16 map pairs (32 samples) + analytical RF | {audit_timing['c1_to_c4_radiownet_2ch_16pairs']['mean_s']:.3f} ± {audit_timing['c1_to_c4_radiownet_2ch_16pairs']['std_s']:.3f} | {audit_timing['c1_to_c4_radiownet_2ch_16pairs']['median_s']:.3f} |",
        f"| **C5 (GT Prior Pre-Check)** | 200 strided DPM val samples (pure 3-px + anchor) | {audit_timing['c5_gt_prior_200_strided_val']['mean_s']:.3f} ± {audit_timing['c5_gt_prior_200_strided_val']['std_s']:.3f} | {audit_timing['c5_gt_prior_200_strided_val']['median_s']:.3f} |",
        f"| **Single Pipeline Total (C1–C5)** | 3-ch strict C1–C4 + 200-sample C5 | **{audit_timing['single_pipeline_c1_to_c5_total']['mean_s']:.3f} ± {audit_timing['single_pipeline_c1_to_c5_total']['std_s']:.3f}** | **{audit_timing['single_pipeline_c1_to_c5_total']['median_s']:.3f}** |",
        "",
        f"## 3. Empirical Wall-Clock Training Time Across All {training_times['total_runs_scanned']} Completed Runs",
        "| Hardware & Architecture Group | Runs | Epochs | Mean ± SD (min) | Mean (h) | Sec / Epoch |",
        "| :--- | :---: | :---: | :---: | ---: | ---: |",
    ]
    for gkey, gv in training_times["groups"].items():
        md.append(
            f"| `{gkey}` | {gv['n_runs']} | {gv['epochs']} | "
            f"{gv['mean_minutes']:.1f} ± {gv['sd_minutes']:.1f} | {gv['mean_hours']:.2f} | {gv['mean_sec_per_epoch']:.1f} |"
        )
    md += ["", f"> **Note**: {training_times['notes']}"]
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[D11 COMPLETE] Saved {json_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
