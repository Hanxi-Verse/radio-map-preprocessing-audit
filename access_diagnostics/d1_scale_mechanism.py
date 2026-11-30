"""D1: Mechanistic probing of input scaling and first-layer channel dominance (R1.4).

Strictly read-only with respect to all saved checkpoints and training data.
Outputs:
  access_diagnostics/outputs/d1_scale_mechanism.json
  access_diagnostics/outputs/d1_scale_mechanism.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper_experiments"))

from common import (  # noqa: E402
    ControlledRadioMapDataset,
    TransRadioUNet,
    load_state_dict_file,
    set_reproducibility,
)

SEEDS = (42, 123, 3407)
FACTORIAL_CELLS = ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct")
ALL_PREPROCESS = ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct", "unit_zero")
CHANNEL_NAMES = ("building", "tx", "distance")
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _sample_indices(total: int, count: int) -> List[int]:
    return np.linspace(0, total - 1, num=count, dtype=int).tolist()


def measure_input_stats(data_root: Path, n_samples: int = 400) -> Dict[str, dict]:
    """Measure input channel statistics on deterministic strided validation samples."""
    stats: Dict[str, dict] = {}
    for cell in ALL_PREPROCESS:
        ds = ControlledRadioMapDataset(data_root, phase="val", preprocess=cell, split_mode="legacy")
        idxs = _sample_indices(len(ds), n_samples)
        ch_sum = np.zeros(3, dtype=np.float64)
        ch_sq = np.zeros(3, dtype=np.float64)
        ch_max = np.zeros(3, dtype=np.float64)
        ch_min = np.full(3, np.inf, dtype=np.float64)
        ch_nz = np.zeros(3, dtype=np.float64)
        n_pix = n_samples * 256 * 256
        for idx in idxs:
            x, _, _, _, _ = ds[idx]
            arr = x.numpy().astype(np.float64)
            for c in range(3):
                ch = arr[c]
                ch_sum[c] += ch.sum()
                ch_sq[c] += np.square(ch).sum()
                ch_max[c] = max(ch_max[c], float(ch.max()))
                ch_min[c] = min(ch_min[c], float(ch.min()))
                ch_nz[c] += float((ch != 0).sum())
        cell_stat = {}
        for c, cname in enumerate(CHANNEL_NAMES):
            mean = ch_sum[c] / n_pix
            rms = float(np.sqrt(ch_sq[c] / n_pix))
            var = max(ch_sq[c] / n_pix - mean * mean, 0.0)
            cell_stat[cname] = {
                "mean": float(mean),
                "std": float(np.sqrt(var)),
                "rms": rms,
                "min": float(ch_min[c]),
                "max": float(ch_max[c]),
                "nonzero_frac": float(ch_nz[c] / n_pix),
            }
        b_rms = cell_stat["building"]["rms"]
        d_rms = cell_stat["distance"]["rms"]
        cell_stat["building_to_distance_rms_ratio"] = float(b_rms / d_rms) if d_rms > 0 else None
        cell_stat["building_to_distance_max_ratio"] = (
            float(cell_stat["building"]["max"] / cell_stat["distance"]["max"])
            if cell_stat["distance"]["max"] > 0
            else None
        )
        stats[cell] = cell_stat
    return stats


def _load_val_batch(data_root: Path, cell: str, n_samples: int = 128) -> torch.Tensor:
    ds = ControlledRadioMapDataset(data_root, phase="val", preprocess=cell, split_mode="legacy")
    idxs = _sample_indices(len(ds), n_samples)
    xs = [ds[i][0] for i in idxs]
    return torch.stack(xs, dim=0)


def measure_trained_first_layer(data_root: Path, device: torch.device) -> Dict[str, dict]:
    """Inspect layer0.0 weights and per-channel pre-activation magnitudes on saved checkpoints."""
    results: Dict[str, dict] = {}
    for cell in FACTORIAL_CELLS:
        x_val = _load_val_batch(data_root, cell, n_samples=128).to(device)
        per_seed = []
        for seed in SEEDS:
            ckpt_path = ROOT / "paper_experiments" / "results" / "factorial" / cell / f"seed_{seed}" / "best.pt"
            sd = load_state_dict_file(ckpt_path, device)
            w = sd["layer0.0.weight"].float()  # [64, 3, 3, 3]
            b = sd["layer0.0.bias"].float()    # [64]

            w_l2 = [float(w[:, c].norm(2).item()) for c in range(3)]
            w_l1 = [float(w[:, c].abs().mean().item()) for c in range(3)]

            # Exact decomposition: conv(x, W) + b = sum_c conv(x_c, W_c) + b
            with torch.no_grad():
                act_rms = []
                act_mean_abs = []
                act_sq_sum = []
                for c in range(3):
                    contrib = F.conv2d(x_val[:, c:c + 1], w[:, c:c + 1], bias=None, padding=1)
                    sq = float(contrib.square().mean().item())
                    act_sq_sum.append(sq)
                    act_rms.append(float(np.sqrt(sq)))
                    act_mean_abs.append(float(contrib.abs().mean().item()))
                full_pre = F.conv2d(x_val, w, bias=b, padding=1)
                full_rms = float(torch.sqrt(full_pre.square().mean()).item())
                post_relu_zero_frac = float((full_pre <= 0).float().mean().item())
                total_sq = sum(act_sq_sum)

            per_seed.append({
                "seed": seed,
                "weight_l2": dict(zip(CHANNEL_NAMES, w_l2)),
                "weight_mean_abs": dict(zip(CHANNEL_NAMES, w_l1)),
                "weight_l2_ratio_d_over_b": float(w_l2[2] / w_l2[0]),
                "weight_l2_ratio_d_over_tx": float(w_l2[2] / w_l2[1]),
                "preact_rms": dict(zip(CHANNEL_NAMES, act_rms)),
                "preact_mean_abs": dict(zip(CHANNEL_NAMES, act_mean_abs)),
                "preact_energy_share": dict(zip(CHANNEL_NAMES, [sq / total_sq for sq in act_sq_sum])),
                "preact_rms_ratio_b_over_d": float(act_rms[0] / act_rms[2]),
                "full_preact_rms": full_rms,
                "relu_dead_frac": post_relu_zero_frac,
            })

        def _agg(getter):
            vals = [getter(item) for item in per_seed]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

        results[cell] = {
            "per_seed": per_seed,
            "summary": {
                "weight_l2": {c: _agg(lambda s, c=c: s["weight_l2"][c]) for c in CHANNEL_NAMES},
                "weight_l2_ratio_d_over_b": _agg(lambda s: s["weight_l2_ratio_d_over_b"]),
                "preact_rms": {c: _agg(lambda s, c=c: s["preact_rms"][c]) for c in CHANNEL_NAMES},
                "preact_energy_share": {c: _agg(lambda s, c=c: s["preact_energy_share"][c]) for c in CHANNEL_NAMES},
                "preact_rms_ratio_b_over_d": _agg(lambda s: s["preact_rms_ratio_b_over_d"]),
                "full_preact_rms": _agg(lambda s: s["full_preact_rms"]),
                "relu_dead_frac": _agg(lambda s: s["relu_dead_frac"]),
            },
        }
    return results


def probe_early_optimization(data_root: Path, device: torch.device, n_steps: int = 20) -> Dict[str, dict]:
    """In-memory fresh-init & early 20-step probe across all 4 factorial cells x 3 seeds."""
    results: Dict[str, dict] = {}
    batch_size = 15
    total_needed = batch_size * n_steps

    for cell in FACTORIAL_CELLS:
        ds = ControlledRadioMapDataset(data_root, phase="train", preprocess=cell, split_mode="legacy")
        # Fixed deterministic subset of train samples across all seeds for controlled probe
        rng_data = np.random.RandomState(2026)
        indices = rng_data.choice(len(ds), size=total_needed, replace=False)
        xs_all, ys_all = [], []
        for idx in indices:
            x, y, _, _, _ = ds[int(idx)]
            xs_all.append(x)
            ys_all.append(y)
        X_all = torch.stack(xs_all, dim=0)
        Y_all = torch.stack(ys_all, dim=0)

        per_seed = []
        for seed in SEEDS:
            set_reproducibility(seed, allow_nondeterministic=False)
            model = TransRadioUNet(inputs=3, output_sigmoid=False).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
            trajectory = []
            for step in range(n_steps):
                xb = X_all[step * batch_size:(step + 1) * batch_size].to(device)
                yb = Y_all[step * batch_size:(step + 1) * batch_size].to(device)

                # Pre-activation channel decomposition at step 0 and final step
                if step in (0, n_steps - 1):
                    with torch.no_grad():
                        w = model.layer0[0].weight
                        c_rms = [
                            float(torch.sqrt(F.conv2d(xb[:, c:c + 1], w[:, c:c + 1], padding=1).square().mean()).item())
                            for c in range(3)
                        ]
                else:
                    c_rms = None

                opt.zero_grad(set_to_none=True)
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
                loss.backward()

                g = model.layer0[0].weight.grad
                g_l2 = [float(g[:, c].norm(2).item()) for c in range(3)]
                total_grad_norm = float(
                    torch.sqrt(sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None)).item()
                )
                opt.step()

                if step in (0, 1, 4, 9, 19):
                    entry = {
                        "step": step,
                        "mse": float(loss.item()),
                        "rmse_db": float(np.sqrt(loss.item()) * 80.0),
                        "grad_l2": dict(zip(CHANNEL_NAMES, g_l2)),
                        "grad_ratio_b_over_d": float(g_l2[0] / max(g_l2[2], 1e-12)),
                        "total_grad_norm": total_grad_norm,
                    }
                    if c_rms is not None:
                        entry["preact_rms"] = dict(zip(CHANNEL_NAMES, c_rms))
                        entry["preact_ratio_b_over_d"] = float(c_rms[0] / max(c_rms[2], 1e-12))
                    trajectory.append(entry)
            per_seed.append({"seed": seed, "trajectory": trajectory})

        # Aggregate step 0 and step 19 across seeds
        def _step_agg(step_idx: int, fn):
            vals = [fn(s["trajectory"][step_idx]) for s in per_seed]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

        results[cell] = {
            "per_seed": per_seed,
            "step0_summary": {
                "mse": _step_agg(0, lambda t: t["mse"]),
                "rmse_db": _step_agg(0, lambda t: t["rmse_db"]),
                "preact_rms": {c: _step_agg(0, lambda t, c=c: t["preact_rms"][c]) for c in CHANNEL_NAMES},
                "preact_ratio_b_over_d": _step_agg(0, lambda t: t["preact_ratio_b_over_d"]),
                "grad_l2": {c: _step_agg(0, lambda t, c=c: t["grad_l2"][c]) for c in CHANNEL_NAMES},
                "grad_ratio_b_over_d": _step_agg(0, lambda t: t["grad_ratio_b_over_d"]),
                "total_grad_norm": _step_agg(0, lambda t: t["total_grad_norm"]),
            },
            "step19_summary": {
                "mse": _step_agg(-1, lambda t: t["mse"]),
                "rmse_db": _step_agg(-1, lambda t: t["rmse_db"]),
                "preact_rms": {c: _step_agg(-1, lambda t, c=c: t["preact_rms"][c]) for c in CHANNEL_NAMES},
                "preact_ratio_b_over_d": _step_agg(-1, lambda t: t["preact_ratio_b_over_d"]),
                "grad_l2": {c: _step_agg(-1, lambda t, c=c: t["grad_l2"][c]) for c in CHANNEL_NAMES},
                "grad_ratio_b_over_d": _step_agg(-1, lambda t: t["grad_ratio_b_over_d"]),
            },
        }
    return results


def write_markdown(payload: dict, out_path: Path) -> None:
    lines = [
        "# D1: Input Scaling & First-Layer Channel Dominance Mechanism (R1.4)",
        "",
        "## 1. Input Channel Distributions (400 strided val samples)",
        "| Cell | Building RMS (max) | Tx RMS (max) | Distance RMS (max) | RMS ratio (b/d) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cell, st in payload["input_stats"].items():
        ratio = f"{st['building_to_distance_rms_ratio']:.1f}x" if st["building_to_distance_rms_ratio"] else "N/A"
        lines.append(
            f"| `{cell}` | {st['building']['rms']:.4f} ({st['building']['max']:.1f}) | "
            f"{st['tx']['rms']:.4f} ({st['tx']['max']:.1f}) | "
            f"{st['distance']['rms']:.4f} ({st['distance']['max']:.3f}) | {ratio} |"
        )

    lines += [
        "",
        "## 2. Trained First-Layer (`layer0.0`) Weight Compensation & Effective Pre-Activation Dominance (n=3)",
        "| Cell | `||W_b||` | `||W_tx||` | `||W_d||` | `W_d/W_b` | Pre-Act RMS (b / tx / d) | Pre-Act `b/d` | Energy Share (b / tx / d) |",
        "| --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for cell in FACTORIAL_CELLS:
        s = payload["trained_first_layer"][cell]["summary"]
        lines.append(
            f"| `{cell}` | {s['weight_l2']['building']['mean']:.3f}±{s['weight_l2']['building']['std']:.3f} | "
            f"{s['weight_l2']['tx']['mean']:.3f}±{s['weight_l2']['tx']['std']:.3f} | "
            f"{s['weight_l2']['distance']['mean']:.3f}±{s['weight_l2']['distance']['std']:.3f} | "
            f"**{s['weight_l2_ratio_d_over_b']['mean']:.2f}x** | "
            f"{s['preact_rms']['building']['mean']:.2f} / {s['preact_rms']['tx']['mean']:.2f} / {s['preact_rms']['distance']['mean']:.2f} | "
            f"**{s['preact_rms_ratio_b_over_d']['mean']:.2f}x** | "
            f"{100*s['preact_energy_share']['building']['mean']:.1f}% / {100*s['preact_energy_share']['tx']['mean']:.1f}% / {100*s['preact_energy_share']['distance']['mean']:.1f}% |"
        )

    lines += [
        "",
        "## 3. Fresh-Init (Step 0) & Early Optimization (Step 19) Probe (n=3)",
        "| Cell | Step-0 MSE (dB) | Step-0 Pre-Act `b/d` | Step-0 Grad `b/d` | Step-0 Total Grad Norm | Step-19 MSE (dB) | Step-19 Pre-Act `b/d` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in FACTORIAL_CELLS:
        s0 = payload["early_optimization"][cell]["step0_summary"]
        s19 = payload["early_optimization"][cell]["step19_summary"]
        lines.append(
            f"| `{cell}` | {s0['mse']['mean']:.4f} ({s0['rmse_db']['mean']:.1f}) | "
            f"**{s0['preact_ratio_b_over_d']['mean']:.1f}x** | "
            f"**{s0['grad_ratio_b_over_d']['mean']:.1f}x** | "
            f"{s0['total_grad_norm']['mean']:.2f} | "
            f"{s19['mse']['mean']:.4f} ({s19['rmse_db']['mean']:.1f}) | "
            f"{s19['preact_ratio_b_over_d']['mean']:.1f}x |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ROOT / "RadioMapSeer"
    print(f"[D1] Device: {device}")
    input_stats = measure_input_stats(data_root, n_samples=400)
    print("[D1] Input stats complete.")
    trained = measure_trained_first_layer(data_root, device)
    print("[D1] Trained first-layer probing complete.")
    early = probe_early_optimization(data_root, device, n_steps=20)
    print("[D1] Early optimization probing complete.")

    payload = {
        "device": str(device),
        "input_stats": input_stats,
        "trained_first_layer": trained,
        "early_optimization": early,
    }
    json_path = OUT_DIR / "d1_scale_mechanism.json"
    md_path = OUT_DIR / "d1_scale_mechanism.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(payload, md_path)
    print(f"[D1] Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
