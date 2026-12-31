"""Measure regularizer magnitudes before choosing a weight sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, *args, **kwargs):
        return it

from common import (
    ControlledRadioMapDataset,
    RegularizedMSE,
    HybridRadioUNet,
    amp_autocast,
    atomic_write_json,
    load_state_dict_file,
    parse_csv_floats,
    set_reproducibility,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quantify MSE and regularizer scales on a fixed checkpoint."
    )
    parser.add_argument("--data-root", type=Path, default=Path("RadioMapSeer"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/HybridRadioUNet_V3_best.pth"),
    )
    parser.add_argument("--phase", choices=("train", "val", "test"), default="val")
    parser.add_argument("--preprocess", default="unit_correct")
    parser.add_argument("--split-mode", choices=("legacy", "balanced"), default="legacy")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--lambdas", default="0.001,0.003,0.01,0.03,0.1,0.3")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper_experiments/diagnostics/regularizer_scale.json"),
    )
    return parser


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    set_reproducibility(42)

    dataset = ControlledRadioMapDataset(
        args.data_root.resolve(), args.phase, args.preprocess, args.split_mode
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = HybridRadioUNet(inputs=3).to(device).eval()
    model.load_state_dict(load_state_dict_file(args.checkpoint.resolve(), device))
    losses = {
        name: RegularizedMSE(name, 1.0).to(device)
        for name in ("isotropic", "radial_raw", "radial_unit_outdoor")
    }

    sum_mse = 0.0
    sum_regularizer: Dict[str, float] = {name: 0.0 for name in losses}
    num_samples = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm(loader, desc="regularizer scale")):
            if args.batches and batch_index >= args.batches:
                break
            inputs, targets = batch[0].to(device), batch[1].to(device)
            with amp_autocast(device, use_amp):
                predictions = model(inputs)
            mse = F.mse_loss(predictions.float(), targets.float())
            batch_size = inputs.shape[0]
            sum_mse += float(mse.item()) * batch_size
            for name, loss in losses.items():
                regularizer = loss.regularizer(predictions.float(), inputs.float())
                sum_regularizer[name] += float(regularizer.item()) * batch_size
            num_samples += batch_size

    if num_samples == 0:
        raise RuntimeError("No samples were processed.")
    mse_mean = sum_mse / num_samples
    lambdas = parse_csv_floats(args.lambdas)
    payload: Dict[str, object] = {
        "checkpoint": args.checkpoint.as_posix(),
        "phase": args.phase,
        "preprocess": args.preprocess,
        "samples": num_samples,
        "mse_normalized": mse_mean,
        "regularizers": {},
    }

    rows: List[Dict[str, object]] = []
    for name in losses:
        reg_mean = sum_regularizer[name] / num_samples
        ratios = {
            f"lambda_{value:.10g}": value * reg_mean / max(mse_mean, 1e-15)
            for value in lambdas
        }
        payload["regularizers"][name] = {
            "raw_mean": reg_mean,
            "lambda_to_weighted_reg_over_mse": ratios,
        }
        for value in lambdas:
            rows.append(
                {
                    "regularizer": name,
                    "lambda": value,
                    "mse_normalized": mse_mean,
                    "regularizer_raw": reg_mean,
                    "weighted_regularizer_to_mse": value
                    * reg_mean
                    / max(mse_mean, 1e-15),
                }
            )

    output = args.output.resolve()
    atomic_write_json(output, payload)
    csv_path = output.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"samples: {num_samples}")
    print(f"MSE: {mse_mean:.8g}")
    for name in losses:
        reg_mean = sum_regularizer[name] / num_samples
        print(f"{name}: raw={reg_mean:.8g}")
        for value in lambdas:
            ratio = value * reg_mean / max(mse_mean, 1e-15)
            print(f"  lambda={value:g}: weighted_reg/MSE={ratio:.6g}")
    print(f"saved: {output}")
    print(f"saved: {csv_path}")


if __name__ == "__main__":
    main()
