"""Regenerate the distance audit and optional historical prediction figures."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import rcParams

from common import (
    DB_RANGE,
    ControlledRadioMapDataset,
    HybridRadioUNet,
    load_state_dict_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Regenerate corrected paper figures.")
    parser.add_argument(
        "--figure",
        choices=("distance", "prediction", "all"),
        default="distance",
        help="The distance audit needs no checkpoint; prediction panels are optional.",
    )
    parser.add_argument("--data-root", type=Path, default=Path("RadioMapSeer"))
    parser.add_argument(
        "--baseline", type=Path,
        default=Path("checkpoints/HybridRadioUNet_V2_epoch_40.pth"),
    )
    parser.add_argument(
        "--corrected",
        type=Path,
        default=Path("checkpoints/HybridRadioUNet_V3_best.pth"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/figures")
    )
    parser.add_argument("--distance-index", type=int, default=0)
    parser.add_argument("--test-indices", type=int, nargs="+", default=(4728, 5494))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dpi", type=int, default=1200)
    return parser


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def show_panel(ax: plt.Axes, array: np.ndarray, cmap: str, vmin: float, vmax: float):
    image = ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#BFC2C7")
        spine.set_linewidth(0.8)
    return image


def tx_location(tx: np.ndarray) -> Tuple[float, float]:
    rows, columns = np.where(tx > 0)
    if len(rows) == 0:
        raise ValueError("Tx mask contains no nonzero pixel.")
    return float(columns.mean()), float(rows.mean())


def mark_tx(ax: plt.Axes, x: float, y: float) -> None:
    ax.scatter([x], [y], s=95, c="#7A7D81", edgecolors="none", zorder=4)
    ax.scatter([x], [y], s=58, c="#F02F35", edgecolors="white", linewidths=1.2, zorder=5)
    ax.annotate(
        "Tx",
        (x, y),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="square,pad=0.15", facecolor="black", edgecolor="black"),
        zorder=6,
    )


def save_figure(fig: plt.Figure, base: Path, dpi: int) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = base.with_suffix(".pdf")
    png_path = base.parent / f"{base.name}_{dpi}dpi.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, bbox_inches="tight", facecolor="white", dpi=dpi)
    print(f"saved: {pdf_path}")
    print(f"saved: {png_path}")


def plot_distance_figure(
    data_root: Path, output_dir: Path, index: int, dpi: int
) -> None:
    invalid = ControlledRadioMapDataset(data_root, "val", "byte_buggy", "legacy")
    corrected = ControlledRadioMapDataset(data_root, "val", "unit_correct", "legacy")
    invalid_inputs = invalid[index][0].numpy()
    corrected_inputs = corrected[index][0].numpy()
    building = corrected_inputs[0]
    tx = corrected_inputs[1]
    invalid_distance = invalid_inputs[2]
    corrected_distance = corrected_inputs[2]
    x, y = tx_location(tx)

    fig = plt.figure(figsize=(7.16, 1.95), constrained_layout=True)
    grid = fig.add_gridspec(1, 5, width_ratios=(1, 1, 1, 1, 0.055))
    axes = [fig.add_subplot(grid[0, column]) for column in range(4)]
    color_axis = fig.add_subplot(grid[0, 4])
    fig.patch.set_facecolor("white")

    show_panel(axes[0], building, "gray_r", 0, 1)
    axes[0].set_title("(a) Building map", fontweight="bold", pad=6)

    show_panel(axes[1], building, "gray_r", 0, 1)
    axes[1].images[0].set_alpha(0.22)
    mark_tx(axes[1], x, y)
    axes[1].set_title("(b) Tx location", fontweight="bold", pad=6)

    show_panel(axes[2], invalid_distance, "viridis", 0, 1)
    mark_tx(axes[2], x, y)
    axes[2].set_title("(c) Tx-independent field", fontweight="bold", pad=6)
    axes[2].text(
        0.05,
        0.93,
        rf"$\sigma={invalid_distance.std():.2f}$",
        transform=axes[2].transAxes,
        ha="left",
        va="top",
        fontsize=7,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BFC2C7", alpha=0.88),
    )

    image = show_panel(axes[3], corrected_distance, "viridis", 0, 1)
    mark_tx(axes[3], x, y)
    axes[3].set_title("(d) Tx-centered distance", fontweight="bold", pad=6)
    axes[3].text(
        0.05,
        0.93,
        rf"$\sigma={corrected_distance.std():.2f}$",
        transform=axes[3].transAxes,
        ha="left",
        va="top",
        fontsize=7,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BFC2C7", alpha=0.88),
    )
    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_label("Normalized distance", fontweight="bold", labelpad=5)
    colorbar.outline.set_edgecolor("#BFC2C7")
    save_figure(fig, output_dir / "fig1_distance_channel_corrected", dpi)
    plt.close(fig)


@torch.no_grad()
def predict(
    model: HybridRadioUNet,
    dataset: ControlledRadioMapDataset,
    index: int,
    device: torch.device,
):
    inputs, target, _, map_id, tx_index = dataset[index]
    prediction_raw = model(inputs.unsqueeze(0).to(device))[0, 0].float().cpu()
    prediction = prediction_raw.clamp(0.0, 1.0)
    error_db = (prediction - target[0]) * DB_RANGE
    rmse = math.sqrt(float(error_db.square().mean().item()))
    return inputs.numpy(), target[0].numpy(), prediction.numpy(), rmse, map_id, tx_index


def plot_prediction_figure(
    data_root: Path,
    output_dir: Path,
    indices,
    baseline_path: Path,
    corrected_path: Path,
    device: torch.device,
    dpi: int,
) -> None:
    baseline_data = ControlledRadioMapDataset(data_root, "test", "byte_buggy", "legacy")
    corrected_data = ControlledRadioMapDataset(data_root, "test", "unit_correct", "legacy")
    baseline = HybridRadioUNet(inputs=3).to(device).eval()
    baseline.load_state_dict(load_state_dict_file(baseline_path, device))
    corrected = HybridRadioUNet(inputs=3).to(device).eval()
    corrected.load_state_dict(load_state_dict_file(corrected_path, device))

    row_count = len(indices)
    fig = plt.figure(figsize=(7.16, 1.75 * row_count), constrained_layout=True)
    grid = fig.add_gridspec(row_count, 5, width_ratios=(1, 1, 1, 1, 0.055))
    axes = [
        [fig.add_subplot(grid[row, column]) for column in range(4)]
        for row in range(row_count)
    ]
    color_axis = fig.add_subplot(grid[:, 4])
    fig.patch.set_facecolor("white")
    column_titles = (
        "(a) Buildings",
        "(b) DPM target",
        "(c) Archived baseline",
        "(d) Bundled correction",
    )

    image = None
    for row, index in enumerate(indices):
        base_input, _, base_pred, base_rmse, map_id, tx_index = predict(
            baseline, baseline_data, int(index), device
        )
        clean_input, target, clean_pred, clean_rmse, clean_map_id, clean_tx = predict(
            corrected, corrected_data, int(index), device
        )
        if (map_id, tx_index) != (clean_map_id, clean_tx):
            raise RuntimeError("Controlled datasets do not refer to the same sample.")

        show_panel(axes[row][0], clean_input[0], "gray_r", 0, 1)
        image = show_panel(axes[row][1], target, "magma", 0, 1)
        show_panel(axes[row][2], base_pred, "magma", 0, 1)
        show_panel(axes[row][3], clean_pred, "magma", 0, 1)
        for column, title in enumerate(column_titles):
            if row == 0:
                axes[row][column].set_title(title, fontweight="bold", pad=6)

        axes[row][0].text(
            -0.22,
            0.5,
            f"Test #{int(index)}\nmap {map_id}, Tx {tx_index}",
            transform=axes[row][0].transAxes,
            ha="right",
            va="center",
            fontsize=7,
            fontweight="bold",
            color="#45484D",
        )
        box = dict(
            boxstyle="round,pad=0.28",
            facecolor="white",
            edgecolor="#BFC2C7",
            alpha=0.9,
        )
        axes[row][2].text(
            0.05,
            0.08,
            f"RMSE {base_rmse:.2f} dB",
            transform=axes[row][2].transAxes,
            fontsize=7,
            fontweight="bold",
            bbox=box,
        )
        axes[row][3].text(
            0.05,
            0.08,
            f"RMSE {clean_rmse:.2f} dB",
            transform=axes[row][3].transAxes,
            fontsize=7,
            fontweight="bold",
            bbox=box,
        )
        axes[row][3].text(
            0.95,
            0.08,
            f"-{base_rmse - clean_rmse:.2f}",
            transform=axes[row][3].transAxes,
            ha="right",
            fontsize=7,
            fontweight="bold",
            color="#14833B",
        )

    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_label("Normalized path gain", fontweight="bold", labelpad=5)
    colorbar.outline.set_edgecolor("#BFC2C7")
    save_figure(fig, output_dir / "fig2_pred_comparison_corrected", dpi)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    if args.figure in ("distance", "all"):
        plot_distance_figure(data_root, output_dir, args.distance_index, args.dpi)
    if args.figure in ("prediction", "all"):
        plot_prediction_figure(
            data_root,
            output_dir,
            args.test_indices,
            args.baseline.resolve(),
            args.corrected.resolve(),
            device,
            args.dpi,
        )


if __name__ == "__main__":
    main()
