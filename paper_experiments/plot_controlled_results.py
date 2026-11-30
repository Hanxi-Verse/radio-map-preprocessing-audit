"""Plot multi-seed controlled results in the visual style of the paper figures."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams


FACTORIAL_ORDER = ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot aggregated controlled experiments.")
    parser.add_argument(
        "--runs", type=Path, default=Path("paper_experiments/summary/runs.csv")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/figures/fig3_controlled_ablation"),
    )
    parser.add_argument("--dpi", type=int, default=1200)
    return parser


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_std(values: Sequence[float]):
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#D9DADD", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#BFC2C7")
        spine.set_linewidth(0.8)
    ax.tick_params(length=2.5, width=0.7, colors="#303236")


def annotate_mean(
    ax: plt.Axes,
    xpos: float,
    mean: float,
    std: float,
    values: Sequence[float],
    color: str,
    *,
    x_offset: float = 0.0,
    horizontal_alignment: str = "center",
) -> None:
    """Place a mean label above both the error bar and seed trajectories."""
    upper_extent = max(mean + std, max(values))
    ax.annotate(
        f"{mean:.3f}",
        (xpos, upper_extent),
        xytext=(x_offset, 5),
        textcoords="offset points",
        ha=horizontal_alignment,
        va="bottom",
        fontsize=7,
        fontweight="semibold",
        color=color,
        bbox={
            "boxstyle": "square,pad=0.08",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.92,
        },
        annotation_clip=False,
        zorder=10,
    )


def plot_factorial(ax: plt.Axes, rows: Sequence[Dict[str, str]]) -> None:
    selected = [row for row in rows if row["study"] == "factorial"]
    by_seed: Dict[int, Dict[str, float]] = defaultdict(dict)
    for row in selected:
        by_seed[int(row["seed"])][row["cell"]] = float(row["test_rmse_db"])
    complete = {
        seed: values
        for seed, values in by_seed.items()
        if all(config in values for config in FACTORIAL_ORDER)
    }
    if not complete:
        raise RuntimeError("No seed has all four factorial cells.")

    x = np.array([0.0, 1.0])
    series = (
        ("Byte-scale building/Tx", "byte_buggy", "byte_correct", "#3B528B"),
        ("Unit-scale building/Tx", "unit_buggy", "unit_correct", "#5EC962"),
    )
    for label, invalid_key, correct_key, color in series:
        for seed, values in sorted(complete.items()):
            ax.plot(
                x,
                [values[invalid_key], values[correct_key]],
                color=color,
                alpha=0.22,
                linewidth=0.7,
                marker="o",
                markersize=2.5,
            )
        invalid_values = [values[invalid_key] for values in complete.values()]
        correct_values = [values[correct_key] for values in complete.values()]
        means = []
        stds = []
        for values in (invalid_values, correct_values):
            mean, std = mean_std(values)
            means.append(mean)
            stds.append(std)
        ax.errorbar(
            x,
            means,
            yerr=stds,
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=5.0,
            markeredgecolor="white",
            markeredgewidth=0.7,
            capsize=3,
            label=label,
            zorder=5,
        )
        for xpos, mean, std, values in zip(
            x, means, stds, (invalid_values, correct_values)
        ):
            annotate_mean(ax, xpos, mean, std, values, color)

    ax.set_xticks(x)
    ax.set_xticklabels(("Tx-independent\nfield", "Tx-centered\ndistance"))
    ax.set_ylabel("Test RMSE (dB)")
    ax.set_title("(a) Preprocessing factorial", fontweight="bold", pad=7)
    ax.legend(frameon=False, fontsize=7, loc="best")
    ax.margins(y=0.10)
    style_axes(ax)


def plot_regularizer(ax: plt.Axes, rows: Sequence[Dict[str, str]]) -> None:
    selected = [
        row
        for row in rows
        if row["study"] == "regularizer"
        and row["regularizer"] == "radial_unit_outdoor"
    ]
    if not selected:
        ax.text(
            0.5,
            0.5,
            "Regularizer runs not available",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#55585D",
        )
        ax.set_title("(b) Scale-calibrated radial prior", fontweight="bold", pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        style_axes(ax)
        return

    by_lambda: Dict[float, List[float]] = defaultdict(list)
    individual: Dict[int, Dict[float, float]] = defaultdict(dict)
    for row in selected:
        value = float(row["lambda"])
        rmse = float(row["test_rmse_db"])
        by_lambda[value].append(rmse)
        individual[int(row["seed"])][value] = rmse
    lambdas = sorted(by_lambda)
    positions = np.arange(len(lambdas), dtype=float)

    for seed, values in sorted(individual.items()):
        if all(value in values for value in lambdas):
            ax.plot(
                positions,
                [values[value] for value in lambdas],
                color="#B63679",
                alpha=0.2,
                linewidth=0.7,
                marker="o",
                markersize=2.5,
            )
    means = []
    stds = []
    for value in lambdas:
        mean, std = mean_std(by_lambda[value])
        means.append(mean)
        stds.append(std)
    ax.errorbar(
        positions,
        means,
        yerr=stds,
        color="#B63679",
        linewidth=1.8,
        marker="o",
        markersize=5.0,
        markeredgecolor="white",
        markeredgewidth=0.7,
        capsize=3,
        zorder=5,
    )
    for index, (xpos, mean, std, value) in enumerate(
        zip(positions, means, stds, lambdas)
    ):
        if index == 2:
            annotate_mean(
                ax,
                xpos,
                mean,
                std,
                by_lambda[value],
                "#8E2A62",
                x_offset=-6,
                horizontal_alignment="right",
            )
        else:
            annotate_mean(
                ax, xpos, mean, std, by_lambda[value], "#8E2A62"
            )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{value:g}" for value in lambdas])
    ax.set_xlabel(r"Regularizer weight $\lambda$")
    ax.set_ylabel("Test RMSE (dB)")
    ax.set_title("(b) Scale-calibrated radial prior", fontweight="bold", pad=7)
    ax.margins(y=0.10)
    style_axes(ax)


def main() -> None:
    args = build_parser().parse_args()
    rows = load_rows(args.runs.resolve())
    rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)
    fig.patch.set_facecolor("white")
    plot_factorial(axes[0], rows)
    plot_regularizer(axes[1], rows)

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output.with_suffix(".pdf")
    png_path = output.parent / f"{output.name}_{args.dpi}dpi.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, bbox_inches="tight", facecolor="white", dpi=args.dpi)
    plt.close(fig)
    print(f"saved: {pdf_path}")
    print(f"saved: {png_path}")


if __name__ == "__main__":
    main()
