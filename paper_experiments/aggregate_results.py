"""Aggregate completed runs and compute seed-paired factorial effects."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from scipy.stats import t as student_t

from common import atomic_write_json


FACTORIAL_CONFIGS = ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate controlled experiment results.")
    parser.add_argument(
        "--results-root", type=Path, default=Path("paper_experiments/results")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper_experiments/summary")
    )
    parser.add_argument("--include-limited", action="store_true")
    return parser


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_std_ci(values: Sequence[float]) -> Dict[str, float]:
    count = len(values)
    mean = statistics.mean(values)
    if count < 2:
        return {
            "n": float(count),
            "mean": mean,
            "std": float("nan"),
            "ci95_half_width": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    std = statistics.stdev(values)
    half_width = student_t.ppf(0.975, count - 1) * std / math.sqrt(count)
    return {
        "n": float(count),
        "mean": mean,
        "std": std,
        "ci95_half_width": half_width,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def load_runs(results_root: Path, include_limited: bool) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in sorted(results_root.rglob("metrics.json")):
        with path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        if metrics.get("status") != "complete":
            continue
        if not include_limited and (
            int(metrics.get("max_train_batches", 0)) > 0
            or int(metrics.get("max_eval_batches", 0)) > 0
        ):
            continue
        spec = metrics["run_spec"]
        rows.append(
            {
                "study": spec["study"],
                "cell": spec["cell"],
                "preprocess": spec["preprocess"],
                "regularizer": spec["regularizer"],
                "lambda": float(spec["lambda"]),
                "seed": int(spec["seed"]),
                "best_epoch": int(metrics["best_epoch"]),
                "val_rmse_db": float(metrics["val"]["rmse_db"]),
                "val_mae_db": float(metrics["val"]["mae_db"]),
                "test_rmse_db": float(metrics["test"]["rmse_db"]),
                "test_mae_db": float(metrics["test"]["mae_db"]),
                "test_weighted_regularizer_to_mse": float(
                    metrics["test"]["weighted_regularizer_to_mse"]
                ),
                "metrics_path": path.relative_to(results_root).as_posix(),
            }
        )
    return rows


def summarize_runs(runs: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in runs:
        groups[(str(row["study"]), str(row["cell"]))].append(row)

    summary: List[Dict[str, object]] = []
    for (study, cell), group in sorted(groups.items()):
        first = group[0]
        val_stats = mean_std_ci([float(row["val_rmse_db"]) for row in group])
        test_stats = mean_std_ci([float(row["test_rmse_db"]) for row in group])
        mae_stats = mean_std_ci([float(row["test_mae_db"]) for row in group])
        ratio_stats = mean_std_ci(
            [float(row["test_weighted_regularizer_to_mse"]) for row in group]
        )
        summary.append(
            {
                "study": study,
                "cell": cell,
                "preprocess": first["preprocess"],
                "regularizer": first["regularizer"],
                "lambda": first["lambda"],
                "n": int(test_stats["n"]),
                "val_rmse_mean": val_stats["mean"],
                "val_rmse_std": val_stats["std"],
                "test_rmse_mean": test_stats["mean"],
                "test_rmse_std": test_stats["std"],
                "test_rmse_ci95_low": test_stats["ci95_low"],
                "test_rmse_ci95_high": test_stats["ci95_high"],
                "test_mae_mean": mae_stats["mean"],
                "test_mae_std": mae_stats["std"],
                "test_weighted_regularizer_to_mse_mean": ratio_stats["mean"],
                "test_weighted_regularizer_to_mse_std": ratio_stats["std"],
            }
        )
    return summary


def factorial_effects(
    runs: Sequence[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    by_seed: Dict[int, Dict[str, float]] = defaultdict(dict)
    for row in runs:
        if row["study"] == "factorial" and row["cell"] in FACTORIAL_CONFIGS:
            by_seed[int(row["seed"])][str(row["cell"])] = float(row["test_rmse_db"])

    effect_rows: List[Dict[str, object]] = []
    for seed, values in sorted(by_seed.items()):
        if not all(config in values for config in FACTORIAL_CONFIGS):
            missing = [config for config in FACTORIAL_CONFIGS if config not in values]
            print(f"warning: seed {seed} lacks factorial cells {missing}; paired effects skipped")
            continue
        effects = {
            "distance_effect_at_byte": values["byte_correct"] - values["byte_buggy"],
            "distance_effect_at_unit": values["unit_correct"] - values["unit_buggy"],
            "normalization_effect_with_buggy": values["unit_buggy"]
            - values["byte_buggy"],
            "normalization_effect_with_correct": values["unit_correct"]
            - values["byte_correct"],
            "interaction": (
                values["unit_correct"]
                - values["unit_buggy"]
                - values["byte_correct"]
                + values["byte_buggy"]
            ),
            "combined_effect": values["unit_correct"] - values["byte_buggy"],
        }
        for effect, delta in effects.items():
            effect_rows.append(
                {
                    "seed": seed,
                    "effect": effect,
                    "delta_test_rmse_db": delta,
                    "improvement_test_rmse_db": -delta,
                }
            )

    grouped: Dict[str, List[float]] = defaultdict(list)
    for row in effect_rows:
        grouped[str(row["effect"])].append(float(row["delta_test_rmse_db"]))
    summary_rows: List[Dict[str, object]] = []
    for effect, values in sorted(grouped.items()):
        stats = mean_std_ci(values)
        summary_rows.append(
            {
                "effect": effect,
                "n": int(stats["n"]),
                "delta_rmse_mean": stats["mean"],
                "delta_rmse_std": stats["std"],
                "delta_rmse_ci95_low": stats["ci95_low"],
                "delta_rmse_ci95_high": stats["ci95_high"],
                "improvement_rmse_mean": -stats["mean"],
            }
        )
    return effect_rows, summary_rows


def regularizer_effects(
    runs: Sequence[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    grouped: Dict[Tuple[str, str], Dict[int, Dict[float, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in runs:
        if row["study"] != "regularizer":
            continue
        key = (str(row["preprocess"]), str(row["regularizer"]))
        grouped[key][int(row["seed"])][float(row["lambda"])] = float(
            row["test_rmse_db"]
        )

    effect_rows: List[Dict[str, object]] = []
    for (preprocess, regularizer), by_seed in sorted(grouped.items()):
        all_lambdas = sorted(
            {weight for values in by_seed.values() for weight in values if weight != 0.0}
        )
        for weight in all_lambdas:
            for seed, values in sorted(by_seed.items()):
                if 0.0 not in values or weight not in values:
                    continue
                delta = values[weight] - values[0.0]
                effect_rows.append(
                    {
                        "preprocess": preprocess,
                        "regularizer": regularizer,
                        "lambda": weight,
                        "seed": seed,
                        "delta_test_rmse_db_vs_zero": delta,
                        "improvement_test_rmse_db_vs_zero": -delta,
                    }
                )

    summary_rows: List[Dict[str, object]] = []
    summary_groups: Dict[Tuple[str, str, float], List[float]] = defaultdict(list)
    for row in effect_rows:
        key = (
            str(row["preprocess"]),
            str(row["regularizer"]),
            float(row["lambda"]),
        )
        summary_groups[key].append(float(row["delta_test_rmse_db_vs_zero"]))
    for (preprocess, regularizer, weight), values in sorted(summary_groups.items()):
        stats = mean_std_ci(values)
        summary_rows.append(
            {
                "preprocess": preprocess,
                "regularizer": regularizer,
                "lambda": weight,
                "n": int(stats["n"]),
                "delta_rmse_mean": stats["mean"],
                "delta_rmse_std": stats["std"],
                "delta_rmse_ci95_low": stats["ci95_low"],
                "delta_rmse_ci95_high": stats["ci95_high"],
                "improvement_rmse_mean": -stats["mean"],
            }
        )
    return effect_rows, summary_rows


def main() -> None:
    args = build_parser().parse_args()
    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(results_root, args.include_limited)
    if not runs:
        raise RuntimeError(f"No complete runs found under {results_root}")

    run_fields = list(runs[0].keys())
    write_csv(output_dir / "runs.csv", runs, run_fields)
    summary = summarize_runs(runs)
    write_csv(output_dir / "summary.csv", summary, list(summary[0].keys()))

    effect_rows, effect_summary = factorial_effects(runs)
    if effect_rows:
        write_csv(
            output_dir / "factorial_effects_by_seed.csv",
            effect_rows,
            list(effect_rows[0].keys()),
        )
        write_csv(
            output_dir / "factorial_effects_summary.csv",
            effect_summary,
            list(effect_summary[0].keys()),
        )

    regularizer_rows, regularizer_summary = regularizer_effects(runs)
    if regularizer_rows:
        write_csv(
            output_dir / "regularizer_effects_by_seed.csv",
            regularizer_rows,
            list(regularizer_rows[0].keys()),
        )
        write_csv(
            output_dir / "regularizer_effects_summary.csv",
            regularizer_summary,
            list(regularizer_summary[0].keys()),
        )

    payload = {
        "results_root": results_root.name,
        "run_count": len(runs),
        "summary": summary,
        "factorial_effects": effect_summary,
        "regularizer_effects": regularizer_summary,
        "sign_convention": (
            "delta = second condition minus first condition; negative delta means lower RMSE"
        ),
    }
    atomic_write_json(output_dir / "summary.json", payload)
    print(f"complete runs: {len(runs)}")
    print(f"saved: {output_dir / 'runs.csv'}")
    print(f"saved: {output_dir / 'summary.csv'}")
    if effect_rows:
        print(f"paired factorial seeds: {len(effect_rows) // 6}")
        print(f"saved: {output_dir / 'factorial_effects_summary.csv'}")
    if regularizer_rows:
        print(f"saved: {output_dir / 'regularizer_effects_summary.csv'}")


if __name__ == "__main__":
    main()
