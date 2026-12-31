"""Run controlled factorial or regularizer experiments with resumable logging."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, *args, **kwargs):
        return it

from common import (
    DB_RANGE,
    PREPROCESS_SPECS,
    ControlledRadioMapDataset,
    RegularizedMSE,
    HybridRadioUNet,
    amp_autocast,
    atomic_write_json,
    count_parameters,
    environment_metadata,
    load_torch_file,
    make_grad_scaler,
    parse_csv_floats,
    parse_csv_ints,
    parse_csv_strings,
    seed_worker,
    set_reproducibility,
    sha256_file,
    stable_float_tag,
)


FACTORIAL_CONFIGS = ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Controlled, multi-seed RadioMapSeer experiments."
    )
    parser.add_argument("--study", choices=("factorial", "regularizer"), default="factorial")
    parser.add_argument("--data-root", type=Path, default=Path("RadioMapSeer"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("paper_experiments/results")
    )
    parser.add_argument("--split-mode", choices=("legacy", "balanced"), default="legacy")
    parser.add_argument(
        "--configs", default=",".join(FACTORIAL_CONFIGS),
        help="Comma-separated preprocessing configs for the factorial study.",
    )
    parser.add_argument(
        "--preprocess", default="unit_correct",
        help="Preprocessing config for the regularizer study.",
    )
    parser.add_argument(
        "--regularizers", default="radial_unit_outdoor",
        help="Comma-separated regularizers for the regularizer study.",
    )
    parser.add_argument(
        "--lambdas", default="0,0.003,0.03,0.3",
        help="Comma-separated weights for the regularizer study.",
    )
    parser.add_argument("--seeds", default="42,123,3407")
    parser.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="0 selects 50 epochs for factorial and 80 for regularizer studies.",
    )
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--eval-workers", type=int, default=None,
        help="Validation/test workers; omitted uses --workers.",
    )
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--peak-lr",
        type=float,
        default=0.0,
        help="0 selects 1e-4 for factorial and 5e-4 for regularizer studies.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--amp-factorial",
        action="store_true",
        help="Opt in to AMP for byte/unit factorial runs; FP32 is the safe default.",
    )
    parser.add_argument("--allow-nondeterministic", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--pause-file", type=Path, default=None,
        help="Exit with code 75 at a saved epoch boundary when this file exists.",
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    return parser


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment.")
    return device


def make_loader(
    dataset: ControlledRadioMapDataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
    generator: Optional[torch.Generator],
    pin_memory: bool,
    drop_last: bool = False,
    prefetch_factor: int = 2,
) -> DataLoader:
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)


def shutdown_loader_workers(loader: DataLoader) -> None:
    """Release persistent Windows worker processes before opening another pool."""
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None


def lr_multiplier(epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(1, warmup_epochs))
    progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def atomic_torch_save(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(temporary))
    os.replace(str(temporary), str(path))


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def append_log(path: Path, message: str) -> None:
    timestamped = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(timestamped, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(timestamped + "\n")


def capture_rng_state(generator: torch.Generator) -> Dict[str, object]:
    state: Dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader_generator": generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, object], generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # A CUDA map_location also moves serialized CPU RNG tensors to CUDA.
    # PyTorch's CPU and DataLoader generators require CPU ByteTensors.
    torch.set_rng_state(state["torch"].cpu())
    generator.set_state(state["loader_generator"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["cuda"]])


def checkpoint_payload(
    model: HybridRadioUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler,
    epoch: int,
    best_epoch: int,
    best_val_rmse: float,
    history: List[Dict[str, object]],
    generator: torch.Generator,
    run_spec: Dict[str, object],
) -> Dict[str, object]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_val_rmse_db": best_val_rmse,
        "history": history,
        "rng_state": capture_rng_state(generator),
        "run_spec": run_spec,
    }


@torch.no_grad()
def evaluate(
    model: HybridRadioUNet,
    criterion: RegularizedMSE,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 0,
    collect_per_sample: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    model.eval()
    sum_squared_error = 0.0
    sum_absolute_error = 0.0
    num_pixels = 0
    sum_reg = 0.0
    num_samples = 0
    per_sample: List[Dict[str, object]] = []

    for batch_number, batch in enumerate(loader):
        if max_batches and batch_number >= max_batches:
            break
        inputs, targets, indices, map_ids, tx_indices = batch
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with amp_autocast(device, use_amp):
            predictions = model(inputs)
            _, _, regularizer = criterion(predictions, targets, inputs)

        errors_db = (predictions.float() - targets.float()) * DB_RANGE
        sum_squared_error += errors_db.square().sum().item()
        sum_absolute_error += errors_db.abs().sum().item()
        num_pixels += targets.numel()
        batch_size = inputs.shape[0]
        sum_reg += float(regularizer.float().item()) * batch_size
        num_samples += batch_size

        if collect_per_sample:
            clamped_errors_db = (
                predictions.float().clamp(0.0, 1.0) - targets.float()
            ) * DB_RANGE
            raw_rmse = torch.sqrt(errors_db.square().flatten(1).mean(dim=1))
            raw_mae = errors_db.abs().flatten(1).mean(dim=1)
            clamped_rmse = torch.sqrt(
                clamped_errors_db.square().flatten(1).mean(dim=1)
            )
            for position in range(batch_size):
                per_sample.append(
                    {
                        "sample_index": int(indices[position]),
                        "map_id": int(map_ids[position]),
                        "tx_index": int(tx_indices[position]),
                        "rmse_db_raw": float(raw_rmse[position].item()),
                        "mae_db_raw": float(raw_mae[position].item()),
                        "rmse_db_clamped": float(clamped_rmse[position].item()),
                    }
                )

    if num_pixels == 0:
        raise RuntimeError("Evaluation loader produced no samples.")
    mse_normalized = sum_squared_error / (num_pixels * DB_RANGE * DB_RANGE)
    reg_mean = sum_reg / max(1, num_samples)
    weighted_reg = criterion.weight * reg_mean
    metrics = {
        "rmse_db": math.sqrt(sum_squared_error / num_pixels),
        "mae_db": sum_absolute_error / num_pixels,
        "mse_normalized": mse_normalized,
        "regularizer": reg_mean,
        "weighted_regularizer": weighted_reg,
        "weighted_regularizer_to_mse": weighted_reg / max(mse_normalized, 1e-15),
        "samples": float(num_samples),
        "pixels": float(num_pixels),
    }
    return metrics, per_sample


def train_one_epoch(
    model: HybridRadioUNet,
    criterion: RegularizedMSE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    epochs: int,
    max_batches: int,
) -> Dict[str, float]:
    model.train()
    sum_total = 0.0
    sum_mse = 0.0
    sum_reg = 0.0
    num_samples = 0
    progress = tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False)
    for batch_number, batch in enumerate(progress):
        if max_batches and batch_number >= max_batches:
            break
        inputs, targets = batch[0], batch[1]
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with amp_autocast(device, use_amp):
            predictions = model(inputs)
            total, mse, regularizer = criterion(predictions, targets, inputs)
        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = inputs.shape[0]
        num_samples += batch_size
        sum_total += float(total.detach().item()) * batch_size
        sum_mse += float(mse.detach().item()) * batch_size
        sum_reg += float(regularizer.detach().item()) * batch_size
        progress.set_postfix(loss=f"{total.detach().item():.6f}")

    if num_samples == 0:
        raise RuntimeError("Training loader produced no samples.")
    mse_mean = sum_mse / num_samples
    reg_mean = sum_reg / num_samples
    return {
        "train_total": sum_total / num_samples,
        "train_mse": mse_mean,
        "train_regularizer": reg_mean,
        "train_weighted_regularizer_to_mse": (
            criterion.weight * reg_mean / max(mse_mean, 1e-15)
        ),
        "train_samples": float(num_samples),
    }


def make_run_plan(args: argparse.Namespace) -> List[Dict[str, object]]:
    seeds = parse_csv_ints(args.seeds)
    if not seeds:
        raise ValueError("At least one seed is required.")
    plan: List[Dict[str, object]] = []
    if args.study == "factorial":
        configs = parse_csv_strings(args.configs)
        unknown = sorted(set(configs) - set(PREPROCESS_SPECS))
        if unknown:
            raise ValueError(f"Unknown preprocessing configs: {unknown}")
        for config in configs:
            for seed in seeds:
                plan.append(
                    {
                        "study": "factorial",
                        "cell": config,
                        "preprocess": config,
                        "regularizer": "none",
                        "lambda": 0.0,
                        "seed": seed,
                        "recipe": "adam_fixed_fp32",
                    }
                )
    else:
        if args.preprocess not in PREPROCESS_SPECS:
            raise ValueError(f"Unknown preprocessing config: {args.preprocess}")
        regularizers = parse_csv_strings(args.regularizers)
        unknown = sorted(set(regularizers) - set(RegularizedMSE.VALID_KINDS))
        if unknown:
            raise ValueError(f"Unknown regularizers: {unknown}")
        lambdas = parse_csv_floats(args.lambdas)
        for regularizer in regularizers:
            if regularizer == "radial_unit_outdoor" and args.preprocess != "unit_correct":
                raise ValueError(
                    "radial_unit_outdoor requires --preprocess unit_correct so its outdoor mask "
                    "and Tx-centered radial direction are well defined."
                )
            for value in lambdas:
                cell = f"{regularizer}_lambda_{stable_float_tag(value)}"
                for seed in seeds:
                    plan.append(
                        {
                            "study": "regularizer",
                            "cell": cell,
                            "preprocess": args.preprocess,
                            "regularizer": regularizer,
                            "lambda": value,
                            "seed": seed,
                            "recipe": "adamw_warmup_cosine_amp",
                        }
                    )
    return plan


def run_directory(output_root: Path, run_spec: Dict[str, object]) -> Path:
    return (
        output_root
        / str(run_spec["study"])
        / str(run_spec["cell"])
        / f"seed_{run_spec['seed']}"
    )


def dry_run(args: argparse.Namespace, run_spec: Dict[str, object], device: torch.device) -> None:
    set_reproducibility(int(run_spec["seed"]), args.allow_nondeterministic)
    dataset = ControlledRadioMapDataset(
        args.data_root, "train", str(run_spec["preprocess"]), args.split_mode
    )
    loader = make_loader(dataset, 1, False, 0, None, device.type == "cuda")
    inputs, targets = next(iter(loader))[:2]
    inputs = inputs.to(device)
    targets = targets.to(device)
    model = HybridRadioUNet(inputs=3).to(device)
    criterion = RegularizedMSE(
        str(run_spec["regularizer"]), float(run_spec["lambda"])
    ).to(device)
    with torch.no_grad():
        predictions = model(inputs)
        total, mse, regularizer = criterion(predictions, targets, inputs)
    if any(not torch.isfinite(value).all().item() for value in (
        inputs, targets, predictions, total, mse, regularizer
    )):
        raise RuntimeError("Smoke check found non-finite inputs, predictions or losses.")
    if inputs.shape != (1, 3, 256, 256) or predictions.shape != targets.shape:
        raise RuntimeError("Smoke check found unexpected input/output shapes.")
    if str(run_spec["preprocess"]).startswith("unit_"):
        if inputs[:, :2].min().item() < 0 or inputs[:, :2].max().item() > 1:
            raise RuntimeError("Unit-scaled building/Tx channels must be in [0, 1].")
    if run_spec["preprocess"] == "unit_zero" and torch.count_nonzero(inputs[:, 2]).item():
        raise RuntimeError("unit_zero smoke check found a nonzero distance channel.")
    print(f"dry-run device: {device}")
    print(f"parameters: {count_parameters(model)}")
    print(f"run spec: {json.dumps(run_spec, sort_keys=True)}")
    print(f"input shape: {tuple(inputs.shape)} target shape: {tuple(targets.shape)}")
    for channel, name in enumerate(("building", "tx", "distance")):
        values = inputs[:, channel]
        print(
            f"{name}: min={values.min().item():.6f} max={values.max().item():.6f} "
            f"std={values.std().item():.6f}"
        )
    print(
        f"forward: pred={tuple(predictions.shape)} total={total.item():.6g} "
        f"mse={mse.item():.6g} reg={regularizer.item():.6g}"
    )


def execute_run(
    args: argparse.Namespace,
    run_spec: Dict[str, object],
    device: torch.device,
) -> bool:
    output_root = args.output_root.resolve()
    directory = run_directory(output_root, run_spec)
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "metrics.json"
    log_path = directory / "run.log"
    if metrics_path.is_file():
        append_log(log_path, "Complete metrics already exist; skipping run.")
        return True

    seed = int(run_spec["seed"])
    set_reproducibility(seed, args.allow_nondeterministic)
    use_amp = (
        device.type == "cuda"
        and not args.no_amp
        and (run_spec["study"] == "regularizer" or args.amp_factorial)
    )
    pin_memory = device.type == "cuda"
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)

    datasets = {
        phase: ControlledRadioMapDataset(
            args.data_root,
            phase,
            str(run_spec["preprocess"]),
            args.split_mode,
        )
        for phase in ("train", "val", "test")
    }
    eval_workers = args.workers if args.eval_workers is None else args.eval_workers
    train_loader = make_loader(
        datasets["train"],
        args.batch_size,
        True,
        args.workers,
        loader_generator,
        pin_memory,
        drop_last=True,
        prefetch_factor=args.prefetch_factor,
    )
    val_loader = make_loader(
        datasets["val"],
        args.eval_batch_size,
        False,
        eval_workers,
        None,
        pin_memory,
        prefetch_factor=args.prefetch_factor,
    )
    test_loader = make_loader(
        datasets["test"],
        args.eval_batch_size,
        False,
        eval_workers,
        None,
        pin_memory,
        prefetch_factor=args.prefetch_factor,
    )

    model = HybridRadioUNet(inputs=3).to(device)
    criterion = RegularizedMSE(
        str(run_spec["regularizer"]), float(run_spec["lambda"])
    ).to(device)
    if run_spec["study"] == "factorial":
        effective_lr = args.peak_lr if args.peak_lr > 0 else 1e-4
        optimizer = torch.optim.Adam(model.parameters(), lr=effective_lr)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)
    else:
        effective_lr = args.peak_lr if args.peak_lr > 0 else 5e-4
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=effective_lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda epoch: lr_multiplier(epoch, args.epochs, args.warmup_epochs),
        )
    scaler = make_grad_scaler(use_amp)

    history: List[Dict[str, object]] = []
    start_epoch = 1
    best_epoch = -1
    best_val_rmse = float("inf")
    last_path = directory / "last.pt"
    best_path = directory / "best.pt"
    if last_path.is_file() and not args.no_resume:
        checkpoint = load_torch_file(last_path, device, weights_only=False)
        if checkpoint.get("run_spec") != run_spec:
            raise RuntimeError(f"Run spec mismatch in existing checkpoint: {last_path}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["epoch"]) + 1
        best_epoch = int(checkpoint["best_epoch"])
        best_val_rmse = float(checkpoint["best_val_rmse_db"])
        restore_rng_state(checkpoint["rng_state"], loader_generator)
        append_log(log_path, f"Resuming at epoch {start_epoch} from {last_path}.")
    elif last_path.is_file():
        raise RuntimeError(
            f"Incomplete run exists at {directory}. Remove --no-resume or choose a new output root."
        )

    manifest = {
        "run_spec": run_spec,
        "arguments": dict(vars(args)),
        "effective_training": {
            "optimizer": optimizer.__class__.__name__,
            "learning_rate": effective_lr,
            "weight_decay": (
                args.weight_decay if run_spec["study"] == "regularizer" else 0.0
            ),
            "scheduler": (
                "warmup_cosine" if run_spec["study"] == "regularizer" else "fixed"
            ),
            "amp": use_amp,
            "epochs": args.epochs,
        },
        "environment": environment_metadata(),
        "parameter_count": count_parameters(model),
        "split_map_ids": {
            phase: [int(value) for value in dataset.map_ids]
            for phase, dataset in datasets.items()
        },
        "code_sha256": {
            "train_controlled.py": sha256_file(Path(__file__)),
            "common.py": sha256_file(Path(__file__).with_name("common.py")),
        },
        "command": sys.argv,
    }
    manifest["arguments"]["data_root"] = str(args.data_root.resolve())
    manifest["arguments"]["output_root"] = str(output_root)
    manifest["arguments"]["pause_file"] = (
        str(args.pause_file.resolve()) if args.pause_file is not None else None
    )
    atomic_write_json(directory / "manifest.json", manifest)

    append_log(
        log_path,
        f"Starting {run_spec['cell']} seed={seed} device={device} amp={use_amp} "
        f"epochs={args.epochs} train/val/test={len(datasets['train'])}/"
        f"{len(datasets['val'])}/{len(datasets['test'])} "
        f"workers={args.workers} eval_workers={eval_workers} "
        f"prefetch_factor={args.prefetch_factor}.",
    )
    run_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model,
            criterion,
            train_loader,
            optimizer,
            scaler,
            device,
            use_amp,
            epoch,
            args.epochs,
            args.max_train_batches,
        )
        scheduler.step()
        val_metrics, _ = evaluate(
            model,
            criterion,
            val_loader,
            device,
            use_amp,
            args.max_eval_batches,
            False,
        )
        row: Dict[str, object] = {
            "epoch": epoch,
            "lr": current_lr,
            **train_metrics,
            "val_rmse_db": val_metrics["rmse_db"],
            "val_mae_db": val_metrics["mae_db"],
            "val_mse_normalized": val_metrics["mse_normalized"],
            "val_regularizer": val_metrics["regularizer"],
            "val_weighted_regularizer_to_mse": val_metrics[
                "weighted_regularizer_to_mse"
            ],
        }
        history.append(row)

        is_best = val_metrics["rmse_db"] < best_val_rmse
        if is_best:
            best_val_rmse = val_metrics["rmse_db"]
            best_epoch = epoch
        payload = checkpoint_payload(
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_epoch,
            best_val_rmse,
            history,
            loader_generator,
            run_spec,
        )
        atomic_torch_save(last_path, payload)
        if is_best:
            atomic_torch_save(best_path, payload)

        write_csv(directory / "history.csv", history, list(history[0].keys()))
        append_log(
            log_path,
            f"epoch={epoch:03d} lr={current_lr:.3e} train_mse={train_metrics['train_mse']:.6g} "
            f"reg/mse={train_metrics['train_weighted_regularizer_to_mse']:.3e} "
            f"val_rmse={val_metrics['rmse_db']:.6f} best={best_val_rmse:.6f}@{best_epoch}",
        )
        if args.pause_file is not None and args.pause_file.is_file():
            for loader in (train_loader, val_loader, test_loader):
                shutdown_loader_workers(loader)
            append_log(
                log_path,
                f"PAUSED after saved epoch {epoch}; checkpoint: {last_path}. "
                "Resume with the same arguments after removing the pause request.",
            )
            return False

    # Train workers are no longer needed. Releasing them here prevents the final
    # validation/test loaders from creating three simultaneous persistent pools.
    shutdown_loader_workers(train_loader)
    gc.collect()

    if not best_path.is_file():
        raise RuntimeError(f"Best checkpoint was not created: {best_path}")
    best_checkpoint = load_torch_file(best_path, device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state"])
    val_metrics, _ = evaluate(
        model,
        criterion,
        val_loader,
        device,
        use_amp,
        args.max_eval_batches,
        False,
    )
    shutdown_loader_workers(val_loader)
    gc.collect()
    test_metrics, per_sample = evaluate(
        model,
        criterion,
        test_loader,
        device,
        use_amp,
        args.max_eval_batches,
        True,
    )
    shutdown_loader_workers(test_loader)
    gc.collect()
    per_sample.sort(key=lambda row: int(row["sample_index"]))
    if per_sample:
        write_csv(
            directory / "test_per_sample.csv",
            per_sample,
            list(per_sample[0].keys()),
        )

    elapsed_seconds = time.time() - run_start
    final_metrics = {
        "status": "complete",
        "run_spec": run_spec,
        "best_epoch": best_epoch,
        "val": val_metrics,
        "test": test_metrics,
        "elapsed_seconds_this_invocation": elapsed_seconds,
        "max_train_batches": args.max_train_batches,
        "max_eval_batches": args.max_eval_batches,
    }
    atomic_write_json(metrics_path, final_metrics)
    append_log(
        log_path,
        f"COMPLETE best_epoch={best_epoch} val_rmse={val_metrics['rmse_db']:.6f} "
        f"test_rmse={test_metrics['rmse_db']:.6f} test_mae={test_metrics['mae_db']:.6f}.",
    )
    return True


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.workers < 0 or (args.eval_workers is not None and args.eval_workers < 0):
        parser.error("worker counts must be nonnegative")
    if args.prefetch_factor < 1:
        parser.error("--prefetch-factor must be positive")
    if args.epochs <= 0:
        args.epochs = 50 if args.study == "factorial" else 80
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    device = resolve_device(args.device)
    plan = make_run_plan(args)
    print(f"planned runs: {len(plan)}")
    for index, spec in enumerate(plan, start=1):
        print(f"  {index:02d}: {json.dumps(spec, sort_keys=True)}")
    if args.dry_run:
        dry_run(args, plan[0], device)
        return 0

    for index, spec in enumerate(plan, start=1):
        if args.pause_file is not None and args.pause_file.is_file():
            print("PAUSED before the next run; no checkpoint was changed.", flush=True)
            return 75
        print(f"\n=== run {index}/{len(plan)}: {spec['cell']} seed={spec['seed']} ===")
        completed = execute_run(args, spec, device)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not completed:
            return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
