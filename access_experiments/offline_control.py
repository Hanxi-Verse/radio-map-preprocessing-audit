"""Offline, fixed-protocol entry point for the first Access control experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "access_experiments"
RESULTS = HERE / "results" / "phase1_zero_distance"
SUMMARY = HERE / "summary" / "phase1_zero_distance"
CONTROL = HERE / "control" / "phase1_zero_distance"
PAUSE_FILE = CONTROL / "pause.request"
SEEDS = (42, 123, 3407)
PAUSED = 75


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def train_arguments(smoke=False):
    args = [
        "paper_experiments/train_controlled.py",
        "--study", "factorial", "--configs", "unit_zero",
        "--seeds", "42,123,3407", "--split-mode", "legacy",
        "--epochs", "50", "--batch-size", "15", "--eval-batch-size", "16",
        "--no-amp", "--workers", "4", "--eval-workers", "2", "--prefetch-factor", "1",
        "--device", "cuda",
        "--data-root", str(ROOT / "RadioMapSeer"),
        "--output-root", str(RESULTS), "--pause-file", str(PAUSE_FILE),
    ]
    if smoke:
        args.append("--dry-run")
    return args


@contextmanager
def execution_lock():
    """The OS releases this lock even if a console or process is killed."""
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / "active.lock").open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\n")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another offline launcher is active. Do not start a second run.") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def expected_spec(cell, seed):
    return dict(study="factorial", cell=cell, preprocess=cell, regularizer="none",
                **{"lambda": 0.0}, seed=seed, recipe="adam_fixed_fp32")


def validate_run(directory, cell, seed, complete=False):
    manifest = read_json(directory / "manifest.json")
    if manifest["run_spec"] != expected_spec(cell, seed):
        raise ValueError(f"Run spec mismatch: {directory}")
    args = manifest["arguments"]
    for key, value in dict(split_mode="legacy", epochs=50, batch_size=15,
                           eval_batch_size=16, max_train_batches=0,
                           max_eval_batches=0, allow_nondeterministic=False).items():
        if args.get(key) != value:
            raise ValueError(f"Unexpected {key}: {directory}")
    effective = manifest["effective_training"]
    for key, value in dict(optimizer="Adam", learning_rate=1e-4, weight_decay=0.0,
                           scheduler="fixed", amp=False, epochs=50).items():
        if effective.get(key) != value:
            raise ValueError(f"Training recipe mismatch ({key}): {directory}")
    if manifest["code_sha256"]["common.py"] != sha256(ROOT / "paper_experiments/common.py"):
        raise ValueError(f"Data/model/loss code changed: {directory}")
    splits = manifest["split_map_ids"]
    sizes = {"train": 501, "val": 100, "test": 99}
    sets = {key: set(values) for key, values in splits.items()}
    if any(len(splits[key]) != size or len(sets[key]) != size for key, size in sizes.items()):
        raise ValueError(f"Wrong split sizes: {directory}")
    if set.union(*sets.values()) != set(range(1, 701)) or any(
        sets[a] & sets[b] for a, b in (("train", "val"), ("val", "test"), ("train", "test"))
    ):
        raise ValueError(f"Invalid/overlapping map split: {directory}")
    if complete:
        metrics = read_json(directory / "metrics.json")
        if metrics.get("status") != "complete" or metrics["run_spec"] != expected_spec(cell, seed):
            raise ValueError(f"Incomplete/wrong metrics: {directory}")
        if metrics.get("max_train_batches", 0) or metrics.get("max_eval_batches", 0):
            raise ValueError(f"Limited-batch result must not enter the comparison: {directory}")
        for phase, samples in (("val", 8000), ("test", 7920)):
            if metrics[phase]["samples"] != samples or metrics[phase]["pixels"] != samples * 256 * 256:
                raise ValueError(f"Incomplete {phase} evaluation: {directory}")
            for key in ("rmse_db", "mae_db"):
                if not math.isfinite(metrics[phase][key]) or metrics[phase][key] < 0:
                    raise ValueError(f"Invalid {phase} {key}: {directory}")
        return manifest, metrics
    return manifest, None


def current_protocol():
    reference_split = None
    for cell in ("unit_buggy", "unit_correct"):
        for seed in SEEDS:
            directory = ROOT / "paper_experiments/results/factorial" / cell / f"seed_{seed}"
            manifest, _ = validate_run(directory, cell, seed, complete=True)
            if reference_split is None:
                reference_split = manifest["split_map_ids"]
            if reference_split != manifest["split_map_ids"]:
                raise ValueError(f"Baseline split mismatch: {directory}")
    return dict(
        schema=1, seeds=list(SEEDS), arguments=train_arguments(),
        split_map_ids=reference_split,
        code_sha256={name: sha256(ROOT / "paper_experiments" / name)
                     for name in ("train_controlled.py", "common.py")},
        runner_sha256=sha256(Path(__file__)),
    )


def check_protocol(freeze=False):
    protocol = current_protocol()
    reference_split = protocol["split_map_ids"]
    record = CONTROL / "protocol.json"
    if record.exists():
        if read_json(record) != protocol:
            raise ValueError("Frozen protocol/code changed. Stop and investigate; do not delete old results.")
    elif RESULTS.exists() and any(RESULTS.iterdir()):
        raise ValueError("Existing new results have no frozen protocol; manual inspection required.")
    expected_dirs = {RESULTS / "factorial/unit_zero" / f"seed_{seed}" for seed in SEEDS}
    for name in ("manifest.json", "metrics.json"):
        for existing in RESULTS.rglob(name) if RESULTS.exists() else ():
            if existing.parent not in expected_dirs:
                raise ValueError(f"Unexpected result directory: {existing.parent}")
    for directory in expected_dirs:
        if not directory.exists() or not any(directory.iterdir()):
            continue
        manifest, _ = validate_run(directory, "unit_zero", int(directory.name[5:]),
                                   complete=(directory / "metrics.json").exists())
        if manifest["split_map_ids"] != reference_split:
            raise ValueError(f"New/baseline split mismatch: {directory}")
        if manifest["code_sha256"] != protocol["code_sha256"]:
            raise ValueError(f"Training source mismatch: {directory}")
        for key, value in dict(workers=4, prefetch_factor=1).items():
            if manifest["arguments"].get(key) != value:
                raise ValueError(f"New-run loader setting changed ({key}): {directory}")
        if manifest["arguments"].get("eval_workers") != 2:
            ledger_path = CONTROL / "evaluation_loader_upgrade.json"
            ledger = read_json(ledger_path) if ledger_path.is_file() else {}
            relative = (directory / "manifest.json").relative_to(RESULTS).as_posix()
            if not (
                manifest["arguments"].get("eval_workers") == 0
                and ledger.get("code_sha256") == protocol["code_sha256"]
                and ledger.get("legacy_manifests", {}).get(relative) == sha256(directory / "manifest.json")
            ):
                raise ValueError(f"Unapproved evaluation-loader setting: {directory}")
    if freeze and not record.exists():
        write_json(record, protocol)
    return protocol


def reconfigure_unstarted():
    """Archive the known workers=0 attempt; refuse any saved training progress."""
    files = list(RESULTS.rglob("*")) if RESULTS.exists() else []
    files = [path for path in files if path.is_file()]
    allowed_dirs = {RESULTS / "factorial/unit_zero" / f"seed_{seed}" for seed in SEEDS}
    if any(path.name not in ("manifest.json", "run.log") or path.parent not in allowed_dirs for path in files):
        raise ValueError("Saved/unknown training files exist; refusing to replace the frozen protocol.")
    old = read_json(CONTROL / "protocol.json")
    new = current_protocol()
    for key in ("schema", "seeds", "split_map_ids"):
        if old[key] != new[key]:
            raise ValueError(f"Not a loader-only change: {key}")
    if old["code_sha256"]["common.py"] != new["code_sha256"]["common.py"]:
        raise ValueError("Model/data/loss code changed; refusing loader-only migration.")
    loader_flags = {"--workers", "--eval-workers", "--prefetch-factor"}
    def strip_loader_options(arguments):
        result = []
        iterator = iter(arguments)
        for value in iterator:
            if value in loader_flags:
                next(iterator)
            else:
                result.append(value)
        return result
    if strip_loader_options(old["arguments"]) != strip_loader_options(new["arguments"]):
        raise ValueError("Non-loader arguments changed; refusing migration.")
    old_args = old["arguments"]
    if old_args[old_args.index("--workers") + 1] != "0":
        raise ValueError("This migration is only for the original workers=0 setup.")
    for name, expected in (("train_controlled.py", old["code_sha256"]["train_controlled.py"]),
                           ("offline_control.py", old["runner_sha256"])):
        if sha256(CONTROL / name) != expected:
            raise ValueError(f"Missing/mismatched pre-edit source backup: {name}")
    for path in files:
        if path.name == "manifest.json":
            manifest, _ = validate_run(path.parent, "unit_zero", int(path.parent.name[5:]))
            if manifest["code_sha256"] != old["code_sha256"]:
                raise ValueError("Unexpected source in the unstarted attempt.")
    archive = CONTROL / "archive" / datetime.now(timezone.utc).strftime("workers_change_%Y%m%dT%H%M%S%fZ")
    archive.resolve().relative_to(CONTROL.resolve())
    archive.mkdir(parents=True)
    shutil.copy2(CONTROL / "protocol.json", archive / "protocol.json")
    for name in ("smoke.log", "smoke_pass.json", "last_invocation.json", "train_controlled.py", "offline_control.py"):
        path = CONTROL / name
        if path.exists():
            path.rename(archive / name)
    for path in files:
        destination = archive / "attempt_before_first_saved_epoch" / path.relative_to(RESULTS)
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)
    write_json(CONTROL / "protocol.json", new)
    write_json(archive / "change.json", dict(
        changed_utc=stamp(), old_workers=0, new_workers=4, eval_workers=2, prefetch_factor=1,
        saved_training_epochs=0, common_py_unchanged=True,
        note="Previous source, smoke and pre-epoch attempt archived; no checkpoint/result was removed."))
    check_protocol()
    print(f"WORKER CONFIG UPDATED. Prior records preserved at: {archive}")


def upgrade_evaluation(verification_path):
    """Approve only eval_workers 0->2, with immutable checkpoints and full-val proof."""
    proof_path = Path(verification_path).resolve()
    proof_path.relative_to((HERE / "benchmarks").resolve())
    proof = read_json(proof_path)
    for key in ("metrics_identical", "predictions_bitwise_identical", "formal_files_unchanged"):
        if proof.get(key) is not True:
            raise ValueError(f"Full-validation proof failed: {key}")
    if proof.get("status") != "complete" or [case["eval_workers"] for case in proof["cases"]] != [0, 2]:
        raise ValueError("Expected complete evaluation-worker comparison 0 versus 2.")
    if any(case["metrics"]["samples"] != 8000 for case in proof["cases"]):
        raise ValueError("The proof must cover all 8000 validation samples.")
    if proof["cases"][0]["metrics"] != proof["cases"][1]["metrics"] or proof["cases"][0]["predictions_sha256"] != proof["cases"][1]["predictions_sha256"]:
        raise ValueError("Validation outputs actually differ.")
    old = read_json(CONTROL / "protocol.json")
    new = current_protocol()
    for key in ("schema", "seeds", "split_map_ids", "code_sha256"):
        if old[key] != new[key]:
            raise ValueError(f"Not an evaluation-loader-only upgrade: {key}")
    expected = list(old["arguments"])
    index = expected.index("--eval-workers") + 1
    if expected[index] != "0":
        raise ValueError("This upgrade only accepts eval_workers=0.")
    expected[index] = "2"
    if expected != new["arguments"]:
        raise ValueError("Non-evaluation arguments changed.")
    if sha256(CONTROL / "offline_control_before_eval.py") != old["runner_sha256"]:
        raise ValueError("Pre-edit controller backup does not match the frozen protocol.")
    reference = RESULTS / "factorial/unit_zero/seed_42"
    current_files = {path.name: sha256(path) for path in reference.iterdir() if path.is_file()}
    if current_files != proof["formal_files_after"] or not (reference / "last.pt").is_file():
        raise ValueError("Formal files changed after verification; refusing upgrade.")
    manifests = {}
    formal_hashes = {}
    metadata = []
    for seed in SEEDS:
        directory = RESULTS / "factorial/unit_zero" / f"seed_{seed}"
        if not (directory / "manifest.json").is_file():
            continue
        manifest, _ = validate_run(directory, "unit_zero", seed, complete=(directory / "metrics.json").is_file())
        if manifest["code_sha256"] != old["code_sha256"] or any(
            manifest["arguments"].get(key) != value for key, value in dict(workers=4, eval_workers=0, prefetch_factor=1).items()
        ):
            raise ValueError("Existing run does not match the old loader/source protocol.")
        path = directory / "manifest.json"
        manifests[path.relative_to(RESULTS).as_posix()] = sha256(path)
        for path in directory.iterdir():
            if path.is_file():
                formal_hashes[path.relative_to(RESULTS).as_posix()] = sha256(path)
                if path.suffix != ".pt":
                    metadata.append(path)
    archive = CONTROL / "archive" / datetime.now(timezone.utc).strftime("evaluation_upgrade_%Y%m%dT%H%M%S%fZ")
    archive.resolve().relative_to(CONTROL.resolve())
    archive.mkdir(parents=True)
    shutil.copy2(CONTROL / "protocol.json", archive / "protocol.json")
    shutil.copy2(CONTROL / "offline_control_before_eval.py", archive / "offline_control.py")
    for path in metadata:
        target = archive / "prior_run_metadata" / path.relative_to(RESULTS)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    ledger = dict(changed_utc=stamp(), previous_eval_workers=0, eval_workers=2,
                  code_sha256=new["code_sha256"], legacy_manifests=manifests,
                  formal_file_sha256=formal_hashes, proof=str(proof_path), proof_sha256=sha256(proof_path),
                  prior_protocol=str(archive / "protocol.json"),
                  note="Only evaluation loading changes; no checkpoint/history/metric is rewritten. Resume keeps the saved epoch.")
    write_json(CONTROL / "evaluation_loader_upgrade.json", ledger)
    write_json(archive / "change.json", ledger)
    write_json(CONTROL / "protocol.json", new)
    check_protocol()
    for name, expected_hash in formal_hashes.items():
        if sha256(RESULTS / name) != expected_hash:
            raise RuntimeError("Formal file changed during upgrade.")
    print(f"EVALUATION LOADER UPGRADED: workers=2; all formal files unchanged. Audit: {archive}")


def invoke(arguments, capture=False):
    command = [sys.executable, "-u"] + arguments
    print("\n> " + subprocess.list2cmdline(command), flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if capture:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        print(result.stdout, end="", flush=True)
        (CONTROL / "smoke.log").write_text(result.stdout, encoding="utf-8")
    else:
        result = subprocess.run(command, cwd=ROOT, env=env)
    write_json(CONTROL / "last_invocation.json", dict(
        finished_utc=stamp(), command=command, returncode=result.returncode))
    if result.returncode not in (0, PAUSED):
        raise RuntimeError(f"Step failed (exit {result.returncode}). Check the console; no automatic retry.")
    return result.returncode


def smoke():
    if invoke(train_arguments(smoke=True), capture=True) != 0:
        raise RuntimeError("Smoke did not complete.")
    write_json(CONTROL / "smoke_pass.json", dict(
        finished_utc=stamp(), check="single sample forward only; not a training/batch-size stress test"))
    print("SMOKE PASSED: one sample + forward. No training or test metric was produced.", flush=True)


def status():
    active = False
    try:
        with execution_lock():
            pass
    except RuntimeError:
        active = True
    print(f"Offline launcher active: {active}; pause requested: {PAUSE_FILE.is_file()}")
    for seed in SEEDS:
        directory = RESULTS / "factorial/unit_zero" / f"seed_{seed}"
        if (directory / "metrics.json").is_file():
            metrics = read_json(directory / "metrics.json")
            print(f"seed={seed}: {metrics['status']}; test RMSE={metrics['test']['rmse_db']:.6f} dB")
        elif (directory / "history.csv").is_file():
            with (directory / "history.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            epoch = rows[-1]["epoch"] if rows else "0"
            print(f"seed={seed}: last history epoch={epoch}/50; incomplete (not necessarily stopped)")
        elif (directory / "manifest.json").is_file():
            print(f"seed={seed}: an attempt was initialized, but no epoch is saved yet")
        else:
            print(f"seed={seed}: no saved epoch yet / not started")
    print("Resume uses last.pt, not best.pt. History is a display aid, not checkpoint verification.")


def paired_comparison():
    rows = []
    for seed in SEEDS:
        values = {}
        for cell in ("unit_buggy", "unit_correct", "unit_zero"):
            root = RESULTS if cell == "unit_zero" else ROOT / "paper_experiments/results"
            _, metrics = validate_run(root / "factorial" / cell / f"seed_{seed}", cell, seed, complete=True)
            for metric in ("rmse_db", "mae_db"):
                values[f"{cell}_{metric}"] = metrics["test"][metric]
        row = dict(seed=seed, **values)
        for metric in ("rmse_db", "mae_db"):
            row[f"correct_minus_zero_{metric}"] = values[f"unit_correct_{metric}"] - values[f"unit_zero_{metric}"]
            row[f"zero_minus_buggy_{metric}"] = values[f"unit_zero_{metric}"] - values[f"unit_buggy_{metric}"]
        rows.append(row)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    with (SUMMARY / "paired_distance_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    effects = {}
    for key in rows[0]:
        if "_minus_" not in key:
            continue
        values = [row[key] for row in rows]
        mean, std = statistics.mean(values), statistics.stdev(values)
        # Student t(0.975, df=2); fixed here because the protocol has exactly 3 seeds.
        half_width = 4.302652729696142 * std / math.sqrt(3)
        effects[key] = dict(n=3, mean=mean, std=std, ci95_low=mean-half_width, ci95_high=mean+half_width)
    write_json(SUMMARY / "paired_distance_comparison.json", dict(
        seeds=list(SEEDS), effects=effects,
        interpretation="Negative delta means lower error. Paired seed-level t intervals, n=3, unadjusted for multiple comparisons; not map-level uncertainty or a causal claim about attention.",
        checkpoint_selection="best validation RMSE within the same 50-epoch Adam protocol; raw predictions",))
    print("Saved paired_distance_comparison.csv/json (RMSE + MAE, same-seed comparisons).")


def aggregate():
    for seed in SEEDS:
        directory = RESULTS / "factorial/unit_zero" / f"seed_{seed}"
        validate_run(directory, "unit_zero", seed, complete=True)
        for name in ("last.pt", "best.pt", "history.csv", "test_per_sample.csv"):
            if not (directory / name).is_file():
                raise ValueError(f"Missing completed-run file: {directory / name}")
        with (directory / "history.csv").open(encoding="utf-8", newline="") as handle:
            epochs = [int(row["epoch"]) for row in csv.DictReader(handle)]
        if epochs != list(range(1, 51)):
            raise ValueError(f"Incomplete/duplicated epoch history: {directory}")
        with (directory / "test_per_sample.csv").open(encoding="utf-8", newline="") as handle:
            count = sum(1 for _ in csv.DictReader(handle))
        if count != 7920:
            raise ValueError(f"Expected 7920 per-sample test rows: {directory}")
    code = invoke(["paper_experiments/aggregate_results.py", "--results-root", str(RESULTS),
                   "--output-dir", str(SUMMARY)])
    if code != 0:
        raise RuntimeError("Aggregation did not complete.")
    paired_comparison()
    print(f"ALL 3 SEEDS COMPLETE. Results: {SUMMARY}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run", "pause", "status", "aggregate", "check", "configure-workers", "configure-evaluation"))
    parser.add_argument("--verification", type=Path)
    args = parser.parse_args()
    if args.action == "pause":
        write_json(PAUSE_FILE, dict(requested_utc=stamp()))
        print("PAUSE REQUESTED. Wait for PAUSED in the TRAINING window and process exit.")
        print("It saves the current train+validation epoch first. Test evaluation, if already running, finishes first.")
        print("Then other GPU tasks may start. Double-click 01_start_or_resume.cmd to resume.")
        return 0
    if args.action == "status":
        status()
        return 0
    with execution_lock():
        if args.action == "configure-evaluation":
            if args.verification is None:
                parser.error("--verification is required for configure-evaluation")
            upgrade_evaluation(args.verification)
            return 0
        if args.action == "configure-workers":
            reconfigure_unstarted()
            return 0
        check_protocol(freeze=args.action in ("smoke", "run"))
        if args.action == "check":
            print("CHECK PASSED: fixed arguments, baseline recipes/splits/code and existing new manifests. No torch import, forward, or training.")
            return 0
        if args.action == "aggregate":
            aggregate()
            return 0
        if args.action == "smoke":
            smoke()
            return 0
        # Explicit Run means resume; an earlier pause request must not block it.
        if PAUSE_FILE.exists():
            PAUSE_FILE.unlink()
        complete = all((RESULTS / "factorial/unit_zero" / f"seed_{seed}/metrics.json").is_file()
                       for seed in SEEDS)
        if not complete:
            smoke()
            if PAUSE_FILE.is_file():
                print("PAUSED after smoke; no training started.")
                return 0
            code = invoke(train_arguments())
            if code == PAUSED:
                print("PAUSED SAFELY. Checkpoint saved; training process has exited. Resume with 01_start_or_resume.cmd.")
                return 0
        aggregate()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nINTERRUPTED. Resume from the last saved epoch; the current unsaved epoch will repeat.", flush=True)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"STOPPED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
