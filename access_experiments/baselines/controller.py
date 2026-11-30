"""One-click baseline orchestration; no torch import in checks/status/pause."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import math
import os
import secrets
import statistics
import subprocess
import sys
from datetime import datetime, timezone

from protocol import (ACCESS, BASE, ROOT, SEEDS, STUDIES, digest, flows, freeze_contract,
                      paths, read_json, require_phase1_complete, stage_directory,
                      validate_complete, validate_stage, write_json)
sys.path.insert(0, str(ACCESS))
from offline_control import execution_lock as global_gpu_lock


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_existing(contract):
    study = contract["study"]
    expected = {stage_directory(flow, stage) for flow in flows(study) for stage in STUDIES[study]["stages"]}
    root = paths(study)["results"]
    for name in ("baseline_manifest.json", "manifest.json", "metrics.json", "last.pt"):
        for path in root.rglob(name) if root.exists() else ():
            if path.parent not in expected:
                raise ValueError(f"Unexpected baseline result directory: {path.parent}")
    for flow in flows(study):
        for stage in STUDIES[study]["stages"]:
            directory = stage_directory(flow, stage)
            if directory.exists() and any(directory.iterdir()):
                validate_stage(contract, flow, stage)
                if (directory / "metrics.json").exists():
                    validate_complete(contract, flow, stage)


def invoke(study, index, stage, mode, token):
    command = [sys.executable, "-u", str(BASE / "train_stage.py"), "--study", study,
               "--flow-index", str(index), "--stage", stage, "--mode", mode]
    print("\n> " + subprocess.list2cmdline(command), flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", RADIO_BASELINE_SESSION_TOKEN=token)
    if mode == "smoke":
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        print(completed.stdout, end="", flush=True)
        (paths(study)["control"] / f"smoke_{index}_{stage}.log").write_text(completed.stdout, encoding="utf-8")
    else:
        completed = subprocess.run(command, cwd=ROOT, env=env)
    write_json(paths(study)["control"] / "last_invocation.json", dict(
        finished_utc=now(), command=command, returncode=completed.returncode))
    if completed.returncode not in (0, 75):
        raise RuntimeError(f"Baseline {mode} failed (exit {completed.returncode}); no automatic retry or batch/precision fallback.")
    return completed.returncode


def status(study):
    pause = paths(study)["pause"].is_file()
    print(f"{study}: pause requested={pause}. This command does not start/stop any process.")
    for flow in flows(study):
        for stage in STUDIES[study]["stages"]:
            directory = stage_directory(flow, stage)
            if (directory / "metrics.json").is_file():
                record = read_json(directory / "metrics.json")
                state = f"{record.get('status')}; test RMSE={record['test']['rmse_db']:.6f}"
            elif (directory / "history.csv").is_file():
                with (directory / "history.csv").open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                state = f"saved history epoch={rows[-1]['epoch'] if rows else '0'}/50 (not necessarily stopped)"
            elif directory.exists() and any(directory.iterdir()):
                state = "initialized, no completed epoch in history yet"
            else:
                state = "not started"
            print(f"{flow['cell']} seed={flow['seed']} {stage}: {state}")
    print("Actual resume uses last.pt; best.pt is only for selection/stage2 initialization.")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot summarize an empty baseline group.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def aggregate(contract):
    study = contract["study"]
    rows = []
    for flow in flows(study):
        for stage in STUDIES[study]["stages"]:
            metrics = validate_complete(contract, flow, stage)
            info = read_json(stage_directory(flow, stage) / "model_info.json")
            rows.append(dict(backbone=flow["backbone"], cell=flow["cell"], seed=flow["seed"],
                             stage=stage, primary=stage == contract["primary_stage"], epochs=50,
                             input_channels=info["input_channels"], parameters_total=info["parameters_total"],
                             parameters_trainable=info["parameters_trainable"], best_epoch=metrics["best_epoch"],
                             val_rmse_db=metrics["val"]["rmse_db"], test_rmse_db=metrics["test"]["rmse_db"],
                             test_mae_db=metrics["test"]["mae_db"]))
    summary = []
    for cell in STUDIES[study]["cells"]:
        for stage in STUDIES[study]["stages"]:
            group = [row for row in rows if row["cell"] == cell and row["stage"] == stage]
            if sorted(row["seed"] for row in group) != sorted(SEEDS):
                raise ValueError("Summary requires exactly the three prescribed seeds per cell/stage.")
            summary.append(dict(backbone=group[0]["backbone"], cell=cell, stage=stage,
                                primary=stage == contract["primary_stage"], n=3,
                                rmse_mean=statistics.mean(row["test_rmse_db"] for row in group),
                                rmse_std=statistics.stdev(row["test_rmse_db"] for row in group),
                                mae_mean=statistics.mean(row["test_mae_db"] for row in group),
                                mae_std=statistics.stdev(row["test_mae_db"] for row in group)))
    output = paths(study)["summary"]
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", summary)
    payload = dict(contract_sha256=digest(contract), runs=rows, summary=summary,
                   primary_stage=contract["primary_stage"],
                   note="Stages/backbones/cells remain separate; no test-based choice between firstU and secondU. Time per invocation is not total training time.")
    if study == "cnn":
        pairs = []
        for seed in SEEDS:
            zero = next(row for row in rows if row["cell"] == "unit_zero" and row["seed"] == seed)
            correct = next(row for row in rows if row["cell"] == "unit_correct" and row["seed"] == seed)
            pairs.append(dict(seed=seed, correct_minus_zero_rmse=correct["test_rmse_db"]-zero["test_rmse_db"],
                              correct_minus_zero_mae=correct["test_mae_db"]-zero["test_mae_db"]))
        effects = {}
        for key in ("correct_minus_zero_rmse", "correct_minus_zero_mae"):
            mean = statistics.mean(row[key] for row in pairs)
            sd = statistics.stdev(row[key] for row in pairs)
            half = 4.302652729696142 * sd / math.sqrt(3)
            effects[key] = dict(mean=mean, std=sd, ci95_low=mean-half, ci95_high=mean+half, n=3)
        write_csv(output / "paired_distance.csv", pairs)
        payload["paired_distance"] = effects
        payload["paired_note"] = "Negative delta is lower error; n=3 seed-paired t intervals, unadjusted for multiple comparisons; not an isolated attention/capacity effect."
    write_json(output / "summary.json", payload)
    print(f"ALL {study.upper()} BASELINE STAGES COMPLETE. Summary: {output}", flush=True)


def execute(study, action):
    if action == "pause":
        write_json(paths(study)["pause"], dict(requested_utc=now(), study=study))
        print(f"PAUSE REQUESTED for {study} only. Current phase1 pause file was NOT touched.")
        print("Wait for PAUSED SAFELY in the baseline training window before other GPU tasks.")
        return 0
    if action == "status":
        status(study)
        return 0
    if action == "check":
        contract = freeze_contract(study)
        validate_existing(contract)
        print(f"PLAN CHECK PASSED: {study}; {len(flows(study))} seed-level flows, "
              f"{len(flows(study))*len(STUDIES[study]['stages'])} stages x 50 epochs. No torch/GPU/model/data loading.")
        return 0
    require_phase1_complete()
    with global_gpu_lock():
        contract = freeze_contract(study, freeze=True)
        validate_existing(contract)
        if action == "aggregate":
            aggregate(contract)
            return 0
        token = secrets.token_hex(24)
        write_json(paths(study)["control"] / "session.json", dict(pid=os.getpid(), token=token, started_utc=now()))
        if action == "run" and paths(study)["pause"].exists():
            paths(study)["pause"].unlink()
        if action == "smoke":
            selected = [index for index, flow in enumerate(flows(study)) if flow["seed"] == SEEDS[0]]
            for index in selected:
                for stage in STUDIES[study]["stages"]:
                    if invoke(study, index, stage, "smoke", token) != 0:
                        raise RuntimeError("Baseline smoke did not finish.")
            return 0
        for index, flow in enumerate(flows(study)):
            for stage in STUDIES[study]["stages"]:
                if paths(study)["pause"].is_file():
                    print("PAUSED SAFELY before the next stage. No new child process started.", flush=True)
                    return 0
                if (stage_directory(flow, stage) / "metrics.json").is_file():
                    validate_complete(contract, flow, stage)
                    print(f"Skip complete: {flow['cell']} seed={flow['seed']} {stage}", flush=True)
                    continue
                if invoke(study, index, stage, "smoke", token) != 0:
                    raise RuntimeError("Baseline smoke failed; no training started.")
                if paths(study)["pause"].is_file():
                    print("PAUSED SAFELY after disposable smoke. No stage training started.", flush=True)
                    return 0
                if invoke(study, index, stage, "train", token) == 75:
                    print("PAUSED SAFELY. Baseline child exited; resume with this study's 01 entry.", flush=True)
                    return 0
                validate_complete(contract, flow, stage)
        aggregate(contract)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=tuple(STUDIES), required=True)
    parser.add_argument("--action", choices=("check", "smoke", "run", "pause", "status", "aggregate"), required=True)
    args = parser.parse_args()
    return execute(args.study, args.action)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nINTERRUPTED. Resume the same baseline entry from the last saved epoch; prefer its 02 pause request.", flush=True)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, KeyError, importlib.metadata.PackageNotFoundError) as error:
        print(f"STOPPED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
