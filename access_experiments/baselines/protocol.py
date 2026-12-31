"""Standard-library-only contracts for isolated baseline runs."""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ACCESS = BASE.parent
ROOT = ACCESS.parent
SEEDS = (42, 123, 3407)
UPSTREAM_COMMIT = "36ab70663443af615c37051ce97da14d04925c7a"
UPSTREAM_AST_SHA256 = "18fc94e0a37b16c2931b3ee172ecfc77d02e85df2cad3ede4d7ae018a84dc752"
# Version-independent canonical source hashes (Python 3.12+ adds type_params=[] to ast.dump).
UPSTREAM_CANONICAL_SRC_SHA256 = "17978b1f595eba751d13f6efa099aa5d3744c331c516167c45c228a7f6de2935"
UPSTREAM_RAW_SEGMENTS_SHA256 = "3a4e161e8f227658d193aa1616cccfc72f2f79c03a62dd1501678a467ed07f16"
STUDIES = {
    "cnn": dict(folder="phase2_cnn", backbone="cnn_identity", cells=("unit_zero", "unit_correct"), stages=("single",)),
    "radiounet": dict(folder="phase3_radiounet_50x2", backbone="upstream_radiownet_2ch", cells=("unit_zero",), stages=("firstU", "secondU")),
}


def parameter_sizes(study, stage):
    if study == "cnn" and stage == "single":
        return 5895617, 5895617
    if study == "radiounet" and stage in ("firstU", "secondU"):
        return 13274031, 10921405 if stage == "firstU" else 2352626
    raise ValueError("Unknown model/stage for parameter-size check.")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def paths(study):
    folder = STUDIES[study]["folder"]
    return dict(results=ACCESS / "results" / folder, summary=ACCESS / "summary" / folder,
                control=ACCESS / "control" / folder,
                pause=ACCESS / "control" / folder / "pause.request")


def flows(study):
    return [dict(study=study, backbone=STUDIES[study]["backbone"], cell=cell, seed=seed)
            for cell in STUDIES[study]["cells"] for seed in SEEDS]


def stage_spec(flow, stage, contract=None):
    if stage not in STUDIES[flow["study"]]["stages"]:
        raise ValueError("Stage does not belong to this backbone.")
    result = dict(study="factorial", cell=f"{flow['backbone']}__{flow['cell']}__{stage}",
                preprocess=flow["cell"], regularizer="none", **{"lambda": 0.0},
                seed=flow["seed"], recipe="adam_fixed_fp32", backbone=flow["backbone"],
                baseline_study=flow["study"], baseline_stage=stage)
    if contract is not None:
        result["baseline_contract_sha256"] = digest(contract)
    return result


def stage_directory(flow, stage):
    spec = stage_spec(flow, stage)
    return paths(flow["study"])["results"] / "factorial" / spec["cell"] / f"seed_{flow['seed']}"


def selected_upstream_ast(source):
    body = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in ("convrelu", "convreluT"):
            body.append(copy.deepcopy(node))
        elif isinstance(node, ast.ClassDef) and node.name == "RadioWNet":
            body.append(ast.ClassDef(name=node.name, bases=copy.deepcopy(node.bases), keywords=[],
                        body=[copy.deepcopy(method) for method in node.body
                              if isinstance(method, ast.FunctionDef) and method.name in ("__init__", "forward")],
                        decorator_list=[]))
    module = ast.Module(body=body, type_ignores=[])
    if [node.name for node in body] != ["convrelu", "convreluT", "RadioWNet"] or len(body[-1].body) != 2:
        raise ValueError("Missing or ambiguous upstream RadioWNet methods.")
    return module


def _selected_raw_segments_sha256(source):
    tree = ast.parse(source)
    segments = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("convrelu", "convreluT"):
            seg = ast.get_source_segment(source, node)
            if seg is not None:
                segments.append(seg)
        elif isinstance(node, ast.ClassDef) and node.name == "RadioWNet":
            methods = [
                ast.get_source_segment(source, method)
                for method in node.body
                if isinstance(method, ast.FunctionDef) and method.name in ("__init__", "forward")
            ]
            if all(seg is not None for seg in methods):
                segments.append("class RadioWNet(nn.Module):\n" + "\n\n".join(methods))
    if len(segments) != 3:
        return None
    joined = "\n\n".join(segments).replace("\r\n", "\n").strip()
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def verify_upstream_source():
    source = (ROOT / "lib/modules.py").read_text(encoding="utf-8")
    module = selected_upstream_ast(source)
    if sys.version_info < (3, 12):
        actual = hashlib.sha256(ast.dump(module, include_attributes=False).encode()).hexdigest()
        if actual != UPSTREAM_AST_SHA256:
            raise ValueError("Selected RadioWNet/helper AST differs from the verified upstream revision.")
    else:
        # Python 3.12+ adds type_params=[] to FunctionDef/ClassDef in ast.dump().
        # Verify canonical unparsed AST source and raw upstream source segments instead.
        canonical_sha = hashlib.sha256(ast.unparse(module).encode("utf-8")).hexdigest()
        raw_sha = _selected_raw_segments_sha256(source)
        if canonical_sha != UPSTREAM_CANONICAL_SRC_SHA256 and raw_sha != UPSTREAM_RAW_SEGMENTS_SHA256:
            raise ValueError("Selected RadioWNet/helper AST differs from the verified upstream revision.")
    return module


def split_reference():
    path = ROOT / "paper_experiments/results/factorial/unit_correct/seed_42/manifest.json"
    manifest = read_json(path)
    if manifest["code_sha256"]["common.py"] != file_sha(ROOT / "paper_experiments/common.py"):
        raise ValueError("Shared model/data/loss source changed since the reference experiment.")
    splits = manifest["split_map_ids"]
    if any(len(splits[key]) != count or len(set(splits[key])) != count
           for key, count in (("train", 501), ("val", 100), ("test", 99))):
        raise ValueError("Unexpected split sizes.")
    if set().union(*[set(value) for value in splits.values()]) != set(range(1, 701)):
        raise ValueError("Invalid or overlapping map split.")
    return splits


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def make_contract(study):
    if study not in STUDIES:
        raise ValueError("Unknown baseline study.")
    verify_upstream_source()
    versions = {name: _package_version(name)
                for name in ("torch", "numpy", "scipy", "scikit-image", "tqdm")}
    sources = [BASE / name for name in ("protocol.py", "controller.py", "train_stage.py", "models.py")]
    sources += [ROOT / "lib/modules.py", ROOT / "paper_experiments/common.py",
                ROOT / "paper_experiments/train_controlled.py", ACCESS / "offline_control.py"]
    return dict(schema="access-baselines-v1", study=study, settings=STUDIES[study],
                seeds=list(SEEDS), split_map_ids=split_reference(),
                training=dict(epochs_per_stage=50, optimizer="Adam", lr=1e-4, weight_decay=0.0,
                              scheduler="fixed", amp=False, batch_size=15, eval_batch_size=16,
                              workers=4, eval_workers=2, prefetch_factor=1, drop_last=True,
                              split_mode="legacy", simulation="DPM", target_threshold=0.2, db_range=80.0,
                              input_scale="building/Tx uint8 divided by 255", all_pixels=True,
                              output_metric="raw unclamped", selection="minimum validation RMSE within stage"),
                python_version=list(__import__("sys").version_info[:3]), packages=versions,
                upstream_commit=UPSTREAM_COMMIT, upstream_ast_sha256=UPSTREAM_AST_SHA256,
                parameters={stage: dict(zip(("total", "trainable"), parameter_sizes(study, stage)))
                            for stage in STUDIES[study]["stages"]},
                source_sha256={str(path.relative_to(ROOT)).replace("\\", "/"): file_sha(path) for path in sources},
                data_root=str((ROOT / "RadioMapSeer").resolve()),
                results_root=str(paths(study)["results"].resolve()),
                primary_stage="single" if study == "cnn" else "secondU")


def freeze_contract(study, freeze=False):
    contract = make_contract(study)
    # JSON roundtrip also normalizes tuples before comparing a frozen record.
    contract = json.loads(json.dumps(contract))
    record = paths(study)["control"] / "protocol.json"
    if record.exists():
        if read_json(record) != contract:
            raise ValueError("Frozen baseline protocol/source/environment changed; use a separately reviewed new output root.")
    elif paths(study)["results"].exists() and any(paths(study)["results"].rglob("*")):
        raise ValueError("Existing baseline results have no frozen contract; manual review required.")
    if freeze and not record.exists():
        write_json(record, contract)
    return contract


def require_phase1_complete():
    for seed in SEEDS:
        path = ACCESS / "results/phase1_zero_distance/factorial/unit_zero" / f"seed_{seed}/metrics.json"
        if not path.is_file():
            raise RuntimeError("First finish all three phase1 unit_zero seeds. No new GPU job was started.")
        metric = read_json(path)
        if metric.get("status") != "complete" or metric["run_spec"]["seed"] != seed or metric["run_spec"]["cell"] != "unit_zero" or metric.get("max_train_batches", 0) or metric.get("max_eval_batches", 0):
            raise ValueError("Phase1 is not fully complete or has a mismatched/limited result.")
        if metric["test"]["samples"] != 7920:
            raise ValueError("Incomplete phase1 test evaluation.")


def require_controller_session(study):
    session_path = paths(study)["control"] / "session.json"
    session = read_json(session_path) if session_path.is_file() else {}
    token = os.environ.get("RADIO_BASELINE_SESSION_TOKEN")
    if not token or session.get("token") != token or session.get("pid") != os.getppid():
        raise RuntimeError("Launch via the baseline controller/01 entry, not train_stage.py directly.")


def expected_stage_manifest(contract, flow, stage):
    dependency = None
    if stage == "secondU":
        first = stage_directory(flow, "firstU")
        validate_complete(contract, flow, "firstU")
        dependency = dict(path=str((first / "best.pt").resolve()), sha256=file_sha(first / "best.pt"))
    return dict(contract_sha256=digest(contract), flow=flow, stage=stage,
                engine_run_spec=stage_spec(flow, stage, contract), firstU_initializer=dependency,
                input_channels=3 if flow["study"] == "cnn" else 2,
                input_distance=flow["cell"] if flow["study"] == "cnn" else "absent",
                phase2_freezes_firstU=stage == "secondU")


def validate_stage(contract, flow, stage, initialize=False):
    directory = stage_directory(flow, stage)
    path = directory / "baseline_manifest.json"
    expected = expected_stage_manifest(contract, flow, stage)
    if path.exists():
        if read_json(path) != expected:
            raise ValueError(f"Baseline stage/dependency contract mismatch: {directory}")
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Unrecognized files without a baseline manifest: {directory}")
    elif initialize:
        write_json(path, expected)
    engine_manifest = directory / "manifest.json"
    if engine_manifest.exists():
        manifest = read_json(engine_manifest)
        if manifest["run_spec"] != stage_spec(flow, stage, contract) or manifest["split_map_ids"] != contract["split_map_ids"]:
            raise ValueError("Engine spec/split does not match baseline contract.")
        args = manifest["arguments"]
        for key, value in dict(epochs=50, batch_size=15, eval_batch_size=16, workers=4,
                               eval_workers=2, prefetch_factor=1, split_mode="legacy", no_amp=True,
                               allow_nondeterministic=False, max_train_batches=0, max_eval_batches=0).items():
            if args.get(key) != value:
                raise ValueError(f"Baseline engine setting mismatch: {key}")
        effective = manifest["effective_training"]
        if any(effective.get(key) != value for key, value in dict(
            optimizer="Adam", learning_rate=1e-4, weight_decay=0.0, scheduler="fixed", amp=False, epochs=50).items()):
            raise ValueError("Baseline effective optimizer/precision/epoch recipe changed.")
        for name in ("train_controlled.py", "common.py"):
            if manifest["code_sha256"][name] != contract["source_sha256"][f"paper_experiments/{name}"]:
                raise ValueError("Baseline engine source changed.")
    return directory


def validate_complete(contract, flow, stage):
    directory = validate_stage(contract, flow, stage)
    required = ("manifest.json", "baseline_manifest.json", "model_info.json", "metrics.json",
                "last.pt", "best.pt", "history.csv", "test_per_sample.csv")
    if any(not (directory / name).is_file() for name in required):
        raise ValueError(f"Stage lacks required completed-run files: {directory}")
    metrics = read_json(directory / "metrics.json")
    if metrics.get("status") != "complete" or metrics["run_spec"] != stage_spec(flow, stage, contract):
        raise ValueError("Stage metrics are incomplete or belong to another stage.")
    if metrics.get("max_train_batches", 0) or metrics.get("max_eval_batches", 0):
        raise ValueError("Limited-batch results cannot enter the final baseline summary.")
    info = read_json(directory / "model_info.json")
    if (info.get("backbone"), info.get("stage"), info.get("input_channels")) != (
        flow["backbone"], stage, 3 if flow["study"] == "cnn" else 2
    ) or (info.get("parameters_total"), info.get("parameters_trainable")) != parameter_sizes(flow["study"], stage):
        raise ValueError("Incorrect model/stage/channel/parameter metadata.")
    for phase, count in (("val", 8000), ("test", 7920)):
        if metrics[phase]["samples"] != count or metrics[phase]["pixels"] != count * 256 * 256:
            raise ValueError("Incomplete baseline validation/test coverage.")
        if any(not math.isfinite(metrics[phase][key]) or metrics[phase][key] < 0 for key in ("rmse_db", "mae_db")):
            raise ValueError("Invalid baseline metric.")
    with (directory / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if [int(row["epoch"]) for row in history] != list(range(1, 51)):
        raise ValueError("Expected exactly 50 saved epochs for this stage.")
    best = min(history, key=lambda row: float(row["val_rmse_db"]))
    if int(best["epoch"]) != metrics["best_epoch"] or not math.isclose(
        float(best["val_rmse_db"]), metrics["val"]["rmse_db"], rel_tol=1e-7, abs_tol=1e-9
    ):
        raise ValueError("Stage best checkpoint selection does not match history.")
    with (directory / "test_per_sample.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = {(int(row["map_id"]), int(row["tx_index"])) for row in rows}
    expected = {(int(map_id), tx) for map_id in contract["split_map_ids"]["test"] for tx in range(80)}
    if len(rows) != 7920 or keys != expected:
        raise ValueError("Missing/duplicated/mismatched per-sample test map/Tx IDs.")
    return metrics
