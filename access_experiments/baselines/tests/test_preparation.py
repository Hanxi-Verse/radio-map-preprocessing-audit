"""Standard-library-only tests; no torch import, tensors, GPU, or real training."""

import ast
import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REAL_BASE = Path(__file__).resolve().parents[1]
REAL_ROOT = REAL_BASE.parents[1]
sys.path.insert(0, str(REAL_BASE))
import protocol as p
import controller as c


class ContractsAndControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.patchers = []
        for module in (p, c):
            for name, value in dict(ROOT=root, ACCESS=root / "access_experiments", BASE=root / "access_experiments/baselines").items():
                if hasattr(module, name):
                    item = patch.object(module, name, value)
                    item.start()
                    self.patchers.append(item)
        p.BASE.mkdir(parents=True)
        (root / "lib").mkdir()
        shutil.copy2(REAL_ROOT / "lib/modules.py", root / "lib/modules.py")
        for name in ("protocol.py", "controller.py", "train_stage.py", "models.py"):
            (p.BASE / name).write_text("# static fixture\n", encoding="utf-8")
        engine = root / "paper_experiments"
        engine.mkdir()
        for name in ("common.py", "train_controlled.py"):
            (engine / name).write_text("# frozen fixture\n", encoding="utf-8")
        (p.ACCESS / "offline_control.py").write_text("# lock helper fixture\n", encoding="utf-8")
        self.splits = dict(train=list(range(1, 502)), val=list(range(502, 602)), test=list(range(602, 701)))
        p.write_json(engine / "results/factorial/unit_correct/seed_42/manifest.json", dict(
            code_sha256={"common.py": p.file_sha(engine / "common.py")}, split_map_ids=self.splits))
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.assertNotIn("torch", sys.modules)
        self.output.__exit__(None, None, None)
        for item in reversed(self.patchers):
            item.stop()
        self.temp.cleanup()

    def contract(self, study="cnn"):
        return p.freeze_contract(study, freeze=True)

    def completed(self, contract, flow, stage="single"):
        directory = p.validate_stage(contract, flow, stage, initialize=True)
        spec = p.stage_spec(flow, stage, contract)
        args = dict(epochs=50, batch_size=15, eval_batch_size=16, workers=4, eval_workers=2,
                    prefetch_factor=1, split_mode="legacy", no_amp=True, allow_nondeterministic=False,
                    max_train_batches=0, max_eval_batches=0)
        p.write_json(directory / "manifest.json", dict(
            run_spec=spec, split_map_ids=self.splits, arguments=args,
            effective_training=dict(optimizer="Adam", learning_rate=1e-4, weight_decay=0.0,
                                    scheduler="fixed", amp=False, epochs=50),
            code_sha256={name: contract["source_sha256"][f"paper_experiments/{name}"]
                         for name in ("common.py", "train_controlled.py")}))
        metrics = dict(status="complete", run_spec=spec, best_epoch=50, max_train_batches=0, max_eval_batches=0,
                       val=dict(samples=8000, pixels=8000*256*256, rmse_db=1.0, mae_db=0.5),
                       test=dict(samples=7920, pixels=7920*256*256, rmse_db=1.1, mae_db=0.6))
        p.write_json(directory / "metrics.json", metrics)
        total, trainable = p.parameter_sizes(flow["study"], stage)
        p.write_json(directory / "model_info.json", dict(backbone=flow["backbone"], stage=stage,
                     input_channels=3 if flow["study"] == "cnn" else 2,
                     parameters_total=total, parameters_trainable=trainable))
        for name in ("last.pt", "best.pt"):
            (directory / name).write_bytes(b"not a torch checkpoint: static fixture only")
        with (directory / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "val_rmse_db"])
            writer.writeheader()
            writer.writerows(dict(epoch=index, val_rmse_db=51-index) for index in range(1, 51))
        with (directory / "test_per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_index", "map_id", "tx_index"])
            writer.writeheader()
            writer.writerows(dict(sample_index=index*80+tx, map_id=map_id, tx_index=tx)
                             for index, map_id in enumerate(self.splits["test"]) for tx in range(80))
        return directory

    def test_plan_counts_budgets_and_stage_separation(self):
        self.assertEqual(len(p.flows("cnn")), 6)
        self.assertEqual(len(p.flows("radiounet")), 3)
        self.assertEqual(p.STUDIES["radiounet"]["stages"], ("firstU", "secondU"))
        self.assertEqual({flow["seed"] for flow in p.flows("cnn")}, {42, 123, 3407})
        self.assertEqual({flow["cell"] for flow in p.flows("cnn")}, {"unit_zero", "unit_correct"})
        self.assertNotEqual(p.paths("cnn")["results"], p.paths("radiounet")["results"])
        flow = p.flows("radiounet")[0]
        self.assertNotEqual(p.stage_directory(flow, "firstU"), p.stage_directory(flow, "secondU"))

    def test_check_does_not_freeze_or_import_torch(self):
        self.assertEqual(c.execute("cnn", "check"), 0)
        self.assertFalse(p.paths("cnn")["control"].exists())
        self.assertFalse(p.paths("cnn")["results"].exists())

    def test_contract_roundtrip_and_source_change_rejection(self):
        first = self.contract()
        self.assertEqual(p.freeze_contract("cnn"), first)
        (p.BASE / "models.py").write_text("# changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen baseline protocol"):
            p.freeze_contract("cnn")

    def test_configuration_hash_is_part_of_checkpoint_run_spec(self):
        contract = self.contract()
        flow = p.flows("cnn")[0]
        first = p.stage_spec(flow, "single", contract)
        changed = json.loads(json.dumps(contract))
        changed["training"]["batch_size"] = 16
        self.assertNotEqual(first, p.stage_spec(flow, "single", changed))
        self.assertEqual(first["baseline_contract_sha256"], p.digest(contract))

    def test_child_session_requires_the_matching_controller_parent(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Launch via"):
                p.require_controller_session("cnn")
        p.write_json(p.paths("cnn")["control"] / "session.json", dict(pid=1234, token="test-token"))
        with patch.dict(os.environ, {"RADIO_BASELINE_SESSION_TOKEN": "test-token"}), patch.object(p.os, "getppid", return_value=1234):
            p.require_controller_session("cnn")
        with patch.dict(os.environ, {"RADIO_BASELINE_SESSION_TOKEN": "wrong-token"}), patch.object(p.os, "getppid", return_value=1234):
            with self.assertRaisesRegex(RuntimeError, "Launch via"):
                p.require_controller_session("cnn")

    def test_no_gpu_job_or_global_lock_before_phase1_completion(self):
        with patch.object(c, "invoke") as child, patch.object(c, "global_gpu_lock") as lock:
            with self.assertRaisesRegex(RuntimeError, "First finish"):
                c.execute("cnn", "run")
            child.assert_not_called()
            lock.assert_not_called()
        self.assertFalse(p.paths("cnn")["control"].exists())

    def test_partial_phase1_does_not_count_as_complete(self):
        root = p.ACCESS / "results/phase1_zero_distance/factorial/unit_zero"
        for seed in p.SEEDS[:2]:
            p.write_json(root / f"seed_{seed}/metrics.json", dict(status="complete",
                         run_spec=dict(seed=seed, cell="unit_zero"), test=dict(samples=7920)))
        with self.assertRaisesRegex(RuntimeError, "First finish"):
            p.require_phase1_complete()

    def test_gpu_lock_failure_does_not_launch_or_pause_current_job(self):
        with patch.object(c, "require_phase1_complete"), \
             patch.object(c, "global_gpu_lock", side_effect=RuntimeError("already active")), \
             patch.object(c, "invoke") as child:
            with self.assertRaisesRegex(RuntimeError, "already active"):
                c.execute("radiounet", "run")
            child.assert_not_called()
        self.assertFalse(p.paths("radiounet")["pause"].exists())

    def test_pause_only_writes_this_baseline_request(self):
        phase1_pause = p.ACCESS / "control/phase1_zero_distance/pause.request"
        p.write_json(phase1_pause, {"keep": True})
        c.execute("cnn", "pause")
        self.assertTrue(p.paths("cnn")["pause"].exists())
        self.assertFalse(p.paths("radiounet")["pause"].exists())
        self.assertEqual(p.read_json(phase1_pause), {"keep": True})

    def test_pause_exit_does_not_start_next_flow_or_aggregate(self):
        with patch.object(c, "require_phase1_complete"), \
             patch.object(c, "global_gpu_lock", return_value=contextlib.nullcontext()), \
             patch.object(c, "invoke", side_effect=[0, 75]) as child, \
             patch.object(c, "aggregate") as aggregate:
            self.assertEqual(c.execute("cnn", "run"), 0)
            self.assertEqual(child.call_count, 2)
            self.assertEqual(child.call_args_list[-1].args[3], "train")
            aggregate.assert_not_called()

    def test_smoke_failure_cannot_start_stage_training(self):
        with patch.object(c, "require_phase1_complete"), \
             patch.object(c, "global_gpu_lock", return_value=contextlib.nullcontext()), \
             patch.object(c, "invoke", side_effect=RuntimeError("smoke failed")) as child:
            with self.assertRaisesRegex(RuntimeError, "smoke failed"):
                c.execute("cnn", "run")
            self.assertEqual(child.call_count, 1)
            self.assertEqual(child.call_args.args[3], "smoke")

    def test_completed_stages_skip_smoke_and_training(self):
        for flow in p.flows("cnn"):
            directory = p.stage_directory(flow, "single")
            p.write_json(directory / "metrics.json", {})
        with patch.object(c, "require_phase1_complete"), \
             patch.object(c, "global_gpu_lock", return_value=contextlib.nullcontext()), \
             patch.object(c, "freeze_contract", return_value={"study": "cnn"}), \
             patch.object(c, "validate_existing"), patch.object(c, "validate_complete"), \
             patch.object(c, "invoke") as child, patch.object(c, "aggregate") as aggregate:
            self.assertEqual(c.execute("cnn", "run"), 0)
            child.assert_not_called()
            aggregate.assert_called_once()

    def test_complete_validation_uses_history_and_exact_map_tx_coverage(self):
        contract = self.contract()
        flow = p.flows("cnn")[0]
        directory = self.completed(contract, flow)
        self.assertEqual(p.validate_complete(contract, flow, "single")["best_epoch"], 50)
        with (directory / "test_per_sample.csv").open("a", encoding="utf-8") as handle:
            handle.write("0,602,0\n")
        with self.assertRaisesRegex(ValueError, "Missing/duplicated"):
            p.validate_complete(contract, flow, "single")

    def test_limited_run_or_incompatible_optimizer_is_rejected(self):
        contract = self.contract()
        flow = p.flows("cnn")[0]
        directory = self.completed(contract, flow)
        metric = p.read_json(directory / "metrics.json")
        metric["max_train_batches"] = 1
        p.write_json(directory / "metrics.json", metric)
        with self.assertRaisesRegex(ValueError, "Limited-batch"):
            p.validate_complete(contract, flow, "single")
        manifest = p.read_json(directory / "manifest.json")
        manifest["effective_training"]["optimizer"] = "AdamW"
        p.write_json(directory / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "optimizer/precision"):
            p.validate_stage(contract, flow, "single")

    def test_stage2_requires_matching_immutable_first_stage_initializer(self):
        contract = self.contract("radiounet")
        flow = p.flows("radiounet")[0]
        with self.assertRaises(ValueError):
            p.expected_stage_manifest(contract, flow, "secondU")
        first = p.stage_directory(flow, "firstU")
        first.mkdir(parents=True, exist_ok=True)
        (first / "best.pt").write_bytes(b"first-stage best A")
        with patch.object(p, "validate_complete", return_value={}):
            directory = p.validate_stage(contract, flow, "secondU", initialize=True)
            recorded = p.read_json(directory / "baseline_manifest.json")
            self.assertEqual(recorded["firstU_initializer"]["sha256"], p.file_sha(first / "best.pt"))
            (first / "best.pt").write_bytes(b"different first-stage best B")
            with self.assertRaisesRegex(ValueError, "dependency contract mismatch"):
                p.validate_stage(contract, flow, "secondU")

    def test_summary_keeps_stage1_stage2_separate_and_fixed_primary(self):
        contract = self.contract("radiounet")
        for flow in p.flows("radiounet"):
            for stage in p.STUDIES["radiounet"]["stages"]:
                p.write_json(p.stage_directory(flow, stage) / "model_info.json", dict(
                    input_channels=2, parameters_total=100, parameters_trainable=30 if stage=="secondU" else 70))
        def metric(_contract, _flow, stage):
            value = 1.0 if stage == "firstU" else 2.0
            return dict(best_epoch=50, val=dict(rmse_db=value), test=dict(rmse_db=value, mae_db=value/2))
        with patch.object(c, "validate_complete", side_effect=metric):
            c.aggregate(contract)
        result = p.read_json(p.paths("radiounet")["summary"] / "summary.json")
        self.assertEqual(result["primary_stage"], "secondU")
        self.assertEqual(len(result["summary"]), 2)
        self.assertEqual([row["n"] for row in result["summary"]], [3, 3])
        self.assertEqual([row["primary"] for row in result["summary"]], [False, True])


class Shape:
    def __init__(self, shape, grad=False):
        self.shape, self.grad = tuple(shape), grad
    def detach(self):
        return Shape(self.shape, False)
    def __getitem__(self, key):
        channels = len(range(*key[1].indices(self.shape[1])))
        return Shape((self.shape[0], channels) + self.shape[2:], self.grad)


class Layer:
    def __init__(self, kind, inputs=0, outputs=0, kernel=1, padding=0, stride=1):
        self.kind, self.inputs, self.outputs = kind, inputs, outputs
        self.kernel, self.padding, self.stride = kernel, padding, stride
        self.parameters = (inputs*outputs*kernel*kernel + outputs) if kind in ("conv", "transpose") else 0
    def __call__(self, value):
        batch, channels, height, width = value.shape
        if self.kind in ("conv", "transpose"):
            if channels != self.inputs:
                raise AssertionError(f"Channel mismatch {channels} != {self.inputs}")
            channels = self.outputs
        if self.kind == "transpose":
            transform = lambda size: (size-1)*self.stride-2*self.padding+self.kernel
        elif self.kind in ("conv", "pool"):
            transform = lambda size: (size+2*self.padding-self.kernel)//self.stride+1
        else:
            transform = lambda size: size
        return Shape((batch, channels, transform(height), transform(width)), value.grad or self.parameters > 0)


class Sequence:
    def __init__(self, *layers):
        self.layers = layers
        self.parameters = sum(layer.parameters for layer in layers)
    def __call__(self, value):
        for layer in self.layers:
            value = layer(value)
        return value


class Module:
    def __call__(self, value):
        return self.forward(value)


def shape_only_upstream():
    def cat(values, dim):
        shape = list(values[0].shape)
        if any(any(item.shape[index] != shape[index] for index in range(4) if index != dim) for item in values):
            raise AssertionError("Incompatible skip-connection spatial shapes.")
        shape[dim] = sum(value.shape[dim] for value in values)
        return Shape(shape, any(value.grad for value in values))
    fake_nn = types.SimpleNamespace(
        Module=Module, Sequential=Sequence,
        Conv2d=lambda inputs, outputs, kernel, padding=0: Layer("conv", inputs, outputs, kernel, padding),
        ConvTranspose2d=lambda inputs, outputs, kernel, stride=2, padding=0: Layer("transpose", inputs, outputs, kernel, padding, stride),
        ReLU=lambda inplace=True: Layer("relu"),
        MaxPool2d=lambda kernel, stride, padding=0, **kwargs: Layer("pool", kernel=kernel, stride=stride, padding=padding))
    module = ast.fix_missing_locations(p.verify_upstream_source())
    namespace = dict(torch=types.SimpleNamespace(cat=cat), nn=fake_nn)
    exec(compile(module, "verified_upstream_shape_only", "exec"), namespace)
    return namespace["RadioWNet"]


class StaticModelTests(unittest.TestCase):
    def test_adapter_arguments_parse_in_the_real_unchanged_engine_parser(self):
        engine_tree = ast.parse((REAL_ROOT / "paper_experiments/train_controlled.py").read_text(encoding="utf-8"))
        parser = next(node for node in engine_tree.body if isinstance(node, ast.FunctionDef) and node.name == "build_parser")
        namespace = dict(argparse=argparse, Path=Path,
                         FACTORIAL_CONFIGS=("byte_buggy", "byte_correct", "unit_buggy", "unit_correct"))
        exec(compile(ast.Module(body=[parser], type_ignores=[]), "engine_parser_only", "exec"), namespace)
        adapter_tree = ast.parse((REAL_BASE / "train_stage.py").read_text(encoding="utf-8"))
        arguments = next(node for node in adapter_tree.body if isinstance(node, ast.FunctionDef) and node.name == "engine_arguments")
        target = dict(engine=types.SimpleNamespace(build_parser=namespace["build_parser"]), ROOT=REAL_ROOT, paths=p.paths)
        exec(compile(ast.Module(body=[arguments], type_ignores=[]), "baseline_args_only", "exec"), target)
        for study in ("cnn", "radiounet"):
            args = target["engine_arguments"](p.flows(study)[0])
            self.assertEqual((args.epochs, args.batch_size, args.eval_batch_size), (50, 15, 16))
            self.assertEqual((args.workers, args.eval_workers, args.prefetch_factor), (4, 2, 1))
            self.assertTrue(args.no_amp)
            self.assertFalse(args.no_resume)
            self.assertEqual(args.device, "cuda")

    def test_upstream_revision_methods_and_helpers_have_verified_ast(self):
        self.assertEqual(len(p.verify_upstream_source().body), 3)
        self.assertNotIn("torch", sys.modules)

    def test_upstream_two_channel_shapes_and_detach_directions(self):
        cls = shape_only_upstream()
        for phase in ("firstU", "secondU"):
            model = cls(inputs=2, phase=phase)
            outputs = model(Shape((15, 2, 256, 256)))
            self.assertEqual([value.shape for value in outputs], [(15, 1, 256, 256)]*2)
            self.assertEqual([value.grad for value in outputs], [phase == "firstU", phase == "secondU"])
            counts = {name: value.parameters for name, value in model.__dict__.items() if isinstance(value, Sequence)}
            active = sum(value for name, value in counts.items() if name.startswith("W") == (phase == "secondU"))
            self.assertEqual((sum(counts.values()), active), p.parameter_sizes("radiounet", phase))

    def test_cnn_inherits_exact_shared_forward_and_removes_entire_block(self):
        source = ast.parse((REAL_BASE / "models.py").read_text(encoding="utf-8"))
        cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "CNNOnly")
        self.assertEqual([node.name for node in cls.body if isinstance(node, ast.FunctionDef)], ["__init__"])
        assignment = next(node for node in cls.body[0].body if isinstance(node, ast.Assign))
        self.assertIsInstance(assignment.targets[0], ast.Attribute)
        self.assertEqual(assignment.targets[0].attr, "transformer")
        self.assertEqual(assignment.targets[0].value.id, "self")
        self.assertEqual(ast.dump(assignment.value), ast.dump(ast.parse("nn.Identity()", mode="eval").body))

    def test_all_prepared_python_files_compile_without_importing_torch(self):
        for path in REAL_BASE.glob("*.py"):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        self.assertNotIn("torch", sys.modules)

    def test_eight_launchers_point_only_to_new_baseline_controller(self):
        for study in ("cnn", "radiounet"):
            launchers = list((REAL_BASE / study).glob("*.cmd"))
            self.assertEqual(len(launchers), 4)
            for path in launchers:
                text = path.read_text(encoding="ascii")
                self.assertIn(f"-Study {study}", text)
                self.assertIn('..\\offline.ps1"', text)
                self.assertNotIn("offline_control.py", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
