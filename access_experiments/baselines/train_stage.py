"""Run one isolated baseline stage through the existing, unchanged training engine."""

import argparse
import contextlib
import functools
import gc
import sys

from protocol import (ROOT, STUDIES, flows, freeze_contract, paths, require_controller_session, require_phase1_complete,
                      stage_directory, stage_spec, validate_complete, validate_stage, write_json)
sys.path.insert(0, str(ROOT / "paper_experiments"))
import torch
import train_controlled as engine
from common import count_parameters, load_torch_file, set_reproducibility, split_map_ids
from models import BaselineDataset, build_model


def engine_arguments(flow):
    return engine.build_parser().parse_args([
        "--study", "factorial", "--configs", flow["cell"], "--seeds", str(flow["seed"]),
        "--epochs", "50", "--split-mode", "legacy", "--batch-size", "15",
        "--eval-batch-size", "16", "--workers", "4", "--eval-workers", "2",
        "--prefetch-factor", "1", "--no-amp", "--weight-decay", "0", "--device", "cuda",
        "--data-root", str(ROOT / "RadioMapSeer"),
        "--output-root", str(paths(flow["study"])["results"]),
        "--pause-file", str(paths(flow["study"])["pause"]),
    ])


def smoke(flow, stage):
    set_reproducibility(flow["seed"])
    channels = 3 if flow["study"] == "cnn" else 2
    dataset = BaselineDataset(ROOT / "RadioMapSeer", "train", flow["cell"], "legacy", channels=channels)
    # Probe the actual batch and optimizer-state memory, only in a disposable model.
    inputs, targets = next(iter(engine.make_loader(dataset, 15, False, 0, None, True)))[:2]
    inputs, targets = inputs.cuda(), targets.cuda()
    model = build_model(flow, stage).cuda().train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    prediction = model(inputs)
    if prediction.shape != targets.shape or inputs.shape != (15, channels, 256, 256):
        raise RuntimeError("Unexpected baseline input/output shape.")
    if inputs[:, :2].min().item() < 0 or inputs[:, :2].max().item() > 1:
        raise RuntimeError("Expected unit-scaled building/Tx channels.")
    if flow["cell"] == "unit_zero" and channels == 3 and torch.count_nonzero(inputs[:, 2]).item():
        raise RuntimeError("Zero-distance baseline has a nonzero distance channel.")
    loss = torch.nn.functional.mse_loss(prediction, targets)
    if not torch.isfinite(prediction).all().item() or not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite baseline smoke output/loss.")
    loss.backward()
    if not any(p.grad is not None for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Active baseline stage received no gradient.")
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Frozen baseline stage received gradients.")
    if any(not torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
        raise RuntimeError("Non-finite smoke gradients.")
    if not any(torch.count_nonzero(p.grad).item() for p in model.parameters() if p.grad is not None):
        raise RuntimeError("All active gradients are zero in smoke. Review labels/output ReLU/initialization; do not silently reseed or change the architecture.")
    optimizer.step()
    torch.cuda.synchronize()
    print(f"SMOKE PASSED: {flow['study']} {flow['cell']} {stage}; inputs={tuple(inputs.shape)} "
          f"parameters={count_parameters(model)} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}; "
          "one disposable batch forward/backward/Adam step; no formal checkpoint written.", flush=True)
    del model, optimizer, inputs, targets, prediction
    gc.collect()
    torch.cuda.empty_cache()


@contextlib.contextmanager
def model_adapter(factory, channels):
    original_model = engine.HybridRadioUNet
    original_dataset = engine.ControlledRadioMapDataset
    engine.HybridRadioUNet = factory
    engine.ControlledRadioMapDataset = functools.partial(BaselineDataset, channels=channels)
    try:
        yield
    finally:
        engine.HybridRadioUNet = original_model
        engine.ControlledRadioMapDataset = original_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=tuple(STUDIES), required=True)
    parser.add_argument("--flow-index", type=int, required=True)
    parser.add_argument("--stage", choices=("single", "firstU", "secondU"), required=True)
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    args = parser.parse_args()
    plan = flows(args.study)
    if not 0 <= args.flow_index < len(plan) or args.stage not in STUDIES[args.study]["stages"]:
        parser.error("Invalid flow/stage for this study.")
    require_phase1_complete()
    require_controller_session(args.study)
    contract = freeze_contract(args.study)
    flow = plan[args.flow_index]
    for phase in ("train", "val", "test"):
        if list(map(int, split_map_ids("legacy", phase))) != contract["split_map_ids"][phase]:
            raise RuntimeError("Runtime dataset split differs from frozen reference IDs.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no silent CPU fallback.")
    if args.mode == "smoke":
        smoke(flow, args.stage)
        return 0
    directory = validate_stage(contract, flow, args.stage, initialize=True)
    if (directory / "metrics.json").is_file():
        validate_complete(contract, flow, args.stage)
        print("Complete baseline stage already exists; skipping.")
        return 0
    if paths(args.study)["pause"].is_file():
        print("PAUSED before starting the baseline stage.")
        return 75
    initializer = None
    if args.stage == "secondU":
        first_path = stage_directory(flow, "firstU") / "best.pt"
        payload = load_torch_file(first_path, "cpu", weights_only=False)
        if payload["run_spec"] != stage_spec(flow, "firstU", contract):
            raise RuntimeError("First-stage checkpoint belongs to a different seed/configuration.")
        initializer = payload["model_state"]
        del payload

    def factory(inputs=3):
        model = build_model(flow, args.stage, initializer)
        write_json(directory / "model_info.json", dict(
            backbone=flow["backbone"], stage=args.stage,
            input_channels=3 if args.study == "cnn" else 2,
            parameters_total=count_parameters(model),
            parameters_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            cnn_removed="entire attention/LN/MLP block" if args.study == "cnn" else None,
            output="unclamped linear" if args.study == "cnn" else "upstream final ReLU",
        ))
        return model

    # Patches are scoped to this new child process, never to the currently running process/files.
    with model_adapter(factory, 3 if args.study == "cnn" else 2):
        complete = engine.execute_run(engine_arguments(flow), stage_spec(flow, args.stage, contract), torch.device("cuda"))
    if not complete:
        print("PAUSED: baseline checkpoint saved; this child process is exiting.", flush=True)
        return 75
    validate_complete(contract, flow, args.stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
