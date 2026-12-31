# Controlled Multi-Phase Experiments (`access_experiments`)

This directory contains the resumable local execution wrappers for Phase 1 (zero-distance hybrid control), the isolated Phase 2–3 baseline runners (`baselines/`), and the portable per-seed and aggregate summary tables (`summary/`) across Phases 1–6.

## Phase 1: Zero-Distance Control (`unit_zero`)

Runs the three-channel hybrid U-Net with unit-scaled building/transmitter masks and an identically zero third channel across seeds `{42, 123, 3407}` under Protocol 1 (deterministic `501/100/99` split, pure MSE, Adam `lr=1e-4`, weight decay `0`, FP32, batch size `15`, `50` epochs, minimum validation RMSE selection).

```powershell
python access_experiments/offline_control.py check
python access_experiments/offline_control.py smoke
python access_experiments/offline_control.py run
python access_experiments/offline_control.py status
python access_experiments/offline_control.py pause
python access_experiments/offline_control.py aggregate
```

- Full run outputs are written to `access_experiments/results/phase1_zero_distance/` (excluded from Git).
- Portable summary tables (`runs.csv`, `summary.csv`, `summary.json`, `paired_distance_comparison.{csv,json}`) are stored under `access_experiments/summary/phase1_zero_distance/`.
- Cross-phase summary CSVs for Phases 2–6 are archived under `access_experiments/summary/`.
