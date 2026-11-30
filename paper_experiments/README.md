# Controlled experiments

## Protocol

The `factorial` study evaluates four combinations of channel scale and distance
encoding under a fixed 50-epoch FP32 Adam recipe. The `regularizer` study uses
unit-scaled, transmitter-centered inputs and evaluates
`lambda in {0, 0.003, 0.03, 0.3}` under a fixed 80-epoch AdamW recipe with AMP,
warmup, and cosine decay. Both studies use seeds `42,123,3407` and select the
minimum-validation-RMSE checkpoint.

The loader-defined legacy split contains 501 training, 100 validation, and 99
test maps. Exact map identifiers are versioned in `splits/legacy_split.json`.

## Commands

```powershell
python paper_experiments/train_controlled.py --study factorial --dry-run --workers 0
powershell -ExecutionPolicy Bypass -File paper_experiments/run_offline.ps1 -Stage factorial
powershell -ExecutionPolicy Bypass -File paper_experiments/run_offline.ps1 -Stage regularizer
python paper_experiments/aggregate_results.py
python paper_experiments/export_splits.py
python paper_experiments/plot_controlled_results.py
python paper_experiments/plot_corrected_legacy_figures.py --figure distance
```

Run from the repository root. The dataset defaults to `RadioMapSeer/`, training
outputs to `paper_experiments/results/`, summaries to
`paper_experiments/summary/`, and figures to `artifacts/figures/`.

## Output contract

Each completed run contains `manifest.json`, `history.csv`, `best.pt`,
`last.pt`, `metrics.json`, `test_per_sample.csv`, and `run.log`. These full
outputs are intentionally ignored by Git. Portable aggregate tables are
versioned under `summary/`; paths in those tables are relative to the results
root.
