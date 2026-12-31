# Isolated Local Baseline Runners (`cnn` and `radiounet`)

This directory provides contract-checked, resumable stage runners for the Phase 2 Local CNN ablation and Phase 3 canonical upstream `RadioWNet` baseline under Protocol 1 (`501/100/99` deterministic split, pure MSE, Adam `lr=1e-4`, weight decay `0`, FP32, batch size `15`, `50` epochs per stage, seeds `{42, 123, 3407}`).

## Studies

| Folder | Study | Scope | Budget |
| --- | --- | --- | --- |
| `cnn/` | Local CNN (`CNNOnly`) | `unit_zero`, `unit_correct` × 3 seeds (6 flows) | 50 epochs/flow (300 epochs total) |
| `radiounet/` | Canonical upstream `RadioWNet` (2-ch) | `firstU` → `secondU` × 3 seeds (3 flows, 6 stages) | 50 + 50 epochs/seed (300 epochs total) |

- **Local CNN (`CNNOnly`)** inherits the shared shallow U-Net encoder/decoder and replaces the entire bottleneck Transformer block (multi-head self-attention, LayerNorms, MLP) with `nn.Identity()` (`5,895,617` parameters).
- **Canonical `RadioWNet` (2-ch)** is compiled directly from the AST-verified upstream `RonLevie/RadioUNet` commit `36ab70663443af615c37051ce97da14d04925c7a` (`13,274,031` total parameters: `10,921,405` trainable in Stage 1 `firstU`, `2,352,626` trainable in Stage 2 `secondU` with Stage 1 frozen from the matching seed's best validation checkpoint). Stage 2 (`secondU`) is pre-designated as the primary baseline.

## Commands

Run from the repository root:

```powershell
python access_experiments/baselines/controller.py --study cnn --action check
python access_experiments/baselines/controller.py --study radiounet --action check
powershell -ExecutionPolicy Bypass -File access_experiments/baselines/offline.ps1 -Study cnn -Action status
powershell -ExecutionPolicy Bypass -File access_experiments/baselines/offline.ps1 -Study radiounet -Action status
```

Supported actions: `check`, `smoke`, `run`, `pause`, `status`, `aggregate`.

## Verification Tests (No GPU or PyTorch Required)

```powershell
python -m unittest discover -s access_experiments/baselines/tests -v
```
