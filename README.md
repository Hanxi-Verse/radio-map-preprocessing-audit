# Radio Map Preprocessing Audit (`v2.3.0`)

Official companion repository for the manuscript:

> **Positional Conditioning, Input-Scaling Diagnostics, and Pre-Training Auditing for Deep Radio-Map Estimation**  
> Hanxi Zhang ([ORCID: 0009-0008-9921-7037](https://orcid.org/0009-0008-9921-7037)) and He Peng\* (\*Corresponding author: `penghe@cup.edu.cn`)  
> College of Mechanical Engineering, China University of Petroleum-Beijing, Beijing 102249, China

Canonical repository: [https://github.com/Hanxi-Verse/radio-map-preprocessing-audit](https://github.com/Hanxi-Verse/radio-map-preprocessing-audit) (release tag `v2.3.0`)

---

## Overview

Deep neural surrogates for urban radio-map estimation (RME) rely heavily on geometric input channels, numerical conditioning, and physics-guided priors, yet bundled pipeline edits frequently obscure attribution and conceal silent geometric defects. This repository provides the complete reproduction code, deterministic split manifest (`501/100/99` map split, `paper_experiments/splits/legacy_split.json`, canonical split SHA-256 `8228c3cd5e8c...`), aggregated evaluation tables and D1–D12 diagnostic reports, publication figure scripts, and the unified five-check pre-training audit suite (`radiomap_audit.py`) for **119 controlled runs** on **RadioMapSeer** spanning three architectural families:

- **Local CNN** (`5.90M` params; `46 px` encoder / `94 px` full output RF),
- **Convolutional–Transformer Hybrid U-Net** (`9.05M` params; four positional variants: No-PE, Full 2D-PE, Q/K-PE, and 4-ch CoordConv), and
- **Canonical Upstream RadioUNet (`RadioWNet`)** (`13.27M` total params; `10.92M` active Stage-1 params; `350 px` encoder / `256 px` full-grid output RF).

All models are trained solely on Dominant Path Model (DPM) maps and evaluated zero-shot on two-bounce ray tracing (IRT2) and dynamic vehicular clutter (carsDPM).

### Key Empirical Findings

1. **Positional Conditioning, Silent Geometric Failure, Noise Robustness & Deployment Faults (RQ1)**
   - Inverting an unnormalized 8-bit transmitter mask (`1 - T`) before SciPy's Euclidean distance transform (`distance_transform_edt`) produces a fixed, transmitter-independent corner coordinate ramp.
   - In a PE-free hybrid CNN–Transformer, this severe defect remains silent and outperforms a zero-distance channel by **−4.54 dB** (`6.759 dB` collapse under `Unit+Zero`) because the monotonic ramp acts as surrogate positional encoding for permutation-equivariant self-attention.
   - Adding zero-parameter 2D sinusoidal positional encoding (Q/K-PE or Full 2D-PE) recovers **4.67–4.72 dB** without any distance channel (while 4-channel CoordConv with `+864` parameters recovers **4.73 dB**).
   - Explicit distance-channel net benefit relative to zero/absent distance diminishes across architectural families of increasing spatial coverage: **Local CNN (−2.85 dB) → PE-grounded Hybrid (−0.39 dB) → single-stage 3-ch RadioWNet (−0.054 dB, unpaired Welch `p = 0.019`, 95% CI `[−0.094, −0.015]`; Holm-adjusted `p = 0.135` across 19 secondary contrasts)**.
   - **Training-Time Gaussian Distance-Channel Corruption Sweep (24 runs, Phase 6)**: Under clean distance (`σ = 0`), No-PE and 2D-PE are statistically indistinguishable (`+0.022 dB†`, Welch `p = 0.121`), yet under online i.i.d. Gaussian corruption `clip(d_cor + N(0, σ²), 0, 1)` across `σ ∈ {0.05, 0.15, 0.30, 0.50}` (binary building/Tx masks untouched, Protocol 1), fixed 2D-PE outperforms No-PE from `σ = 0.05` (`−0.039 dB`) to `σ = 0.50` (**−0.687 dB**, **4.6× less degradation**: `+0.197` vs. `+0.906 dB`, `100%` map win rate).
   - **Zero-Retraining Deployment Faults & Coherent Tx-Localization Jitter (`d12`)**: Clean-trained 2D-PE models still collapse when an auxiliary distance channel fails unexpectedly at inference without noise-aware training (`36.88 dB` on Zero, `15.66 dB` on Buggy, `9.70 dB` at `σ = 0.50`; Welch `p >= 0.14` vs. No-PE), whereas 2-ch `RadioWNet S2` (`1.650 dB`) is strictly invariant to auxiliary faults. Under physically coherent `2/5/10 m` Tx-localization offsets shifting both `T` and `d` onto valid outdoor pixels, all four backbones converge to the same localization-error floor (`1.88–3.92 dB`).

2. **Architecture-Dependent Input Conditioning, Deep Scaling Mechanisms & Network KPIs (RQ2)**
   - Core Hybrid `2×2` factorial (`n = 5`) analyzed with **Graybill–Wang crossed (seed + map) 95% CIs** (`11/11` contrasts obey the law of total variance and survive Holm–Bonferroni `p_Holm <= 1.33e-4`) reveals a `+1.002 dB` positive interaction (`GW 95% CI [+0.780, +1.225]`), contrasting with Local CNN (`−0.052 dB`, Welch `p = 0.017`, `p_Holm = 0.135`).
   - Along the interventional `Byte+Correct → Byte-Bal.+Correct (1.808 ± 0.059 dB) → Unit+Correct (1.633 ± 0.016 dB)` path (`n = 3` matched seeds, Protocol 1), **~67%** (`−0.348 ± 0.030 dB`) of the `0.523 dB` scaling gap arises from **cross-channel scale imbalance** and **~33%** (`−0.175 ± 0.049 dB`, paired `t`-CI `[−0.297, −0.052]`, Welch `p = 0.029`) from **absolute byte-scale amplitude**.
   - **Forward-Pass Mechanistic Probes (`d12`, unified 200-sample)**: Pre-LayerNorm bottleneck residual swamping (`||x3|| / ||MHSA(LN(x3))||`: `15.82× → 2.27×` in `Byte-Bal.+Cor.` vs. `0.07× → 0.83×` in `Unit+Cor.`) and decoder `dec0` raw-skip swamping (`||x_raw|| / ||up0||`: `25.20× → 31.58×` in `Byte-Bal.+Cor.` vs. `15.73× → 2.32×` in `Unit+Cor.`) explain both the hybrid's `0.52 dB` gap and Local CNN's smaller `−0.235 dB` byte loss (`0/64` permanently dead `layer0` filters across all regimes; `Byte-Bal.+Cor.` Step-0 MSE `582.8 dB`). Under a constructed byte-input stress test feeding unnormalized `[0, 255]` masks to canonical `RadioWNet`, Epoch-1 training triggers bounded-ReLU collapse (`19.931 dB` val RMSE).
   - **Outdoor Wireless Coverage & Outage-Zone KPIs (`d12`, 99 test maps)**: Joint correction reduces outdoor P95 tail error by **`2.54×`** (`9.36 → 3.69 dB`), raises coverage F1 (`−100 dB`) from `92.26%` to **`97.80%`**, raises outage-zone F1 (`−115 dB`) from `89.05%` to **`96.59%`**, and lowers missed-outage rate by `−9.65 pp` (`12.47% → 2.82%`).

3. **Wall-Free 3-Pixel Prior Audit & Region-Gated (LOS-Gated) Control (RQ3)**
   - Pure 3-pixel wall-free same-stratum GT ray-casting audits (`>1q = 0.392 dB/px`, flat-zero floor excluded; removing `13.9%–37.5%` anchor-only wall-crossing artifacts; `99.67%` Bresenham / `99.94%` DDA agreement across all 99 test maps) confirm genuine radial path-gain increases in NLOS wall-diffraction edges (`17.53%` DPM test, `18.96%` IRT2, `18.01%` carsDPM).
   - Unified strict-FP32 100-map validation gradient probes show that unconditional `λ = 0.3` degrades NLOS (`2.007 dB`) and wall-edge (`2.610 dB`) accuracy via large prior gradients (`30.5%` of MSE norm) in physically incompatible NLOS zones. Restricting the penalty strictly to geometric LOS (**LOS-Gated Control**, `9.1%` gradient ratio) eliminates NLOS degradation without outperforming pure MSE (`1.577` vs. `1.576 dB`; unconditional `λ = 0.03` reaches `1.567 dB†`, strict-FP32 paired `t`-CI `[−0.0172, +0.0002]`, `p = 0.052`, with `+0.0076 dB` MAE increase).

4. **Unified Pre-Training Audit Suite (`radiomap_audit.py`) & Computational Efficiency (`D11`)**
   - Five consolidated model-agnostic pre-training checks (C1–C5, including `NaN`/`Inf` finiteness, one-hot Tx validation, general monotonic distance mode, declarative spatial grounding, and pure 3-px wall-free C5) flag **`15/16` (`93.8%`, 95% Clopper–Pearson CI `[69.8%, 99.8%]`) pre-tuning → `16/16` (`100.0%`, `[79.4%, 100.0%]`) post-tuning** development defects (`val[0:12]`, `0/4` FPR `[0.0%, 60.2%]`) and **`7/8` (`87.5%`, `[47.3%, 99.7%]`)** strictly held-out defects (`val[12:24]`, `0/8` FPR `[0.0%, 36.9%]`; **`0/12` combined FPR `[0.0%, 26.5%]`**), executing cleanly on public upstream `RadioWNet`.
   - **Computational Efficiency (`d11_efficiency_benchmark.py`, RTX 4070 strict FP32 `256×256`)**: A complete single-pipeline CPU audit (C1–C5) finishes in **`2.33 ± 0.22 s`** (`0.53 s` for C1–C4 on 3-ch Hybrid [`0.43 s` on 2-ch RadioWNet] + `1.79 s` for 200-sample pure 3-px C5). Pure Stage-1 VRAM-verified inference runs at `7.16 GMACs` / `B=1: 6.97 ms (163.0 MiB)` / `B=15: 4.24 ms (734.9 MiB)` for `RadioWNet 3-ch S1`, `11.04 GMACs` / `B=1: 3.38 ms (101.5 MiB)` / `B=15: 4.65 ms (895.6 MiB)` for `Hybrid + Full 2D-PE`, `10.17 GMACs` / `B=1: 2.93 ms (79.5 MiB)` for `Local CNN`, and `12.73 GMACs` / `B=1: 12.14 ms (171.7 MiB)` / `B=15: 9.00 ms (1247.2 MiB)` for cascaded `RadioWNet 2-ch S2`, with empirical 119-run training wall-clock summaries archived in `access_diagnostics/outputs/d11_efficiency_benchmark.json`.

---

## Repository Structure

```text
radio-map-preprocessing-audit/
├── access_diagnostics/
│   ├── radiomap_audit.py                # Unified 5-check pre-training audit suite (C1-C5)
│   ├── geometry_utils.py                # 512-step 2D ray-cast LOS/NLOS & wall-proximity masks
│   ├── d1_scale_mechanism.py            # Layer-0 pre-activation & activation-sparsity probes (RQ2)
│   ├── d2_prior_gt_physics.py           # Ground-truth radial violation & LOS/NLOS audit (RQ3)
│   ├── d3_d4_spatial_and_xsim.py        # Stratified spatial error & zero-shot IRT2/carsDPM eval
│   ├── d6_audit_mutation_benchmark.py   # 20-case development mutation benchmark (val[0:12])
│   ├── d7_deep_review_diagnostics.py    # Fine-grid RF cliff, wall-free edge >1q, border control
│   ├── d8_phase5_master_eval.py         # Master Phase 5 evaluation, n=5 stats & TOST
│   ├── d9_round2_minor_fixes.py         # 16-case held-out mutation audit (val[12:24]) & C5 checks
│   ├── d10_phase6_noise_eval.py         # Phase 6 Gaussian distance-noise robustness CIs & win rates
│   ├── d11_efficiency_benchmark.py      # GMACs, strict FP32 latency/VRAM, CPU audit & train times
│   ├── d12_peer_review_remediation.py   # Pure 3-px GT audit, Graybill-Wang/Welch, Pre-LN/skip hooks,
│   │                                    # unified Table 9 FP32 probe, zero-retrain faults & network KPIs
│   └── outputs/                         # Archived JSON & Markdown diagnostic reports (D1-D12)
├── access_experiments/
│   ├── offline_control.py               # Resumable local runner (Phase 1 zero-distance)
│   ├── baselines/                       # Local CNN & canonical RadioWNet stage runners + AST verifier
│   │   ├── protocol.py                  # Python 3.9-3.13 compatible upstream AST/source verifier
│   │   └── tests/                       # 22 stdlib-friendly unit tests for baseline contracts
│   └── summary/                         # Portable per-seed & aggregate CSV/JSON tables (Phases 1-6)
├── colab_runners/
│   ├── train_h100.py                    # Phase 4 runner (calibration, 2D PE, RadioWNet byte, CNN)
│   ├── train_phase5_planC.py            # Phase 5 40-run runner (PE grid, scaling, LOS control, n=5)
│   ├── train_phase6_noise.py            # Phase 6 24-run online Gaussian distance-corruption runner
│   ├── Run_H100_Experiments.ipynb       # Cloud GPU notebook for Phase 4
│   ├── Run_Phase5_PlanC.ipynb           # Cloud GPU notebook for Phase 5
│   ├── Run_Phase6_Noise.ipynb           # Cloud GPU notebook for Phase 6
│   └── pack_dataset_for_colab.py        # Lossless RadioMapSeer DPM packager
├── paper_experiments/                   # Phase 0 hybrid factorial & radial regularizer code & splits
│   ├── splits/legacy_split.json         # Deterministic 501/100/99 map split manifest
│   ├── diagnostics/                     # Regularizer scale calibration tables
│   └── summary/                         # 24-run Phase 0 summary tables
├── lib/
│   └── modules.py                       # Verified upstream RadioWNet (MIT) + HybridRadioUNet
├── figures/
│   ├── generate_figures.py              # Publication figure generator (PDF + 300-DPI PNG)
│   └── figs/                            # Sequentially named publication figures (fig1-fig8)
├── artifacts/figures/                   # Preserved baseline vector figures
├── tests/                               # Fast CPU unit tests (no dataset or GPU required)
├── CITATION.cff
├── LICENSE
├── NOTICE
├── environment.yml
└── requirements.txt
```

Full datasets, trained model checkpoints (`*.pt`), and large intermediate per-sample artifacts are excluded from Git.

---

## Reproducibility Scope: Offline Archived JSONs vs. Full Dataset + Checkpoints

To keep the repository and companion archive lightweight and transparent:

- **100% Offline (No RadioMapSeer or Checkpoints Required)**:
  - All unit tests (`tests/` and `access_experiments/baselines/tests/`, verified across Python 3.9–3.13).
  - CLI `--help` inspection for every diagnostic, audit, training, and figure script.
  - Complete inspection of all archived aggregated CSV/JSON/Markdown results (`paper_experiments/summary/`, `access_experiments/summary/`, `access_diagnostics/outputs/d1..d12_*.{json,md}`).
  - Direct regeneration of **Figures 2, 3, 7, and 8** purely from frozen diagnostic JSONs:
    ```powershell
    python figures/generate_figures.py --figures json-only --out-dir figures/figs
    ```
- **Requires Public RadioMapSeer Dataset (`RadioMapSeer/`)**:
  - Live `radiomap_audit.py`, `d6_audit_mutation_benchmark.py`, `d9_round2_minor_fixes.py`, `d11_efficiency_benchmark.py` CPU audit timings, and pure 3-px ground-truth monotonicity audits (`d2`, `d12` Block 1).
- **Requires Public RadioMapSeer + Re-trained Checkpoints / Intermediate Artifacts**:
  - **Figures 1 and 6** require `access_diagnostics/outputs/qualitative_cases.npz` (produced by `d3_d4_spatial_and_xsim.py` from `RadioMapSeer/` + trained checkpoints).
  - **Figure 4(c)** requires the 15 per-run `history.csv` epoch logs under `paper_experiments/results/` and `access_experiments/results/` (Panels 4(a)–(b) derive from frozen JSONs).
  - **Figure 5(a)** requires the 23 per-sample `test_per_sample.csv` files under `paper_experiments/results/` and `access_experiments/results/` (Panels 5(b)–(c) derive from frozen JSONs).
  - Running `python figures/generate_figures.py` without `--strict` automatically regenerates every figure whose inputs are present (Figures 2, 3, 7, 8 out of the box) and reports clearly which optional intermediate files are needed for the remaining panels.

---

## RadioMapSeer Dataset

Download RadioMapSeer from the [official dataset page](https://radiomapseer.github.io/) and extract it to `RadioMapSeer/` at the repository root:

```text
RadioMapSeer/
  png/buildings_complete/<map_id>.png
  png/antennas/<map_id>_<tx_id>.png
  gain/DPM/<map_id>_<tx_id>.png
  gain/IRT2/<map_id>_<tx_id>.png          # Required for zero-shot IRT2 evaluation
  gain/carsDPM/<map_id>_<tx_id>.png       # Required for zero-shot carsDPM evaluation
```

RadioMapSeer is a separate research artifact not covered by this repository's MIT License. Please cite both the dataset paper and artifact:

- C. Yapar, R. Levie, G. Kutyniok, and G. Caire, "Dataset of Pathloss and ToA Radio Maps With Localization Application," *arXiv:2212.11777*, 2022, doi:10.48550/arXiv.2212.11777.
- C. Yapar, R. Levie, G. Kutyniok, and G. Caire, "Dataset of Pathloss and ToA Radio Maps With Localization Application," *IEEE DataPort*, 2022, doi:10.21227/0gtx-6v30.

---

## Environment Setup

Experiments and unit tests were verified on Python 3.9–3.13, PyTorch 2.6.0 (CUDA 12.4) / PyTorch 2.14.1 (CUDA 12.6), NumPy, SciPy, Pillow, Matplotlib, and optional `scikit-image` / `tqdm`.

```powershell
conda env create -f environment.yml
conda activate radio_map_audit
```

Or install into an existing compatible Python environment:

```powershell
python -m pip install -r requirements.txt
```

---

## Quick Verification (No Dataset or GPU Required)

Run the fast CPU test suites verifying preprocessing formulas, unified `radiomap_audit` checks (including `Unit+Log-Dist`, `NaN`/`Inf`, empty/multi-Tx, and `Byte-Bal.+Cor.` edge cases), upstream `RadioWNet` AST integrity (Python 3.9–3.13), baseline stage contracts, and release metadata:

```powershell
python -m unittest discover -s tests -v
python -m unittest discover -s access_experiments/baselines/tests -v
python figures/generate_figures.py --figures json-only --out-dir tmp_figs_check
```

---

## Running the Pre-Training Audit & Experiments

Once `RadioMapSeer/` is extracted in the repository root:

1. **Run the unified 5-check `radiomap_audit` suite, two-split 36-case mutation benchmarks, efficiency benchmark, and D12 remediation diagnostics**:
   ```powershell
   python access_diagnostics/radiomap_audit.py
   python access_diagnostics/d6_audit_mutation_benchmark.py
   python access_diagnostics/d9_round2_minor_fixes.py
   python access_diagnostics/d11_efficiency_benchmark.py
   python access_diagnostics/d12_peer_review_remediation.py --help
   ```
2. **Reproduce Phase 0 controlled hybrid factorial & regularizer sweep (24 runs)**:
   ```powershell
   python paper_experiments/train_controlled.py --study factorial --dry-run --workers 0
   powershell -ExecutionPolicy Bypass -File paper_experiments/run_offline.ps1 -Stage factorial
   powershell -ExecutionPolicy Bypass -File paper_experiments/run_offline.ps1 -Stage regularizer
   ```
3. **Reproduce Phase 1–3 local baselines (zero-distance, Local CNN, RadioWNet)**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File access_experiments/baselines/offline.ps1 -Study cnn -Action status
   powershell -ExecutionPolicy Bypass -File access_experiments/baselines/offline.ps1 -Study radiounet -Action status
   ```
4. **Reproduce Phase 4–6 cloud GPU matrices (80 cloud-GPU runs)**:
   See `colab_runners/train_h100.py`, `colab_runners/train_phase5_planC.py`, and `colab_runners/train_phase6_noise.py` (all support `--smoke` verification, lossless RAM/GPU caching, multi-worker parallel scheduling, and epoch-level checkpoint resumption).

---

## Citation

If you use this code, audit suite, or experimental findings, please cite the accompanying manuscript and software release (see [`CITATION.cff`](CITATION.cff)).

## License

Released under the [MIT License](LICENSE). Original RadioUNet architecture components retain their upstream MIT copyright notice (see [`NOTICE`](NOTICE)).
