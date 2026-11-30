# Radio Map Preprocessing Audit (v2.0.0)

Official companion repository for the manuscript:

> **Positional Information, Input Conditioning, and Prior Compatibility in Deep Radio-Map Estimation: A Controlled Multi-Backbone Study**  
> Hanxi Zhang, College of Mechanical Engineering, China University of Petroleum-Beijing, Beijing 102249, China

Canonical repository: [https://github.com/Hanxi-Verse/radio-map-preprocessing-audit](https://github.com/Hanxi-Verse/radio-map-preprocessing-audit)

---

## Overview

Deep neural surrogates for urban radio-map estimation (RME) rely heavily on geometric input channels, numerical conditioning, and physics-guided priors, yet bundled pipeline edits frequently obscure true attribution. This repository provides the complete reproduction code, deterministic split manifests, aggregated evaluation tables, figure scripts, and executable pre-training audit suite (`radiomap_audit`) for **95 controlled runs** on **RadioMapSeer** spanning three architectural families—shallow local convolutional U-Net, shallow CNN–Transformer hybrid U-Net (four positional variants), and canonical RadioUNet—trained solely on Dominant Path Model (DPM) maps and evaluated zero-shot on two-bounce ray tracing (IRT2) and dynamic vehicular obstruction (carsDPM).

### Key Empirical Findings

1. **Positional Information & Silent Geometric Failure (RQ1)**
   - Inverting an unnormalized 8-bit transmitter mask (`1 - T`) before SciPy's Euclidean distance transform (`distance_transform_edt`) produces a fixed, transmitter-independent corner coordinate ramp.
   - In a PE-free hybrid CNN–Transformer, this severe bug remains silent and outperforms a zero-distance channel by **4.54 dB** because the monotonic ramp acts as surrogate positional encoding for permutation-equivariant self-attention.
   - Adding zero-parameter 2D sinusoidal positional encoding (full or Q/K-only) or static coordinate channels recovers **4.67–4.73 dB** without any distance channel.
   - Explicit distance-channel net benefit relative to zero/absent distance follows a decreasing ordering across our three architectural families as spatial coverage increases: **Local CNN (−2.85 dB) → PE-grounded Hybrid (−0.39 dB) → single-stage 3-ch RadioUNet (−0.05 dB, n=3 seed t-CI spanning zero)**.
2. **Architecture-Dependent Input Conditioning (RQ2)**
   - Along the `Byte+Correct → Byte-Balanced → Unit` decomposition path in the hybrid U-Net (Protocol 1 fixed-LR Adam), the **0.52 dB** scaling gap under correct distance splits into **~66% (−0.34 dB) cross-channel imbalance** and **~34% (−0.18 dB) absolute amplitude**.
   - Under a constructed stress test feeding unnormalized byte inputs to canonical RadioUNet, first-epoch training induces output-ReLU death collapse (the upstream loader normalizes inputs).
3. **Prior–Physics Compatibility (RQ3)**
   - Quantization-tolerant 512-step 2D ray-cast auditing confirms substantial legitimate radial path-gain increases in NLOS diffraction zones.
   - Unconditional radial monotonicity regularization degrades NLOS accuracy via large prior gradients (`32.7%` vs. `11.4%` gradient norm ratio) applied in physically incompatible NLOS regions. Gating the penalty strictly to geometric LOS eliminates NLOS degradation without improving accuracy over pure MSE under dense supervision.
4. **Executable Pre-Training Audit Suite (`radiomap_audit`)**
   - Five model-agnostic pre-training checks achieve **15/16 pre-tuning (16/16 post-tuning)** detection on a 20-case development benchmark and **7/7 (100%)** detection on a strictly held-out 16-case verification benchmark on disjoint maps (**0/13 false alarms** combined), and run cleanly on upstream RadioWNet.

---

## Repository Structure

```text
radio-map-preprocessing-audit/
├── access_diagnostics/
│   ├── radiomap_audit.py              # Executable 5-check pre-training audit suite
│   ├── geometry_utils.py              # 512-step 2D ray-cast LOS/NLOS & wall-proximity masks
│   ├── d1_scale_mechanism.py          # Layer-0 pre-activation & dying-ReLU probes (RQ2)
│   ├── d2_prior_gt_physics.py         # Ground-truth radial violation & LOS/NLOS audit (RQ3)
│   ├── d3_d4_spatial_and_xsim.py      # Stratified spatial error & zero-shot IRT2/carsDPM eval
│   ├── d6_audit_mutation_benchmark.py # 20-case development mutation benchmark
│   ├── d7_deep_review_diagnostics.py  # Fine-grid RF cliff, distance-controlled border, gradient cosine
│   ├── d8_phase5_master_eval.py       # Master 95-run evaluation, hierarchical bootstrap & TOST
│   ├── d9_round2_minor_fixes.py       # Part B/C map-clustered CIs, 200-sample C5, 16-case held-out audit
│   └── outputs/                       # Aggregated JSON & Markdown diagnostic reports (D1–D9)
├── access_experiments/
│   ├── offline_control.py             # Resumable local runner (Phase 1 zero-distance)
│   ├── baselines/                     # Local CNN & canonical RadioWNet stage runners + AST verifier
│   └── summary/                       # Portable per-seed & aggregate CSV/JSON tables (Phases 1–5)
├── colab_runners/
│   ├── train_h100.py                  # Phase 4 runner (calibration, 2D PE, RadioUNet byte, CNN factorial)
│   ├── train_phase5_planC.py          # Phase 5 40-run Plan C runner (PE grid, scale decomposition, LOS prior, n=5)
│   ├── Run_H100_Experiments.ipynb     # Cloud GPU notebook for Phase 4
│   ├── Run_Phase5_PlanC.ipynb         # Cloud GPU notebook for Phase 5
│   └── pack_dataset_for_colab.py      # Lossless RadioMapSeer DPM packager
├── paper_experiments/                 # Phase 0 (v1) hybrid factorial & radial regularizer code, splits & summaries
│   ├── splits/legacy_split.json       # Deterministic 500/100/100 map split manifest
│   ├── diagnostics/                   # Regularizer scale calibration tables
│   └── summary/                       # 24-run Phase 0 summary tables
├── lib/
│   └── modules.py                     # Verified upstream RadioWNet architecture (MIT)
├── figures/
│   ├── generate_figures.py            # Reproduces all 7 manuscript figures (PDF + 300-DPI PNG)
│   └── figs/                          # Final publication figures (fig1–fig7)
├── artifacts/figures/                 # Preserved v1 vector figures
├── tests/                             # Fast CPU unit tests (no dataset or GPU required)
├── CITATION.cff
├── LICENSE
├── NOTICE
├── environment.yml
└── requirements.txt
```

Full datasets, trained model checkpoints (`*.pt`), and transient caches are intentionally excluded from Git.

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

- C. Yapar, R. Levie, G. Kutyniok, and G. Caire, "Dataset of Pathloss and ToA Radio Maps With Localization Application," *arXiv:2212.11777*, 2022.
- C. Yapar, R. Levie, G. Kutyniok, and G. Caire, "Dataset of Pathloss and ToA Radio Maps With Localization Application," *IEEE DataPort*, 2022, doi:10.21227/0gtx-6v30.

---

## Environment Setup

Experiments were executed with Python 3.9–3.11, PyTorch 2.6.0 (CUDA 12.4), NumPy, SciPy, scikit-image, Matplotlib, Pillow, and tqdm.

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

Run the fast CPU test suite verifying preprocessing formulas, `radiomap_audit` checks, upstream RadioWNet AST integrity, and release metadata:

```powershell
python -m unittest discover -s tests -v
```

---

## Running the Pre-Training Audit & Experiments

Once `RadioMapSeer/` is extracted in the repository root:

1. **Run the 5-check `radiomap_audit` suite and two-split 36-case mutation benchmarks**:
   ```powershell
   python access_diagnostics/radiomap_audit.py
   python access_diagnostics/d6_audit_mutation_benchmark.py
   python access_diagnostics/d9_round2_minor_fixes.py
   ```
2. **Reproduce Phase 0 controlled hybrid factorial & regularizer sweep (24 runs)**:
   ```powershell
   python paper_experiments/train_controlled.py --study factorial --dry-run --workers 0
   powershell -ExecutionPolicy Bypass -File paper_experiments/run_offline.ps1 -Stage factorial
   powershell -ExecutionPolicy Bypass -File paper_experiments/run_offline.ps1 -Stage regularizer
   ```
3. **Reproduce Phase 1–3 local baselines (zero-distance, Local CNN, RadioUNet)**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File access_experiments/baselines/offline.ps1 -Study cnn -Action status
   powershell -ExecutionPolicy Bypass -File access_experiments/baselines/offline.ps1 -Study radiounet -Action status
   ```
4. **Reproduce Phase 4–5 multi-backbone & Plan C matrix (56 cloud-GPU runs)**:
   See `colab_runners/train_h100.py` and `colab_runners/train_phase5_planC.py` (supports `--smoke-only` verification, lossless RAM caching, multi-worker parallel scheduling, and epoch-level checkpoint resumption).

---

## Citation

If you use this code, audit suite, or experimental findings, please cite the accompanying manuscript and software release (see [`CITATION.cff`](CITATION.cff)).

## License

Released under the [MIT License](LICENSE). Original RadioUNet architecture components retain their upstream MIT copyright notice (see [`NOTICE`](NOTICE)).
