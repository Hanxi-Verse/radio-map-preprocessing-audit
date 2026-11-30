"""Generate all 7 publication-grade IEEE Access v2 figures (vector PDF + 300-DPI PNG).

Integrates ALL 95 controlled runs (Phases 1-5), D1-D8 diagnostics, and addresses every visual review point:
  - Fig 1: True TransRadioUNet schematic architecture diagram (skips, PE injection modes, RF=46/94 px) + EDT geometry
  - Fig 2: Cross-backbone 2x2 factorials (Hybrid n=5 w/ hierarchical CI, CNN n=3) + clean horizontal M1/M2/M3/M9 ladder
  - Fig 3: M4 init->converged layer-0 pre-activation ratio + causal byte_balanced decomposition + 50-ep trajectories
  - Fig 4: 5-seed pooled ECDF (unclipped [-9.5, +1] dB) + M8 fine 10-px RF cliff (r=47 px) + distance-controlled border
  - Fig 5: Pre-specified qualitative 2-scene path-gain predictions & absolute error maps (readable model names)
  - Fig 6: Zero-shot cross-simulator generalization (DPM -> carsDPM & IRT2) across core + Phase 5 models
  - Fig 7: M7 quantization-tolerant non-flat GT violations + closed-loop LOS-gated lambda=0.3 rescue & gradient cosine
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
DIAG = ROOT / "access_diagnostics" / "outputs"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

P_EXP = ROOT / "paper_experiments" / "results"
P_ACC = ROOT / "access_experiments" / "results"
P5_ROOT = P_ACC / "phase5_planC" / "results_phase5"
if not (P5_ROOT / "m1_pe_grid").is_dir():
    P5_ROOT = P_ACC / "phase5_planC"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_CYAN = "#008B9B"
C_TEAL = "#1B8A5A"
C_ORANGE = "#D96B27"
C_RED = "#C53030"
C_PURPLE = "#6B46C1"
C_GOLD = "#B7791F"
C_GRAY = "#5A6577"
C_LIGHT = "#E2E8F0"


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT / f"{stem}.pdf"
    png_path = OUT / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved {pdf_path.name} + {png_path.name}")


def _load_json(name: str) -> dict:
    return json.loads((DIAG / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: True TransRadioUNet Architecture Schematic + EDT Geometry
# ---------------------------------------------------------------------------
def make_fig1(qual_npz: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.86))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[2.65, 0.88, 0.88, 1.00], wspace=0.33)

    # Panel (a): True U-shaped schematic architecture diagram of TransRadioUNet + skips + PE modes + RF
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10.6)
    ax0.set_ylim(0, 10.6)
    ax0.axis("off")
    ax0.set_title("(a) TransRadioUNet Schematic, Skips & PE Modes", fontsize=7.8, pad=5)

    def _box(x, y, w, h, fc, ec, txt, fs=5.1, bold=False, tc="#111111"):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.16",
                                   facecolor=fc, edgecolor=ec, linewidth=0.88)
        ax0.add_patch(r)
        ax0.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=fs,
                 fontweight="bold" if bold else "normal", color=tc, linespacing=1.16)

    def _arr(x1, y1, x2, y2, col="#333333", ls="-", lw=0.80):
        ax0.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16",
                                     color=col, lw=lw, ls=ls))

    # Top row: Input (left) & Output Head (right)
    _box(0.10, 9.10, 3.25, 1.15, "#EBF4FF", C_BLUE, "Input [B, T, D]\n3x256² (or 4ch)", fs=4.7, bold=True, tc=C_NAVY)
    _box(7.25, 9.10, 3.25, 1.15, "#E6FFFA", C_TEAL, "1x1 Linear Head\n256² Path Gain", fs=4.7, bold=True, tc=C_TEAL)

    # 4 Encoder stages (left column descending, wide boxes -> zero text overflow)
    enc_stages = [
        (7.80, "E0: 64@128² (3x3+P)"),
        (6.50, "E1: 128@64² (3x3+P)"),
        (5.20, "E2: 256@32² (3x3+P)"),
        (3.90, "E3: 512@16² (3x3+P)"),
    ]
    for y, lbl in enc_stages:
        _box(0.10, y, 3.25, 0.88, "#EDF2F7", C_NAVY, lbl, fs=4.55)

    # 4 Decoder stages (right column ascending)
    dec_stages = [
        (3.90, "D3: 256@32² (Up+S)"),
        (5.20, "D2: 128@64² (Up+S)"),
        (6.50, "D1: 64@128² (Up+S)"),
        (7.80, "D0: 32@256² (Up+S)"),
    ]
    for y, lbl in dec_stages:
        _box(7.25, y, 3.25, 0.88, "#F0FFF4", C_TEAL, lbl, fs=4.55)

    # Vertical encoder arrows (x = 1.72)
    for y_top, y_bot in [(9.08, 8.70), (7.78, 7.40), (6.48, 6.10), (5.18, 4.80), (3.88, 3.30)]:
        _arr(1.72, y_top, 1.72, y_bot)

    # Vertical decoder arrows (x = 8.88)
    for y_bot, y_top in [(3.30, 3.88), (4.80, 5.18), (6.10, 6.48), (7.40, 7.78), (8.70, 9.08)]:
        _arr(8.88, y_bot, 8.88, y_top)

    # Clean horizontal/diagonal U-Net skip connections across middle gap (x = 3.38 -> 7.22)
    _arr(3.38, 9.55, 7.22, 8.32, col=C_BLUE, ls="--", lw=0.75)
    ax0.text(5.30, 9.66, "Raw skip -> D0", ha="center", va="center", fontsize=4.6, color=C_BLUE, fontweight="bold")
    _arr(3.38, 8.20, 7.22, 6.96, col=C_GRAY, ls="--", lw=0.68)
    _arr(3.38, 6.90, 7.22, 5.66, col=C_GRAY, ls="--", lw=0.68)
    _arr(3.38, 5.60, 7.22, 4.36, col=C_GRAY, ls="--", lw=0.68)
    ax0.text(5.30, 7.05, "U-Net Skip\nConnections", ha="center", va="center", fontsize=4.5, color=C_GRAY,
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=6)

    # Encoder RF callout badge neatly inside the lower middle gap
    ax0.text(5.30, 4.25, "Enc. RF = 46 px", ha="center", va="center", fontsize=4.7, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5F5", ec=C_RED, lw=0.6))

    # Full-width U-bottom Bottleneck block (zero collision with E3/D3!)
    _box(0.10, 1.55, 10.40, 1.72, "#FAF5FF", C_PURPLE,
         "16x16 Bottleneck (256 tokens x 512 ch)\n"
         "• Local CNN: Identity (Full Output RF = 94 px, r = 47 px)\n"
         "• Hybrid: 8-head MHSA (No PE / QK-PE / Full 2D-PE, 0 extra)",
         fs=4.45, tc="#2D1B4E")

    # Footer reference bar: Canonical Upstream RadioWNet
    _box(0.10, 0.12, 10.40, 1.12, "#EBF8FF", C_CYAN,
         "Canonical Ref. — Upstream RadioWNet (2ch & 3ch, Commit 36ab7066):\n"
         "6x(5x5 Conv+Pool2) -> 4x4 | Enc. RF = 350 px > 256 | Final ReLU",
         fs=4.4, tc="#0A3D4C")

    # Panels (b), (c), (d): Scene, Buggy EDT, Fixed EDT
    bld = qual_npz["median_case__building"]
    r_tx, c_tx = [int(v) for v in qual_npz["median_case__tx_coord"]]
    los = qual_npz["median_case__los_mask"]

    ax1 = fig.add_subplot(gs[0, 1])
    vis = np.zeros((256, 256, 3), dtype=np.float32)
    is_b = bld > 127
    vis[is_b] = [0.14, 0.20, 0.30]
    vis[(~is_b) & los] = [0.97, 0.90, 0.72]
    vis[(~is_b) & (~los)] = [0.76, 0.82, 0.89]
    ax1.imshow(vis, interpolation="nearest")
    ax1.scatter([c_tx], [r_tx], s=26, c=C_RED, edgecolors="white", linewidths=0.8, zorder=5)
    ax1.set_title("(b) Layout & LOS", fontsize=6.9, pad=5)
    ax1.set_xticks([]); ax1.set_yticks([])
    leg_elems = [
        patches.Patch(facecolor=[0.14, 0.20, 0.30], label="Bldg"),
        patches.Patch(facecolor=[0.97, 0.90, 0.72], edgecolor="#999999", linewidth=0.4, label="LOS"),
        patches.Patch(facecolor=[0.76, 0.82, 0.89], edgecolor="#999999", linewidth=0.4, label="NLOS"),
    ]
    ax1.legend(handles=leg_elems, loc="lower left", frameon=True, framealpha=0.88,
               fontsize=5.3, handlelength=0.9, borderpad=0.20, labelspacing=0.16)

    d_bug = distance_transform_edt(np.ones((256, 256), dtype=np.uint8)) / 362.0
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(d_bug, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax2.scatter([c_tx], [r_tx], s=26, c=C_RED, edgecolors="white", linewidths=0.8, zorder=5)
    ax2.scatter([0], [0], s=30, marker="x", c="white", linewidths=1.2, zorder=6)
    ax2.annotate("min (-1,0)", xy=(6, 8), xytext=(44, 42),
                 color="white", fontsize=5.8, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="white", lw=0.8))
    ax2.text(0.96, 0.05, f"$\\sigma$={d_bug.std():.2f}", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=5.8, fontweight="bold", color="#111111",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax2.set_title("(c) Corrupted EDT", fontsize=6.9, pad=5)
    ax2.set_xticks([]); ax2.set_yticks([])

    ys, xs = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    d_cor = np.sqrt((ys - r_tx) ** 2 + (xs - c_tx) ** 2) / 362.0
    ax3 = fig.add_subplot(gs[0, 3])
    im3 = ax3.imshow(d_cor, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax3.scatter([c_tx], [r_tx], s=26, c=C_RED, edgecolors="white", linewidths=0.8, zorder=5)
    ax3.text(0.96, 0.05, f"$\\sigma$={d_cor.std():.2f}", transform=ax3.transAxes, ha="right", va="bottom",
             fontsize=5.8, fontweight="bold", color="#111111",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax3.set_title("(d) Tx-Centered", fontsize=6.9, pad=5)
    ax3.set_xticks([]); ax3.set_yticks([])
    cb = fig.colorbar(im3, ax=ax3, fraction=0.048, pad=0.04)
    cb.set_label("Norm. dist. (/362)", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)

    _save(fig, "fig1_architecture_and_edt")


# ---------------------------------------------------------------------------
# Figure 2: Cross-Backbone 2x2 Factorials (Hybrid n=5, CNN n=3) + Horizontal Positional Ladder
# ---------------------------------------------------------------------------
def make_fig2(d3a: dict, d8: dict) -> None:
    n5_cells = d8["n5_hierarchical_stats"]["n5_cell_summaries"]
    n5_con = d8["n5_hierarchical_stats"]["n5_contrasts"]
    gs_data = d3a["global_summary"]
    p5_ev = d8["phase5_eval"]

    fig = plt.figure(figsize=(7.16, 3.00))
    # Separate left (a, b) and right (c) GridSpecs so Panel (c) y-labels never collide with Panel (b)!
    gs_left = GridSpec(1, 2, figure=fig, left=0.06, right=0.47, wspace=0.42)
    gs_right = GridSpec(1, 1, figure=fig, left=0.67, right=0.99)

    # Panel (a): TransRadioUNet 2x2 (n=5 seeds!)
    ax0 = fig.add_subplot(gs_left[0, 0])
    x = np.array([0, 1])
    for scale, col, mk, lbl in [("byte", C_RED, "o", "Byte [0,255]"), ("unit", C_BLUE, "s", "Unit [0,1]")]:
        b_vals = n5_cells[f"{scale}_buggy"]["per_seed"]
        c_vals = n5_cells[f"{scale}_correct"]["per_seed"]
        for bv, cv in zip(b_vals, c_vals):
            ax0.plot(x, [bv, cv], color=col, alpha=0.25, lw=0.85)
        ax0.errorbar(x, [np.mean(b_vals), np.mean(c_vals)],
                     yerr=[np.std(b_vals, ddof=1), np.std(c_vals, ddof=1)],
                     color=col, marker=mk, markersize=4.6, lw=1.65, capsize=2.6, label=lbl, zorder=4)
    ax0.set_xticks(x); ax0.set_xticklabels(["Corrupted\nEDT", "Tx-Centered\nEDT"], fontsize=6.6)
    ax0.set_xlim(-0.25, 1.25); ax0.set_ylim(0.95, 4.30)
    ax0.set_ylabel("DPM Test RMSE (dB)")
    ax0.set_title("(a) Hybrid 2x2 (n=5)", fontsize=7.8, pad=5)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)
    ax0.legend(frameon=False, loc="upper right", fontsize=5.9)
    inter = n5_con["interaction"]
    ci = inter["hier_seed_map_ci95"]
    ax0.text(0.50, 0.03, f"Inter.: {inter['mean']:+.3f} dB\nCI [{ci[0]:+.2f}, {ci[1]:+.2f}]",
             transform=ax0.transAxes, ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7FAFC", ec=C_GRAY, lw=0.5))

    # Panel (b): CNNOnly 2x2 (n=3 seeds)
    ax1 = fig.add_subplot(gs_left[0, 1])
    for scale, col, mk, lbl in [("byte", C_RED, "o", "Byte [0,255]"), ("unit", C_BLUE, "s", "Unit [0,1]")]:
        b_vals = [gs_data[f"cnn_{scale}_buggy"]["per_seed"][str(s)]["test_rmse_db"] for s in (42, 123, 3407)]
        c_vals = [gs_data[f"cnn_{scale}_correct"]["per_seed"][str(s)]["test_rmse_db"] for s in (42, 123, 3407)]
        for bv, cv in zip(b_vals, c_vals):
            ax1.plot(x, [bv, cv], color=col, alpha=0.28, lw=0.85)
        ax1.errorbar(x, [np.mean(b_vals), np.mean(c_vals)],
                     yerr=[np.std(b_vals, ddof=1), np.std(c_vals, ddof=1)],
                     color=col, marker=mk, markersize=4.6, lw=1.65, capsize=2.6, label=lbl, zorder=4)
    ax1.set_xticks(x); ax1.set_xticklabels(["Corrupted\nEDT", "Tx-Centered\nEDT"], fontsize=6.6)
    ax1.set_xlim(-0.25, 1.25); ax1.set_ylim(3.55, 7.85)
    ax1.set_ylabel("DPM Test RMSE (dB)")
    ax1.set_title("(b) Local CNN 2x2 (n=3)", fontsize=7.8, pad=5)
    ax1.grid(axis="y", ls="--", alpha=0.35, lw=0.6)
    ax1.legend(frameon=False, loc="upper right", fontsize=5.9)
    ax1.text(0.50, 0.03, "Inter.: -0.052 dB\n(Nearly additive)",
             transform=ax1.transAxes, ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7FAFC", ec=C_GRAY, lw=0.5))

    # Panel (c): Clean horizontal bar ladder covering M1, M2, M3, M9 (ALL strictly matched n=3 seeds {42,123,3407}!)
    ax2 = fig.add_subplot(gs_right[0, 0])
    items = [
        ("Hybrid: Zero (no PE)", gs_data["hybrid_unit_zero"]["test_rmse_mean"], gs_data["hybrid_unit_zero"]["test_rmse_std"], C_RED),
        ("Hybrid: Buggy (no PE)", gs_data["hybrid_unit_buggy"]["test_rmse_mean"], gs_data["hybrid_unit_buggy"]["test_rmse_std"], C_ORANGE),
        ("Hybrid + QK-PE (Zero)", p5_ev["p5_2dpe_qk_unit_zero"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_2dpe_qk_unit_zero"]["summary"]["dpm"]["all"]["rmse_std"], C_PURPLE),
        ("Hybrid + Full-PE (Zero)", gs_data["hybrid_2dpe_unit_zero"]["test_rmse_mean"], gs_data["hybrid_2dpe_unit_zero"]["test_rmse_std"], C_PURPLE),
        ("Hybrid + Full-PE (Bug)", p5_ev["p5_2dpe_unit_buggy"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_2dpe_unit_buggy"]["summary"]["dpm"]["all"]["rmse_std"], C_PURPLE),
        ("Hybrid + CoordConv (4ch)", p5_ev["p5_coordconv_4ch"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_coordconv_4ch"]["summary"]["dpm"]["all"]["rmse_std"], C_GOLD),
        ("RadioWNet 1st (3ch Bug)", p5_ev["p5_radiounet_3ch_buggy"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_radiounet_3ch_buggy"]["summary"]["dpm"]["all"]["rmse_std"], C_CYAN),
        ("RadioWNet 1st (2ch)", gs_data["radiounet_firstU"]["test_rmse_mean"], gs_data["radiounet_firstU"]["test_rmse_std"], C_CYAN),
        ("RadioWNet 1st (3ch Cor)", p5_ev["p5_radiounet_3ch_correct"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_radiounet_3ch_correct"]["summary"]["dpm"]["all"]["rmse_std"], C_TEAL),
        ("Hybrid + Full-PE (Cor)", p5_ev["p5_2dpe_unit_correct"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_2dpe_unit_correct"]["summary"]["dpm"]["all"]["rmse_std"], C_BLUE),
        ("RadioWNet 2nd (2ch)", gs_data["radiounet_secondU"]["test_rmse_mean"], gs_data["radiounet_secondU"]["test_rmse_std"], C_TEAL),
        ("Hybrid: Log-Dist (FSPL)", p5_ev["p5_unit_logdist"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_unit_logdist"]["summary"]["dpm"]["all"]["rmse_std"], C_NAVY),
        ("Hybrid: Linear Cor (3s)", gs_data["hybrid_unit_correct"]["test_rmse_mean"], gs_data["hybrid_unit_correct"]["test_rmse_std"], C_NAVY),
    ]
    ys_pos = np.arange(len(items))[::-1]
    vals = [it[1] for it in items]
    errs = [it[2] for it in items]
    cols = [it[3] for it in items]
    ax2.barh(ys_pos, vals, xerr=errs, height=0.68, color=cols, edgecolor="#222", lw=0.45, capsize=1.8, alpha=0.92)
    for yp, v in zip(ys_pos, vals):
        ax2.text(v + 0.12, yp, f"{v:.2f}", va="center", ha="left", fontsize=5.7, fontweight="bold", color="#222")
    ax2.set_yticks(ys_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=5.8)
    ax2.set_xlim(0, 7.9)
    ax2.set_xlabel("DPM Test RMSE (dB)")
    ax2.set_title("(c) Positional & Full-RF Ladder", fontsize=7.8, pad=5)
    ax2.grid(axis="x", ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig2_cross_backbone_factorial")


# ---------------------------------------------------------------------------
# Figure 3: M4 Input-Scaling Mechanism (Init->Conv Pre-Act + Scaling Decomposition + Trajectories)
# ---------------------------------------------------------------------------
def make_fig3(d1: dict, d8: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.58))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.05, 1.25], wspace=0.36)

    # Panel (a): Init vs Converged First-Layer Pre-Activation RMS Ratio (b / d)
    ax0 = fig.add_subplot(gs[0, 0])
    bc_init = float(np.mean([r["trajectory"][0]["preact_ratio_b_over_d"] for r in d1["early_optimization"]["byte_correct"]["per_seed"]]))
    bc_conv = float(d1["trained_first_layer"]["byte_correct"]["summary"]["preact_rms_ratio_b_over_d"]["mean"])
    bb_init = float(np.mean([r["trajectory"][0]["preact_ratio_b_over_d"] for r in d1["early_optimization"]["byte_buggy"]["per_seed"]]))
    bb_conv = float(d1["trained_first_layer"]["byte_buggy"]["summary"]["preact_rms_ratio_b_over_d"]["mean"])
    uc_init = float(np.mean([r["trajectory"][0]["preact_ratio_b_over_d"] for r in d1["early_optimization"]["unit_correct"]["per_seed"]]))
    uc_conv = float(d1["trained_first_layer"]["unit_correct"]["summary"]["preact_rms_ratio_b_over_d"]["mean"])
    bal_conv = float(d8["m4_byte_balanced_layer0_probe"]["preact_b_over_d_mean"])
    bal_init = uc_init

    cats = ["Byte+\nBuggy", "Byte+\nCorrect", "Byte-Bal.\nCorrect", "Unit+\nCorrect"]
    init_v = [bb_init, bc_init, bal_init, uc_init]
    conv_v = [bb_conv, bc_conv, bal_conv, uc_conv]
    xc = np.arange(len(cats))
    bw = 0.36
    ax0.bar(xc - bw/2, init_v, width=bw, color=C_ORANGE, alpha=0.78, edgecolor="#222", lw=0.5, label="Init (Step 0)")
    ax0.bar(xc + bw/2, conv_v, width=bw, color=C_NAVY, alpha=0.92, edgecolor="#222", lw=0.5, label="Converged (Ep 50)")
    ax0.set_yscale("log")
    ax0.axhline(1.0, color=C_GRAY, ls=":", lw=0.8)
    for i, (iv, cv) in enumerate(zip(init_v, conv_v)):
        ax0.text(i - bw/2 - 0.03, iv * 1.22, f"{iv:.0f}x" if iv >= 10 else f"{iv:.1f}x", ha="center", va="bottom", fontsize=5.0, color=C_ORANGE, fontweight="bold")
        ax0.text(i + bw/2 + 0.03, cv * 1.22, f"{cv:.1f}x", ha="center", va="bottom", fontsize=5.0, color=C_NAVY, fontweight="bold")
    ax0.set_xticks(xc); ax0.set_xticklabels(cats, fontsize=5.9)
    ax0.set_ylim(0.4, 4200)
    ax0.set_ylabel("Layer-0 Pre-Act RMS (Bldg / Dist)")
    ax0.set_title("(a) Layer-0 Pre-Act Ratio", fontsize=7.8, pad=5)
    ax0.legend(frameon=False, loc="upper right", fontsize=5.6)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    # Panel (b): M4 Scaling Decomposition (strictly matched n=3 seeds {42,123,3407}!)
    ax1 = fig.add_subplot(gs[0, 1])
    gs3 = _load_json("d3_csv_and_bootstrap.json")["global_summary"]
    bal_s = d8["phase5_eval"]["p5_byte_balanced_correct"]["summary"]["dpm"]["all"]
    m4_labels = ["Byte +\nCorrect\n(Imbal.)", "Byte-Bal.\nCorrect\n(All 255)", "Unit +\nCorrect\n(All [0,1])"]
    m4_means = [gs3["hybrid_byte_correct"]["test_rmse_mean"], bal_s["rmse_mean"], gs3["hybrid_unit_correct"]["test_rmse_mean"]]
    m4_stds = [gs3["hybrid_byte_correct"]["test_rmse_std"], bal_s["rmse_std"], gs3["hybrid_unit_correct"]["test_rmse_std"]]
    m4_cols = [C_RED, C_ORANGE, C_TEAL]
    xb = np.arange(3)
    ax1.bar(xb, m4_means, yerr=m4_stds, width=0.56, color=m4_cols, edgecolor="#222", lw=0.5, capsize=3.0)
    for i, (m, s) in enumerate(zip(m4_means, m4_stds)):
        ax1.text(i, m + s + 0.05, f"{m:.3f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
    d_imb = m4_means[1] - m4_means[0]
    d_mag = m4_means[2] - m4_means[1]
    pct_imb = 100.0 * abs(d_imb) / max(abs(m4_means[2] - m4_means[0]), 1e-6)
    ax1.annotate(f"{d_imb:+.2f} dB\n({pct_imb:.0f}% imbal.)", xy=(0.95, m4_means[1] + 0.16), xytext=(0.45, 2.48),
                 ha="center", fontsize=5.5, fontweight="bold", color=C_ORANGE,
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))
    ax1.annotate(f"{d_mag:+.2f} dB\n({100-pct_imb:.0f}% mag.)", xy=(1.95, m4_means[2] + 0.12), xytext=(1.68, 2.25),
                 ha="center", fontsize=5.5, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax1.set_xticks(xb); ax1.set_xticklabels(m4_labels, fontsize=5.8)
    ax1.set_ylim(0, 2.88)
    ax1.set_ylabel("DPM Test RMSE (dB)")
    ax1.set_title("(b) Scaling Decomposition", fontsize=7.8, pad=5)
    ax1.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    # Panel (c): 50-Epoch Validation Trajectories (including QK-only PE & CoordConv!)
    ax2 = fig.add_subplot(gs[0, 2])
    def _load_curves(paths: List[Path]):
        arr = []
        for p in paths:
            with p.open(encoding="utf-8") as f:
                arr.append([float(r["val_rmse_db"]) for r in csv.DictReader(f)])
        a = np.array(arr)
        return np.arange(1, a.shape[1] + 1), a.mean(axis=0), a.std(axis=0, ddof=1)

    curve_specs = [
        ("Zero (no PE)", [P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}/history.csv" for s in (42, 123, 3407)], C_RED, "-"),
        ("Buggy (no PE)", [P_EXP / f"factorial/unit_buggy/seed_{s}/history.csv" for s in (42, 123, 3407)], C_ORANGE, "--"),
        ("QK-only PE", [P5_ROOT / f"m3_pe_mechanism/hybrid_2dpe_qk__unit_zero/seed_{s}/history.csv" for s in (42, 123, 3407)], C_PURPLE, "-."),
        ("CoordConv (4ch)", [P5_ROOT / f"m3_pe_mechanism/hybrid_coordconv__4ch/seed_{s}/history.csv" for s in (42, 123, 3407)], C_GOLD, ":"),
        ("Unit Correct", [P_EXP / f"factorial/unit_correct/seed_{s}/history.csv" for s in (42, 123, 3407)], C_TEAL, "-"),
    ]
    for lbl, plist, col, ls in curve_specs:
        ep, mu, sd = _load_curves(plist)
        ax2.plot(ep, mu, color=col, ls=ls, lw=1.35, label=lbl)
        ax2.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.14)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation RMSE (dB)")
    ax2.set_ylim(1.3, 7.7)
    ax2.set_xlim(1, 50)
    ax2.set_title("(c) Validation Dynamics", fontsize=7.8, pad=5)
    ax2.legend(frameon=True, framealpha=0.9, loc="center right", fontsize=5.5, borderpad=0.2, labelspacing=0.22)
    ax2.grid(ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig3_scale_mechanism_dynamics")


# ---------------------------------------------------------------------------
# Figure 4: 5-Seed Pooled ECDF (Unclipped) + M8 Fine 10-px RF Cliff + Distance-Controlled Border
# ---------------------------------------------------------------------------
def make_fig4(d7: dict, d8: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.52))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.18, 1.05], wspace=0.33)

    # Panel (a): 5-seed pooled ECDF (39,600 samples) with full unclipped x-axis [-9.5, +1.0]
    ax0 = fig.add_subplot(gs[0, 0])
    def _load_5seed_samples(cell: str) -> np.ndarray:
        vals = []
        for s in (42, 123, 3407, 7, 2024):
            if s in (7, 2024):
                p = P5_ROOT / (f"m5_seeds_5/hybrid_2dpe__unit_zero/seed_{s}/test_per_sample.csv" if cell == "2dpe_zero"
                               else f"m5_seeds_5/hybrid__{cell}/seed_{s}/test_per_sample.csv")
            elif cell in ("byte_buggy", "unit_correct"):
                p = P_EXP / f"factorial/{cell}/seed_{s}/test_per_sample.csv"
            elif cell == "unit_zero":
                p = P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}/test_per_sample.csv"
            elif cell == "2dpe_zero":
                p = P_ACC / f"phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{s}/test_per_sample.csv"
            else:
                raise ValueError(cell)
            with p.open(encoding="utf-8") as f:
                vals.append([float(r["rmse_db_raw"]) for r in csv.DictReader(f)])
        return np.concatenate(vals)

    def _load_3seed_samples(paths: List[Path]) -> np.ndarray:
        vals = []
        for p in paths:
            with p.open(encoding="utf-8") as f:
                vals.append([float(r["rmse_db_raw"]) for r in csv.DictReader(f)])
        return np.concatenate(vals)

    s_bb = _load_5seed_samples("byte_buggy")
    s_uc = _load_5seed_samples("unit_correct")
    s_uz = _load_5seed_samples("unit_zero")
    s_pe = _load_5seed_samples("2dpe_zero")
    s_uc3 = _load_3seed_samples([P_EXP / f"factorial/unit_correct/seed_{s}/test_per_sample.csv" for s in (42, 123, 3407)])
    s_rw3 = _load_3seed_samples([P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{s}/test_per_sample.csv" for s in (42, 123, 3407)])

    ecdf_specs = [
        ("2D-PE - Zero (100%)", s_pe - s_uz, C_PURPLE, "-"),
        ("UnitCor - ByteBug (99.9%)", s_uc - s_bb, C_BLUE, "-"),
        ("UnitCor - Radio2nd (52%)", s_uc3 - s_rw3, C_GRAY, "--"),
    ]
    for lbl, diffs, col, ls in ecdf_specs:
        sd = np.sort(diffs)
        # Subsample 800 points for crisp vector PDF
        idx = np.linspace(0, len(sd) - 1, 800, dtype=int)
        y = np.linspace(0.0, 1.0, len(idx))
        ax0.plot(sd[idx], y, color=col, ls=ls, lw=1.4, label=lbl)
    ax0.axvline(0.0, color="#222", ls=":", lw=0.8)
    ax0.set_xlim(-9.5, 1.0)
    ax0.set_ylim(0, 1.02)
    ax0.set_xlabel("Paired Sample RMSE Change (dB)")
    ax0.set_ylabel("Empirical CDF (Pooled Seeds)")
    ax0.set_title("(a) Pooled Paired ECDFs", fontsize=7.8, pad=5)
    ax0.legend(frameon=True, framealpha=0.9, loc="upper left", fontsize=5.3, borderpad=0.2)
    ax0.grid(ls="--", alpha=0.35, lw=0.6)

    # Panel (b): M8 Fine-Grained 10-px Tx-Distance Curve (0..220 px) showing exact r=47 px RF cliff!
    ax1 = fig.add_subplot(gs[0, 1])
    fc7 = d7["m8_m9_spatial_and_levie"]["fine_10px_distance_curves"]
    bins = np.array(fc7["cnn_unit_zero"]["bin_centers_px"][:22])  # 5..215 px
    curve_defs = [
        ("CNN Zero", fc7["cnn_unit_zero"]["rmse_mean"][:22], C_RED, "--"),
        ("Hybrid Zero", fc7["hybrid_unit_zero"]["rmse_mean"][:22], C_ORANGE, "-"),
        ("QK-only PE", d8["phase5_eval"]["p5_2dpe_qk_unit_zero"]["summary"]["dpm_extra"]["fine_10px_rmse_mean"][:22], C_PURPLE, "-."),
        ("Hybrid Correct", fc7["hybrid_unit_correct"]["rmse_mean"][:22], C_NAVY, "-"),
        ("RadioWNet 2nd", fc7["radiounet_secondU"]["rmse_mean"][:22], C_TEAL, ":"),
    ]
    for lbl, vals, col, ls in curve_defs:
        ax1.plot(bins, vals, color=col, ls=ls, lw=1.35, label=lbl)
    ax1.axvline(47.0, color=C_RED, ls=":", lw=1.0)
    ax1.annotate("RF radius\n= 47 px", xy=(47, 5.8), xytext=(64, 5.2),
                 fontsize=5.6, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75))
    ax1.set_xlim(0, 220); ax1.set_ylim(1.0, 11.6)
    ax1.set_xlabel("Pixel Distance to Tx (px)")
    ax1.set_ylabel("Outdoor Test RMSE (dB)")
    ax1.set_title("(b) 10-px RF Cliff Profile", fontsize=7.8, pad=5)
    ax1.legend(frameon=True, framealpha=0.9, loc="upper right", fontsize=5.3, borderpad=0.2, labelspacing=0.18)
    ax1.grid(ls="--", alpha=0.35, lw=0.6)

    # Panel (c): M8 Distance-Controlled Border Penalty (Q1 Edge minus Q4 Center inside fixed distance bands)
    ax2 = fig.add_subplot(gs[0, 2])
    dcb = d7["m8_m9_spatial_and_levie"]["distance_controlled_border_rmse"]
    bands = ["0-50px", "50-100px", "100-150px", "150-200px"]
    blbls = ["0-50", "50-100", "100-150", "150-200"]
    xb = np.arange(len(bands))
    for gid, lbl, col, mk, ls in [
        ("hybrid_byte_buggy", "Byte+Buggy", C_RED, "o", "-"),
        ("hybrid_unit_buggy", "Unit+Buggy", C_ORANGE, "s", "--"),
        ("hybrid_2dpe_unit_zero", "2D-PE Zero", C_PURPLE, "^", "-."),
        ("hybrid_unit_correct", "Unit+Correct", C_NAVY, "D", "-"),
        ("radiounet_secondU", "RadioWNet 2nd", C_TEAL, "v", ":"),
    ]:
        ys_v = [dcb[gid][b]["Q1_minus_Q4"] for b in bands]
        ax2.plot(xb, ys_v, color=col, marker=mk, ls=ls, markersize=3.8, lw=1.25, label=lbl)
    ax2.axhline(0.0, color="#222", ls=":", lw=0.8)
    ax2.set_xticks(xb); ax2.set_xticklabels(blbls, fontsize=6.1)
    ax2.set_xlabel("Controlled Pixel-to-Tx Band (px)")
    ax2.set_ylabel("Border Penalty Q1 - Q4 (dB)")
    ax2.set_ylim(-0.12, 1.02)
    ax2.set_title("(c) Distance-Controlled Border", fontsize=7.8, pad=5)
    ax2.legend(frameon=True, framealpha=0.9, loc="upper left", fontsize=5.1, borderpad=0.18, labelspacing=0.16)
    ax2.grid(ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig4_spatial_paired_strata")


# ---------------------------------------------------------------------------
# Figure 5: Pre-Specified Deterministic Qualitative Scenes (Seed 42)
# ---------------------------------------------------------------------------
def make_fig5(qual_npz: dict, qual_meta: dict) -> None:
    scenes = [
        ("median_case", "Median-RMSE Scene (Map 456, Tx 41)"),
        ("dense_nlos_case", "Dense-Urban NLOS Scene (Map 53, Tx 34)"),
    ]
    cols_spec = [
        ("gt", "Ground Truth\n(DPM)"),
        ("hybrid_unit_zero", "Hybrid\nZero (no PE)"),
        ("hybrid_byte_buggy", "Hybrid\nByte+Buggy"),
        ("hybrid_2dpe_unit_zero", "Hybrid+2D-PE\nZero (0-prm)"),
        ("hybrid_unit_correct", "Hybrid\nUnit+Correct"),
        ("radiounet_secondU", "RadioWNet\n2nd-Stage (2ch)"),
    ]
    fig = plt.figure(figsize=(7.16, 4.95))
    gs = GridSpec(4, 7, figure=fig, width_ratios=[1, 1, 1, 1, 1, 1, 0.08],
                  height_ratios=[1, 1, 1, 1], wspace=0.06, hspace=0.22)

    im_gain = im_err = None
    for s_idx, (skey, stitle) in enumerate(scenes):
        r_top = s_idx * 2
        r_bot = s_idx * 2 + 1
        gt = qual_npz[f"{skey}__gt_dpm"]
        bld = qual_npz[f"{skey}__building"] > 127
        los = qual_npz[f"{skey}__los_mask"]
        r_tx, c_tx = [int(v) for v in qual_npz[f"{skey}__tx_coord"]]

        for c_idx, (mkey, mtitle) in enumerate(cols_spec):
            ax_t = fig.add_subplot(gs[r_top, c_idx])
            arr = gt if mkey == "gt" else np.clip(qual_npz[f"{skey}__pred__{mkey}"], 0.0, 1.0)
            im_gain = ax_t.imshow(arr, cmap="inferno", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax_t.scatter([c_tx], [r_tx], s=14, c="#00FFFF", edgecolors="black", linewidths=0.45, zorder=5)
            ax_t.set_xticks([]); ax_t.set_yticks([])
            if s_idx == 0:
                ax_t.set_title(mtitle, fontsize=6.4, pad=3)
            if c_idx == 0:
                ax_t.set_ylabel("Pred / GT", fontsize=6.5, fontweight="bold")
                ax_t.text(0.0, 1.06 if s_idx == 1 else 1.28, stitle, transform=ax_t.transAxes,
                          fontsize=7.2, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

            ax_b = fig.add_subplot(gs[r_bot, c_idx])
            if mkey == "gt":
                vis = np.zeros((256, 256, 3), dtype=np.float32)
                vis[bld] = [0.14, 0.20, 0.30]
                vis[(~bld) & los] = [0.97, 0.90, 0.72]
                vis[(~bld) & (~los)] = [0.76, 0.82, 0.89]
                ax_b.imshow(vis, interpolation="nearest")
                ax_b.scatter([c_tx], [r_tx], s=14, c=C_RED, edgecolors="white", linewidths=0.45, zorder=5)
                ax_b.set_ylabel("LOS / |Err|", fontsize=6.5, fontweight="bold")
                ax_b.text(0.5, 0.06, "LOS / NLOS", transform=ax_b.transAxes, ha="center", va="bottom",
                          fontsize=5.4, fontweight="bold", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
            else:
                err_db = np.abs(qual_npz[f"{skey}__pred__{mkey}"] - gt) * 80.0
                rmse_db = float(np.sqrt(np.mean(err_db ** 2)))
                im_err = ax_b.imshow(err_db, cmap="magma", vmin=0.0, vmax=12.0, interpolation="nearest")
                ax_b.text(0.95, 0.06, f"{rmse_db:.2f} dB", transform=ax_b.transAxes, ha="right", va="bottom",
                          fontsize=5.6, fontweight="bold", color="white",
                          bbox=dict(boxstyle="round,pad=0.14", fc="#111111", ec="none", alpha=0.72))
            ax_b.set_xticks([]); ax_b.set_yticks([])

    cax1 = fig.add_subplot(gs[0, 6])
    cb1 = fig.colorbar(im_gain, cax=cax1); cb1.set_label("Norm. Gain", fontsize=6.3); cb1.ax.tick_params(labelsize=5.8)
    cax2 = fig.add_subplot(gs[1, 6])
    cb2 = fig.colorbar(im_err, cax=cax2); cb2.set_label("|Error| (dB)", fontsize=6.3); cb2.ax.tick_params(labelsize=5.8)
    cax3 = fig.add_subplot(gs[2, 6])
    cb3 = fig.colorbar(im_gain, cax=cax3); cb3.set_label("Norm. Gain", fontsize=6.3); cb3.ax.tick_params(labelsize=5.8)
    cax4 = fig.add_subplot(gs[3, 6])
    cb4 = fig.colorbar(im_err, cax=cax4); cb4.set_label("|Error| (dB)", fontsize=6.3); cb4.ax.tick_params(labelsize=5.8)

    _save(fig, "fig5_qualitative_comparison")


# ---------------------------------------------------------------------------
# Figure 6: Cross-Simulator Zero-Shot Generalization (DPM -> carsDPM & IRT2)
# ---------------------------------------------------------------------------
def make_fig6(d3b: dict, d8: dict) -> None:
    res3 = d3b["results"]
    res5 = d8["phase5_eval"]

    def _get(src, gid, dom, st="all"):
        d = (res3 if src == 3 else res5)[gid]["summary"][dom][st]
        return d["rmse_mean"], d["rmse_std"]

    fig = plt.figure(figsize=(7.16, 2.75))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.55, 1.0], wspace=0.25)

    models = [
        ("Hyb Byte+Bug", 3, "hybrid_byte_buggy"),
        ("Hyb Unit+Bug", 3, "hybrid_unit_buggy"),
        ("Hyb Zero", 3, "hybrid_unit_zero"),
        ("Hyb QK-PE", 5, "p5_2dpe_qk_unit_zero"),
        ("Hyb CoordConv", 5, "p5_coordconv_4ch"),
        ("Hyb Byte-Bal", 5, "p5_byte_balanced_correct"),
        ("Hyb Unit+Cor", 3, "hybrid_unit_correct"),
        ("Hyb Log-Dist", 5, "p5_unit_logdist"),
        ("Radio 3ch-Cor", 5, "p5_radiounet_3ch_correct"),
        ("Radio 2nd-2ch", 3, "radiounet_secondU"),
    ]
    xs = np.arange(len(models))
    bw = 0.27

    ax0 = fig.add_subplot(gs[0, 0])
    for j, (dom, col, lbl) in enumerate([
        ("dpm", C_NAVY, "In-domain DPM"),
        ("carsDPM", C_CYAN, "Zero-shot carsDPM"),
        ("irt2", C_ORANGE, "Zero-shot IRT2 (Ray Tracing)"),
    ]):
        vals = [_get(src, gid, dom)[0] for _, src, gid in models]
        errs = [_get(src, gid, dom)[1] for _, src, gid in models]
        ax0.bar(xs + (j - 1) * bw, vals, yerr=errs, width=bw, color=col,
                edgecolor="#222", lw=0.45, capsize=1.5, label=lbl)
    ax0.set_xticks(xs)
    ax0.set_xticklabels([l for l, _, _ in models], fontsize=5.9, rotation=28, ha="right", rotation_mode="anchor")
    ax0.set_ylim(0, 8.2)
    ax0.set_ylabel("Test RMSE (dB, All-Pixel)")
    ax0.set_title("(a) Zero-Shot Cross-Simulator Transfer (N=7,920)", fontsize=7.8, pad=5)
    ax0.legend(frameon=True, framealpha=0.92, loc="upper right", fontsize=5.8)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    ax1 = fig.add_subplot(gs[0, 1])
    sub = [
        ("Byte+Bug", 3, "hybrid_byte_buggy"),
        ("QK-PE", 5, "p5_2dpe_qk_unit_zero"),
        ("CoordConv", 5, "p5_coordconv_4ch"),
        ("Unit+Cor", 3, "hybrid_unit_correct"),
        ("Radio 3ch", 5, "p5_radiounet_3ch_correct"),
        ("Radio 2nd", 3, "radiounet_secondU"),
    ]
    x1 = np.arange(len(sub))
    bw2 = 0.36
    los_v = [_get(src, gid, "irt2", "los")[0] for _, src, gid in sub]
    nlos_v = [_get(src, gid, "irt2", "nlos")[0] for _, src, gid in sub]
    ax1.bar(x1 - bw2/2, los_v, width=bw2, color=C_TEAL, edgecolor="#222", lw=0.45, label="IRT2 LOS")
    ax1.bar(x1 + bw2/2, nlos_v, width=bw2, color=C_RED, edgecolor="#222", lw=0.45, label="IRT2 NLOS")
    for i, (lv, nv) in enumerate(zip(los_v, nlos_v)):
        ax1.text(i - bw2/2 - 0.03, lv + 0.14, f"{lv:.2f}", ha="center", va="bottom", fontsize=5.3, color=C_TEAL, fontweight="bold")
        ax1.text(i + bw2/2 + 0.03, nv + 0.14, f"{nv:.2f}", ha="center", va="bottom", fontsize=5.3, color=C_RED, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l for l, _, _ in sub], fontsize=6.0, rotation=24, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0, 7.6)
    ax1.set_ylabel("Zero-Shot IRT2 RMSE (dB)")
    ax1.set_title("(b) IRT2 Ray-Tracing LOS vs. NLOS", fontsize=7.8, pad=5)
    ax1.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.9)
    ax1.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig6_cross_simulator_transfer")


# ---------------------------------------------------------------------------
# Figure 7: M7 Quantization-Tolerant GT Violations + Closed-Loop LOS-Gated Prior Rescue
# ---------------------------------------------------------------------------
def make_fig7(d2: dict, d3b: dict, d7: dict, d8: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.62))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.10, 1.16, 1.16], wspace=0.42)

    # Panel (a): GT Non-Flat >1q (0.392 dB) & NLOS Near-Edge (>0.4 dB) Violations
    ax0 = fig.add_subplot(gs[0, 0])
    m7q = d7["m7_quant_and_flat_audit"]["gt_quant_and_flat"]
    cats = ["Out.\n(>1q)", "NLOS\n(>1q)", "LOS\nEdge", "NLOS\nEdge"]
    xs = np.arange(len(cats))
    bw = 0.26
    for j, (ds_k, col, lbl) in enumerate([
        ("test_DPM", C_NAVY, "GT DPM"),
        ("test_IRT2", C_ORANGE, "GT IRT2"),
        ("test_carsDPM", C_CYAN, "GT carsDPM"),
    ]):
        g = m7q[ds_k]
        vals = [
            100.0 * g["outdoor_all"]["viol_gt1q_nonflat"],
            100.0 * g["nlos"]["viol_gt1q_nonflat"],
            100.0 * g["los_near_edge"]["viol_gt_0p4db"],
            100.0 * g["nlos_near_edge"]["viol_gt_0p4db"],
        ]
        ax0.bar(xs + (j - 1) * bw, vals, width=bw, color=col, edgecolor="#222", lw=0.45, label=lbl)
    ax0.set_xticks(xs); ax0.set_xticklabels(cats, fontsize=5.9)
    ax0.set_ylim(0, 18.5)
    ax0.set_ylabel("Non-Flat Viol. > 1 Quant. (%)")
    ax0.set_title("(a) GT Violations (>1q)", fontsize=7.8, pad=5)
    ax0.legend(frameon=False, loc="upper left", fontsize=5.7)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    # Panel (b): Closed-Loop LOS-Gated Rescue across LOS / NLOS / Edge (1-3px)
    ax1 = fig.add_subplot(gs[0, 1])
    res3 = d3b["results"]
    losg = d8["phase5_eval"]["p5_los_gated_lam0p3"]["summary"]["dpm"]
    x_labels = ["0", "0.003", "0.03", "0.3\nUnc.", "0.3\nLOS"]
    xl = np.arange(len(x_labels))
    for sk, col, mk, lbl in [
        ("los", C_TEAL, "o", "LOS"),
        ("nlos", C_RED, "^", "NLOS"),
        ("edge_1_3px", C_PURPLE, "s", "Wall Edge (1-3px)"),
    ]:
        mu = [res3[g]["summary"]["dpm"][sk]["rmse_mean"] for g in ("reg_lam0", "reg_lam0p003", "reg_lam0p03", "reg_lam0p3")] + [losg[sk]["rmse_mean"]]
        sd = [res3[g]["summary"]["dpm"][sk]["rmse_std"] for g in ("reg_lam0", "reg_lam0p003", "reg_lam0p03", "reg_lam0p3")] + [losg[sk]["rmse_std"]]
        ax1.errorbar(xl[:4], mu[:4], yerr=sd[:4], color=col, marker=mk, markersize=4.2, capsize=2.2, lw=1.35, label=lbl)
        ax1.errorbar([4], [mu[4]], yerr=[sd[4]], color=col, marker=mk, markersize=5.4, capsize=2.5, lw=1.5, mfc="white", mew=1.3)
        ax1.plot([3, 4], [mu[3], mu[4]], color=col, ls="--", lw=0.9, alpha=0.75)
    ax1.axvline(3.5, color=C_GRAY, ls=":", lw=0.8)
    ax1.annotate("Rescued\n(-0.41 dB)", xy=(4.0, losg["edge_1_3px"]["rmse_mean"] + 0.06), xytext=(3.65, 2.70),
                 ha="center", fontsize=5.5, fontweight="bold", color=C_PURPLE,
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.8))
    ax1.set_xticks(xl); ax1.set_xticklabels(x_labels, fontsize=5.9)
    ax1.set_xlabel(r"Regularizer $\lambda$ & Gating")
    ax1.set_ylabel("DPM Test RMSE (dB)")
    ax1.set_ylim(1.22, 2.98)
    ax1.set_title("(b) LOS-Gated Prior Rescue", fontsize=7.8, pad=5)
    ax1.legend(frameon=True, framealpha=0.92, loc="upper left", fontsize=5.2, borderpad=0.2, labelspacing=0.18)
    ax1.grid(ls="--", alpha=0.35, lw=0.6)

    # Panel (c): Validation Gradient Ratio & Cosine (including LOS-Gated lambda=0.3!)
    ax2 = fig.add_subplot(gs[0, 2])
    rg = d2["regularizer_gradients"]
    lg_g = d8["m7_los_gated_grad_probe"]
    lams = ["0", "0.003", "0.03", "0.3"]
    g_ratio = [100.0 * rg[l]["summary"]["grad_norm_ratio_weighted_over_mse"]["mean"] for l in lams] + [100.0 * lg_g["grad_ratio_mean"]]
    cos_m = [rg[l]["summary"]["grad_cosine_mse_reg"]["mean"] for l in lams] + [lg_g["grad_cos_mean"]]
    cos_s = [rg[l]["summary"]["grad_cosine_mse_reg"]["std"] for l in lams] + [float(np.std([r["grad_cos_mean"] for r in lg_g["per_seed"]], ddof=1))]

    bar_cols = [C_BLUE] * 4 + [C_TEAL]
    ax2.bar(xl, g_ratio, width=0.52, color=bar_cols, alpha=0.36, edgecolor="#222", lw=0.65, label=r"$\|\nabla \lambda R\|/\|\nabla \mathrm{MSE}\|$ (%)")
    ax2.axvline(3.5, color=C_GRAY, ls=":", lw=0.8)
    ax2.set_ylabel("Grad Norm Ratio (%)", color=C_NAVY)
    ax2.tick_params(axis="y", labelcolor=C_NAVY)
    ax2.set_ylim(0, 52)
    ax2.set_xticks(xl); ax2.set_xticklabels(x_labels, fontsize=5.9)
    ax2.set_xlabel(r"Regularizer $\lambda$ & Gating")
    ax2.set_title("(c) Prior Grad. Norm & Cosine", fontsize=7.6, pad=5)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.errorbar(xl[:4], cos_m[:4], yerr=cos_s[:4], color=C_RED, marker="o", markersize=4.3, capsize=2.2, lw=1.4,
                  label=r"$\cos(\nabla\mathrm{MSE}, \nabla R)$")
    ax2r.errorbar([4], [cos_m[4]], yerr=[cos_s[4]], color=C_TEAL, marker="D", markersize=4.8, capsize=2.2, lw=1.4)
    ax2r.axhline(0.0, color=C_RED, ls=":", lw=0.85)
    ax2r.set_ylabel("Gradient Cosine", color=C_RED)
    ax2r.tick_params(axis="y", labelcolor=C_RED)
    ax2r.set_ylim(-0.44, 0.72)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=5.2, borderpad=0.2)

    _save(fig, "fig7_radial_prior_physics")


def main() -> None:
    d1 = _load_json("d1_scale_mechanism.json")
    d2 = _load_json("d2_prior_gt_physics.json")
    d3a = _load_json("d3_csv_and_bootstrap.json")
    d3b = _load_json("d3_d4_regional_and_xsim.json")
    d7 = _load_json("d7_deep_review_diagnostics.json")
    d8 = _load_json("d8_phase5_master_eval.json")
    qual_npz = dict(np.load(str(DIAG / "qualitative_cases.npz")))

    make_fig1(qual_npz)
    make_fig2(d3a, d8)
    make_fig3(d1, d8)
    make_fig4(d7, d8)
    make_fig5(qual_npz, d3b["qualitative_cases"])
    make_fig6(d3b, d8)
    make_fig7(d2, d3b, d7, d8)
    print("[ALL 7 UPGRADED V2 FIGURES GENERATED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
