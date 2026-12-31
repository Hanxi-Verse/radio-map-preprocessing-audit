"""Generate all 8 publication-grade MDPI Electronics figures (vector PDF + 300-DPI PNG).

Integrates all 119 controlled runs (Phases 0-6) and D1-D12 diagnostic outputs in strict
sequential order matching Figures 1-8 of the manuscript:
  - Fig 1 (fig1_architecture_and_edt): Hybrid & Local CNN schematic (skips, PE modes, RF=46/94 px) + EDT geometry
  - Fig 2 (fig2_cross_backbone_factorial): Cross-backbone 2x2 factorials (Hybrid n=5 w/ Graybill-Wang CI,
    Local CNN n=3 w/ Welch CI) + horizontal positional/RF ladder
  - Fig 3 (fig3_noise_robustness): Continuous distance-channel Gaussian noise robustness (Hybrid No-PE vs. Full 2D-PE)
  - Fig 4 (fig4_scale_mechanism_dynamics): Unified 200-sample Layer-0 pre-activation ratio + interventional
    Byte-Bal.+Correct scaling decomposition + 50-epoch validation trajectories
  - Fig 5 (fig5_spatial_paired_strata): Unclipped 5-seed pooled paired ECDFs + fine 10-px RF cliff (r=47 px)
    + distance-controlled border penalty
  - Fig 6 (fig6_qualitative_comparison): Pre-specified qualitative 2-scene path-gain predictions & |Error| maps
  - Fig 7 (fig7_cross_simulator_transfer): Zero-shot cross-simulator generalization (DPM -> carsDPM & IRT2, n=3)
    & IRT2 LOS vs. NLOS stratification (mean +/- SD)
  - Fig 8 (fig8_radial_prior_physics): Wall-free 3-px quantization-tolerant (>1q) GT violations + LOS-gated control
    + unified 100-map strict-FP32 validation gradient norm & cosine probe
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
DIAG = ROOT / "access_diagnostics" / "outputs"
DEFAULT_OUT = (
    ROOT / "paper_electronics" / "figs"
    if (ROOT / "paper_electronics").is_dir()
    else Path(__file__).resolve().parent / "figs"
)
OUT = DEFAULT_OUT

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
    OUT.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT / f"{stem}.pdf"
    png_path = OUT / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved {pdf_path} + {png_path.name}")


def _load_json(name: str) -> dict:
    return json.loads((DIAG / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Hybrid & Local CNN Architecture Schematic + EDT Geometry
# ---------------------------------------------------------------------------
def make_fig1(qual_npz: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.90))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[2.68, 0.88, 0.88, 1.00], wspace=0.33)

    # Panel (a): U-shaped schematic architecture diagram of Hybrid & Local CNN + skips + PE modes + RF
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10.6)
    ax0.set_ylim(0, 10.6)
    ax0.axis("off")
    ax0.set_title("(a) Hybrid & Local CNN Schematic, Skips & PE Modes", fontsize=7.6, pad=5)

    def _box(x, y, w, h, fc, ec, txt, fs=5.1, bold=False, tc="#111111"):
        r = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=0.88,
        )
        ax0.add_patch(r)
        ax0.text(
            x + w / 2, y + h / 2, txt,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.18,
        )

    def _arr(x1, y1, x2, y2, col="#333333", ls="-", lw=0.80):
        ax0.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.32,head_width=0.16",
                color=col, lw=lw, ls=ls,
            ),
        )

    # Top row: Input (left) & Output Head (right)
    _box(0.10, 9.10, 3.25, 1.15, "#EBF4FF", C_BLUE, "Input [B, T, D]\n3\u00d7256\u00b2 (or 4ch)", fs=4.7, bold=True, tc=C_NAVY)
    _box(7.25, 9.10, 3.25, 1.15, "#E6FFFA", C_TEAL, "1\u00d71 Linear Head\n256\u00b2 Path Gain", fs=4.7, bold=True, tc=C_TEAL)

    # 4 Encoder stages (left column descending)
    enc_stages = [
        (7.80, "E0: 64@128\u00b2 (3\u00d73+P)"),
        (6.50, "E1: 128@64\u00b2 (3\u00d73+P)"),
        (5.20, "E2: 256@32\u00b2 (3\u00d73+P)"),
        (3.90, "E3: 512@16\u00b2 (3\u00d73+P)"),
    ]
    for y, lbl in enc_stages:
        _box(0.10, y, 3.25, 0.88, "#EDF2F7", C_NAVY, lbl, fs=4.55)

    # 4 Decoder stages (right column ascending)
    dec_stages = [
        (3.90, "D3: 256@32\u00b2 (Up+S)"),
        (5.20, "D2: 128@64\u00b2 (Up+S)"),
        (6.50, "D1: 64@128\u00b2 (Up+S)"),
        (7.80, "D0: 32@256\u00b2 (Up+S)"),
    ]
    for y, lbl in dec_stages:
        _box(7.25, y, 3.25, 0.88, "#F0FFF4", C_TEAL, lbl, fs=4.55)

    # Vertical encoder arrows (x = 1.72)
    for y_top, y_bot in [(9.08, 8.70), (7.78, 7.40), (6.48, 6.10), (5.18, 4.80), (3.88, 3.30)]:
        _arr(1.72, y_top, 1.72, y_bot)

    # Vertical decoder arrows (x = 8.88)
    for y_bot, y_top in [(3.30, 3.88), (4.80, 5.18), (6.10, 6.48), (7.40, 7.78), (8.70, 9.08)]:
        _arr(8.88, y_bot, 8.88, y_top)

    # U-Net skip connections across middle gap (x = 3.38 -> 7.22)
    _arr(3.38, 9.55, 7.22, 8.32, col=C_BLUE, ls="--", lw=0.75)
    ax0.text(5.30, 9.66, "Raw skip \u2192 D0", ha="center", va="center", fontsize=4.6, color=C_BLUE, fontweight="bold")
    _arr(3.38, 8.20, 7.22, 6.96, col=C_GRAY, ls="--", lw=0.68)
    _arr(3.38, 6.90, 7.22, 5.66, col=C_GRAY, ls="--", lw=0.68)
    _arr(3.38, 5.60, 7.22, 4.36, col=C_GRAY, ls="--", lw=0.68)
    ax0.text(
        5.30, 7.05, "U-Net Skip\nConnections", ha="center", va="center", fontsize=4.5, color=C_GRAY,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=6,
    )

    # Encoder RF callout badge inside lower middle gap
    ax0.text(
        5.30, 4.25, "Enc. RF = 46 px", ha="center", va="center", fontsize=4.7, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5F5", ec=C_RED, lw=0.6),
    )

    # Full-width U-bottom Bottleneck block
    _box(
        0.10, 1.55, 10.40, 1.72, "#FAF5FF", C_PURPLE,
        "16\u00d716 Bottleneck (256 tokens \u00d7 512 ch)\n"
        "\u2022 Local CNN: Identity (Full Output RF = 94 px, r = 47 px)\n"
        "\u2022 Hybrid: 8-head MHSA (No-PE / Q/K-PE / Full 2D-PE, 0 extra)",
        fs=4.35, tc="#2D1B4E",
    )

    # Footer reference bar: Canonical Upstream RadioWNet
    _box(
        0.10, 0.12, 10.40, 1.12, "#EBF8FF", C_CYAN,
        "Canonical Ref. \u2014 Upstream RadioWNet (2ch & 3ch, Commit 36ab7066):\n"
        "6\u00d7(5\u00d75 Conv+Pool2) \u2192 4\u00d74 | Enc. RF = 350 px > 256 | Final ReLU",
        fs=3.95, tc="#0A3D4C",
    )

    # Panels (b), (c), (d): Scene, Corrupted EDT, Tx-Centered EDT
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
    ax1.scatter([c_tx], [r_tx], s=28, c=C_RED, edgecolors="white", linewidths=0.85, zorder=5)
    ax1.set_title("(b) Layout & LOS", fontsize=6.9, pad=5)
    ax1.set_xticks([]); ax1.set_yticks([])
    leg_elems = [
        patches.Patch(facecolor=[0.14, 0.20, 0.30], label="Bldg"),
        patches.Patch(facecolor=[0.97, 0.90, 0.72], edgecolor="#999999", linewidth=0.4, label="LOS"),
        patches.Patch(facecolor=[0.76, 0.82, 0.89], edgecolor="#999999", linewidth=0.4, label="NLOS"),
    ]
    # Place legend cleanly below Panel (b) away from red Tx dot
    ax1.legend(
        handles=leg_elems, loc="upper center", bbox_to_anchor=(0.50, -0.05),
        ncol=3, frameon=True, framealpha=0.95, facecolor="white", edgecolor="#CBD5E0",
        fontsize=5.0, handlelength=0.8, handletextpad=0.30, columnspacing=0.55,
        borderpad=0.25,
    )

    d_bug = distance_transform_edt(np.ones((256, 256), dtype=np.uint8)) / 362.0
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(d_bug, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax2.scatter([c_tx], [r_tx], s=26, c=C_RED, edgecolors="white", linewidths=0.8, zorder=5)
    # Clean corner marker and arrow spacing with proper Unicode minus
    ax2.scatter([10], [10], s=22, marker="x", c="white", linewidths=1.1, zorder=6)
    ax2.annotate(
        "min (\u22121, 0)", xy=(19, 19), xytext=(58, 62),
        va="top", ha="left",
        color="white", fontsize=5.5, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="white", lw=0.85, shrinkA=2, shrinkB=2),
    )
    ax2.text(
        0.96, 0.05, rf"$\sigma_{{\mathrm{{spatial}}}}$={d_bug.std():.2f}",
        transform=ax2.transAxes, ha="right", va="bottom",
        fontsize=5.1, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
    )
    ax2.set_title("(c) Corrupted EDT", fontsize=6.9, pad=5)
    ax2.set_xticks([]); ax2.set_yticks([])

    ys, xs = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    d_cor = np.sqrt((ys - r_tx) ** 2 + (xs - c_tx) ** 2) / 362.0
    ax3 = fig.add_subplot(gs[0, 3])
    im3 = ax3.imshow(d_cor, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax3.scatter([c_tx], [r_tx], s=26, c=C_RED, edgecolors="white", linewidths=0.8, zorder=5)
    ax3.text(
        0.96, 0.05, rf"$\sigma_{{\mathrm{{spatial}}}}$={d_cor.std():.2f}",
        transform=ax3.transAxes, ha="right", va="bottom",
        fontsize=5.1, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
    )
    ax3.set_title("(d) Tx-Centered", fontsize=6.9, pad=5)
    ax3.set_xticks([]); ax3.set_yticks([])
    cb = fig.colorbar(im3, ax=ax3, fraction=0.048, pad=0.04)
    cb.set_label("Norm. dist. (/362)", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)

    _save(fig, "fig1_architecture_and_edt")


# ---------------------------------------------------------------------------
# Figure 2: Cross-Backbone 2x2 Factorials (Hybrid n=5, Local CNN n=3) + Horizontal Positional Ladder
# ---------------------------------------------------------------------------
def make_fig2(d3a: dict, d8: dict, d12: dict) -> None:
    n5_cells = d8["n5_hierarchical_stats"]["n5_cell_summaries"]
    n5_con_d8 = d8["n5_hierarchical_stats"]["n5_contrasts"]
    inter_d12 = d12["block2_gold_standard_stats"]["part_a_n5"]["interaction"]
    cnn_inter_d12 = d12["block2_gold_standard_stats"]["part_bc_contrasts"]["cnn_interaction"]
    gs_data = d3a["global_summary"]
    p5_ev = d8["phase5_eval"]

    fig = plt.figure(figsize=(7.16, 3.04))
    gs_left = GridSpec(1, 2, figure=fig, left=0.06, right=0.46, wspace=0.42)
    gs_right = GridSpec(1, 1, figure=fig, left=0.68, right=0.99)

    # Panel (a): Hybrid 2x2 (n=5 seeds) with Graybill-Wang crossed 95% CI from d12
    ax0 = fig.add_subplot(gs_left[0, 0])
    x = np.array([0, 1])
    for scale, col, mk, lbl in [("byte", C_RED, "o", "Byte [0,255]"), ("unit", C_BLUE, "s", "Unit [0,1]")]:
        b_vals = n5_cells[f"{scale}_buggy"]["per_seed"]
        c_vals = n5_cells[f"{scale}_correct"]["per_seed"]
        for bv, cv in zip(b_vals, c_vals):
            ax0.plot(x, [bv, cv], color=col, alpha=0.25, lw=0.85)
        ax0.errorbar(
            x, [np.mean(b_vals), np.mean(c_vals)],
            yerr=[np.std(b_vals, ddof=1), np.std(c_vals, ddof=1)],
            color=col, marker=mk, markersize=4.6, lw=1.65, capsize=2.6, label=lbl, zorder=4,
        )
    ax0.set_xticks(x); ax0.set_xticklabels(["Corrupted\nEDT", "Tx-Centered\nEDT"], fontsize=6.6)
    ax0.set_xlim(-0.25, 1.25); ax0.set_ylim(0.95, 4.30)
    ax0.set_ylabel("DPM Test RMSE (dB)")
    ax0.set_title("(a) Hybrid 2\u00d72 (n=5)", fontsize=7.8, pad=5)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)
    ax0.legend(frameon=False, loc="upper right", fontsize=5.9)
    inter_m = n5_con_d8["interaction"]["mean"]
    gw_ci = inter_d12["crossed_seed_map"]["gw_crossed_ci95"]
    ax0.text(
        0.50, 0.03,
        f"Inter: {inter_m:+.3f} dB\nGW CI [{gw_ci[0]:+.2f}, {gw_ci[1]:+.2f}]",
        transform=ax0.transAxes, ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F7FAFC", ec=C_GRAY, lw=0.5),
    )

    # Panel (b): Local CNN 2x2 (n=3 seeds) with Welch 95% CI & Holm status from d12
    ax1 = fig.add_subplot(gs_left[0, 1])
    for scale, col, mk, lbl in [("byte", C_RED, "o", "Byte [0,255]"), ("unit", C_BLUE, "s", "Unit [0,1]")]:
        b_vals = [gs_data[f"cnn_{scale}_buggy"]["per_seed"][str(s)]["test_rmse_db"] for s in (42, 123, 3407)]
        c_vals = [gs_data[f"cnn_{scale}_correct"]["per_seed"][str(s)]["test_rmse_db"] for s in (42, 123, 3407)]
        for bv, cv in zip(b_vals, c_vals):
            ax1.plot(x, [bv, cv], color=col, alpha=0.28, lw=0.85)
        ax1.errorbar(
            x, [np.mean(b_vals), np.mean(c_vals)],
            yerr=[np.std(b_vals, ddof=1), np.std(c_vals, ddof=1)],
            color=col, marker=mk, markersize=4.6, lw=1.65, capsize=2.6, label=lbl, zorder=4,
        )
    ax1.set_xticks(x); ax1.set_xticklabels(["Corrupted\nEDT", "Tx-Centered\nEDT"], fontsize=6.6)
    ax1.set_xlim(-0.25, 1.25); ax1.set_ylim(3.55, 7.85)
    ax1.set_ylabel("DPM Test RMSE (dB)")
    ax1.set_title("(b) Local CNN 2\u00d72 (n=3)", fontsize=7.8, pad=5)
    ax1.grid(axis="y", ls="--", alpha=0.35, lw=0.6)
    ax1.legend(frameon=False, loc="upper right", fontsize=5.9)
    cnn_m = cnn_inter_d12["mean_diff"]
    cnn_p = cnn_inter_d12["welch"]["p_value"]
    ax1.text(
        0.50, 0.03,
        f"Inter: \u2212{abs(cnn_m):.3f} dB\nWelch p={cnn_p:.3f}, Holm n.s.",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=4.85, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F7FAFC", ec=C_GRAY, lw=0.5),
    )

    # Panel (c): Horizontal unit-scale ladder (strictly matched n=3 seeds {42,123,3407})
    ax2 = fig.add_subplot(gs_right[0, 0])
    items = [
        ("Hybrid: Zero (No-PE)", gs_data["hybrid_unit_zero"]["test_rmse_mean"], gs_data["hybrid_unit_zero"]["test_rmse_std"], C_RED),
        ("Hybrid: Buggy (No-PE)", gs_data["hybrid_unit_buggy"]["test_rmse_mean"], gs_data["hybrid_unit_buggy"]["test_rmse_std"], C_ORANGE),
        ("Hybrid + Q/K-PE (Zero)", p5_ev["p5_2dpe_qk_unit_zero"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_2dpe_qk_unit_zero"]["summary"]["dpm"]["all"]["rmse_std"], C_PURPLE),
        ("Hybrid + 2D-PE (Zero)", gs_data["hybrid_2dpe_unit_zero"]["test_rmse_mean"], gs_data["hybrid_2dpe_unit_zero"]["test_rmse_std"], C_PURPLE),
        ("Hybrid + 2D-PE (Bug.)", p5_ev["p5_2dpe_unit_buggy"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_2dpe_unit_buggy"]["summary"]["dpm"]["all"]["rmse_std"], C_PURPLE),
        ("Hybrid + CoordConv (4ch)", p5_ev["p5_coordconv_4ch"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_coordconv_4ch"]["summary"]["dpm"]["all"]["rmse_std"], C_GOLD),
        ("RadioWNet S1 (3ch Bug.)", p5_ev["p5_radiounet_3ch_buggy"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_radiounet_3ch_buggy"]["summary"]["dpm"]["all"]["rmse_std"], C_CYAN),
        ("RadioWNet S1 (2ch)", gs_data["radiounet_firstU"]["test_rmse_mean"], gs_data["radiounet_firstU"]["test_rmse_std"], C_CYAN),
        ("RadioWNet S1 (3ch Cor.)", p5_ev["p5_radiounet_3ch_correct"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_radiounet_3ch_correct"]["summary"]["dpm"]["all"]["rmse_std"], C_TEAL),
        ("Hybrid + 2D-PE (Cor.)", p5_ev["p5_2dpe_unit_correct"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_2dpe_unit_correct"]["summary"]["dpm"]["all"]["rmse_std"], C_BLUE),
        ("RadioWNet S2 (2ch)", gs_data["radiounet_secondU"]["test_rmse_mean"], gs_data["radiounet_secondU"]["test_rmse_std"], C_TEAL),
        ("Hybrid: Unit+Log-Dist.", p5_ev["p5_unit_logdist"]["summary"]["dpm"]["all"]["rmse_mean"],
         p5_ev["p5_unit_logdist"]["summary"]["dpm"]["all"]["rmse_std"], C_NAVY),
        ("Hybrid: Unit+Cor. (No-PE)", gs_data["hybrid_unit_correct"]["test_rmse_mean"], gs_data["hybrid_unit_correct"]["test_rmse_std"], C_NAVY),
    ]
    ys_pos = np.arange(len(items))[::-1]
    vals = [it[1] for it in items]
    errs = [it[2] for it in items]
    cols = [it[3] for it in items]
    ax2.barh(ys_pos, vals, xerr=errs, height=0.68, color=cols, edgecolor="#222", lw=0.45, capsize=1.8, alpha=0.92)
    rw2_base = gs_data["radiounet_secondU"]["test_rmse_mean"]
    ax2.axvline(rw2_base, color=C_TEAL, ls="--", lw=1.05, alpha=0.92, zorder=4)
    ax2.annotate(
        f"RadioWNet S2 baseline\n({rw2_base:.2f} dB)",
        xy=(rw2_base, 3.5), xytext=(3.15, 3.5),
        va="center", ha="left", fontsize=5.3, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.55, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
        zorder=6,
    )
    for yp, v in zip(ys_pos, vals):
        ax2.text(v + 0.12, yp, f"{v:.2f}", va="center", ha="left", fontsize=5.6, fontweight="bold", color="#222")
    ax2.set_yticks(ys_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=5.6)
    ax2.set_xlim(0, 7.9)
    ax2.set_xlabel("DPM Test RMSE (dB)")
    ax2.set_title("(c) Positional & Full-RF Ladder", fontsize=7.8, pad=5)
    ax2.grid(axis="x", ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig2_cross_backbone_factorial")


# ---------------------------------------------------------------------------
# Figure 3: Distance-Channel Gaussian Noise Robustness (Hybrid No-PE vs. Full 2D-PE)
# ---------------------------------------------------------------------------
def make_fig3(d10: dict, d3a: dict, d12: dict) -> None:
    sigmas = np.array(d10["sigmas"], dtype=float)
    keys = [f"{s:.2f}" for s in sigmas]
    pl = d10["per_level"]
    cm_d10 = d10["contrasts_pe_minus_nope_matched_sigma"]
    t5_d12 = d12["block2_gold_standard_stats"]["table5_phase6_noise"]
    cm_d12 = t5_d12["matched_sigma"]
    cc_d12 = t5_d12["clean_eval"]

    nope_m = np.array([pl[k]["hybrid"]["test_rmse_mean"] for k in keys])
    nope_s = np.array([pl[k]["hybrid"]["test_rmse_std"] for k in keys])
    pe_m = np.array([pl[k]["hybrid_2dpe"]["test_rmse_mean"] for k in keys])
    pe_s = np.array([pl[k]["hybrid_2dpe"]["test_rmse_std"] for k in keys])

    pe_zero_ref = float(d3a["global_summary"]["hybrid_2dpe_unit_zero"]["test_rmse_mean"])
    nope_bug_ref = float(d3a["global_summary"]["hybrid_unit_buggy"]["test_rmse_mean"])

    fig = plt.figure(figsize=(7.16, 2.52))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.02], wspace=0.33)

    # Panel (a): Matched-sigma DPM Test RMSE vs. Gaussian Noise sigma
    ax0 = fig.add_subplot(gs[0, 0])
    for s_idx in range(3):
        ax0.plot(
            sigmas, [pl[k]["hybrid"]["per_seed_test_rmse"][s_idx] for k in keys],
            color=C_RED, lw=0.65, alpha=0.28,
        )
        ax0.plot(
            sigmas, [pl[k]["hybrid_2dpe"]["per_seed_test_rmse"][s_idx] for k in keys],
            color=C_TEAL, lw=0.65, alpha=0.28,
        )

    ax0.fill_between(sigmas, pe_m, nope_m, where=(nope_m >= pe_m), color=C_TEAL, alpha=0.11, interpolate=True)
    ax0.errorbar(
        sigmas, nope_m, yerr=nope_s, color=C_RED, marker="o", markersize=4.6, lw=1.7, capsize=2.8,
        label="Hybrid (No-PE)",
    )
    ax0.errorbar(
        sigmas, pe_m, yerr=pe_s, color=C_TEAL, marker="s", markersize=4.6, lw=1.7, capsize=2.8,
        label="Hybrid + Full 2D-PE",
    )

    ax0.axhline(pe_zero_ref, color=C_PURPLE, ls="--", lw=0.95, alpha=0.88)
    ax0.text(
        0.012, pe_zero_ref + 0.025, f"2D-PE + Zero ({pe_zero_ref:.2f} dB)",
        fontsize=5.3, fontweight="bold", color=C_PURPLE, va="bottom", ha="left",
    )
    ax0.axhline(nope_bug_ref, color=C_ORANGE, ls=":", lw=0.95, alpha=0.92)
    ax0.text(
        0.012, nope_bug_ref + 0.025, f"No-PE + Buggy ({nope_bug_ref:.2f} dB)",
        fontsize=5.3, fontweight="bold", color=C_ORANGE, va="bottom", ha="left",
    )

    # Divergence callout at sigma=0.50
    ax0.annotate(
        "", xy=(0.50, pe_m[-1] + 0.03), xytext=(0.50, nope_m[-1] - 0.03),
        arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.0),
    )
    ax0.text(
        0.483, 0.5 * (pe_m[-1] + nope_m[-1]), "\u22120.69 dB\n(4.6\u00d7 less\ndegrad.)",
        ha="right", va="center", fontsize=5.3, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_NAVY, lw=0.5, alpha=0.92),
    )

    for x, yn, yp in zip(sigmas, nope_m, pe_m):
        if x == 0.0:
            ax0.text(x, yp + 0.045, f"{yp:.2f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_TEAL)
            ax0.text(x, yn - 0.055, f"{yn:.2f}", ha="center", va="top", fontsize=5.2, fontweight="bold", color=C_RED)
        elif x in (0.15, 0.30, 0.50):
            ax0.text(x, yn + 0.045, f"{yn:.2f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_RED)
            ax0.text(x, yp - 0.055, f"{yp:.2f}", ha="center", va="top", fontsize=5.2, fontweight="bold", color=C_TEAL)

    ax0.set_xlim(-0.035, 0.54)
    ax0.set_ylim(1.48, 2.74)
    ax0.set_xticks(sigmas)
    ax0.set_xticklabels(["0", "0.05", "0.15", "0.30", "0.50"])
    ax0.set_xlabel(r"Distance-Channel Gaussian Noise $\sigma$ (Clamped $[0,1]$)")
    ax0.set_ylabel("Matched-Noise DPM Test RMSE (dB)")
    ax0.set_title("(a) Distance-Noise Robustness (n=3)", fontsize=7.8, pad=5)
    ax0.legend(frameon=True, framealpha=0.96, facecolor="white", loc="upper left", fontsize=5.7, borderpad=0.30, labelspacing=0.36)
    ax0.grid(ls="--", alpha=0.35, lw=0.6)

    # Panel (b): 2D-PE Advantage (2D-PE - No-PE) with d12 Primary 95% Seed CIs (Welch at sigma=0, paired t at sigma>0)
    ax1 = fig.add_subplot(gs[0, 1])
    dm = np.array([cm_d12[k]["mean_diff"] for k in keys])
    dm_lo = np.array([cm_d12[k]["mean_diff"] - cm_d12[k]["primary_ci95"][0] for k in keys])
    dm_hi = np.array([cm_d12[k]["primary_ci95"][1] - cm_d12[k]["mean_diff"] for k in keys])

    dc = np.array([cc_d12[k]["mean_diff"] for k in keys])
    dc_lo = np.array([cc_d12[k]["mean_diff"] - cc_d12[k]["primary_ci95"][0] for k in keys])
    dc_hi = np.array([cc_d12[k]["primary_ci95"][1] - cc_d12[k]["mean_diff"] for k in keys])

    ax1.axhline(0.0, color="#222", ls=":", lw=0.9)
    ax1.axhspan(-1.25, 0.0, color=C_TEAL, alpha=0.05)

    ax1.errorbar(
        sigmas - 0.005, dm, yerr=[dm_lo, dm_hi], color=C_NAVY, marker="D", markersize=4.5, lw=1.6,
        capsize=2.6, label=r"Matched-$\sigma$ Eval (95% Seed CI)",
    )
    ax1.errorbar(
        sigmas + 0.005, dc, yerr=[dc_lo, dc_hi], color=C_PURPLE, marker="^", markersize=4.3, lw=1.25,
        ls="--", capsize=2.4, alpha=0.88, label=r"Clean-Dist. Eval ($\sigma_{\mathrm{eval}}{=}0$, 95% CI)",
    )

    # Keep +0.022† cleanly right of y-axis; explicitly label sample win % for paired sigma > 0 matching Table 5
    ax1.text(0.016, 0.095, f"{dm[0]:+.3f}\u2020", ha="left", va="bottom", fontsize=5.0, fontweight="bold", color=C_NAVY)
    ax1.annotate(
        f"\u2212{abs(dm[1]):.3f}\n({cm_d10['0.05']['sample_win_pct']:.0f}% sample win)",
        xy=(0.045, dm[1] - 0.025), xytext=(0.012, -0.35),
        ha="left", va="top", fontsize=4.65, fontweight="bold", color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.65),
    )
    ax1.annotate(
        f"\u2212{abs(dm[2]):.3f}\n({cm_d10['0.15']['sample_win_pct']:.0f}% sample win)",
        xy=(0.145, dm[2] + 0.025), xytext=(0.175, 0.03),
        ha="left", va="bottom", fontsize=4.65, fontweight="bold", color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.65),
    )
    ax1.text(
        0.318, -0.25, f"\u2212{abs(dm[3]):.3f}\n({cm_d10['0.30']['sample_win_pct']:.0f}% sample win)",
        ha="left", va="bottom", fontsize=4.65, fontweight="bold", color=C_NAVY,
    )
    ax1.annotate(
        f"\u2212{abs(dm[4]):.3f}\n({cm_d10['0.50']['sample_win_pct']:.0f}% sample win)",
        xy=(0.491, dm[4] - 0.03), xytext=(0.486, -0.87),
        ha="right", va="top", fontsize=4.65, fontweight="bold", color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.65),
    )

    ax1.text(0.01, -1.16, "Negative values favor Hybrid + Full 2D-PE", fontsize=5.2, style="italic", color=C_TEAL)
    ax1.set_xlim(-0.035, 0.54)
    ax1.set_ylim(-1.22, 0.24)
    ax1.set_xticks(sigmas)
    ax1.set_xticklabels(["0", "0.05", "0.15", "0.30", "0.50"])
    ax1.set_xlabel(r"Training Distance-Channel Noise $\sigma$")
    ax1.set_ylabel(r"$\Delta = \mathrm{2D\text{-}PE} - \mathrm{No\text{-}PE}$ (dB)")
    ax1.set_title("(b) 2D-PE Advantage & 95% Seed CIs", fontsize=7.8, pad=5)
    ax1.legend(
        frameon=True, framealpha=0.96, facecolor="white", loc="lower left", bbox_to_anchor=(0.0, 0.08),
        fontsize=4.75, borderpad=0.25, labelspacing=0.30,
    )
    ax1.grid(ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig3_noise_robustness")


# ---------------------------------------------------------------------------
# Figure 4: Input-Scaling Mechanism (Unified 200-Sample Pre-Act + Scaling Decomp. + Trajectories)
# ---------------------------------------------------------------------------
def make_fig4(d3a: dict, d8: dict, d12: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.66))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.16, 1.05, 1.23], wspace=0.36)

    # Panel (a): Unified 200-sample Init vs Converged First-Layer Pre-Activation RMS Ratio (b / d) from d12 Block 3
    ax0 = fig.add_subplot(gs[0, 0])
    hyb_b3 = d12["block3_mechanistic_scaling"]["hybrid"]
    regimes = [
        ("byte_buggy", "Byte+\nBuggy"),
        ("byte_correct", "Byte+\nCorrect"),
        ("byte_balanced_correct", "Byte-Bal.\n+ Correct"),
        ("unit_correct", "Unit+\nCorrect"),
    ]
    cats = [lbl for _, lbl in regimes]
    init_v = [float(hyb_b3[k]["init"]["summary"]["layer0_preact_ratio_b_over_d"]["mean"]) for k, _ in regimes]
    conv_v = [float(hyb_b3[k]["converged"]["summary"]["layer0_preact_ratio_b_over_d"]["mean"]) for k, _ in regimes]

    xc = np.arange(len(cats))
    bw = 0.32
    gap = 0.03
    x_init = xc - bw / 2 - gap / 2
    x_conv = xc + bw / 2 + gap / 2
    ax0.bar(x_init, init_v, width=bw, color=C_ORANGE, alpha=0.78, edgecolor="#222", lw=0.5, label="Init (Step 0)")
    ax0.bar(x_conv, conv_v, width=bw, color=C_NAVY, alpha=0.92, edgecolor="#222", lw=0.5, label="Converged (Ep 50)")
    ax0.set_yscale("log")
    ax0.axhline(1.0, color=C_GRAY, ls=":", lw=0.8)

    for i, (iv, cv) in enumerate(zip(init_v, conv_v)):
        iv_lbl = f"{iv:.0f}\u00d7" if iv >= 10 else f"{iv:.1f}\u00d7"
        cv_lbl = f"{cv:.1f}\u00d7"
        ax0.text(
            x_init[i] - (0.04 if i >= 2 else 0.0), iv * 1.26, iv_lbl,
            ha="center", va="bottom", fontsize=4.8, color=C_ORANGE, fontweight="bold",
        )
        if i in (0, 1):
            # Anchor left-aligned strictly inside/right of blue bar's left edge -> ZERO contact with tall orange bar!
            ax0.text(
                i + gap / 2 + 0.015, cv * 1.28, cv_lbl,
                ha="left", va="bottom", fontsize=4.8, color=C_NAVY, fontweight="bold",
            )
        else:
            ax0.text(
                x_conv[i] + 0.06, cv * 1.26, cv_lbl,
                ha="center", va="bottom", fontsize=4.8, color=C_NAVY, fontweight="bold",
            )

    ax0.set_xlim(-0.52, len(cats) - 0.36)
    ax0.set_xticks(xc); ax0.set_xticklabels(cats, fontsize=5.6)
    ax0.set_ylim(0.4, 4200)
    ax0.set_ylabel("Layer-0 Pre-Act RMS (Bldg / Dist)")
    ax0.set_title("(a) Layer-0 Pre-Act Ratio", fontsize=7.8, pad=5)
    ax0.legend(frameon=False, loc="upper right", fontsize=5.5)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    # Panel (b): Interventional Scaling Decomposition (Byte+Cor -> Byte-Bal.+Cor -> Unit+Cor)
    ax1 = fig.add_subplot(gs[0, 1])
    gs3 = d3a["global_summary"]
    bal_s = d8["phase5_eval"]["p5_byte_balanced_correct"]["summary"]["dpm"]["all"]
    m4_labels = ["Byte +\nCorrect\n(Imbal.)", "Byte-Bal.\n+ Correct\n(All 255)", "Unit +\nCorrect\n(All [0,1])"]
    m4_means = [
        gs3["hybrid_byte_correct"]["test_rmse_mean"],
        bal_s["rmse_mean"],
        gs3["hybrid_unit_correct"]["test_rmse_mean"],
    ]
    m4_stds = [
        gs3["hybrid_byte_correct"]["test_rmse_std"],
        bal_s["rmse_std"],
        gs3["hybrid_unit_correct"]["test_rmse_std"],
    ]
    m4_cols = [C_RED, C_ORANGE, C_TEAL]
    xb = np.arange(3)
    ax1.bar(xb, m4_means, yerr=m4_stds, width=0.56, color=m4_cols, edgecolor="#222", lw=0.5, capsize=3.0)
    for i, (m, s) in enumerate(zip(m4_means, m4_stds)):
        ax1.text(i, m + s + 0.05, f"{m:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    d_imb = m4_means[1] - m4_means[0]   # -0.3484 dB -> -0.35 dB
    d_mag = m4_means[2] - m4_means[1]   # -0.1745 dB -> -0.175 dB
    pct_imb = 100.0 * abs(d_imb) / max(abs(m4_means[2] - m4_means[0]), 1e-6)
    ax1.annotate(
        f"\u2212{abs(d_imb):.2f} dB\n({pct_imb:.0f}% imbal.)",
        xy=(0.95, m4_means[1] + m4_stds[1] + 0.19), xytext=(0.45, 2.54),
        ha="center", fontsize=5.3, fontweight="bold", color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8),
    )
    ax1.annotate(
        f"\u2212{abs(d_mag):.3f} dB\n({100 - pct_imb:.0f}% mag.)",
        xy=(1.95, m4_means[2] + m4_stds[2] + 0.19), xytext=(1.68, 2.28),
        ha="center", fontsize=5.3, fontweight="bold", color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8),
    )
    ax1.set_xticks(xb); ax1.set_xticklabels(m4_labels, fontsize=5.7)
    ax1.set_ylim(0, 2.95)
    ax1.set_ylabel("DPM Test RMSE (dB)")
    ax1.set_title("(b) Scaling Decomposition", fontsize=7.8, pad=5)
    ax1.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    # Panel (c): 50-Epoch Validation Trajectories (mean +/- SD shading)
    ax2 = fig.add_subplot(gs[0, 2])

    def _load_curves(paths: List[Path]):
        arr = []
        for p in paths:
            with p.open(encoding="utf-8") as f:
                arr.append([float(r["val_rmse_db"]) for r in csv.DictReader(f)])
        a = np.array(arr)
        return np.arange(1, a.shape[1] + 1), a.mean(axis=0), a.std(axis=0, ddof=1)

    curve_specs = [
        ("Zero (No-PE)", [P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}/history.csv" for s in (42, 123, 3407)], C_RED, "-"),
        ("Buggy (No-PE)", [P_EXP / f"factorial/unit_buggy/seed_{s}/history.csv" for s in (42, 123, 3407)], C_ORANGE, "--"),
        ("Q/K-PE (Zero)", [P5_ROOT / f"m3_pe_mechanism/hybrid_2dpe_qk__unit_zero/seed_{s}/history.csv" for s in (42, 123, 3407)], C_PURPLE, "-."),
        ("CoordConv (4ch)", [P5_ROOT / f"m3_pe_mechanism/hybrid_coordconv__4ch/seed_{s}/history.csv" for s in (42, 123, 3407)], C_GOLD, ":"),
        ("Unit+Correct", [P_EXP / f"factorial/unit_correct/seed_{s}/history.csv" for s in (42, 123, 3407)], C_TEAL, "-"),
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
    ax2.legend(frameon=True, framealpha=0.92, loc="center right", fontsize=5.4, borderpad=0.22, labelspacing=0.22)
    ax2.grid(ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig4_scale_mechanism_dynamics")


# ---------------------------------------------------------------------------
# Figure 5: 5-Seed Pooled ECDF (Strictly Unclipped Left Tail) + Fine 10-px RF Cliff + Border Bias
# ---------------------------------------------------------------------------
def make_fig5(d7: dict, d8: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.62))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.14, 1.18, 1.08], wspace=0.35)

    # Panel (a): 5-seed pooled ECDF (39,600 pairs) with unclipped left tail [-12.8, +1.5]
    ax0 = fig.add_subplot(gs[0, 0])

    def _load_5seed_samples(cell: str) -> np.ndarray:
        vals = []
        for s in (42, 123, 3407, 7, 2024):
            if s in (7, 2024):
                p = P5_ROOT / (
                    f"m5_seeds_5/hybrid_2dpe__unit_zero/seed_{s}/test_per_sample.csv"
                    if cell == "2dpe_zero"
                    else f"m5_seeds_5/hybrid__{cell}/seed_{s}/test_per_sample.csv"
                )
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
    s_rw3 = _load_3seed_samples([
        P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{s}/test_per_sample.csv"
        for s in (42, 123, 3407)
    ])

    ecdf_specs = [
        ("2D-PE \u2212 No-PE (Zero, 100%)", s_pe - s_uz, C_PURPLE, "-"),
        ("Unit+Cor. \u2212 Byte+Bug. (99.9%)", s_uc - s_bb, C_BLUE, "-"),
        ("Unit+Cor. \u2212 RadioWNet S2 (52%)", s_uc3 - s_rw3, C_GRAY, "--"),
    ]
    for lbl, diffs, col, ls in ecdf_specs:
        sd = np.sort(diffs)
        idx = np.linspace(0, len(sd) - 1, 1000, dtype=int)
        y = np.linspace(0.0, 1.0, len(idx))
        ax0.plot(sd[idx], y, color=col, ls=ls, lw=1.4, label=lbl)
    ax0.axvline(0.0, color="#222", ls=":", lw=0.8)
    ax0.set_xlim(-12.8, 1.5)
    ax0.set_xticks([-12, -9, -6, -3, 0])
    # Clean headroom above y=1.0 so upper-left legend NEVER intersects the purple curve
    ax0.set_ylim(0.0, 1.34)
    ax0.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax0.set_xlabel("Paired Sample RMSE Change (dB)")
    ax0.set_ylabel("Empirical CDF (Pooled Seeds)")
    ax0.set_title("(a) Pooled Paired ECDFs", fontsize=7.8, pad=5)
    ax0.legend(
        frameon=True, framealpha=1.0, facecolor="white", edgecolor="#CBD5E0",
        loc="upper left", fontsize=4.75, borderpad=0.22, labelspacing=0.18, handlelength=1.3,
    )
    ax0.grid(ls="--", alpha=0.35, lw=0.6)

    # Panel (b): Fine-Grained 10-px Tx-Distance Curve (0..220 px) showing exact r=47 px RF cliff
    ax1 = fig.add_subplot(gs[0, 1])
    fc7 = d7["m8_m9_spatial_and_levie"]["fine_10px_distance_curves"]
    bins = np.array(fc7["cnn_unit_zero"]["bin_centers_px"][:22])  # 5..215 px
    curve_defs = [
        ("Local CNN (Zero)", fc7["cnn_unit_zero"]["rmse_mean"][:22], C_RED, "--"),
        ("Hybrid Zero (No-PE)", fc7["hybrid_unit_zero"]["rmse_mean"][:22], C_ORANGE, "-"),
        ("Q/K-PE (Zero)", d8["phase5_eval"]["p5_2dpe_qk_unit_zero"]["summary"]["dpm_extra"]["fine_10px_rmse_mean"][:22], C_PURPLE, "-."),
        ("Unit+Correct", fc7["hybrid_unit_correct"]["rmse_mean"][:22], C_NAVY, "-"),
        ("RadioWNet S2", fc7["radiounet_secondU"]["rmse_mean"][:22], C_TEAL, ":"),
    ]
    for lbl, vals, col, ls in curve_defs:
        ax1.plot(bins, vals, color=col, ls=ls, lw=1.35, label=lbl)
    ax1.axvline(47.0, color=C_RED, ls=":", lw=1.0)
    ax1.annotate(
        "RF radius\n= 47 px", xy=(47, 5.8), xytext=(64, 5.2),
        fontsize=5.6, fontweight="bold", color=C_RED,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75),
    )
    ax1.set_xlim(0, 220); ax1.set_ylim(1.0, 13.0)
    ax1.set_xlabel("Pixel Distance to Tx (px)")
    ax1.set_ylabel("Outdoor Test RMSE (dB)")
    ax1.set_title("(b) 10-px RF Cliff Profile", fontsize=7.8, pad=5)
    ax1.legend(
        frameon=True, framealpha=0.96, facecolor="white", edgecolor="#CBD5E0",
        loc="upper right", fontsize=4.9, borderpad=0.20, labelspacing=0.16,
    )
    ax1.grid(ls="--", alpha=0.35, lw=0.6)

    # Panel (c): Distance-Controlled Border Penalty (legend parked cleanly above all data points!)
    ax2 = fig.add_subplot(gs[0, 2])
    dcb = d7["m8_m9_spatial_and_levie"]["distance_controlled_border_rmse"]
    bands = ["0-50px", "50-100px", "100-150px", "150-200px"]
    blbls = ["0\u201350", "50\u2013100", "100\u2013150", "150\u2013200"]
    xb = np.arange(len(bands))
    for gid, lbl, col, mk, ls in [
        ("hybrid_byte_buggy", "Byte+Buggy", C_RED, "o", "-"),
        ("hybrid_unit_buggy", "Unit+Buggy", C_ORANGE, "s", "--"),
        ("hybrid_2dpe_unit_zero", "2D-PE (Zero)", C_PURPLE, "^", "-."),
        ("hybrid_unit_correct", "Unit+Correct", C_NAVY, "D", "-"),
        ("radiounet_secondU", "RadioWNet S2", C_TEAL, "v", ":"),
    ]:
        ys_v = [dcb[gid][b]["Q1_minus_Q4"] for b in bands]
        ax2.plot(xb, ys_v, color=col, marker=mk, ls=ls, markersize=3.8, lw=1.25, label=lbl)
    ax2.axhline(0.0, color="#222", ls=":", lw=0.8)
    ax2.set_xticks(xb); ax2.set_xticklabels(blbls, fontsize=6.0)
    ax2.set_xlabel("Controlled Pixel-to-Tx Band (px)")
    ax2.set_ylabel("Border Penalty Q1 \u2212 Q4 (dB)")
    # Generous headroom above max y=0.88 so 2-column legend NEVER touches any marker or line!
    ax2.set_ylim(-0.12, 1.38)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_title("(c) Distance-Controlled Border", fontsize=7.8, pad=5)
    ax2.legend(
        frameon=True, framealpha=1.0, facecolor="white", edgecolor="#CBD5E0",
        loc="upper center", ncol=2, fontsize=4.55,
        borderpad=0.22, labelspacing=0.20, columnspacing=0.65, handlelength=1.3, handletextpad=0.35,
    )
    ax2.grid(ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig5_spatial_paired_strata")


# ---------------------------------------------------------------------------
# Figure 6: Pre-Specified Deterministic Qualitative Scenes (Seed 42)
# ---------------------------------------------------------------------------
def make_fig6(qual_npz: dict, qual_meta: dict) -> None:
    scenes = [
        ("median_case", "Median-RMSE Scene (Map 456, Tx 41)"),
        ("dense_nlos_case", "Dense-Urban NLOS Scene (Map 53, Tx 34)"),
    ]
    cols_spec = [
        ("gt", "Ground Truth\n(DPM)"),
        ("hybrid_unit_zero", "Hybrid Zero\n(No-PE)"),
        ("hybrid_byte_buggy", "Hybrid\nByte+Buggy"),
        ("hybrid_unit_buggy", "Hybrid\nUnit+Buggy"),
        ("hybrid_2dpe_unit_zero", "Hybrid+2D-PE\nZero (0-prm)"),
        ("hybrid_unit_correct", "Hybrid\nUnit+Correct"),
        ("radiounet_secondU", "RadioWNet\nS2 (2ch)"),
    ]
    fig = plt.figure(figsize=(7.16, 4.86))
    gs = GridSpec(
        5, 8, figure=fig,
        width_ratios=[1, 1, 1, 1, 1, 1, 1, 0.09],
        height_ratios=[1, 1, 0.24, 1, 1],
        wspace=0.05, hspace=0.14,
    )

    im_gain = im_err = None
    ax_geom_bottom = None
    row_pairs = [(0, 1), (3, 4)]
    for s_idx, (skey, stitle) in enumerate(scenes):
        r_top, r_bot = row_pairs[s_idx]
        gt = qual_npz[f"{skey}__gt_dpm"]
        bld = qual_npz[f"{skey}__building"] > 127
        los = qual_npz[f"{skey}__los_mask"]
        r_tx, c_tx = [int(v) for v in qual_npz[f"{skey}__tx_coord"]]

        for c_idx, (mkey, mtitle) in enumerate(cols_spec):
            ax_t = fig.add_subplot(gs[r_top, c_idx])
            arr = gt if mkey == "gt" else np.clip(qual_npz[f"{skey}__pred__{mkey}"], 0.0, 1.0)
            im_gain = ax_t.imshow(arr, cmap="inferno", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax_t.scatter([c_tx], [r_tx], s=12, c="#00FFFF", edgecolors="black", linewidths=0.4, zorder=5)
            ax_t.set_xticks([]); ax_t.set_yticks([])
            if s_idx == 0:
                ax_t.set_title(mtitle, fontsize=5.8, pad=4)
            if c_idx == 0:
                ax_t.set_ylabel("Pred / GT", fontsize=6.3, fontweight="bold")
                ax_t.text(
                    0.0, 1.12 if s_idx == 1 else 1.34, stitle,
                    transform=ax_t.transAxes,
                    fontsize=7.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom",
                )

            ax_b = fig.add_subplot(gs[r_bot, c_idx])
            if mkey == "gt":
                vis = np.zeros((256, 256, 3), dtype=np.float32)
                vis[bld] = [0.14, 0.20, 0.30]
                vis[(~bld) & los] = [0.97, 0.90, 0.72]
                vis[(~bld) & (~los)] = [0.76, 0.82, 0.89]
                ax_b.imshow(vis, interpolation="nearest")
                ax_b.scatter([c_tx], [r_tx], s=12, c=C_RED, edgecolors="white", linewidths=0.4, zorder=5)
                ax_b.set_ylabel("LOS / |Err|", fontsize=6.3, fontweight="bold")
                if s_idx == 1:
                    ax_geom_bottom = ax_b
            else:
                err_db = np.abs(qual_npz[f"{skey}__pred__{mkey}"] - gt) * 80.0
                rmse_db = float(np.sqrt(np.mean(err_db ** 2)))
                im_err = ax_b.imshow(err_db, cmap="magma", vmin=0.0, vmax=12.0, interpolation="nearest")
                # Crisp high-contrast dark box behind ALL white RMSE overlays (fixes MAJ-19 #4)
                ax_b.text(
                    0.95, 0.06, f"{rmse_db:.2f} dB", transform=ax_b.transAxes, ha="right", va="bottom",
                    fontsize=5.2, fontweight="bold", color="white",
                    bbox=dict(facecolor="black", alpha=0.72, edgecolor="none", pad=1.3),
                )
            ax_b.set_xticks([]); ax_b.set_yticks([])

    # Compact horizontal LOS / NLOS / Bldg / Tx color legend cleanly below leftmost geometry column
    if ax_geom_bottom is not None:
        geom_handles = [
            patches.Patch(facecolor=[0.97, 0.90, 0.72], edgecolor="#666666", linewidth=0.45, label="LOS"),
            patches.Patch(facecolor=[0.76, 0.82, 0.89], edgecolor="#666666", linewidth=0.45, label="NLOS"),
            patches.Patch(facecolor=[0.14, 0.20, 0.30], edgecolor="#222222", linewidth=0.45, label="Bldg"),
            mpl.lines.Line2D([], [], marker="o", linestyle="none", markersize=4.2,
                             markerfacecolor=C_RED, markeredgecolor="white", markeredgewidth=0.5, label="Tx"),
        ]
        ax_geom_bottom.legend(
            handles=geom_handles, loc="upper left", bbox_to_anchor=(0.0, -0.07),
            ncol=4, frameon=True, framealpha=0.96, facecolor="white", edgecolor="#CBD5E0",
            fontsize=5.4, handlelength=0.95, handletextpad=0.35, columnspacing=0.80, borderpad=0.28,
        )

    cax1 = fig.add_subplot(gs[0, 7])
    cb1 = fig.colorbar(im_gain, cax=cax1); cb1.set_label("Norm. Gain", fontsize=6.0); cb1.ax.tick_params(labelsize=5.5)
    cax2 = fig.add_subplot(gs[1, 7])
    cb2 = fig.colorbar(im_err, cax=cax2); cb2.set_ticks([0, 3, 6, 9, 12]); cb2.set_label("|Error| (dB)", fontsize=6.0); cb2.ax.tick_params(labelsize=5.5)
    cax3 = fig.add_subplot(gs[3, 7])
    cb3 = fig.colorbar(im_gain, cax=cax3); cb3.set_label("Norm. Gain", fontsize=6.0); cb3.ax.tick_params(labelsize=5.5)
    cax4 = fig.add_subplot(gs[4, 7])
    cb4 = fig.colorbar(im_err, cax=cax4); cb4.set_ticks([0, 3, 6, 9, 12]); cb4.set_label("|Error| (dB)", fontsize=6.0); cb4.ax.tick_params(labelsize=5.5)

    _save(fig, "fig6_qualitative_comparison")


# ---------------------------------------------------------------------------
# Figure 7: Cross-Simulator Zero-Shot Generalization (DPM -> carsDPM & IRT2, n=3 matched seeds)
# ---------------------------------------------------------------------------
def make_fig7(d3b: dict, d8: dict) -> None:
    res3 = d3b["results"]
    res5 = d8["phase5_eval"]

    def _get(src, gid, dom, st="all"):
        d = (res3 if src == 3 else res5)[gid]["summary"][dom][st]
        return d["rmse_mean"], d["rmse_std"]

    fig = plt.figure(figsize=(7.16, 2.88))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.46, 1.10], wspace=0.25)

    models = [
        ("Hyb Byte+Bug.", 3, "hybrid_byte_buggy"),
        ("Hyb Unit+Bug.", 3, "hybrid_unit_buggy"),
        ("Hyb Zero", 3, "hybrid_unit_zero"),
        ("Hyb Q/K-PE", 5, "p5_2dpe_qk_unit_zero"),
        ("Hyb CoordConv", 5, "p5_coordconv_4ch"),
        ("Hyb Byte-Bal.", 5, "p5_byte_balanced_correct"),
        ("Hyb Unit+Cor.", 3, "hybrid_unit_correct"),
        ("Hyb Log-Dist", 5, "p5_unit_logdist"),
        ("RadioWNet S1 3ch", 5, "p5_radiounet_3ch_correct"),
        ("RadioWNet S2 2ch", 3, "radiounet_secondU"),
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
        ax0.bar(
            xs + (j - 1) * bw, vals, yerr=errs, width=bw, color=col,
            edgecolor="#222", lw=0.45, capsize=1.5, label=lbl,
        )
    ax0.set_xticks(xs)
    ax0.set_xticklabels([l for l, _, _ in models], fontsize=5.6, rotation=30, ha="right", rotation_mode="anchor")
    ax0.set_ylim(0, 8.2)
    ax0.set_ylabel("Test RMSE (dB, All-Pixel)")
    ax0.set_title("(a) Zero-Shot Transfer (n=3 matched seeds)", fontsize=7.5, pad=5)
    ax0.legend(frameon=True, framealpha=0.92, loc="upper right", fontsize=5.6)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    # Panel (b): IRT2 LOS vs NLOS with mean +/- SD error bars (fixes MAJ-19 #3)
    ax1 = fig.add_subplot(gs[0, 1])
    sub = [
        ("Byte+Bug.", 3, "hybrid_byte_buggy"),
        ("Q/K-PE", 5, "p5_2dpe_qk_unit_zero"),
        ("CoordConv", 5, "p5_coordconv_4ch"),
        ("Unit+Cor.", 3, "hybrid_unit_correct"),
        ("RadioWNet S1 3ch", 5, "p5_radiounet_3ch_correct"),
        ("RadioWNet S2 2ch", 3, "radiounet_secondU"),
    ]
    x1 = np.arange(len(sub))
    bw2 = 0.32
    gap = 0.030  # crisp visual gap separating green LOS and red NLOS bars
    los_x = x1 - bw2 / 2 - gap
    nlos_x = x1 + bw2 / 2 + gap
    los_v = [_get(src, gid, "irt2", "los")[0] for _, src, gid in sub]
    los_e = [_get(src, gid, "irt2", "los")[1] for _, src, gid in sub]
    nlos_v = [_get(src, gid, "irt2", "nlos")[0] for _, src, gid in sub]
    nlos_e = [_get(src, gid, "irt2", "nlos")[1] for _, src, gid in sub]

    ax1.bar(
        los_x, los_v, yerr=los_e, width=bw2, color=C_TEAL,
        edgecolor="#222", lw=0.45, capsize=1.8, error_kw=dict(lw=0.75), label="IRT2 LOS",
    )
    ax1.bar(
        nlos_x, nlos_v, yerr=nlos_e, width=bw2, color=C_RED,
        edgecolor="#222", lw=0.45, capsize=1.8, error_kw=dict(lw=0.75), label="IRT2 NLOS",
    )
    # Place every numeric label strictly ABOVE bar + errorbar cap; green right-aligned strictly left of red bar!
    for i, (lv, le, nv, ne) in enumerate(zip(los_v, los_e, nlos_v, nlos_e)):
        ax1.text(
            i - gap, lv + le + 0.13, f"{lv:.2f}",
            ha="right", va="bottom", fontsize=4.65, color=C_TEAL, fontweight="bold",
        )
        ax1.text(
            nlos_x[i], nv + ne + 0.13, f"{nv:.2f}",
            ha="center", va="bottom", fontsize=4.65, color=C_RED, fontweight="bold",
        )
    ax1.set_xlim(-0.58, len(sub) - 0.44)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l for l, _, _ in sub], fontsize=5.6, rotation=28, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0, 7.6)
    ax1.set_ylabel("Zero-Shot IRT2 RMSE (dB)")
    ax1.set_title("(b) IRT2 LOS vs. NLOS (n=3, mean \u00b1 SD)", fontsize=7.5, pad=5)
    ax1.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.7)
    ax1.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    _save(fig, "fig7_cross_simulator_transfer")


# ---------------------------------------------------------------------------
# Figure 8: Wall-Free 3-px GT Violations (>1q Non-Flat) + LOS-Gated Control & Unified FP32 Gradient Probe
# ---------------------------------------------------------------------------
def make_fig8(d12: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.72))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.14, 1.18], wspace=0.43)

    # Panel (a): Pure 3-pixel wall-free non-flat >1q (0.392 dB/px) GT violations from d12 Block 1 (fixes CRIT-04)
    ax0 = fig.add_subplot(gs[0, 0])
    gt_b1 = d12["block1_gt_monotonicity_and_raycast"]["gt_monotonicity"]
    cats = ["Out.\n(>1q)", "NLOS\n(>1q)", "LOS\nEdge\n(>1q)", "NLOS\nEdge\n(>1q)"]
    xs = np.arange(len(cats))
    bw = 0.25
    for j, (ds_k, col, lbl) in enumerate([
        ("test_DPM", C_NAVY, "GT DPM"),
        ("test_IRT2", C_ORANGE, "GT IRT2"),
        ("test_carsDPM", C_CYAN, "GT carsDPM"),
    ]):
        g = gt_b1[ds_k]["modes"]["pure3_same_stratum"]
        vals = [
            100.0 * g["outdoor_all"]["viol_gt1q_nonflat"],
            100.0 * g["nlos"]["viol_gt1q_nonflat"],
            100.0 * g["los_near_edge"]["viol_gt1q_nonflat"],
            100.0 * g["nlos_near_edge"]["viol_gt1q_nonflat"],
        ]
        ax0.bar(xs + (j - 1) * bw, vals, width=bw, color=col, edgecolor="#222", lw=0.45, label=lbl)
    ax0.set_xticks(xs); ax0.set_xticklabels(cats, fontsize=5.5)
    ax0.set_ylim(0, 23.0)
    ax0.set_yticks([0, 5, 10, 15, 20])
    ax0.set_ylabel("Non-Flat Viol. > 1 Quant. (%)")
    ax0.set_title("(a) Wall-Free GT Viol. (>1q)", fontsize=7.6, pad=5)
    ax0.legend(frameon=False, loc="upper left", fontsize=5.5)
    ax0.grid(axis="y", ls="--", alpha=0.35, lw=0.6)

    # Panel (b): LOS-Gated Control across LOS / NLOS / Wall Edge (1-3px), strict-FP32 mean +/- SD from d12 Block 4
    ax1 = fig.add_subplot(gs[0, 1])
    ev4 = d12["block4_unified_table9"]["eval_strict_fp32"]
    settings = ["lam0", "lam0p003", "lam0p03", "lam0p3_uncond", "lam0p3_los_gated"]
    x_labels = ["0", "0.003", "0.03", "0.3\nUnc.", "0.3\nLOS"]
    xl = np.arange(len(x_labels))
    leg_b_handles = []
    for sk, col, mk, lbl in [
        ("los", C_TEAL, "o", "LOS"),
        ("nlos", C_RED, "^", "NLOS"),
        ("edge_1_3px", C_PURPLE, "s", "Wall Edge (1\u20133px)"),
    ]:
        mu = [float(ev4[g]["summary"]["dpm"][sk]["rmse_mean"]) for g in settings]
        sd = [float(ev4[g]["summary"]["dpm"][sk]["rmse_sd"]) for g in settings]
        ax1.errorbar(xl[:4], mu[:4], yerr=sd[:4], color=col, marker=mk, markersize=4.2, capsize=2.2, lw=1.35)
        ax1.errorbar([4], [mu[4]], yerr=[sd[4]], color=col, marker=mk, markersize=5.4, capsize=2.5, lw=1.5, mfc="white", mew=1.3)
        ax1.plot([3, 4], [mu[3], mu[4]], color=col, ls="--", lw=0.9, alpha=0.75)
        leg_b_handles.append(
            mpl.lines.Line2D([], [], color=col, marker=mk, markersize=4.2, lw=1.35, label=lbl)
        )
    ax1.axvline(3.5, color=C_GRAY, ls=":", lw=0.8, zorder=1)
    edge_mit = float(ev4["lam0p3_los_gated"]["summary"]["dpm"]["edge_1_3px"]["rmse_mean"])
    edge_unc = float(ev4["lam0p3_uncond"]["summary"]["dpm"]["edge_1_3px"]["rmse_mean"])
    ax1.annotate(
        f"Mitigated\n(\u2212{abs(edge_mit - edge_unc):.2f} dB)",
        xy=(4.0, edge_mit + 0.08), xytext=(3.82, 2.75),
        ha="center", fontsize=5.35, fontweight="bold", color=C_PURPLE,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.8),
        zorder=6,
    )
    ax1.set_xticks(xl); ax1.set_xticklabels(x_labels, fontsize=5.9)
    ax1.set_xlabel(r"Regularizer $\lambda$ & Gating")
    ax1.set_ylabel("DPM Test RMSE (dB)")
    ax1.set_ylim(1.22, 3.12)
    ax1.set_title("(b) LOS-Gated Control", fontsize=7.6, pad=5)
    ax1.legend(
        handles=leg_b_handles,
        frameon=True, framealpha=1.0, facecolor="white", edgecolor="#CBD5E0",
        loc="upper left", fontsize=5.0, borderpad=0.30, labelspacing=0.26, handlelength=1.4,
    )
    ax1.grid(ls="--", alpha=0.35, lw=0.6)

    # Panel (c): Unified 100-Map Strided Strict-FP32 Gradient Probe from d12 Block 4 (fixes MAJ-03 & MAJ-19 #2)
    ax2 = fig.add_subplot(gs[0, 2])
    gp = d12["block4_unified_table9"]["unified_grad_probe_bs15_17batches_255samples"]
    g_ratio = [100.0 * float(gp[g]["grad_ratio_of_means_mean"]) for g in settings]
    cos_m = [float(gp[g]["grad_cos_mean"]) for g in settings]
    cos_s = [float(gp[g]["grad_cos_sd"]) for g in settings]

    ax2.bar(
        xl[:4], g_ratio[:4], width=0.52, color=C_BLUE, alpha=0.36, edgecolor="#222", lw=0.65,
    )
    ax2.bar(
        [xl[4]], [g_ratio[4]], width=0.52, color=C_TEAL, alpha=0.42, edgecolor="#222", lw=0.65,
    )
    # Stop vertical dotted separator strictly below the legend box (y=0..38) so it NEVER touches the legend!
    ax2.plot([3.5, 3.5], [0.0, 38.0], color=C_GRAY, ls=":", lw=0.8, zorder=1)
    ax2.set_ylabel(r"$\|\nabla \lambda R\|/\|\nabla \mathrm{MSE}\|$ (%)", color=C_NAVY)
    ax2.tick_params(axis="y", labelcolor=C_NAVY)
    ax2.set_ylim(0, 56)
    ax2.set_xticks(xl); ax2.set_xticklabels(x_labels, fontsize=5.9)
    ax2.set_xlabel(r"Regularizer $\lambda$ & Gating")
    ax2.set_title("(c) Prior Grad. Norm & Cosine", fontsize=7.6, pad=5)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.errorbar(
        xl[:4], cos_m[:4], yerr=cos_s[:4], color=C_RED, marker="o", markersize=4.3, capsize=2.2, lw=1.4,
    )
    ax2r.errorbar(
        [xl[4]], [cos_m[4]], yerr=[cos_s[4]], color=C_TEAL, marker="D", markersize=4.8, capsize=2.2, lw=1.4,
        linestyle="none",
    )
    ax2r.axhline(0.0, color=C_RED, ls=":", lw=0.85)
    ax2r.set_ylabel(r"$\cos(\nabla\mathrm{MSE}, \nabla R)$", color=C_RED)
    ax2r.tick_params(axis="y", labelcolor=C_RED)
    ax2r.set_ylim(-0.42, 0.88)

    leg_c_handles = [
        patches.Patch(facecolor=C_BLUE, alpha=0.42, edgecolor="#222", lw=0.6, label="Ratio: Unc."),
        patches.Patch(facecolor=C_TEAL, alpha=0.48, edgecolor="#222", lw=0.6, label="Ratio: 0.3 LOS"),
        mpl.lines.Line2D([], [], color=C_RED, marker="o", markersize=4.0, lw=1.35, label="Cos: Unc."),
        mpl.lines.Line2D([], [], color=C_TEAL, marker="D", markersize=4.2, lw=0.0, label="Cos: 0.3 LOS"),
    ]
    leg_c = ax2r.legend(
        handles=leg_c_handles, loc="upper left", ncol=2,
        frameon=True, framealpha=1.0, facecolor="white", edgecolor="#CBD5E0",
        fontsize=4.65, borderpad=0.30, labelspacing=0.34, columnspacing=0.85, handlelength=1.15, handletextpad=0.40,
    )
    leg_c.set_zorder(10)

    _save(fig, "fig8_radial_prior_physics")


def _missing_paths(paths: List[Path]) -> List[Path]:
    return [p for p in paths if not p.is_file()]


def _fig4_required_histories() -> List[Path]:
    return [
        *(P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}/history.csv" for s in (42, 123, 3407)),
        *(P_EXP / f"factorial/unit_buggy/seed_{s}/history.csv" for s in (42, 123, 3407)),
        *(P5_ROOT / f"m3_pe_mechanism/hybrid_2dpe_qk__unit_zero/seed_{s}/history.csv" for s in (42, 123, 3407)),
        *(P5_ROOT / f"m3_pe_mechanism/hybrid_coordconv__4ch/seed_{s}/history.csv" for s in (42, 123, 3407)),
        *(P_EXP / f"factorial/unit_correct/seed_{s}/history.csv" for s in (42, 123, 3407)),
    ]


def _fig5_required_samples() -> List[Path]:
    paths: List[Path] = []
    for cell in ("byte_buggy", "unit_correct", "unit_zero", "2dpe_zero"):
        for s in (42, 123, 3407, 7, 2024):
            if s in (7, 2024):
                p = P5_ROOT / (
                    f"m5_seeds_5/hybrid_2dpe__unit_zero/seed_{s}/test_per_sample.csv"
                    if cell == "2dpe_zero"
                    else f"m5_seeds_5/hybrid__{cell}/seed_{s}/test_per_sample.csv"
                )
            elif cell in ("byte_buggy", "unit_correct"):
                p = P_EXP / f"factorial/{cell}/seed_{s}/test_per_sample.csv"
            elif cell == "unit_zero":
                p = P_ACC / f"phase1_zero_distance/factorial/unit_zero/seed_{s}/test_per_sample.csv"
            else:
                p = P_ACC / f"phase4_h100/m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{s}/test_per_sample.csv"
            paths.append(p)
    for s in (42, 123, 3407):
        paths.append(
            P_ACC / f"phase3_radiounet_50x2/factorial/upstream_radiownet_2ch__unit_zero__secondU/seed_{s}/test_per_sample.csv"
        )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate publication-grade manuscript figures (PDF + PNG). "
            "Figures 2, 3, 7, and 8 regenerate purely from archived D1-D12 JSON outputs; "
            "Figures 1 and 6 additionally require qualitative_cases.npz, Figure 4(c) requires "
            "per-run history.csv files, and Figure 5(a) requires per-sample test_per_sample.csv files."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory for generated PDF and PNG figures (default: figures/figs).",
    )
    parser.add_argument(
        "--figures",
        default="all",
        help="Which figures to generate: 'all', 'json-only' (2,3,7,8), or comma-separated IDs e.g. '2,3,7,8'.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with an error if any requested figure is missing optional intermediate .npz/.csv artifacts.",
    )
    return parser.parse_args()


def _parse_figure_selection(spec: str) -> List[int]:
    token = spec.strip().lower()
    if token == "all":
        return [1, 2, 3, 4, 5, 6, 7, 8]
    if token == "json-only":
        return [2, 3, 7, 8]
    selected = []
    for part in token.split(","):
        part = part.strip()
        if not part:
            continue
        fid = int(part)
        if fid not in range(1, 9):
            raise ValueError(f"Figure ID must be in 1..8, got {fid}")
        if fid not in selected:
            selected.append(fid)
    return selected


def main() -> None:
    global OUT
    args = parse_args()
    OUT = args.out_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    selected = _parse_figure_selection(args.figures)

    d3a = _load_json("d3_csv_and_bootstrap.json")
    d3b = _load_json("d3_d4_regional_and_xsim.json")
    d7 = _load_json("d7_deep_review_diagnostics.json")
    d8 = _load_json("d8_phase5_master_eval.json")
    d10 = _load_json("d10_phase6_noise_eval.json")
    d12 = _load_json("d12_peer_review_remediation.json")

    qual_path = DIAG / "qualitative_cases.npz"
    qual_npz = dict(np.load(str(qual_path))) if qual_path.is_file() else None
    missing_hist = _missing_paths(_fig4_required_histories())
    missing_samp = _missing_paths(_fig5_required_samples())

    generated: List[int] = []
    skipped: List[str] = []

    def _skip_or_raise(fig_id: int, reason: str) -> None:
        msg = f"[SKIP] Figure {fig_id}: {reason}"
        if args.strict:
            raise FileNotFoundError(msg)
        print(msg)
        skipped.append(f"Fig {fig_id} ({reason})")

    for fid in selected:
        if fid == 1:
            if qual_npz is None:
                _skip_or_raise(1, f"missing optional {qual_path.relative_to(ROOT).as_posix()} (generated by d3_d4_spatial_and_xsim.py from RadioMapSeer + checkpoints)")
            else:
                make_fig1(qual_npz)
                generated.append(1)
        elif fid == 2:
            make_fig2(d3a, d8, d12)
            generated.append(2)
        elif fid == 3:
            make_fig3(d10, d3a, d12)
            generated.append(3)
        elif fid == 4:
            if missing_hist:
                _skip_or_raise(4, f"missing {len(missing_hist)}/15 optional per-run history.csv files for Panel (c)")
            else:
                make_fig4(d3a, d8, d12)
                generated.append(4)
        elif fid == 5:
            if missing_samp:
                _skip_or_raise(5, f"missing {len(missing_samp)}/23 optional per-sample test_per_sample.csv files for Panel (a)")
            else:
                make_fig5(d7, d8)
                generated.append(5)
        elif fid == 6:
            if qual_npz is None:
                _skip_or_raise(6, f"missing optional {qual_path.relative_to(ROOT).as_posix()} (generated by d3_d4_spatial_and_xsim.py from RadioMapSeer + checkpoints)")
            else:
                make_fig6(qual_npz, d3b["qualitative_cases"])
                generated.append(6)
        elif fid == 7:
            make_fig7(d3b, d8)
            generated.append(7)
        elif fid == 8:
            make_fig8(d12)
            generated.append(8)

    print(f"[DONE] Generated figures {generated} -> {OUT}")
    if skipped:
        print(f"[INFO] Skipped {len(skipped)} figure(s) needing raw training/checkpoint artifacts: {'; '.join(skipped)}")


if __name__ == "__main__":
    main()
