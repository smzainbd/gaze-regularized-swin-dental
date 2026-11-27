"""
CPU-Only Publication Figure Generator for JIIM Round-1 Revision
(review_1/code/r1_figures.py).

Design invariant: ZERO torch import (runs cleanly on any CPU machine with only
matplotlib, numpy, pandas, and standard library). Saves 300 DPI PNG + PDF
figures strictly under review_1/result/figures/.

Generates:
  1. fig_r1_kl_curves.{png,pdf} (R2.4a):
       Per-epoch train_kl & val_kl trajectories across lambda in {0, 0.05, 0.2, 1.0, 5.0}
       (5-fold mean +/- 1 SD ribbon, seed=42, warmup boundary marked at epoch 8).
  2. fig_r1_lambda_dose_response.{png,pdf} (R2.4c / R1.2):
       3-panel dose-response vs. lambda: (A) best-epoch train/val KL,
       (B) train vs. test attention-gaze alignment (NSS & CC),
       (C) CV val AUROC & held-out test ensemble AUROC [95% bootstrap CI].
  3. fig_r1_fig1_architecture_fixed.{png,pdf} (QA fix for JDIM-D-26-03923.pdf p.30):
       Clean two-stage Swin-T + LoRA + U-Net Decoder + Blended Head schematic
       eliminating the Eq.(1) text-overlap / right-border collision.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


# Consistent colorblind-safe Okabe-Ito inspired palette
LAMBDA_STYLE: Dict[float, Tuple[str, str, str]] = {
    0.0: ("#64748B", "--", r"$\lambda_{\max}=0$ (Ablation)"),
    0.05: ("#0F766E", "-", r"$\lambda_{\max}=0.05$ (Confirmatory)"),
    0.2: ("#2563EB", "-", r"$\lambda_{\max}=0.2$"),
    1.0: ("#D97706", "-", r"$\lambda_{\max}=1.0$"),
    5.0: ("#DC2626", "-", r"$\lambda_{\max}=5.0$"),
}


def _format_lambda_tag(lam: float) -> str:
    if abs(lam) < 1e-12:
        return "ablation"
    if abs(lam - 0.05) < 1e-12:
        return "gaze"
    return "lam" + f"{lam:g}".replace(".", "p")


def _apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def _save_fig(fig: plt.Figure, out_dir: str, stem: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{stem}.png")
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# Figure 1 (R2.4a): Per-Epoch Train & Validation KL Curves
# ---------------------------------------------------------------------------

def plot_kl_curves(
    result_dir: str,
    lambdas: Sequence[float] = (0.0, 0.05, 0.2, 1.0, 5.0),
    seed: int = 42,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    warmup_epochs: int = 8,
) -> Tuple[str, str]:
    """Plot 5-fold mean +/- SD train_kl and val_kl trajectories across epochs."""
    _apply_pub_style()
    history_dir = os.path.join(result_dir, "histories")
    figure_dir = os.path.join(result_dir, "figures")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    panel_meta = [
        (axes[0], "train_kl", "A. Training Gaze KL Divergence"),
        (axes[1], "val_kl", "B. Validation Gaze KL Divergence"),
    ]

    any_plotted = False
    for lam in lambdas:
        tag = _format_lambda_tag(float(lam))
        color, ls, label = LAMBDA_STYLE.get(
            float(lam), ("#334155", "-", rf"$\lambda_{{\max}}={lam:g}$")
        )
        fold_series: Dict[str, Dict[int, List[float]]] = {"train_kl": {}, "val_kl": {}}

        for fold in folds:
            h_path = os.path.join(history_dir, f"r1_cv_{tag}_s{seed}_f{fold}_history.json")
            if not os.path.isfile(h_path):
                continue
            with open(h_path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            for rec in hist:
                ep = int(rec.get("epoch", -1))
                if ep < 0:
                    continue
                for key in ("train_kl", "val_kl"):
                    val = rec.get(key)
                    if val is not None and np.isfinite(val):
                        fold_series[key].setdefault(ep, []).append(float(val))

        for ax, key, _ in panel_meta:
            eps = sorted(fold_series[key].keys())
            if not eps:
                continue
            any_plotted = True
            means = np.array([np.mean(fold_series[key][e]) for e in eps], dtype=float)
            sds = np.array(
                [np.std(fold_series[key][e], ddof=1) if len(fold_series[key][e]) > 1 else 0.0 for e in eps],
                dtype=float,
            )
            ax.plot(eps, means, color=color, linestyle=ls, linewidth=2.0, label=label)
            ax.fill_between(eps, means - sds, means + sds, color=color, alpha=0.14, linewidth=0)

    if not any_plotted:
        plt.close(fig)
        raise FileNotFoundError(
            f"No completed history JSON files found in {history_dir} for seed={seed}."
        )

    for ax, _, title in panel_meta:
        ax.axvline(warmup_epochs - 1, color="#475569", linestyle=":", linewidth=1.2)
        ax.text(
            warmup_epochs - 0.6,
            0.96,
            f"Warmup ends (E{warmup_epochs - 1})",
            transform=ax.get_xaxis_transform(),
            fontsize=8,
            color="#475569",
            va="top",
        )
        ax.set_title(title, pad=8)
        ax.set_xlabel("Stage-2 Training Epoch")
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel(r"Sample-Weighted $D_{\mathrm{KL}}(g \,\|\, a)$ (nats)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(labels), 5),
        frameon=False,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return _save_fig(fig, figure_dir, "fig_r1_kl_curves")


# ---------------------------------------------------------------------------
# Figure 2 (R2.4c / R1.2): Lambda-Sweep Dose-Response Plot
# ---------------------------------------------------------------------------

def plot_lambda_dose_response(result_dir: str) -> Tuple[str, str]:
    """
    3-panel dose-response figure reading r1_table4_uniform.csv and
    r1_manipulation_nss_cc.csv from review_1/result/tables/.
    """
    _apply_pub_style()
    table_dir = os.path.join(result_dir, "tables")
    figure_dir = os.path.join(result_dir, "figures")

    t4_path = os.path.join(table_dir, "r1_table4_uniform.csv")
    nss_path = os.path.join(table_dir, "r1_manipulation_nss_cc.csv")
    if not os.path.isfile(t4_path):
        raise FileNotFoundError(f"Missing {t4_path}; run r1_eval_audit.py first.")
    if not os.path.isfile(nss_path):
        raise FileNotFoundError(f"Missing {nss_path}; run r1_eval_audit.py first.")

    df_t4 = pd.read_csv(t4_path)
    df_t4 = df_t4[df_t4["gaze_lambda_max"].notna()].sort_values("gaze_lambda_max").reset_index(drop=True)
    df_nss = pd.read_csv(nss_path).sort_values("gaze_lambda_max").reset_index(drop=True)

    x_idx = np.arange(len(df_t4))
    x_labels = [f"{v:g}" for v in df_t4["gaze_lambda_max"].values]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel A: Train & Val KL at Best Checkpoint
    ax = axes[0]
    ax.errorbar(
        x_idx - 0.06,
        df_t4["train_kl_at_best_mean"],
        yerr=df_t4["train_kl_at_best_std"],
        fmt="o-",
        color="#0F766E",
        capsize=3.5,
        linewidth=1.8,
        label="Train KL (5-fold)",
    )
    ax.errorbar(
        x_idx + 0.06,
        df_t4["val_kl_at_best_mean"],
        yerr=df_t4["val_kl_at_best_std"],
        fmt="s--",
        color="#2563EB",
        capsize=3.5,
        linewidth=1.8,
        label="Val KL (5-fold)",
    )
    ax.set_title("A. Regularizer Engagement (KL)")
    ax.set_ylabel(r"$D_{\mathrm{KL}}(g \,\|\, a)$ (nats)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel(r"Gaze Weight $\lambda_{\max}$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="best")

    # Panel B: Train vs. Test NSS & CC
    ax = axes[1]
    x_nss = np.arange(len(df_nss))
    ax.errorbar(
        x_nss - 0.08,
        df_nss["train_nss_mean"],
        yerr=df_nss["train_nss_std"],
        fmt="o-",
        color="#0F766E",
        capsize=3.5,
        linewidth=1.8,
        label="Train NSS",
    )
    ax.errorbar(
        x_nss + 0.08,
        df_nss["test_nss_mean"],
        yerr=df_nss["test_nss_std"],
        fmt="o--",
        color="#14B8A6",
        capsize=3.5,
        linewidth=1.6,
        label="Test NSS",
    )
    ax.errorbar(
        x_nss - 0.04,
        df_nss["train_cc_mean"],
        yerr=df_nss["train_cc_std"],
        fmt="s-",
        color="#D97706",
        capsize=3.5,
        linewidth=1.8,
        label="Train CC",
    )
    ax.errorbar(
        x_nss + 0.04,
        df_nss["test_cc_mean"],
        yerr=df_nss["test_cc_std"],
        fmt="s--",
        color="#F59E0B",
        capsize=3.5,
        linewidth=1.6,
        label="Test CC",
    )
    ax.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.set_title("B. Attention–Gaze Alignment")
    ax.set_ylabel("NSS / Pearson CC")
    ax.set_xticks(x_nss)
    ax.set_xticklabels([f"{v:g}" for v in df_nss["gaze_lambda_max"].values])
    ax.set_xlabel(r"Gaze Weight $\lambda_{\max}$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="best", ncol=2)

    # Panel C: CV Val AUROC & Held-Out Test Ensemble AUROC
    ax = axes[2]
    ax.errorbar(
        x_idx - 0.07,
        df_t4["cv_val_auroc_mean"],
        yerr=df_t4["cv_val_auroc_std"],
        fmt="o-",
        color="#334155",
        capsize=3.5,
        linewidth=1.8,
        label="CV Val AUROC (mean ± SD)",
    )
    test_est = df_t4["test_ens_auroc"].values
    test_err_lo = np.maximum(0.0, test_est - df_t4["test_ens_ci_low"].values)
    test_err_hi = np.maximum(0.0, df_t4["test_ens_ci_high"].values - test_est)
    ax.errorbar(
        x_idx + 0.07,
        test_est,
        yerr=[test_err_lo, test_err_hi],
        fmt="D-",
        color="#DC2626",
        capsize=3.5,
        linewidth=1.8,
        label="Test Ensemble AUROC [95% CI]",
    )
    ax.axhline(0.5, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.set_title("C. Lesion Detection AUROC")
    ax.set_ylabel("AUROC")
    ymin = min(0.45, float(np.nanmin(df_t4["test_ens_ci_low"].values)) - 0.04)
    ymax = max(0.85, float(np.nanmax(df_t4["test_ens_ci_high"].values)) + 0.04)
    ax.set_ylim(max(0.0, ymin), min(1.0, ymax))
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel(r"Gaze Weight $\lambda_{\max}$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    return _save_fig(fig, figure_dir, "fig_r1_lambda_dose_response")


# ---------------------------------------------------------------------------
# Figure 3 (QA Fix for Page 30 Figure 1): Clean Architecture Schematic
# ---------------------------------------------------------------------------

def plot_fixed_figure1_architecture(result_dir: str) -> Tuple[str, str]:
    """
    Generate clean, non-overlapping Figure 1 architecture diagram fixing the
    Eq.(1) text-collision / right-border overflow caught in JDIM-D-26-03923.pdf.
    """
    _apply_pub_style()
    figure_dir = os.path.join(result_dir, "figures")

    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 6.8)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str,
        fc: str,
        ec: str,
        title_size: float = 9.5,
        sub_size: float = 8.0,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.10,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="#0F172A",
        )
        if subtitle:
            ax.text(
                x + w / 2.0,
                y + h * 0.28,
                subtitle,
                ha="center",
                va="center",
                fontsize=sub_size,
                color="#334155",
            )

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155", ls: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, linestyle=ls, shrinkA=2, shrinkB=2),
        )

    # Banner title
    ax.text(
        7.0,
        6.45,
        "Two-Stage Gaze-Regularized LoRA Swin-T Architecture & Loss Coupling",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    # Input radiograph
    draw_box(
        0.3, 2.75, 2.1, 1.3,
        "Panoramic OPG",
        "224×224×3 Input\n(Stage 1: OralXrays-91\nStage 2: Tufts TDD)",
        fc="#F1F5F9", ec="#475569",
    )

    # Backbone: Frozen Swin-T + LoRA
    draw_box(
        3.0, 2.55, 2.9, 1.7,
        "Swin-Tiny Backbone",
        "Frozen weights + LoRA\n(q_proj, v_proj; r=8, α=16)\nMulti-scale features f₁–f₄",
        fc="#E0F2FE", ec="#0284C7",
    )
    draw_arrow(2.5, 3.4, 2.9, 3.4)

    # Upper branch: Global Classification Head
    draw_box(
        6.7, 4.45, 2.8, 1.25,
        "Global Cls Head",
        "MeanPool(f₄: 7×7×768)\nLN → MLP → z_glob",
        fc="#DCFCE7", ec="#16A34A",
    )
    draw_arrow(6.0, 3.85, 6.62, 4.95)

    # Middle branch: Spatial U-Net Decoder + MIL Max-Pool
    draw_box(
        6.7, 2.65, 2.8, 1.35,
        "Spatial U-Net Decoder",
        "Skip-fused f₁–f₄ → 224×224\nAux BCE+Dice (w=0.10)\nMIL: max s(h,w)",
        fc="#FEF3C7", ec="#D97706",
    )
    draw_arrow(6.0, 3.4, 6.62, 3.35)

    # Lower branch: Gaze KL Regularizer (Stage-2 only)
    draw_box(
        6.7, 0.65, 3.2, 1.45,
        "Final-Stage Attention KL",
        "Last-block 7×7 attn → 48×48\nD_KL(g_expert || a) × λ(t)\n(Warmup 8 ep; λ_max ∈ {0..5})",
        fc="#FCE7F3", ec="#DB2777",
    )
    draw_arrow(5.2, 2.45, 6.62, 1.38, color="#DB2777", ls="--")

    # Expert Gaze Map input to KL box
    draw_box(
        2.9, 0.72, 2.8, 1.15,
        "Expert Gaze Map (TDD)",
        "Single radiologist (48×48)\nBilinear normalized density g",
        fc="#FDF2F8", ec="#BE185D",
    )
    draw_arrow(5.8, 1.3, 6.62, 1.3, color="#BE185D")

    # Right-hand Blended Output Box (placed cleanly inside x=[10.3, 13.7], zero overlap!)
    draw_box(
        10.35, 3.35, 3.3, 1.75,
        "Blended Lesion Logit",
        "Eq. (1): z = z_glob + β·max s(h,w)\nStage 1: β = 0.0\nStage 2: β = 0.5\nLoss: BCE + Pseudo + Aux + λ·KL",
        fc="#EDE9FE", ec="#7C3AED",
    )
    draw_arrow(9.6, 5.05, 10.28, 4.55)
    draw_arrow(9.6, 3.35, 10.28, 3.95)
    draw_arrow(10.0, 1.4, 11.95, 3.25, color="#DB2777", ls="--")

    # Note at bottom explaining architectural decoupling (R2.2)
    ax.text(
        7.0,
        0.18,
        "Note: Gaze KL acts only on final-stage 7×7 self-attention via LoRA gradients; "
        "decision logit z depends on mean-pooled f₄ (z_glob) and decoder max-pool s(h,w).",
        ha="center",
        va="center",
        fontsize=8.2,
        style="italic",
        color="#475569",
    )

    return _save_fig(fig, figure_dir, "fig_r1_fig1_architecture_fixed")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="JIIM Round-1 Revision CPU-Only Figure Generator")
    parser.add_argument(
        "--fig",
        choices=("all", "kl", "dose", "arch"),
        default="all",
        help="Which figure(s) to generate.",
    )
    parser.add_argument(
        "--result-dir",
        default="/content/drive/MyDrive/DENTAL/review_1/result",
        help="Path to review_1/result directory.",
    )
    args = parser.parse_args()

    if args.fig in ("all", "arch"):
        p_png, p_pdf = plot_fixed_figure1_architecture(args.result_dir)
        print(f"[r1_figures] Saved fixed Figure 1: {p_png} / {p_pdf}")
    if args.fig in ("all", "kl"):
        p_png, p_pdf = plot_kl_curves(args.result_dir)
        print(f"[r1_figures] Saved KL curves: {p_png} / {p_pdf}")
    if args.fig in ("all", "dose"):
        p_png, p_pdf = plot_lambda_dose_response(args.result_dir)
        print(f"[r1_figures] Saved lambda dose-response: {p_png} / {p_pdf}")


if __name__ == "__main__":
    main()
