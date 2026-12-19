"""Generate the 3 publication vector PDF figures (Figs. 1-3) directly from results/holdout_12seed.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def build_figures(h: dict, out_dir: Path, fmt: str = "pdf", dpi: int = 300):
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = ("pdf", "png") if fmt == "both" else (fmt,)

    def _save(fig, stem: str):
        for ext in exts:
            if ext == "png":
                fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
            else:
                fig.savefig(out_dir / f"{stem}.pdf")

    # Figure 1: Multi-Step Gauge Invariance + 12-Seed Suite 0 Recovery
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.38))
    g = h["gauge_invariance"]
    g_keys = ["adamw", "lora_pro", "fact_muon", "fact_muon_matched", "base", "fixed_ridge", "gifso_dual"]
    g_lbls = ["AdamW", "LoRA-Pro", "Fact-Muon", "Fact-M.\nMatched", "Base\n(32b)", "Fixed-R.\n(32b)", "GIFSO-Dual\n(64b)"]
    g_vals = [max(g[k]["kappa=100"]["step5"], 1e-16) for k in g_keys]
    colors = ["#7f7f7f", "#9467bd", "#ff7f0e", "#d62728", "#6baed6", "#2171b5", "#08306b"]
    bars = ax1.bar(range(len(g_keys)), g_vals, color=colors, edgecolor="black", linewidth=0.5, width=0.64)
    ax1.set_yscale("log")
    ax1.axhline(1e-8, color="#2ca02c", linestyle="--", linewidth=0.9, label="Strict $10^{-8}$ target")
    ax1.set_xticks(range(len(g_keys)))
    ax1.set_xticklabels(g_lbls, rotation=24, ha="right", fontsize=6.4)
    ax1.set_ylabel("5-Step Gauge Error ($\\kappa{=}100$)")
    ax1.set_title("(a) 5-Step $GL(r)$ Gauge Invariance ($\\beta{=}0.85$)")
    ax1.set_ylim(1e-15, 2e3)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.8)
    for b, v in zip(bars, g_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 2.2, f"{v:.1e}", ha="center", va="bottom", fontsize=5.8)

    s0 = h["suite0"]
    sigmas = ["noise_0.5", "noise_1.5", "noise_3.0"]
    x = np.arange(len(sigmas))
    w = 0.13
    plot_m = [
        ("lora_pro", "LoRA-Pro", "#9467bd"),
        ("adamw", "AdamW", "#7f7f7f"),
        ("fact_muon_matched", "Fact-Muon-M", "#d62728"),
        ("base", "Base (Abl.)", "#6baed6"),
        ("gifso_dual", "GIFSO-Dual", "#2ca02c"),
        ("fixed_ridge", "Fixed-Ridge", "#08306b"),
    ]
    for idx, (k, lbl, col) in enumerate(plot_m):
        means = [s0[s]["results"][k]["mean"] for s in sigmas]
        stds = [s0[s]["results"][k]["std"] for s in sigmas]
        ax2.bar(
            x + (idx - 2.5) * w, means, w, yerr=stds, capsize=1.6, error_kw={"lw": 0.6},
            label=lbl, color=col, edgecolor="black", linewidth=0.45,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["$\\sigma_\\varepsilon{=}0.5$", "$\\sigma_\\varepsilon{=}1.5$", "$\\sigma_\\varepsilon{=}3.0$"])
    ax2.set_ylabel("Rel. Functional Error ($\\downarrow$)")
    ax2.set_ylim(0.0, 0.72)
    ax2.set_title("(b) Rotated Anisotropic Recovery (12 Seeds)")
    ax2.legend(ncol=2, frameon=False, loc="upper left", fontsize=6.6, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(pad=0.6)
    _save(fig, "fig1_suite0_gauge")
    plt.close(fig)

    # Figure 2: Locked 12-Seed NLP Holdout (SST-2 + 4-Task CL)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.38))
    nc = h["nlp_sst2_clean"]["results"]
    nn_ = h["nlp_sst2_noisy20"]["results"]
    m_nlp = ["adamw", "lora_pro", "fact_muon", "fact_muon_matched", "fixed_ridge", "gifso_dual"]
    lbl_nlp = ["AdamW", "LoRA-Pro", "Fact-M.", "Fact-M.\nMatched", "Fixed-\nRidge", "GIFSO-\nDual"]
    x1 = np.arange(len(m_nlp))
    ax1.bar(
        x1 - 0.19, [nc[k]["mean_acc"] * 100 for k in m_nlp], 0.36,
        yerr=[nc[k]["std_acc"] * 100 for k in m_nlp], capsize=1.8, error_kw={"lw": 0.65},
        label="SST-2 Clean", color="#2171b5", edgecolor="black", linewidth=0.45,
    )
    ax1.bar(
        x1 + 0.19, [nn_[k]["mean_acc"] * 100 for k in m_nlp], 0.36,
        yerr=[nn_[k]["std_acc"] * 100 for k in m_nlp], capsize=1.8, error_kw={"lw": 0.65},
        label="SST-2 20% Noise", color="#fdae6b", edgecolor="black", linewidth=0.45,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lbl_nlp, rotation=16, ha="right", fontsize=7.0)
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.set_ylim(67.5, 76.0)
    ax1.set_title("(a) BERT-Tiny GLUE SST-2 (12 Seeds)")
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.8)

    ncl = h["nlp_continual_4task"]["results"]
    cl_keys = [
        "frozen_backbone", "adamw", "lora_pro", "fact_muon_matched",
        "gifso_dual", "fixed_ridge", "fixed_ridge_matched_lr", "unnorm_anchor",
    ]
    cl_lbls = ["Frozen", "AdamW", "LoRA-Pro", "Fact-M.", "GIFSO-Dual", "Fixed-R.", "FR (0.74$\\times$)", "Unnorm.A."]
    cl_cols = ["#999999", "#7f7f7f", "#9467bd", "#d62728", "#2ca02c", "#4292c6", "#9ecae1", "#08306b"]
    x2 = np.arange(len(cl_keys))
    ax2.bar(
        x2, [ncl[k]["mean_avg_acc"] * 100 for k in cl_keys],
        yerr=[ncl[k]["std_avg_acc"] * 100 for k in cl_keys], capsize=1.8, error_kw={"lw": 0.65},
        color=cl_cols, edgecolor="black", linewidth=0.45, width=0.64,
    )
    ax2.axhline(
        ncl["frozen_backbone"]["mean_avg_acc"] * 100, color="#444444", linestyle="--", linewidth=0.85, label="Frozen Backbone"
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cl_lbls, rotation=24, ha="right", fontsize=6.8)
    ax2.set_ylabel("4-Task Avg. Accuracy (%)")
    ax2.set_ylim(51.5, 68.5)
    ax2.set_title("(b) 4-Task Continual GLUE (12 Seeds)")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.8)
    fig.tight_layout(pad=0.6)
    _save(fig, "fig2_nlp_12seed")
    plt.close(fig)

    # Figure 3: Locked 12-Seed Vision Holdout (ViT-Tiny-224 ID & OOD)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.38))
    vc = h["vis_fmnist_clean"]["results"]
    vn = h["vis_fmnist_noisy20"]["results"]
    m_v = ["adamw", "lora_pro", "fact_muon_matched", "fixed_ridge", "gifso_dual"]
    lbl_v = ["AdamW", "LoRA-Pro\n(AdamW)", "Fact-M.\nMatched", "Fixed-\nRidge", "GIFSO-\nDual"]
    xv = np.arange(len(m_v))
    ax1.bar(
        xv - 0.19, [vc[k]["mean_id_acc"] * 100 for k in m_v], 0.36,
        yerr=[vc[k]["std_id_acc"] * 100 for k in m_v], capsize=1.8, error_kw={"lw": 0.65},
        label="Clean ID", color="#2171b5", edgecolor="black", linewidth=0.45,
    )
    ax1.bar(
        xv + 0.19, [vn[k]["mean_id_acc"] * 100 for k in m_v], 0.36,
        yerr=[vn[k]["std_id_acc"] * 100 for k in m_v], capsize=1.8, error_kw={"lw": 0.65},
        label="20% Noise ID", color="#fdae6b", edgecolor="black", linewidth=0.45,
    )
    ax1.set_xticks(xv)
    ax1.set_xticklabels(lbl_v, rotation=14, ha="right", fontsize=7.0)
    ax1.set_ylabel("In-Distribution Test Acc. (%)")
    ax1.set_ylim(78.0, 91.5)
    ax1.set_title("(a) ViT-Tiny-224 FashionMNIST ID (12 Seeds)")
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.8)

    ax2.bar(
        xv - 0.19, [vc[k]["mean_ood_acc"] * 100 for k in m_v], 0.36,
        yerr=[vc[k]["std_ood_acc"] * 100 for k in m_v], capsize=1.8, error_kw={"lw": 0.65},
        label="Clean OOD", color="#2ca02c", edgecolor="black", linewidth=0.45,
    )
    ax2.bar(
        xv + 0.19, [vn[k]["mean_ood_acc"] * 100 for k in m_v], 0.36,
        yerr=[vn[k]["std_ood_acc"] * 100 for k in m_v], capsize=1.8, error_kw={"lw": 0.65},
        label="20% Noise OOD", color="#e6550d", edgecolor="black", linewidth=0.45,
    )
    ax2.set_xticks(xv)
    ax2.set_xticklabels(lbl_v, rotation=14, ha="right", fontsize=7.0)
    ax2.set_ylabel("Corrupted OOD Test Acc. (%)")
    ax2.set_ylim(43.0, 62.5)
    ax2.set_title("(b) ViT-Tiny-224 Per-Sample OOD (12 Seeds)")
    ax2.legend(frameon=False, loc="upper right", fontsize=6.8)
    fig.tight_layout(pad=0.6)
    _save(fig, "fig3_vision_12seed")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate paper figures (Figs. 1-3) from holdout JSON.")
    parser.add_argument("--input", type=Path, default=Path("results/holdout_12seed.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--format", choices=("pdf", "png", "both"), default="pdf")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    build_figures(data, args.out_dir, fmt=args.format, dpi=args.dpi)
    print(f"Generated 3 figures ({args.format}) in {args.out_dir}")


if __name__ == "__main__":
    main()
