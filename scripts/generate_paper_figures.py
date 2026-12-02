"""Generate publication-quality 300-DPI PDF + PNG figures for the Main-Track AI Conference paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mfg_agent.config import BENCHMARK_DIR, PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)

C_GRAY = "#64748b"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf/.png")


def make_fig1_vision(d_vis: dict, d_sota: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    for ax, key, title in [
        (axes[0], "mvtec15", "MVTec AD (15 Categories, 5,354 imgs)"),
        (axes[1], "visa12", "VisA (12 Categories, 10,821 imgs)"),
    ]:
        dv = d_vis[key]
        ds = d_sota[key]
        metrics = ["Image-AUROC", "Pixel-AUROC", "Pixel-AUPRO@0.30"]
        wrn_vals = [
            ds["mean_wrn50_patchcore_i_auroc"] * 100,
            ds["mean_wrn50_patchcore_p_auroc"] * 100,
            ds["mean_wrn50_patchcore_p_aupro30"] * 100,
        ]
        ours_vals = [
            dv["mean_greedy_448_auroc"] * 100,
            dv["mean_pixel_auroc_448"] * 100,
            dv["mean_pixel_aupro30_448"] * 100,
        ]
        x = np.arange(len(metrics))
        w = 0.34
        b1 = ax.bar(x - w / 2, wrn_vals, w, label="PatchCore (WRN-50-2, Same Protocol)", color=C_BLUE, edgecolor="black", linewidth=0.5)
        b2 = ax.bar(x + w / 2, ours_vals, w, label="DINOv2-448 Sharp ML Greedy (Ours)", color=C_GREEN, edgecolor="black", linewidth=0.5)
        ax.axhline(dv["mean_global_cls_auroc"] * 100, color=C_GRAY, linestyle=":", linewidth=1.2, label=f"Global CLS I-AUROC ({dv['mean_global_cls_auroc']*100:.1f}%)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 0.4), ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(75, 103.5)
        ax.set_ylabel("Score (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    _save(fig, "fig1_vision_sota_localization")


def make_fig2_pareto_ltt(d_vis: dict, d_sota: dict, d_smd_ltt: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # Panel A: VisA 224->448 Pareto
    p_visa = d_vis["visa12"]["cascade_pareto_mean"]
    bs = [r["budget"] * 100 for r in p_visa]
    axes[0].plot(bs, [r["margin_auroc"] * 100 for r in p_visa], "-o", color=C_GREEN, linewidth=2.2, label="Margin Cascade (Ours)")
    axes[0].plot(bs, [r["random_auroc"] * 100 for r in p_visa], "--s", color=C_GRAY, linewidth=1.6, label="Random (10 seeds)")
    axes[0].plot(bs, [r["oracle_auroc"] * 100 for r in p_visa], ":^", color=C_BLUE, linewidth=1.8, label="Oracle Upper Bound")
    axes[0].axhline(d_vis["visa12"]["mean_greedy_448_auroc"] * 100, color=C_ORANGE, linestyle="-.", linewidth=1.1, label="Full 448px (100%)")
    axes[0].set_title("(a) VisA-12 224px→448px Pareto", fontweight="bold")
    axes[0].set_xlabel("Stage-2 (448px) Call Budget (%)")
    axes[0].set_ylabel("Mean Image-AUROC (%)")
    axes[0].legend(loc="lower right", frameon=True)

    # Panel B: Pooled 1D FST-LTT Guarantee Verification (Empirical Disagreement vs Target eps)
    eps_vals = [0.01, 0.02, 0.03, 0.05]
    eps_pct = [e * 100 for e in eps_vals]
    axes[1].plot([0, 5.5], [0, 5.5], "k--", linewidth=1.1, label="Guarantee Boundary (y = ε)")
    for label, src, col, mk in [
        ("MVTec-15 (n=1,725)", d_sota["mvtec15"]["pooled_fst_ltt_20trials"], C_GREEN, "o"),
        ("VisA-12 (n=2,162)", d_sota["visa12"]["pooled_fst_ltt_20trials"], C_BLUE, "s"),
        ("SMD-28 (7,390 wins)", d_smd_ltt["pooled_fst_ltt_20trials"], C_ORANGE, "^"),
    ]:
        ys = [src[f"eps_{e}"]["fst_disagreement_mean"] * 100 for e in eps_vals]
        axes[1].plot(eps_pct, ys, f"-{mk}", color=col, linewidth=2.0, markersize=6, label=label)
    axes[1].set_title("(b) Pooled 1D FST-LTT Agreement Control", fontweight="bold")
    axes[1].set_xlabel("Target Disagreement Risk ε (%)")
    axes[1].set_ylabel("Held-Out Disagreement Rate (%)")
    axes[1].set_xlim(0.5, 5.3)
    axes[1].set_ylim(0.0, 5.3)
    axes[1].legend(loc="upper left", frameon=True)

    # Panel C: 1D FST-LTT Call Savings vs 2D Bonferroni Collapse at eps=0.03 & eps=0.05
    labels = ["MVTec-15\n(ε=3%)", "MVTec-15\n(ε=5%)", "VisA-12\n(ε=3%)", "VisA-12\n(ε=5%)", "SMD-28\n(ε=3%)", "SMD-28\n(ε=5%)"]
    fst_sav = [
        d_sota["mvtec15"]["pooled_fst_ltt_20trials"]["eps_0.03"]["fst_savings_pct"],
        d_sota["mvtec15"]["pooled_fst_ltt_20trials"]["eps_0.05"]["fst_savings_pct"],
        d_sota["visa12"]["pooled_fst_ltt_20trials"]["eps_0.03"]["fst_savings_pct"],
        d_sota["visa12"]["pooled_fst_ltt_20trials"]["eps_0.05"]["fst_savings_pct"],
        d_smd_ltt["pooled_fst_ltt_20trials"]["eps_0.03"]["fst_savings_pct"],
        d_smd_ltt["pooled_fst_ltt_20trials"]["eps_0.05"]["fst_savings_pct"],
    ]
    bonf_sav = [
        (1.0 - d_sota["mvtec15"]["pooled_fst_ltt_20trials"]["eps_0.03"]["bonf2d_call_rate_mean"]) * 100,
        (1.0 - d_sota["mvtec15"]["pooled_fst_ltt_20trials"]["eps_0.05"]["bonf2d_call_rate_mean"]) * 100,
        (1.0 - d_sota["visa12"]["pooled_fst_ltt_20trials"]["eps_0.03"]["bonf2d_call_rate_mean"]) * 100,
        (1.0 - d_sota["visa12"]["pooled_fst_ltt_20trials"]["eps_0.05"]["bonf2d_call_rate_mean"]) * 100,
        (1.0 - d_smd_ltt["pooled_fst_ltt_20trials"]["eps_0.03"]["bonf2d_call_rate_mean"]) * 100,
        (1.0 - d_smd_ltt["pooled_fst_ltt_20trials"]["eps_0.05"]["bonf2d_call_rate_mean"]) * 100,
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[2].bar(x - w / 2, bonf_sav, w, color=C_GRAY, edgecolor="black", linewidth=0.5, label="2D Bonferroni")
    axes[2].bar(x + w / 2, fst_sav, w, color=C_GREEN, edgecolor="black", linewidth=0.5, label="1D FST-LTT (Ours)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7.5)
    axes[2].set_ylabel("Stage-2 Calls Skipped (%)")
    axes[2].set_ylim(0, 105)
    axes[2].set_title("(c) Stage-2 Compute Savings (20 Splits)", fontweight="bold")
    axes[2].legend(loc="upper left", frameon=True)

    _save(fig, "fig2_pooled_fst_ltt_pareto")


def make_fig3_timeseries(d_smd1: dict, d_smd2: dict, d_cmapss: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))

    # Panel A: SMD-28 Leak-Free All Baselines + MOMENT-1 + Granite TTM-r2
    t1 = d_smd1["summary_table"]
    t2 = d_smd2["summary_table"]
    names = ["PCA", "IForest", "AR(1)", "Z-Score", "MOMENT-1", "TTM-r2", "MOMENT\n+Dev", "TTM-r2\n+Dev (Ours)"]
    auroc_v = [
        t1["pca_recon"]["auroc_mean"] * 100,
        t1["iforest"]["auroc_mean"] * 100,
        t1["ar1_persist"]["auroc_mean"] * 100,
        t1["zscore"]["auroc_mean"] * 100,
        t2["moment1_zero_shot"]["auroc_mean"] * 100,
        t2["ttm_zero_shot"]["auroc_mean"] * 100,
        t2["moment1_hybrid_leakfree"]["auroc_mean"] * 100,
        t2["ttm_hybrid_leakfree"]["auroc_mean"] * 100,
    ]
    vus_v = [
        t1["pca_recon"]["vus_pr_mean"] * 100,
        t1["iforest"]["vus_pr_mean"] * 100,
        t1["ar1_persist"]["vus_pr_mean"] * 100,
        t1["zscore"]["vus_pr_mean"] * 100,
        t2["moment1_zero_shot"]["vus_pr_mean"] * 100,
        t2["ttm_zero_shot"]["vus_pr_mean"] * 100,
        t2["moment1_hybrid_leakfree"]["vus_pr_mean"] * 100,
        t2["ttm_hybrid_leakfree"]["vus_pr_mean"] * 100,
    ]
    x = np.arange(len(names))
    w = 0.36
    axes[0].bar(x - w / 2, auroc_v, w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="Strict AUROC (%)")
    axes[0].bar(x + w / 2, vus_v, w, color=C_ORANGE, edgecolor="black", linewidth=0.5, label="VUS-PR TSB-AD (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=7.6)
    axes[0].set_ylim(25, 92)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("(a) SMD-28 Leak-Free TSAD (1.41M rows)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True)

    # Panel B: C-MAPSS FD001-004 2x2 Diagnostic (Auto-EB Rescue + RevIN Negative Finding)
    fds = ["FD001\n(1R)", "FD002\n(6R)", "FD003\n(1R)", "FD004\n(6R)"]
    pd_c = d_cmapss["per_dataset"]
    g_raw = [pd_c[f]["global_gamma0"]["raw_stats_only"]["rmse"] for f in ("FD001", "FD002", "FD003", "FD004")]
    e_raw = [pd_c[f]["auto_bic_eb_ours"]["raw_stats_only"]["rmse"] for f in ("FD001", "FD002", "FD003", "FD004")]
    g_ttm = [pd_c[f]["global_gamma0"]["pure_frozen_ttm"]["rmse"] for f in ("FD001", "FD002", "FD003", "FD004")]
    e_ttm = [pd_c[f]["auto_bic_eb_ours"]["pure_frozen_ttm"]["rmse"] for f in ("FD001", "FD002", "FD003", "FD004")]

    x2 = np.arange(len(fds))
    w2 = 0.20
    axes[1].bar(x2 - 1.5 * w2, g_raw, w2, color=C_SKY, edgecolor="black", linewidth=0.4, label="Stats (Global γ=0)")
    axes[1].bar(x2 - 0.5 * w2, e_raw, w2, color=C_GREEN, edgecolor="black", linewidth=0.4, label="Stats (Auto-EB γ_c)")
    axes[1].bar(x2 + 0.5 * w2, g_ttm, w2, color=C_RED, edgecolor="black", linewidth=0.4, label="Pure TTM (Global γ=0)")
    axes[1].bar(x2 + 1.5 * w2, e_ttm, w2, color=C_ORANGE, edgecolor="black", linewidth=0.4, label="Pure TTM (Auto-EB γ_c)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(fds)
    axes[1].set_ylabel("Test RUL RMSE (lower is better)")
    axes[1].set_title("(b) C-MAPSS 2×2: Auto-EB Rescue vs RevIN Limitation", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=7.6, frameon=True)

    _save(fig, "fig3_smd_and_cmapss_ts")


def make_fig4_knn_stress(d_sota: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    for ax, key, title in [
        (axes[0], "mvtec15", "MVTec AD (6 Cats) Contamination + Lighting Shift"),
        (axes[1], "visa12", "VisA (6 Cats) Contamination + Lighting Shift"),
    ]:
        rows = d_sota[key]["contamination_knn_density_stress"]
        rates = [0.05, 0.10]
        labels = ["5% Bank Contam\n+ Lighting Shift", "10% Bank Contam\n+ Lighting Shift"]
        ung = [np.mean([r["unguarded_auroc"] for r in rows if r["contam_rate"] == rt]) * 100 for rt in rates]
        cnt = [np.mean([r["centroid_trim_auroc"] for r in rows if r["contam_rate"] == rt]) * 100 for rt in rates]
        knn = [np.mean([r["knn_density_ours_auroc"] for r in rows if r["contam_rate"] == rt]) * 100 for rt in rates]

        x = np.arange(len(rates))
        w = 0.25
        b1 = ax.bar(x - w, ung, w, color=C_GRAY, edgecolor="black", linewidth=0.5, label="Unguarded Hard Bank")
        b2 = ax.bar(x, cnt, w, color=C_RED, edgecolor="black", linewidth=0.5, label="Global Centroid Trim")
        b3 = ax.bar(x + w, knn, w, color=C_GREEN, edgecolor="black", linewidth=0.5, label="Local kNN-Density (Ours)")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 0.35), ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(78, 100.5)
        ax.set_ylabel("Mean Image-AUROC (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower left", frameon=True)
    _save(fig, "fig4_knn_contamination_stress")


def main() -> None:
    d_vis = json.loads((BENCHMARK_DIR / "diag2_vision_rigorous.json").read_text())
    d_sota = json.loads((BENCHMARK_DIR / "paper_vision_sota_ltt.json").read_text())
    d_smd1 = json.loads((BENCHMARK_DIR / "diag1_smd_rigorous.json").read_text())
    d_smd2 = json.loads((BENCHMARK_DIR / "paper_smd_moment_ltt.json").read_text())
    d_cmapss = json.loads((BENCHMARK_DIR / "diag3_cmapss_rigorous.json").read_text())

    make_fig1_vision(d_vis, d_sota)
    make_fig2_pareto_ltt(d_vis, d_sota, d_smd2)
    make_fig3_timeseries(d_smd1, d_smd2, d_cmapss)
    make_fig4_knn_stress(d_sota)
    print("All 4 publication figures generated cleanly!")


if __name__ == "__main__":
    main()
