"""Generate 3 crisp 300-DPI publication figures for the unified LACE paper across ALL 5 cascades
(Vision ViT-S->B448 on MVTec-15 & VisA-12, Time-Series Dev->TTM & TTM->MOMENT on SMD-28,
and Cross-Modal RGB -> RGB+IR+3D on ICLR 2025 MulSen-AD!).
"""

from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mfg_agent.config import BENCHMARK_DIR, PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)

C_GREEN = "#009E73"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"
C_GRAY = "#64748b"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf/.png")


def make_fig1_dispred_and_calls(dv: dict, dt: dict, dm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8))

    suites = [
        ("MVTec-15\n(ViT-S→B448)", dv["mvtec15"]["h1_offline_20trials"]),
        ("VisA-12\n(ViT-S→B448)", dv["visa12"]["h1_offline_20trials"]),
        ("MulSen-AD\n(RGB→3-Modal)", dm["h1_offline_20trials"]),
        ("SMD-28\n(Dev→TTM)", dt["pair_a_dev_to_ttm"]["h1_offline_20trials"]),
        ("SMD-28\n(TTM→MOMENT)", dt["pair_b_ttm_to_moment"]["h1_offline_20trials"]),
    ]
    labels = [s[0] for s in suites]
    v_conf = [s[1]["dispred_auroc_conformal_mean"] * 100 for s in suites]
    v_marg = [s[1]["dispred_auroc_margin_mean"] * 100 for s in suites]
    v_lace = [s[1]["dispred_auroc_lace_mean"] * 100 for s in suites]

    x = np.arange(len(labels))
    w = 0.26
    b1 = axes[0].bar(x - w, v_conf, w, color=C_GRAY, edgecolor="black", linewidth=0.5, label="Conformal p-value")
    b2 = axes[0].bar(x, v_marg, w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="Scalar Margin |z₁−θ₁|")
    b3 = axes[0].bar(x + w, v_lace, w, color=C_GREEN, edgecolor="black", linewidth=0.5, label="LACE Structural η̂(ψ₁) (Ours)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 0.7), ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].set_ylim(15, 105)
    axes[0].set_ylabel("Disagreement Prediction AUROC (%)")
    axes[0].set_title("(a) H1: Self-Supervised Disagreement Prediction (5 Cascades)", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True)

    # Panel B: Stage-2 Call Rate vs eps on SMD Pair A & MulSen-AD Cross-Modal
    eps_v = [2.0, 3.0, 5.0]
    eks = ["eps_0.02", "eps_0.03", "eps_0.05"]
    sa = dt["pair_a_dev_to_ttm"]["h1_offline_20trials"]["by_epsilon"]
    sm = dm["h1_offline_20trials"]["by_epsilon"]
    sv = dv["visa12"]["h1_offline_20trials"]["by_epsilon"]

    axes[1].plot(eps_v, [sa[k]["lace_call_rate"] * 100 for k in eks], "-o", color=C_GREEN, linewidth=2.3, label="SMD Pair A: LACE (Ours)")
    axes[1].plot(eps_v, [sa[k]["margin_call_rate"] * 100 for k in eks], "--o", color=C_GREEN, alpha=0.6, linewidth=1.5, label="SMD Pair A: Scalar Margin")
    axes[1].plot(eps_v, [sm[k]["lace_call_rate"] * 100 for k in eks], "-^", color=C_PURPLE, linewidth=2.3, label="MulSen-AD 3-Modal: LACE (Ours)")
    axes[1].plot(eps_v, [sm[k]["margin_call_rate"] * 100 for k in eks], "--^", color=C_PURPLE, alpha=0.6, linewidth=1.5, label="MulSen-AD 3-Modal: Scalar Margin")
    axes[1].plot(eps_v, [sv[k]["lace_call_rate"] * 100 for k in eks], "-s", color=C_BLUE, linewidth=2.0, label="VisA-12: LACE (Ours)")
    axes[1].plot(eps_v, [sv[k]["bonf2d_call_rate"] * 100 for k in eks], ":s", color=C_RED, linewidth=1.5, label="VisA-12: 2D Bonferroni")
    axes[1].set_xlabel("Target Disagreement Risk ε (%)")
    axes[1].set_ylabel("Stage-2 Call Rate (%)  (lower is better)")
    axes[1].set_title("(b) H1: Stage-2 Call Rate at Matched Risk ε", fontweight="bold")
    axes[1].set_ylim(0, 88)
    axes[1].legend(loc="upper right", frameon=True, fontsize=7.2)

    _save(fig, "lace_fig1_h1_dispred_calls")


def make_fig2_guarantee_and_drift(dv: dict, dt: dict, dm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.7))

    eps_v = [2.0, 3.0, 5.0]
    eks = ["eps_0.02", "eps_0.03", "eps_0.05"]
    axes[0].plot([1.5, 5.3], [1.5, 5.3], "k--", linewidth=1.1, label="Risk Boundary (y = ε)")
    for name, src, col, mk in [
        ("MVTec-15 (ViT-S→B448)", dv["mvtec15"]["h1_offline_20trials"]["by_epsilon"], C_GREEN, "o"),
        ("VisA-12 (ViT-S→B448)", dv["visa12"]["h1_offline_20trials"]["by_epsilon"], C_BLUE, "s"),
        ("MulSen-AD (RGB→3-Modal)", dm["h1_offline_20trials"]["by_epsilon"], C_PURPLE, "P"),
        ("SMD-28 (Dev→TTM)", dt["pair_a_dev_to_ttm"]["h1_offline_20trials"]["by_epsilon"], C_ORANGE, "^"),
        ("SMD-28 (TTM→MOMENT)", dt["pair_b_ttm_to_moment"]["h1_offline_20trials"]["by_epsilon"], C_RED, "D"),
    ]:
        axes[0].plot(eps_v, [src[k]["lace_disagreement"] * 100 for k in eks], f"-{mk}", color=col, linewidth=2.0, markersize=5.5, label=name)
    axes[0].set_xlim(1.7, 5.3)
    axes[0].set_ylim(0.0, 5.3)
    axes[0].set_xlabel("Target Disagreement Risk ε (%)")
    axes[0].set_ylabel("Held-Out Disagreement Rate (%)")
    axes[0].set_title("(a) Theorem 2: Finite-Sample Agreement Control (All 5)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True, fontsize=7.4)

    drift_items = [
        ("MVTec Drift\n(ε=3%)", dv["mvtec15"]["h2_nonstationary_drift"]["eps_0.03"]["static_offline_disagreement_all"] * 100, dv["mvtec15"]["h2_nonstationary_drift"]["eps_0.03"]["lace_online_disagreement_all"] * 100, 3.0),
        ("VisA Drift\n(ε=3%)", dv["visa12"]["h2_nonstationary_drift"]["eps_0.03"]["static_offline_disagreement_all"] * 100, dv["visa12"]["h2_nonstationary_drift"]["eps_0.03"]["lace_online_disagreement_all"] * 100, 3.0),
        ("MulSen RGB\nShift (ε=3%)", dm["h2_rgb_shift_ir3d_invariant"]["eps_0.03"]["static_offline_disagreement_all"] * 100, dm["h2_rgb_shift_ir3d_invariant"]["eps_0.03"]["lace_online_disagreement_all"] * 100, 3.0),
        ("SMD Chrono\nPair A (ε=5%)", dt["pair_a_dev_to_ttm"]["h2_chronological_drift"]["eps_0.05"]["static_offline_disagreement"] * 100, dt["pair_a_dev_to_ttm"]["h2_chronological_drift"]["eps_0.05"]["lace_online_disagreement"] * 100, 5.0),
        ("SMD Chrono\nPair B (ε=5%)", dt["pair_b_ttm_to_moment"]["h2_chronological_drift"]["eps_0.05"]["static_offline_disagreement"] * 100, dt["pair_b_ttm_to_moment"]["h2_chronological_drift"]["eps_0.05"]["lace_online_disagreement"] * 100, 5.0),
    ]
    x = np.arange(len(drift_items))
    w = 0.35
    st_v = [d[1] for d in drift_items]
    on_v = [d[2] for d in drift_items]
    b1 = axes[1].bar(x - w / 2, st_v, w, color=C_RED, edgecolor="black", linewidth=0.5, label="Static Offline LTT")
    b2 = axes[1].bar(x + w / 2, on_v, w, color=C_GREEN, edgecolor="black", linewidth=0.5, label="LACE-Online HT Control (Ours)")
    for i, d in enumerate(drift_items):
        axes[1].hlines(d[3], i - 0.42, i + 0.42, colors="black", linestyles="--", linewidth=1.2, label="Target ε" if i == 0 else None)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h + 0.15), ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([d[0] for d in drift_items], fontsize=7.3)
    axes[1].set_ylabel("Realized Stream Disagreement (%)")
    axes[1].set_ylim(0, max(max(st_v), max(on_v)) + 1.8)
    axes[1].set_title("(b) Theorem 3: Non-Stationary Drift Control (All 5)", fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True, fontsize=7.4)

    _save(fig, "lace_fig2_h2_guarantees_drift")


def make_fig3_real_latency_and_crossmodal(dv: dict, dt: dict, dm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))

    # Panel A: MulSen-AD Cross-Modal Complementarity (RGB-S1 vs IR vs 3D vs 3-Modal Stage-2)
    ms = dm["modality_summary"]
    m_names = ["RGB Only\n(Stage-1 S)", "RGB Only\n(Base 448)", "Infrared\nOnly (IR)", "3D Laser\nOnly (.stl)", "3-Modal\n(Stage-2)"]
    m_vals = [
        ms["mean_rgb_s1_auroc"] * 100,
        ms["mean_rgb_448_auroc"] * 100,
        ms["mean_ir_only_auroc"] * 100,
        ms["mean_pc3d_only_auroc"] * 100,
        ms["mean_fused_3modal_auroc"] * 100,
    ]
    cols_m = [C_SKY, C_BLUE, C_ORANGE, C_GRAY, C_GREEN]
    xm = np.arange(len(m_names))
    bm = axes[0].bar(xm, m_vals, 0.55, color=cols_m, edgecolor="black", linewidth=0.5)
    for bar in bm:
        h = bar.get_height()
        axes[0].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 0.6), ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(m_names, fontsize=7.8)
    axes[0].set_ylim(60, 103)
    axes[0].set_ylabel("Mean Image-AUROC across 15 Cats (%)")
    axes[0].set_title("(a) ICLR 2025 MulSen-AD: 3-Modal Complementarity", fontweight="bold")

    # Panel B: Real End-to-End GPU/Sensor Latency Reduction across ALL 5 Cascades
    all_labels = ["MVTec-15\n(ViT-S→B448)", "VisA-12\n(ViT-S→B448)", "MulSen-AD\n(RGB→3-Mod)", "SMD-28\n(Dev→TTM)", "SMD-28\n(TTM→MOM)"]
    reds = [
        dv["mvtec15"]["h3_real_latency"]["real_gpu_speedup_pct"],
        dv["visa12"]["h3_real_latency"]["real_gpu_speedup_pct"],
        dm["h3_real_latency"]["real_end2end_speedup_pct"],
        dt["pair_a_dev_to_ttm"]["h3_real_latency"]["real_gpu_speedup_pct"],
        dt["pair_b_ttm_to_moment"]["h3_real_latency"]["real_gpu_speedup_pct"],
    ]
    cols = [C_BLUE, C_SKY, C_PURPLE, C_ORANGE, C_GREEN]
    xb = np.arange(len(all_labels))
    bars = axes[1].bar(xb, reds, 0.54, color=cols, edgecolor="black", linewidth=0.6)
    for bar in bars:
        h = bar.get_height()
        axes[1].annotate(f"-{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(all_labels, fontsize=7.5)
    axes[1].set_ylabel("Real End-to-End Latency Reduction (%)")
    axes[1].set_ylim(0, 88)
    axes[1].set_title("(b) H3: Actual RTX 5080 Wall-Clock Speedup (All 5)", fontweight="bold")

    _save(fig, "lace_fig3_h3_real_latency")


def main() -> None:
    dv = json.loads((BENCHMARK_DIR / "lace_vision_results.json").read_text())
    dt = json.loads((BENCHMARK_DIR / "lace_timeseries_results.json").read_text())
    dm = json.loads((BENCHMARK_DIR / "lace_mulsen3modal_results.json").read_text())
    make_fig1_dispred_and_calls(dv, dt, dm)
    make_fig2_guarantee_and_drift(dv, dt, dm)
    make_fig3_real_latency_and_crossmodal(dv, dt, dm)
    print("All 3 updated 5-cascade LACE figures generated cleanly!")


if __name__ == "__main__":
    main()
