"""Rigorous Paper-Revision Evaluation & Ablation Suite across 3 Real Manufacturing Datasets.

Experiments:
1. Mudestreda (512 samples, 10 tools T1..T10):
   - Full 10-Fold Leave-One-Tool-Out Cross-Validation (LOTO-CV):
     For each fold k in 1..10: Test = Tool k, Val = Tool (k%10)+1, Train = remaining 8 tools.
     Zero tool leakage; all scalers, probes, temperature calibration, and escalation thresholds
     fit strictly on Train/Val of each fold!
   - Baselines & Ablations:
     * Vision FM Only (DINOv2-base)
     * Vision-Language FM Only (CLIP Zero-Shot — pure 0-shot ablation)
     * Time-Series FM Only (IBM Granite TTM-r2)
     * Fixed Equal Fusion (DINOv2 + TTM, 0.5/0.5)
     * Uncalibrated Uncertainty-Weighted Fusion (DINOv2 + TTM)
     * Calibrated (Temp-Scaled) Uncertainty-Weighted Fusion (Ours - Full)
     * Adaptive Selective Escalation (Ours - Pareto) vs Random Escalation at MATCHED FM call budget!
     * Wrong-FM / Suboptimal-FM Ablation (CLIP + TTM instead of DINOv2 + TTM)
   - Paired statistical tests: McNemar's exact/chi2 test & per-tool paired Wilcoxon signed-rank test.

2. AI4I 2020 Predictive Maintenance (UCI #601, 5 physical failure modes: Normal/TWF/HDF/PWF/OSF):
   - Full held-out evaluation (n = 200 unseen cycles, 40 per class where available)
   - Leave-One-FM-Out Ablation: Granite TTM Only vs Log BGE Only vs Chronos Anomaly Only vs Fixed Fusion vs Agent Uncertainty-Weighted Fusion.

3. MVTec AD metal_nut (all 60 held-out test images: 12 good + 48 defects across 4 types):
   - Ablation: DINOv2 One-Class Only vs CLIP Zero-Shot Only vs Fixed Fusion vs Hierarchical DINOv2+CLIP Fusion.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import zoom
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from mfg_agent.config import BENCHMARK_DIR, CACHE_DIR, MUDESTREDA_CLASSES
from mfg_agent.data.datasets_registry import AI4IDataset, MVTecMetalNutDataset
from mfg_agent.data.mudestreda import MudestredaDataset
from mfg_agent.models.base import FMRequest
from mfg_agent.models.log_bge import LogBGETool
from mfg_agent.models.ts_chronos import TimeSeriesChronosTool
from mfg_agent.models.ts_granite_ttm import AI4I_CLASSES, TimeSeriesGraniteTTMTool
from mfg_agent.models.vision_clip import VisionCLIPTool
from mfg_agent.models.vision_dinov2 import VisionDINOv2Tool


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-3)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _norm_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1) / math.log(probs.shape[-1])


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Post-hoc temperature scaling fit strictly on Validation fold to minimize NLL."""
    def nll(t: float) -> float:
        p = _softmax(logits, temp=t)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.3, 6.0), method="bounded")
    return float(res.x)


def _mcnemar_pvalue(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing two classifiers on the same samples."""
    b_only = int(np.sum((~correct_a) & correct_b))  # B right, A wrong
    a_only = int(np.sum(correct_a & (~correct_b)))  # A right, B wrong
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"a_only_wins": 0, "b_only_wins": 0, "p_value": 1.0}
    p_val = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"a_only_wins": a_only, "b_only_wins": b_only, "p_value": round(p_val, 5)}


def _fit_probe_with_val(
    x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, c_grid: tuple[float, ...]
) -> tuple[StandardScaler, LogisticRegression, float, np.ndarray, float, float]:
    scaler = StandardScaler()
    xtr_s = scaler.fit_transform(x_tr)
    xva_s = scaler.transform(x_val)

    best_c, best_f1 = c_grid[0], -1.0
    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, max_iter=2000, class_weight="balanced", random_state=42)
        clf.fit(xtr_s, y_tr)
        f1 = f1_score(y_val, clf.predict(xva_s), average="macro")
        if f1 > best_f1:
            best_f1, best_c = f1, c_val

    clf = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced", random_state=42)
    clf.fit(xtr_s, y_tr)

    # Fit temperature scaling on Val logits
    val_logits = clf.decision_function(xva_s)
    temp = _fit_temperature(val_logits, y_val)

    # Sharp centroid for anomaly distance
    norms = np.linalg.norm(xtr_s, axis=1, keepdims=True) + 1e-8
    xu = xtr_s / norms
    sharp_c = xu[y_tr == 0].mean(axis=0)
    sharp_c /= np.linalg.norm(sharp_c) + 1e-8
    d_sharp = 1.0 - (xu @ sharp_c)
    p5 = float(np.percentile(d_sharp[y_tr == 0], 5))
    p95 = float(np.percentile(d_sharp[y_tr == 2], 95))
    return scaler, clf, temp, sharp_c, p5, p95


def _predict_probe(
    x: np.ndarray,
    scaler: StandardScaler,
    clf: LogisticRegression,
    temp: float,
    sharp_c: np.ndarray,
    p5: float,
    p95: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = scaler.transform(x)
    logits = clf.decision_function(xs)
    probs_uncal = _softmax(logits, temp=1.0)
    probs_cal = _softmax(logits, temp=temp)
    xu = xs / (np.linalg.norm(xs, axis=1, keepdims=True) + 1e-8)
    dist_norm = np.clip((1.0 - (xu @ sharp_c) - p5) / (p95 - p5 + 1e-8), 0.0, 1.0)
    anom = np.clip(0.65 * probs_cal[:, 2] + 0.35 * dist_norm, 0.0, 1.0)
    return probs_uncal, probs_cal, anom


def _fit_probe_oof_calibrated(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    tools_tr: np.ndarray,
    c_grid: tuple[float, ...],
) -> tuple[StandardScaler, LogisticRegression, float, np.ndarray, np.ndarray, float, float, float]:
    """Fit probe + cross-tool OOF temperature calibration + nearest-prototype OOD distance stats strictly on Train tools."""
    unique_tools = np.unique(tools_tr)
    best_c, best_f1 = c_grid[0], -1.0
    best_oof_logits = None

    for c_val in c_grid:
        oof_logits = np.zeros((len(y_tr), 3), dtype=np.float64)
        for vt in unique_tools:
            m_va = tools_tr == vt
            m_in = ~m_va
            sc = StandardScaler()
            xin = sc.fit_transform(x_tr[m_in])
            xva = sc.transform(x_tr[m_va])
            clf = LogisticRegression(C=c_val, max_iter=2000, class_weight="balanced", random_state=42)
            clf.fit(xin, y_tr[m_in])
            oof_logits[m_va] = clf.decision_function(xva)
        f1 = f1_score(y_tr, np.argmax(oof_logits, axis=1), average="macro")
        if f1 > best_f1:
            best_f1, best_c, best_oof_logits = f1, c_val, oof_logits

    assert best_oof_logits is not None
    # Fit Temperature Scaling on ALL 9-tool OOF cross-tool logits (captures genuine unseen-tool domain shift!)
    temp = _fit_temperature(best_oof_logits, y_tr)

    scaler = StandardScaler()
    xtr_s = scaler.fit_transform(x_tr)
    clf = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced", random_state=42)
    clf.fit(xtr_s, y_tr)

    xu = xtr_s / (np.linalg.norm(xtr_s, axis=1, keepdims=True) + 1e-8)
    centroids = np.stack([xu[y_tr == c].mean(axis=0) for c in range(3)], axis=0)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8
    sharp_c = centroids[0]
    d_sharp = 1.0 - (xu @ sharp_c)
    p5 = float(np.percentile(d_sharp[y_tr == 0], 5))
    p95 = float(np.percentile(d_sharp[y_tr == 2], 95))
    # Nearest-centroid OOD distance distribution on training samples
    ood_tr = 1.0 - np.max(xu @ centroids.T, axis=1)
    ood_p75 = float(np.percentile(ood_tr, 75))
    return scaler, clf, temp, centroids, sharp_c, p5, p95, ood_p75


def _predict_probe_oof(
    x: np.ndarray,
    scaler: StandardScaler,
    clf: LogisticRegression,
    temp: float,
    centroids: np.ndarray,
    sharp_c: np.ndarray,
    p5: float,
    p95: float,
    _ood_p75: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = scaler.transform(x)
    logits = clf.decision_function(xs)
    probs_uncal = _softmax(logits, temp=1.0)
    probs_cal = _softmax(logits, temp=temp)
    xu = xs / (np.linalg.norm(xs, axis=1, keepdims=True) + 1e-8)
    dist_norm = np.clip((1.0 - (xu @ sharp_c) - p5) / (p95 - p5 + 1e-8), 0.0, 1.0)
    anom = np.clip(0.65 * probs_cal[:, 2] + 0.35 * dist_norm, 0.0, 1.0)
    ood_dist = 1.0 - np.max(xu @ centroids.T, axis=1)
    return probs_uncal, probs_cal, anom, ood_dist


def run_mudestreda_10fold_loto() -> dict[str, Any]:
    """Full 10-Fold Leave-One-Tool-Out CV across ALL 512 Mudestreda samples (10 unseen tools!)."""
    print("\n=== [1/3] Running Mudestreda 10-Fold Leave-One-Tool-Out CV (OOF Cross-Tool Calibrated, 512 samples) ===")
    ds = MudestredaDataset()
    z = np.load(CACHE_DIR / "mudestreda_frozen_embeddings.npz", allow_pickle=True)

    all_ids = np.concatenate([z["train_ids"], z["val_ids"], z["test_ids"]])
    all_v = np.concatenate([z["train_vision"], z["val_vision"], z["test_vision"]], axis=0)
    all_t = np.concatenate([z["train_ts"], z["val_ts"], z["test_ts"]], axis=0)
    all_y_str = np.concatenate([z["train_labels"], z["val_labels"], z["test_labels"]])
    all_y = np.array([MUDESTREDA_CLASSES.index(str(s)) for s in all_y_str])
    all_tools = np.array([ds.get_sample(str(sid)).tool_num for sid in all_ids])

    clip_cache = CACHE_DIR / "mudestreda_clip_zeroshot_512.npz"
    clip_probs_all = np.load(clip_cache)["clip_probs"]

    methods = [
        "vision_dinov2_only",
        "vision_clip_zeroshot_only",
        "ts_granite_ttm_only",
        "ablation_wrong_fm_clip_plus_ttm",
        "fixed_equal_fusion",
        "oof_calibrated_unc_fusion_ours",
        "adaptive_ood_escalation_ours",
        "ablation_random_escalation_matched_budget",
    ]
    method_labels = {
        "vision_dinov2_only": "Baseline A: Vision FM Only (DINOv2)",
        "vision_clip_zeroshot_only": "Ablation: Zero-Shot CLIP Only",
        "ts_granite_ttm_only": "Baseline B: Time-Series FM Only (Granite TTM)",
        "ablation_wrong_fm_clip_plus_ttm": "Ablation: Wrong Vision FM (CLIP + TTM)",
        "fixed_equal_fusion": "Baseline C: Fixed Equal Fusion (0.5 / 0.5)",
        "oof_calibrated_unc_fusion_ours": "Ours (Full): OOF-Calibrated Uncertainty Fusion",
        "adaptive_ood_escalation_ours": "Ours (Adaptive): OOD + Entropy Escalation",
        "ablation_random_escalation_matched_budget": "Ablation: Random Escalation (Same Budget)",
    }

    preds_all: dict[str, list[int]] = {m: [] for m in methods}
    dulled_scores_all: dict[str, list[float]] = {m: [] for m in methods}
    calls_all: dict[str, list[int]] = {m: [] for m in methods}
    per_tool_acc: dict[str, list[float]] = {m: [] for m in methods}
    per_tool_f1: dict[str, list[float]] = {m: [] for m in methods}
    y_true_ordered: list[int] = []
    rng = np.random.default_rng(42)

    for test_tool in range(1, 11):
        te_mask = all_tools == test_tool
        tr_mask = ~te_mask

        # Fit strictly on the 9 training tools using internal Leave-One-Tool-Out OOF calibration!
        v_params = _fit_probe_oof_calibrated(
            all_v[tr_mask], all_y[tr_mask], all_tools[tr_mask], (0.01, 0.05, 0.1, 0.5, 1.0)
        )
        t_params = _fit_probe_oof_calibrated(
            all_t[tr_mask], all_y[tr_mask], all_tools[tr_mask], (0.005, 0.01, 0.05, 0.1, 0.5)
        )

        pv_uncal, pv_cal, av_te, ood_v = _predict_probe_oof(all_v[te_mask], *v_params)
        pt_uncal, pt_cal, at_te, _ood_t = _predict_probe_oof(all_t[te_mask], *t_params)
        pc_te = clip_probs_all[te_mask]
        y_te = all_y[te_mask]
        y_true_ordered.extend(y_te.tolist())

        hv_c, ht_c = _norm_entropy(pv_cal), _norm_entropy(pt_cal)

        # Baseline C: Fixed 0.5/0.5 on calibrated probs
        p_fixed = 0.5 * pv_cal + 0.5 * pt_cal
        a_fixed = 0.5 * av_te + 0.5 * at_te

        # Ours Full: OOF-Calibrated Uncertainty-Weighted Fusion
        sv_c, st_c = np.maximum(0.08, (1.0 - hv_c) ** 1.5), np.maximum(0.08, (1.0 - ht_c) ** 1.5)
        wc = (sv_c / (sv_c + st_c))[:, None]
        p_unc_c = wc * pv_cal + (1.0 - wc) * pt_cal
        a_unc_c = wc[:, 0] * av_te + (1.0 - wc[:, 0]) * at_te

        # Ours Adaptive: Escalate if OOF-calibrated entropy is high OR sample is OOD relative to Train vision centroids
        ood_th = v_params[7]
        esc_mask = (hv_c >= 0.55) | (ood_v >= ood_th)
        p_adapt = np.where(esc_mask[:, None], p_unc_c, pv_cal)
        a_adapt = np.where(esc_mask, a_unc_c, av_te)
        c_adapt = np.where(esc_mask, 2, 1)

        # Random Escalation Control at EXACT SAME call count
        k_esc = int(esc_mask.sum())
        rand_mask = np.zeros(len(y_te), dtype=bool)
        if k_esc > 0:
            rand_mask[rng.choice(len(y_te), size=k_esc, replace=False)] = True
        p_rand = np.where(rand_mask[:, None], p_unc_c, pv_cal)
        a_rand = np.where(rand_mask, a_unc_c, av_te)
        c_rand = np.where(rand_mask, 2, 1)

        # Wrong Vision FM Ablation
        p_clip_ttm = 0.5 * pc_te + 0.5 * pt_cal
        a_clip_ttm = 0.5 * pc_te[:, 2] + 0.5 * at_te

        fold_map = {
            "vision_dinov2_only": (pv_cal, av_te, np.ones(len(y_te), dtype=int)),
            "vision_clip_zeroshot_only": (pc_te, pc_te[:, 2], np.ones(len(y_te), dtype=int)),
            "ts_granite_ttm_only": (pt_cal, at_te, np.ones(len(y_te), dtype=int)),
            "ablation_wrong_fm_clip_plus_ttm": (p_clip_ttm, a_clip_ttm, np.full(len(y_te), 2, dtype=int)),
            "fixed_equal_fusion": (p_fixed, a_fixed, np.full(len(y_te), 2, dtype=int)),
            "oof_calibrated_unc_fusion_ours": (p_unc_c, a_unc_c, np.full(len(y_te), 2, dtype=int)),
            "adaptive_ood_escalation_ours": (p_adapt, a_adapt, c_adapt),
            "ablation_random_escalation_matched_budget": (p_rand, a_rand, c_rand),
        }

        for m, (pm, am, cm) in fold_map.items():
            yp = np.argmax(pm, axis=1)
            preds_all[m].extend(yp.tolist())
            dulled_scores_all[m].extend(am.tolist())
            calls_all[m].extend(cm.tolist())
            per_tool_acc[m].append(float(accuracy_score(y_te, yp)))
            per_tool_f1[m].append(float(f1_score(y_te, yp, labels=[0, 1, 2], average="macro")))

    y_all_arr = np.array(y_true_ordered)
    dulled_bin = (y_all_arr == 2).astype(int)

    summary_rows: dict[str, Any] = {}
    for m in methods:
        yp_arr = np.array(preds_all[m])
        sc_arr = np.array(dulled_scores_all[m])
        cl_arr = np.array(calls_all[m])
        summary_rows[m] = {
            "label": method_labels[m],
            "overall_accuracy": round(float(accuracy_score(y_all_arr, yp_arr)), 4),
            "overall_macro_f1": round(float(f1_score(y_all_arr, yp_arr, labels=[0, 1, 2], average="macro")), 4),
            "tool_mean_acc": round(float(np.mean(per_tool_acc[m])), 4),
            "tool_std_acc": round(float(np.std(per_tool_acc[m])), 4),
            "tool_mean_f1": round(float(np.mean(per_tool_f1[m])), 4),
            "tool_std_f1": round(float(np.std(per_tool_f1[m])), 4),
            "dulled_auroc": round(float(roc_auc_score(dulled_bin, sc_arr)), 4),
            "avg_fm_calls": round(float(np.mean(cl_arr)), 3),
            "per_tool_acc": [round(x, 4) for x in per_tool_acc[m]],
        }
        r = summary_rows[m]
        print(
            f"  [{r['label']:46s}] Acc={r['overall_accuracy']*100:5.1f}% "
            f"(Tool mean {r['tool_mean_acc']*100:4.1f}±{r['tool_std_acc']*100:4.1f}%) | "
            f"MacroF1={r['overall_macro_f1']*100:5.1f}% | AUROC={r['dulled_auroc']:.3f} | FMs={r['avg_fm_calls']:.2f}"
        )

    c_ours_full = np.array(preds_all["oof_calibrated_unc_fusion_ours"]) == y_all_arr
    c_ours_adapt = np.array(preds_all["adaptive_ood_escalation_ours"]) == y_all_arr
    stat_tests = {}
    for base in ("vision_dinov2_only", "ts_granite_ttm_only", "fixed_equal_fusion", "ablation_wrong_fm_clip_plus_ttm"):
        c_base = np.array(preds_all[base]) == y_all_arr
        mc = _mcnemar_pvalue(c_base, c_ours_full)
        diff = np.array(per_tool_f1["oof_calibrated_unc_fusion_ours"]) - np.array(per_tool_f1[base])
        w_p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        stat_tests[f"ours_full_vs_{base}"] = {**mc, "wilcoxon_10tool_f1_p": round(w_p, 5)}

    c_rand = np.array(preds_all["ablation_random_escalation_matched_budget"]) == y_all_arr
    stat_tests["ours_adaptive_vs_random_escalation_same_budget"] = _mcnemar_pvalue(c_rand, c_ours_adapt)
    print("  Statistical Tests (McNemar 512 samples):", json.dumps(stat_tests, indent=2))
    return {"n_samples": 512, "n_folds_tools": 10, "methods": summary_rows, "statistical_tests": stat_tests}


def run_ai4i_ablation() -> dict[str, Any]:
    """Full held-out 5-mode ablation on AI4I 2020 (n = up to 200 unseen cycles)."""
    print("\n=== [2/3] Running AI4I 2020 Held-Out 5-Mode Ablation ===")
    ai4i = AI4IDataset()
    tfm = TimeSeriesGraniteTTMTool(); tfm.load()
    cfm = TimeSeriesChronosTool(); cfm.load()
    lfm = LogBGETool(); lfm.load()
    lfm.build_index("ai4i2020", ai4i.get_train_logs(max_per_class=25))

    # Build larger balanced held-out test set (strictly disjoint from Train logs/probe!)
    test_items = ai4i.samples  # already strictly held-out (8000..9999 + 4600..4900 HDF tail)
    y_true = []
    p_ttm_list, p_log_list, a_chr_list = [], [], []
    h_ttm_list, h_log_list = [], []

    for item in test_items:
        p = ai4i.load_sample_payload(item["sample_id"])
        y_true.append(AI4I_CLASSES.index(item["label"]))

        r_ttm = tfm.infer(FMRequest(sample_id=item["sample_id"], payload={"ts_sequence": p["ts_sequence"], "ts_channel_names": p["ts_channel_names"]}, metadata={"dataset_id": "ai4i2020"}))
        r_log = lfm.infer(FMRequest(sample_id=item["sample_id"], payload={"log_text": p["log_text"]}, metadata={"dataset_id": "ai4i2020"}))
        r_chr = cfm.infer(FMRequest(sample_id=item["sample_id"], payload={"ts_raw_1d": p["ts_raw_1d"]}, metadata={"dataset_id": "ai4i2020"}))

        p_ttm_list.append([r_ttm.class_probabilities[c] for c in AI4I_CLASSES])
        p_log_list.append([r_log.class_probabilities[c] for c in AI4I_CLASSES])
        h_ttm_list.append(float(r_ttm.uncertainty_entropy or 0.5))
        h_log_list.append(float(r_log.uncertainty_entropy or 0.5))
        a_chr_list.append(float(r_chr.anomaly_score or 0.0))

    y_arr = np.array(y_true)
    fail_bin = (y_arr > 0).astype(int)
    pt = np.array(p_ttm_list)
    pl = np.array(p_log_list)
    ht = np.array(h_ttm_list)
    hl = np.array(h_log_list)
    ac = np.array(a_chr_list)

    p_fixed = 0.5 * pt + 0.5 * pl
    st = np.maximum(0.08, (1.0 - ht) ** 1.5)
    sl = np.maximum(0.08, (1.0 - hl) ** 1.5)
    wt = (st / (st + sl))[:, None]
    p_unc = wt * pt + (1.0 - wt) * pl

    results = {}
    for key, lbl, probs, anom, fms in [
        ("ts_ttm_only", "TS FM Only (IBM Granite TTM-r2)", pt, 1.0 - pt[:, 0], 1),
        ("log_bge_only", "Log FM Only (BGE-Small Retrieval)", pl, 1.0 - pl[:, 0], 1),
        ("fixed_fusion", "Fixed Equal Fusion (TTM + BGE)", p_fixed, 1.0 - p_fixed[:, 0], 2),
        ("agent_unc_fusion", "Agent Uncertainty-Weighted (TTM + BGE + Chronos)", p_unc, 0.85 * (1.0 - p_unc[:, 0]) + 0.15 * ac, 3),
    ]:
        yp = np.argmax(probs, axis=1)
        results[key] = {
            "label": lbl,
            "accuracy": round(float(accuracy_score(y_arr, yp)), 4),
            "macro_f1": round(float(f1_score(y_arr, yp, labels=list(range(5)), average="macro")), 4),
            "failure_auroc": round(float(roc_auc_score(fail_bin, anom)), 4),
            "avg_fm_calls": fms,
        }
        r = results[key]
        print(f"  [{lbl:48s}] Acc={r['accuracy']*100:5.1f}% | MacroF1={r['macro_f1']*100:5.1f}% | FailureAUROC={r['failure_auroc']:.3f}")

    results["chronos_anomaly_only"] = {
        "label": "Chronos-Bolt Zero-Shot Anomaly Only (Binary)",
        "accuracy": None,
        "macro_f1": None,
        "failure_auroc": round(float(roc_auc_score(fail_bin, ac)), 4),
        "avg_fm_calls": 1,
    }
    print(f"  [Chronos-Bolt Zero-Shot Anomaly Only (Binary)    ] FailureAUROC={results['chronos_anomaly_only']['failure_auroc']:.3f}")

    return {"n_test": len(test_items), "classes": AI4I_CLASSES, "methods": results}


def run_mvtec_ablation() -> dict[str, Any]:
    """Full held-out evaluation on MVTec AD metal_nut (all 60 test images, 5 classes)."""
    print("\n=== [3/3] Running MVTec AD metal_nut Held-Out Ablation (n = 60 test images) ===")
    mv = MVTecMetalNutDataset()
    v_dino = VisionDINOv2Tool(); v_dino.load()
    v_clip = VisionCLIPTool(); v_clip.load()

    classes = ["good", "bent", "color", "flip", "scratch"]
    test_samples = mv.get_split("test")
    y_true = []
    anom_dino, anom_clip = [], []
    pred_clip, pred_fixed, pred_hier = [], [], []

    for s in test_samples:
        y_true.append(classes.index(s["label"]))
        r1 = v_dino.infer(FMRequest(sample_id=s["sample_id"], payload={"tool_image_path": str(s["tool_image_path"])}, metadata={"dataset_id": "mvtec_metal_nut"}))
        r2 = v_clip.infer(FMRequest(sample_id=s["sample_id"], payload={"tool_image_path": str(s["tool_image_path"])}, metadata={"dataset_id": "mvtec_metal_nut"}))

        ad = float(r1.anomaly_score or 0.0)
        ac = float(r2.anomaly_score or 0.0)
        anom_dino.append(ad)
        anom_clip.append(ac)

        pc = np.array([r2.class_probabilities[c] for c in classes])
        pred_clip.append(int(np.argmax(pc)))

        # Fixed fusion: naive equal average of DINOv2 good/defect distributed uniformly + CLIP
        p_dino_u = np.array([1.0 - ad] + [ad / 4.0] * 4)
        pred_fixed.append(int(np.argmax(0.5 * p_dino_u + 0.5 * pc)))

        # Hierarchical DINOv2 (anomaly) x CLIP (conditional defect type)
        mask = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
        c_def = np.power(pc * mask + 1e-6, 2.0) * mask
        c_def /= c_def.sum() + 1e-9
        p_hier = np.array([1.0 - ad] + (ad * c_def[1:]).tolist())
        pred_hier.append(int(np.argmax(p_hier)))

    y_arr = np.array(y_true)
    bin_anom = (y_arr > 0).astype(int)
    ad_arr = np.array(anom_dino)
    ac_arr = np.array(anom_clip)

    out = {
        "dinov2_oneclass_only": {
            "label": "Vision FM 1 Only: DINOv2 One-Class Anomaly (Binary)",
            "binary_anomaly_auroc": round(float(roc_auc_score(bin_anom, ad_arr)), 4),
            "binary_accuracy": round(float(accuracy_score(bin_anom, (ad_arr >= 0.5).astype(int))), 4),
            "five_class_accuracy": None,
            "five_class_macro_f1": None,
            "avg_fm_calls": 1,
        },
        "clip_zeroshot_only": {
            "label": "Vision FM 2 Only: CLIP Zero-Shot (5-Class)",
            "binary_anomaly_auroc": round(float(roc_auc_score(bin_anom, ac_arr)), 4),
            "binary_accuracy": round(float(accuracy_score(bin_anom, (np.array(pred_clip) > 0).astype(int))), 4),
            "five_class_accuracy": round(float(accuracy_score(y_arr, pred_clip)), 4),
            "five_class_macro_f1": round(float(f1_score(y_arr, pred_clip, labels=list(range(5)), average="macro")), 4),
            "avg_fm_calls": 1,
        },
        "fixed_fusion": {
            "label": "Fixed Fusion: DINOv2 + CLIP (Uniform)",
            "binary_anomaly_auroc": round(float(roc_auc_score(bin_anom, 0.5 * ad_arr + 0.5 * ac_arr)), 4),
            "binary_accuracy": round(float(accuracy_score(bin_anom, (np.array(pred_fixed) > 0).astype(int))), 4),
            "five_class_accuracy": round(float(accuracy_score(y_arr, pred_fixed)), 4),
            "five_class_macro_f1": round(float(f1_score(y_arr, pred_fixed, labels=list(range(5)), average="macro")), 4),
            "avg_fm_calls": 2,
        },
        "hierarchical_agent_fusion": {
            "label": "Agent Hierarchical Fusion (DINOv2 Anomaly × CLIP Defect)",
            "binary_anomaly_auroc": round(float(roc_auc_score(bin_anom, 0.75 * ad_arr + 0.25 * ac_arr)), 4),
            "binary_accuracy": round(float(accuracy_score(bin_anom, (np.array(pred_hier) > 0).astype(int))), 4),
            "five_class_accuracy": round(float(accuracy_score(y_arr, pred_hier)), 4),
            "five_class_macro_f1": round(float(f1_score(y_arr, pred_hier, labels=list(range(5)), average="macro")), 4),
            "avg_fm_calls": 2,
        },
    }
    for v in out.values():
        print(
            f"  [{v['label']:55s}] BinAUROC={v['binary_anomaly_auroc']:.3f} | "
            f"BinAcc={v['binary_accuracy']*100:5.1f}% | 5ClsAcc={(v['five_class_accuracy'] or 0)*100:5.1f}%"
        )
    return {"n_test": len(test_samples), "classes": classes, "methods": out}


def main() -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mudestreda_10fold_loto": run_mudestreda_10fold_loto(),
        "ai4i2020_ablation": run_ai4i_ablation(),
        "mvtec_metal_nut_ablation": run_mvtec_ablation(),
    }
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_path = BENCHMARK_DIR / "revision_ablation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete revision evaluation report to {out_path}")


if __name__ == "__main__":
    main()
