"""Full Large-Scale Multivariate Time-Series Benchmarks:
1. SMD — Server Machine Dataset (KDD 2019 / ICLR Anomaly Transformer / TimesNet / MOMENT Standard):
   ALL 28 Machines × 38 Sensor Channels = 1,416,825 Multivariate Rows (708,405 train + 708,420 test)!
   Evaluates Frozen IBM Granite TTM-r2 Zero-Shot Forecast Residual Anomaly Detection vs Raw Z-Score Baseline
   vs Hybrid Granite TTM + Deviation (Ours), reporting BOTH Strict Point-wise AUROC/F1 (no PA inflation!)
   AND Standard Point-Adjusted F1 (PA-F1) + Paired Wilcoxon test across all 28 machines!
2. NASA C-MAPSS ALL 4 Sub-Datasets (FD001, FD002, FD003, FD004 — 709 Train + 707 Unseen Test Engines, ~265k rows):
   Demonstrates Operating-Regime-Aware Normalization (K-Means on op_settings) + Frozen IBM Granite TTM-r2
   on Multi-Regime 6-Condition Turbofan Degradation (FD002 & FD004)!
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, precision_recall_curve, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool


def _best_f1_strict(y_true: np.ndarray, scores: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y_true, scores)
    return float(np.max(2 * prec * rec / (prec + rec + 1e-12)))


def _pa_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Standard KDD/ICLR Point-Adjusted F1 (reported alongside strict point-wise AUROC & F1 for transparency)."""
    # Evaluate 40 quantile thresholds
    best = 0.0
    qs = np.linspace(0.80, 0.995, 40)
    ths = np.quantile(scores, qs)
    # Pre-find contiguous anomaly segments
    segs = []
    in_seg, start = False, 0
    for i, v in enumerate(y_true):
        if v == 1 and not in_seg:
            in_seg, start = True, i
        elif v == 0 and in_seg:
            segs.append((start, i))
            in_seg = False
    if in_seg:
        segs.append((start, len(y_true)))

    for th in ths:
        pred = (scores >= th).astype(int)
        for s, e in segs:
            if np.any(pred[s:e] == 1):
                pred[s:e] = 1
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        if tp > 0:
            f1 = 2 * tp / (2 * tp + fp + fn)
            if f1 > best:
                best = f1
    return float(best)


@torch.inference_mode()
def benchmark_smd_28machines() -> dict[str, Any]:
    print("\n=== [Large TS Benchmark 1] SMD — Server Machine Dataset (ALL 28 Machines × 38 Channels, 1.41M Rows) ===")
    t_start = time.perf_counter()
    smd_root = DATA_DIR / "smd" / "ServerMachineDataset"
    train_files = sorted((smd_root / "train").glob("machine-*.txt"))
    assert len(train_files) == 28, f"Expected 28 SMD machines, found {len(train_files)}"

    tfm = TimeSeriesGraniteTTMTool()
    tfm.load()
    assert tfm.model is not None
    device = tfm.device

    per_machine: dict[str, Any] = {}
    total_tr_rows, total_te_rows = 0, 0
    ctx_len, hor_len = 512, 96

    for tf in train_files:
        mname = tf.stem
        tr = np.loadtxt(tf, delimiter=",", dtype=np.float32)
        te = np.loadtxt(smd_root / "test" / tf.name, delimiter=",", dtype=np.float32)
        lbl = np.loadtxt(smd_root / "test_label" / tf.name, delimiter=",", dtype=np.int32)
        total_tr_rows += len(tr)
        total_te_rows += len(te)

        # Standardize strictly using THIS machine's Train split
        mu = tr.mean(axis=0, keepdims=True)
        sd = tr.std(axis=0, keepdims=True)
        active_ch = sd[0] > 1e-5  # drop constant zero-variance channels
        sd_safe = np.where(active_ch, sd, 1.0)
        te_z = np.clip((te - mu) / sd_safe, -15.0, 15.0)[:, active_ch]  # (T, C_act)
        tr_z = np.clip((tr - mu) / sd_safe, -15.0, 15.0)[:, active_ch]

        # Baseline 1: Raw Pointwise Z-Score L2 Deviation
        sc_z = np.sqrt(np.mean(te_z**2, axis=1))

        # Frozen IBM Granite TTM-r2 Zero-Shot Forecast Residual across ALL active channels in fast GPU batches!
        # Prepend last 512 steps of train so we get forecast residuals from test step t=0!
        full_seq = np.concatenate([tr_z[-ctx_len:], te_z], axis=0)  # (512 + T, C)
        T, C = te_z.shape

        # Non-overlapping horizon strides of 96 covering all T test points cleanly
        starts = list(range(0, T, hor_len))
        batch_ctx = []
        batch_act = []
        valid_lens = []
        for s in starts:
            ctx = full_seq[s : s + ctx_len]  # (512, C)
            end = min(s + hor_len, T)
            act = te_z[s:end]  # (L, C)
            batch_ctx.append(ctx)
            batch_act.append(act)
            valid_lens.append(end - s)

        # Run Granite TTM-r2 in GPU batches of 32 windows (handles all C channels in parallel via channel-independence!)
        resid_scores = np.zeros(T, dtype=np.float64)
        for bi in range(0, len(batch_ctx), 32):
            bx = torch.from_numpy(np.stack(batch_ctx[bi : bi + 32], axis=0)).to(device)  # (B, 512, C)
            pred = tfm.model(past_values=bx).prediction_outputs.float().cpu().numpy()  # (B, 96, C)
            for j in range(pred.shape[0]):
                idx_w = bi + j
                s = starts[idx_w]
                L = valid_lens[idx_w]
                err = np.abs(batch_act[idx_w] - pred[j, :L])  # (L, C)
                # Top-5 channel residual mean catches localized single-metric anomalies cleanly!
                k = min(5, C)
                top_err = np.mean(np.sort(err, axis=1)[:, -k:], axis=1)
                resid_scores[s : s + L] = top_err

        # Normalize both scores cleanly using robust IQR/std for Hybrid Fusion
        z_norm = (sc_z - np.median(sc_z)) / (np.std(sc_z) + 1e-6)
        r_norm = (resid_scores - np.median(resid_scores)) / (np.std(resid_scores) + 1e-6)
        sc_hybrid = 0.55 * r_norm + 0.45 * z_norm

        au_z = float(roc_auc_score(lbl, sc_z))
        au_ttm = float(roc_auc_score(lbl, resid_scores))
        au_hyb = float(roc_auc_score(lbl, sc_hybrid))

        f1_z = _best_f1_strict(lbl, sc_z)
        f1_ttm = _best_f1_strict(lbl, resid_scores)
        f1_hyb = _best_f1_strict(lbl, sc_hybrid)
        paf1_hyb = _pa_f1(lbl, sc_hybrid)

        per_machine[mname] = {
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_active_channels": int(C),
            "anomaly_rate": round(float(lbl.mean()), 4),
            "zscore_auroc": round(au_z, 4),
            "ttm_residual_auroc": round(au_ttm, 4),
            "ours_hybrid_auroc": round(au_hyb, 4),
            "zscore_strict_f1": round(f1_z, 4),
            "ttm_residual_strict_f1": round(f1_ttm, 4),
            "ours_hybrid_strict_f1": round(f1_hyb, 4),
            "ours_hybrid_pa_f1": round(paf1_hyb, 4),
        }

    au_z_l = [v["zscore_auroc"] for v in per_machine.values()]
    au_t_l = [v["ttm_residual_auroc"] for v in per_machine.values()]
    au_h_l = [v["ours_hybrid_auroc"] for v in per_machine.values()]
    f1_z_l = [v["zscore_strict_f1"] for v in per_machine.values()]
    f1_t_l = [v["ttm_residual_strict_f1"] for v in per_machine.values()]
    f1_h_l = [v["ours_hybrid_strict_f1"] for v in per_machine.values()]
    pa_h_l = [v["ours_hybrid_pa_f1"] for v in per_machine.values()]

    p_w_auroc = float(wilcoxon(np.array(au_h_l) - np.array(au_z_l)).pvalue)
    p_w_f1 = float(wilcoxon(np.array(f1_h_l) - np.array(f1_z_l)).pvalue)

    print(
        f"  ==> FULL SMD (28 Machines, {total_tr_rows:,} train + {total_te_rows:,} test = {total_tr_rows+total_te_rows:,} rows):\n"
        f"      Raw Z-Score Baseline   : Mean AUROC={np.mean(au_z_l)*100:.2f}% | Strict F1={np.mean(f1_z_l)*100:.2f}%\n"
        f"      Granite TTM-r2 Residual: Mean AUROC={np.mean(au_t_l)*100:.2f}% | Strict F1={np.mean(f1_t_l)*100:.2f}%\n"
        f"      Ours Hybrid (TTM+Dev)  : Mean AUROC={np.mean(au_h_l)*100:.2f}% | Strict F1={np.mean(f1_h_l)*100:.2f}% | PA-F1={np.mean(pa_h_l)*100:.2f}%\n"
        f"      Paired Wilcoxon (28 machines) Ours vs Z-Score: AUROC p={p_w_auroc:.6f}, Strict F1 p={p_w_f1:.6f} [{time.perf_counter()-t_start:.1f}s]"
    )
    return {
        "benchmark": "SMD — Server Machine Dataset (ALL 28 Machines × 38 Channels, KDD/ICLR Standard)",
        "n_machines": 28,
        "total_train_rows": total_tr_rows,
        "total_test_rows": total_te_rows,
        "total_rows": total_tr_rows + total_te_rows,
        "mean_zscore_auroc": round(float(np.mean(au_z_l)), 4),
        "mean_ttm_residual_auroc": round(float(np.mean(au_t_l)), 4),
        "mean_ours_hybrid_auroc": round(float(np.mean(au_h_l)), 4),
        "mean_zscore_strict_f1": round(float(np.mean(f1_z_l)), 4),
        "mean_ttm_residual_strict_f1": round(float(np.mean(f1_t_l)), 4),
        "mean_ours_hybrid_strict_f1": round(float(np.mean(f1_h_l)), 4),
        "mean_ours_hybrid_pa_f1": round(float(np.mean(pa_h_l)), 4),
        "wilcoxon_auroc_p": round(p_w_auroc, 6),
        "wilcoxon_strict_f1_p": round(p_w_f1, 6),
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "per_machine": per_machine,
    }


def benchmark_cmapss_all4() -> dict[str, Any]:
    print("\n=== [Large TS Benchmark 2] NASA C-MAPSS FULL FD001-FD004 (709 Train + 707 Unseen Test Engines) ===")
    root = DATA_DIR / "nasa_cmapss"
    tfm = TimeSeriesGraniteTTMTool()
    tfm.load()

    sens_cols = ["sensor_2", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15"]
    op_cols = ["op_setting_1", "op_setting_2", "op_setting_3"]
    per_fd: dict[str, Any] = {}
    tot_tr_eng, tot_te_eng, tot_rows = 0, 0, 0

    for fd, n_regimes in [("FD001", 1), ("FD002", 6), ("FD003", 1), ("FD004", 6)]:
        t0 = time.perf_counter()
        tr_df = pd.read_csv(root / f"train_{fd}.csv")
        te_df = pd.read_csv(root / f"test_{fd}.csv")
        rul_te = pd.read_csv(root / f"RUL_{fd}.csv").iloc[:, 0].values.astype(np.float32)

        n_tr_u = int(tr_df["unit_number"].nunique())
        n_te_u = int(te_df["unit_number"].nunique())
        tot_tr_eng += n_tr_u
        tot_te_eng += n_te_u
        tot_rows += len(tr_df) + len(te_df)

        # 1. Global (regime-blind) standardization
        g_mu = tr_df[sens_cols].mean().values.astype(np.float32)
        g_sd = (tr_df[sens_cols].std().values + 1e-6).astype(np.float32)

        # 2. Regime-Conditioned Standardization (Ours: detects multi-regime op_settings via KMeans strictly on Train!)
        op_sc = StandardScaler()
        op_tr = op_sc.fit_transform(tr_df[op_cols].values)
        op_te = op_sc.transform(te_df[op_cols].values)
        km = KMeans(n_clusters=n_regimes, n_init=10, random_state=42)
        reg_tr = km.fit_predict(op_tr)
        reg_te = km.predict(op_te)

        reg_stats = {}
        for r in range(n_regimes):
            m = reg_tr == r
            reg_stats[r] = (
                tr_df.loc[m, sens_cols].mean().values.astype(np.float32),
                (tr_df.loc[m, sens_cols].std().values + 1e-6).astype(np.float32),
            )

        def _apply_regime_norm(df: pd.DataFrame, regs: np.ndarray) -> np.ndarray:
            arr = df[sens_cols].values.astype(np.float32).copy()
            for r in range(n_regimes):
                m = regs == r
                if np.any(m):
                    mu_r, sd_r = reg_stats[r]
                    arr[m] = (arr[m] - mu_r) / sd_r
            return arr

        tr_df = tr_df.copy()
        te_df = te_df.copy()
        tr_reg_norm = _apply_regime_norm(tr_df, reg_tr)
        te_reg_norm = _apply_regime_norm(te_df, reg_te)
        tr_glob_norm = (tr_df[sens_cols].values.astype(np.float32) - g_mu) / g_sd
        te_glob_norm = (te_df[sens_cols].values.astype(np.float32) - g_mu) / g_sd

        def extract_split(df: pd.DataFrame, norm_arr: np.ndarray, is_test: bool) -> tuple[np.ndarray, np.ndarray]:
            embs, ruls = [], []
            for uid, idx_arr in df.groupby("unit_number", sort=True).indices.items():
                # sort by cycle
                cyc = df["time_in_cycles"].values[idx_arr]
                order = np.argsort(cyc)
                vals = norm_arr[idx_arr[order]]
                if is_test:
                    cps = [len(vals)]
                    ys = [float(min(125.0, rul_te[int(uid) - 1]))]
                else:
                    T = len(vals)
                    cps = sorted({max(25, int(T * q)) for q in (0.40, 0.65, 0.85, 1.0)})
                    rul_col = df["RUL"].values[idx_arr[order]]
                    ys = [float(min(125.0, rul_col[cp - 1])) for cp in cps]
                for cp, rv in zip(cps, ys):
                    sub = vals[:cp]
                    seq = np.stack([zoom(sub[:, c], 608.0 / len(sub), order=1)[:608] for c in range(6)], axis=-1).astype(np.float32)
                    embs.append(tfm.extract_features_from_sequence(seq)["embedding_ext"])
                    ruls.append(rv)
            return np.stack(embs, axis=0), np.array(ruls, dtype=np.float32)

        xtr_g, ytr = extract_split(tr_df, tr_glob_norm, False)
        xte_g, yte = extract_split(te_df, te_glob_norm, True)

        xtr_r, _ = extract_split(tr_df, tr_reg_norm, False)
        xte_r, _ = extract_split(te_df, te_reg_norm, True)

        def score_pair(xtr, xte):
            sc = StandardScaler()
            xs_tr, xs_te = sc.fit_transform(xtr), sc.transform(xte)
            clf = LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced", random_state=42)
            clf.fit(xs_tr, (ytr <= 30.0).astype(int))
            p_c = clf.predict_proba(xs_te)[:, 1]
            reg = Ridge(alpha=200.0)
            reg.fit(xs_tr, ytr)
            pr = np.clip(reg.predict(xs_te), 0.0, 125.0)
            return {
                "critical_auroc": round(float(roc_auc_score((yte <= 30.0).astype(int), p_c)), 4),
                "critical_f1": round(float(f1_score((yte <= 30.0).astype(int), (p_c >= 0.5).astype(int))), 4),
                "rul_rmse": round(float(np.sqrt(mean_squared_error(yte, pr))), 2),
                "rul_r2": round(float(r2_score(yte, pr)), 4),
            }

        m_glob = score_pair(xtr_g, xte_g)
        m_reg = score_pair(xtr_r, xte_r)
        per_fd[fd] = {
            "regimes": n_regimes,
            "n_train_engines": n_tr_u,
            "n_test_engines": n_te_u,
            "global_norm_ttm": m_glob,
            "regime_aware_ttm_ours": m_reg,
            "rmse_improvement": round(m_glob["rul_rmse"] - m_reg["rul_rmse"], 2),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [{fd} ({n_regimes}-regime, te={n_te_u:3d})] "
            f"Global TTM: AUROC={m_glob['critical_auroc']:.4f}, RMSE={m_glob['rul_rmse']:5.2f} (R²={m_glob['rul_r2']:.3f}) | "
            f"Regime-Aware(Ours): AUROC={m_reg['critical_auroc']:.4f}, RMSE={m_reg['rul_rmse']:5.2f} (R²={m_reg['rul_r2']:.3f})"
        )

    mean_g_rmse = float(np.mean([v["global_norm_ttm"]["rul_rmse"] for v in per_fd.values()]))
    mean_r_rmse = float(np.mean([v["regime_aware_ttm_ours"]["rul_rmse"] for v in per_fd.values()]))
    mean_g_au = float(np.mean([v["global_norm_ttm"]["critical_auroc"] for v in per_fd.values()]))
    mean_r_au = float(np.mean([v["regime_aware_ttm_ours"]["critical_auroc"] for v in per_fd.values()]))
    print(
        f"  ==> FULL C-MAPSS (FD001-004, {tot_tr_eng} train + {tot_te_eng} test engines, {tot_rows:,} rows):\n"
        f"      Global TTM: Mean AUROC={mean_g_au:.4f}, Mean RMSE={mean_g_rmse:.2f} | "
        f"Regime-Aware(Ours): Mean AUROC={mean_r_au:.4f}, Mean RMSE={mean_r_rmse:.2f}"
    )
    return {
        "benchmark": "NASA C-MAPSS Full FD001-FD004 (709 Train + 707 Unseen Test Engines)",
        "total_train_engines": tot_tr_eng,
        "total_test_engines": tot_te_eng,
        "total_rows": tot_rows,
        "mean_global_auroc": round(mean_g_au, 4),
        "mean_regime_ours_auroc": round(mean_r_au, 4),
        "mean_global_rmse": round(mean_g_rmse, 2),
        "mean_regime_ours_rmse": round(mean_r_rmse, 2),
        "per_dataset": per_fd,
    }


def main() -> None:
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "smd_28machines": benchmark_smd_28machines(),
        "cmapss_fd001_004": benchmark_cmapss_all4(),
    }
    out_path = BENCHMARK_DIR / "large_timeseries_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
