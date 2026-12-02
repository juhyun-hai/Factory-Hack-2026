"""Diagnostic 3 (Strict Main-Track Go/No-Go): NASA C-MAPSS FD001-FD004 2x2 Factorial + EB Shrinkage.

Directly addresses EVERY critique from the Claude/Codex/Antigravity SAC audit:
  1. Separates PURE Frozen Granite TTM-r2 backbone embeddings (NO handcrafted mean/std/drift/tail!)
     vs Handcrafted Stats Only + Ridge vs Combined (embedding_ext).
  2. Removes Oracle K=1/6: tests Automatic Train-Only BIC Regime Discovery + Closed-Form
     Empirical-Bayes Nuisance Shrinkage (gamma_c = tau^2 / (tau^2 + sigma^2 / n_eff_c)).
  3. Reports BOTH RMSE and Official PHM NASA Asymmetric Score (plus R^2 and Critical AUROC).
  4. Runs Small-Sample / Regime-Noise Stress Test (10% train engines & noisy operating settings)
     across 5 seeds to test whether EB Shrinkage (gamma_c) beats BOTH Global (gamma=0) AND Hard (gamma=1).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR
from mfg_agent.core.eb_conditioning import EmpiricalBayesRegimeConditioner
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official PHM08 / NASA C-MAPSS asymmetric scoring function (lower is better)."""
    d = y_pred - y_true  # d < 0: early prediction (less penalty), d >= 0: late prediction (heavy penalty)
    pen = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(pen))


@torch.inference_mode()
def extract_separated_features(
    tfm: TimeSeriesGraniteTTMTool,
    df: pd.DataFrame,
    norm_arr: np.ndarray,
    rul_te: np.ndarray | None,
    is_test: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pure_ttm, raw_stats, combined, y_rul) strictly separated!"""
    assert tfm.model is not None
    device = tfm.device

    seqs = []
    ruls = []
    for uid, idx_arr in df.groupby("unit_number", sort=True).indices.items():
        cyc = df["time_in_cycles"].values[idx_arr]
        order = np.argsort(cyc)
        vals = norm_arr[idx_arr[order]]
        if is_test:
            assert rul_te is not None
            cps = [len(vals)]
            ys = [float(min(125.0, rul_te[int(uid) - 1]))]
        else:
            T = len(vals)
            cps = sorted({max(25, int(T * q)) for q in (0.40, 0.65, 0.85, 1.0)})
            rul_col = df["RUL"].values[idx_arr[order]]
            ys = [float(min(125.0, rul_col[cp - 1])) for cp in cps]
        for cp, rv in zip(cps, ys):
            sub = vals[:cp]
            seq = np.stack(
                [zoom(sub[:, c], 608.0 / len(sub), order=1)[:608] for c in range(vals.shape[1])],
                axis=-1,
            ).astype(np.float32)
            seqs.append(seq)
            ruls.append(rv)

    seqs_arr = np.stack(seqs, axis=0)  # (N, 608, C)
    ctx_all = seqs_arr[:, :512, :]
    fut_all = seqs_arr[:, 512:, :]

    # 1. Pure Handcrafted Statistical Features (NO FM!)
    raw_mean = ctx_all.mean(axis=1)
    raw_std = ctx_all.std(axis=1)
    raw_drift = ctx_all[:, -128:, :].mean(axis=1) - ctx_all[:, :128, :].mean(axis=1)
    tail_mean = fut_all.mean(axis=1)
    raw_stats = np.concatenate([raw_mean, raw_std, raw_drift, tail_mean], axis=1).astype(np.float32)

    # 2. Pure Frozen Granite TTM-r2 Backbone + Zero-Shot Forecast Residuals (batched GPU)
    pure_list = []
    for bi in range(0, len(ctx_all), 64):
        bx = torch.from_numpy(ctx_all[bi : bi + 64]).to(device)
        out = tfm.model(past_values=bx, output_hidden_states=True)
        pred = out.prediction_outputs.detach().float().cpu().numpy()  # (B, 96, C)
        bb = out.backbone_hidden_state.detach().float().cpu().numpy()  # (B, C, P, D) or (B, ...)
        B = pred.shape[0]
        bb_mean = bb.mean(axis=2).reshape(B, -1)
        bb_std = bb.std(axis=2).reshape(B, -1)
        res_rmse = np.sqrt(np.mean((fut_all[bi : bi + 64] - pred) ** 2, axis=1))
        pure_list.append(np.concatenate([bb_mean, bb_std, res_rmse], axis=1).astype(np.float32))
    pure_ttm = np.concatenate(pure_list, axis=0)
    combined = np.concatenate([pure_ttm, raw_stats], axis=1).astype(np.float32)
    return pure_ttm, raw_stats, combined, np.array(ruls, dtype=np.float32)


def eval_feature_set(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, yte: np.ndarray) -> dict[str, float]:
    sc = StandardScaler()
    xs_tr = sc.fit_transform(xtr)
    xs_te = sc.transform(xte)
    # Tune Ridge alpha cleanly on internal 20% train-val split (zero test peeking!)
    n_val = max(20, len(xs_tr) // 5)
    best_alpha, best_mse = 200.0, 1e18
    for a in (1.0, 10.0, 50.0, 200.0, 1000.0):
        m = Ridge(alpha=a).fit(xs_tr[:-n_val], ytr[:-n_val])
        p = np.clip(m.predict(xs_tr[-n_val:]), 0.0, 125.0)
        mse = float(mean_squared_error(ytr[-n_val:], p))
        if mse < best_mse:
            best_mse, best_alpha = mse, a
    reg = Ridge(alpha=best_alpha).fit(xs_tr, ytr)
    pred = np.clip(reg.predict(xs_te), 0.0, 125.0)

    clf = LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced", random_state=42)
    clf.fit(xs_tr, (ytr <= 30.0).astype(int))
    p_crit = clf.predict_proba(xs_te)[:, 1]
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(yte, pred))), 2),
        "nasa_score": round(nasa_asymmetric_score(yte, pred), 1),
        "r2": round(float(r2_score(yte, pred)), 4),
        "critical_auroc": round(float(roc_auc_score((yte <= 30.0).astype(int), p_crit)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    root = DATA_DIR / "nasa_cmapss"
    tfm = TimeSeriesGraniteTTMTool()
    tfm.load()

    sens_cols = ["sensor_2", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15"]
    op_cols = ["op_setting_1", "op_setting_2", "op_setting_3"]

    print("=== Diagnostic 3: NASA C-MAPSS FD001-FD004 Strict 2x2 Factorial + Auto-BIC EB Shrinkage ===")
    per_fd: dict[str, Any] = {}

    for fd, oracle_k in [("FD001", 1), ("FD002", 6), ("FD003", 1), ("FD004", 6)]:
        tr_df = pd.read_csv(root / f"train_{fd}.csv")
        te_df = pd.read_csv(root / f"test_{fd}.csv")
        rul_te = pd.read_csv(root / f"RUL_{fd}.csv").iloc[:, 0].values.astype(np.float32)

        op_tr = tr_df[op_cols].values.astype(np.float64)
        op_te = te_df[op_cols].values.astype(np.float64)
        s_tr = tr_df[sens_cols].values.astype(np.float64)
        s_te = te_df[sens_cols].values.astype(np.float64)
        avg_cycles = len(tr_df) / max(1, tr_df["unit_number"].nunique())

        cond_results: dict[str, Any] = {}
        for cname, cond in [
            ("global_gamma0", EmpiricalBayesRegimeConditioner(mode="global")),
            ("oracle_hard_gamma1", EmpiricalBayesRegimeConditioner(mode="hard", oracle_k=oracle_k)),
            ("auto_bic_eb_ours", EmpiricalBayesRegimeConditioner(mode="eb", max_k=8)),
        ]:
            cond.fit(op_tr, s_tr, sample_weight_eff_scale=avg_cycles)
            tr_norm = cond.transform(op_tr, s_tr)
            te_norm = cond.transform(op_te, s_te)

            tr_pure, tr_raw, tr_comb, ytr = extract_separated_features(tfm, tr_df, tr_norm, None, False)
            te_pure, te_raw, te_comb, yte = extract_separated_features(tfm, te_df, te_norm, rul_te, True)

            cond_results[cname] = {
                "conditioner_diag": cond.diagnostics,
                "raw_stats_only": eval_feature_set(tr_raw, ytr, te_raw, yte),
                "pure_frozen_ttm": eval_feature_set(tr_pure, ytr, te_pure, yte),
                "combined_ttm_plus_stats": eval_feature_set(tr_comb, ytr, te_comb, yte),
            }

        per_fd[fd] = cond_results
        eb = cond_results["auto_bic_eb_ours"]
        gl = cond_results["global_gamma0"]
        oc = cond_results["oracle_hard_gamma1"]
        print(
            f"\n[{fd} | Auto-BIC K*={eb['conditioner_diag']['k_selected']} (oracle={oracle_k}), "
            f"mean_gamma={eb['conditioner_diag']['mean_gamma']:.3f}]"
        )
        print(
            f"  Global(γ=0)     | RawStats RMSE={gl['raw_stats_only']['rmse']:5.2f} (NASA={gl['raw_stats_only']['nasa_score']:7.1f}) "
            f"| PureTTM RMSE={gl['pure_frozen_ttm']['rmse']:5.2f} (NASA={gl['pure_frozen_ttm']['nasa_score']:7.1f})"
        )
        print(
            f"  OracleHard(γ=1) | RawStats RMSE={oc['raw_stats_only']['rmse']:5.2f} (NASA={oc['raw_stats_only']['nasa_score']:7.1f}) "
            f"| PureTTM RMSE={oc['pure_frozen_ttm']['rmse']:5.2f} (NASA={oc['pure_frozen_ttm']['nasa_score']:7.1f})"
        )
        print(
            f"  Auto-EB(Ours)   | RawStats RMSE={eb['raw_stats_only']['rmse']:5.2f} (NASA={eb['raw_stats_only']['nasa_score']:7.1f}) "
            f"| PureTTM RMSE={eb['pure_frozen_ttm']['rmse']:5.2f} (NASA={eb['pure_frozen_ttm']['nasa_score']:7.1f}) "
            f"| Combined RMSE={eb['combined_ttm_plus_stats']['rmse']:5.2f}"
        )

    # Stress Test: Low-Data + Spurious Over-Clustering (K=8 on FD001 & 15%-engine subsample on FD002, 5 seeds)
    print("\n=== Stress Test: EB Shrinkage (γ_c) vs Hard Conditioning (γ=1) under Over-Clustering & Small-N (5 seeds) ===")
    stress: dict[str, Any] = {}
    for fd, frac, forced_k in [("FD001", 0.25, 8), ("FD002", 0.12, 8), ("FD004", 0.12, 8)]:
        tr_df = pd.read_csv(root / f"train_{fd}.csv")
        te_df = pd.read_csv(root / f"test_{fd}.csv")
        rul_te = pd.read_csv(root / f"RUL_{fd}.csv").iloc[:, 0].values.astype(np.float32)
        units = np.sort(tr_df["unit_number"].unique())

        rmses = {"global": [], "hard_k8": [], "eb_k8": []}
        gammas = []
        for sd in range(5):
            rng = np.random.default_rng(100 + sd)
            sub_u = rng.choice(units, size=max(12, int(len(units) * frac)), replace=False)
            sub_df = tr_df[tr_df["unit_number"].isin(sub_u)].copy()
            # Inject modest operating-sensor noise to simulate fixture/calibration shift
            op_tr = sub_df[op_cols].values.astype(np.float64) + rng.normal(0, 0.02, (len(sub_df), 3))
            op_te = te_df[op_cols].values.astype(np.float64)
            s_tr = sub_df[sens_cols].values.astype(np.float64)
            s_te = te_df[sens_cols].values.astype(np.float64)
            avg_c = len(sub_df) / len(sub_u)

            for key, mode, ok in [
                ("global", "global", None),
                ("hard_k8", "hard", forced_k),
                ("eb_k8", "eb", forced_k),
            ]:
                c = EmpiricalBayesRegimeConditioner(mode=mode, oracle_k=ok, random_state=sd)
                c.fit(op_tr, s_tr, sample_weight_eff_scale=avg_c)
                if key == "eb_k8":
                    gammas.append(c.diagnostics["mean_gamma"])
                tr_p, _, _, ytr = extract_separated_features(tfm, sub_df, c.transform(op_tr, s_tr), None, False)
                te_p, _, _, yte = extract_separated_features(tfm, te_df, c.transform(op_te, s_te), rul_te, True)
                rmses[key].append(eval_feature_set(tr_p, ytr, te_p, yte)["rmse"])

        stress[f"{fd}_frac{frac}_k{forced_k}"] = {
            "global_rmse_mean": round(float(np.mean(rmses["global"])), 2),
            "global_rmse_std": round(float(np.std(rmses["global"])), 2),
            "hard_k8_rmse_mean": round(float(np.mean(rmses["hard_k8"])), 2),
            "hard_k8_rmse_std": round(float(np.std(rmses["hard_k8"])), 2),
            "eb_k8_rmse_mean": round(float(np.mean(rmses["eb_k8"])), 2),
            "eb_k8_rmse_std": round(float(np.std(rmses["eb_k8"])), 2),
            "mean_eb_gamma": round(float(np.mean(gammas)), 3),
        }
        st = stress[f"{fd}_frac{frac}_k{forced_k}"]
        print(
            f"  [{fd} frac={frac:.2f} K={forced_k}] "
            f"Global={st['global_rmse_mean']:.2f}±{st['global_rmse_std']:.2f} | "
            f"Hard(γ=1)={st['hard_k8_rmse_mean']:.2f}±{st['hard_k8_rmse_std']:.2f} | "
            f"EB(γ={st['mean_eb_gamma']:.2f})={st['eb_k8_rmse_mean']:.2f}±{st['eb_k8_rmse_std']:.2f}"
        )

    # Aggregate Go/No-Go verdict
    mean_raw_eb = float(np.mean([per_fd[fd]["auto_bic_eb_ours"]["raw_stats_only"]["rmse"] for fd in per_fd]))
    mean_pure_eb = float(np.mean([per_fd[fd]["auto_bic_eb_ours"]["pure_frozen_ttm"]["rmse"] for fd in per_fd]))
    mean_comb_eb = float(np.mean([per_fd[fd]["auto_bic_eb_ours"]["combined_ttm_plus_stats"]["rmse"] for fd in per_fd]))
    mean_raw_nasa = float(np.mean([per_fd[fd]["auto_bic_eb_ours"]["raw_stats_only"]["nasa_score"] for fd in per_fd]))
    mean_pure_nasa = float(np.mean([per_fd[fd]["auto_bic_eb_ours"]["pure_frozen_ttm"]["nasa_score"] for fd in per_fd]))

    verdict = {
        "mean_eb_raw_stats_rmse": round(mean_raw_eb, 2),
        "mean_eb_pure_ttm_rmse": round(mean_pure_eb, 2),
        "mean_eb_combined_rmse": round(mean_comb_eb, 2),
        "mean_eb_raw_stats_nasa": round(mean_raw_nasa, 1),
        "mean_eb_pure_ttm_nasa": round(mean_pure_nasa, 1),
        "ttm_beats_handcrafted_stats": bool(mean_pure_eb < mean_raw_eb),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"\n==> DIAGNOSTIC 3 VERDICT (Mean FD001-004 under Auto-BIC EB):\n"
        f"    Handcrafted Stats Only: RMSE={mean_raw_eb:.2f}, NASA={mean_raw_nasa:.1f}\n"
        f"    Pure Frozen TTM-r2    : RMSE={mean_pure_eb:.2f}, NASA={mean_pure_nasa:.1f}\n"
        f"    Combined (TTM+Stats)  : RMSE={mean_comb_eb:.2f}\n"
        f"    Pure TTM beats Handcrafted Stats? {verdict['ttm_beats_handcrafted_stats']} [{verdict['runtime_sec']}s]"
    )

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic": "Diagnostic 3: NASA C-MAPSS FD001-FD004 Strict 2x2 Factorial + Auto-BIC EB Shrinkage",
        "verdict": verdict,
        "per_dataset": per_fd,
        "stress_test_5seed": stress,
    }
    out_path = BENCHMARK_DIR / "diag3_cmapss_rigorous.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
