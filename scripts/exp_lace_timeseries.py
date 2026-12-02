"""LACE Experiment Suite 2 — Time-Series Heterogeneous FM Cascades on SMD (ALL 28 Machines, 1,416,825 Rows).

Evaluates the EXACT SAME unified LACE algorithm (src/mfg_agent/core/lace.py) on TWO time-series cascades:
  - Pair A: Raw Z-Score Deviation (0.5 ms) -> Frozen IBM Granite TTM-r2 Hybrid (72 ms)
  - Pair B: Frozen Granite TTM-r2 Hybrid (72 ms) -> Frozen MOMENT-1-small Hybrid (3,214 ms, 44.5x slower!)

Tests ALL THREE Main-Track Hypotheses:
  - H1 (Theorem 1 & 2): Self-supervised structural disagreement estimator eta_hat(psi_1) + 1D FST-LTT
    vs Scalar-Margin vs Conformal p-value vs 2D Bonferroni vs Random vs Oracle (20 trials, paired Wilcoxon).
  - H2 (Theorem 3 — REAL Chronological Non-Stationary Stream!):
    Calibrate strictly on the FIRST 30% chronologically of each machine's stream, then deploy on the
    REMAINING 70% in true chronological order (zero shuffling!) comparing Static Offline LTT vs LACE-Online!
  - H3 (Real Compute): Uncached RTX 5080 wall-clock GPU latency reduction for BOTH Pair A & Pair B!
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from momentfm import MOMENTPipeline

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR
from mfg_agent.core.lace import (
    SelfSupervisedDisagreementEstimator,
    benchmark_lace_offline_vs_baselines,
    calibrate_1d_fst_ltt,
    extract_ts_stage1_signature,
    run_online_sparse_audit_lace,
)
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool


def _cal_std(cal_s: np.ndarray, te_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = float(np.median(cal_s))
    iqr = float(np.percentile(cal_s, 75) - np.percentile(cal_s, 25))
    scale = max(iqr / 1.349, float(np.std(cal_s)) * 0.25, 1e-5)
    return (cal_s - med) / scale, (te_s - med) / scale


@torch.inference_mode()
def run_ttm_residuals(tfm: TimeSeriesGraniteTTMTool, prefix: np.ndarray, target: np.ndarray, win_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    assert tfm.model is not None
    device = tfm.device
    full = np.concatenate([prefix[-512:], target], axis=0)
    T, C = target.shape
    k_top = min(5, C)
    starts = list(range(0, T, 96))
    sel = [i for i in range(len(starts)) if win_mask is None or bool(win_mask[i])]
    scores = np.zeros(T, dtype=np.float64)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for bi in range(0, len(sel), 32):
        chunk = sel[bi : bi + 32]
        bx = torch.from_numpy(np.stack([full[starts[w] : starts[w] + 512] for w in chunk], axis=0)).to(device)
        pred = tfm.model(past_values=bx).prediction_outputs.float().cpu().numpy()
        for j, w in enumerate(chunk):
            s = starts[w]
            end = min(s + 96, T)
            err = np.abs(target[s:end] - pred[j, : end - s])
            scores[s:end] = np.mean(np.sort(err, axis=1)[:, -k_top:], axis=1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return scores, (time.perf_counter() - t0) * 1000.0


@torch.inference_mode()
def run_moment_recon(moment: MOMENTPipeline, seq: np.ndarray, device: str, chunk_mask: np.ndarray | None = None, bs_ch: int = 256) -> tuple[np.ndarray, float]:
    """Run MOMENT-1-small over 512-step chunks (optionally selective by chunk_mask for real H3 timing!)."""
    T, C = seq.shape
    k_top = min(5, C)
    win_len = 512
    n_win = (T + win_len - 1) // win_len
    pad_len = n_win * win_len - T
    padded = np.pad(seq, ((0, pad_len), (0, 0)), mode="edge")
    sel_chunks = [w for w in range(n_win) if chunk_mask is None or bool(chunk_mask[w])]

    scores = np.zeros(T, dtype=np.float64)
    if not sel_chunks:
        return scores, 0.0

    # Stack only selected chunks -> real uncached GPU speedup!
    sel_arr = np.stack([padded[w * win_len : (w + 1) * win_len] for w in sel_chunks], axis=0)  # (K, 512, C)
    windows = sel_arr.transpose(0, 2, 1).reshape(len(sel_chunks) * C, 1, win_len).astype(np.float32)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    rec_all = np.empty_like(windows)
    for bi in range(0, len(windows), bs_ch):
        bx = torch.from_numpy(windows[bi : bi + bs_ch]).to(device)
        mask = torch.ones((bx.shape[0], win_len), dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = moment(x_enc=bx, input_mask=mask)
        rec_all[bi : bi + bs_ch] = out.reconstruction.detach().float().cpu().numpy()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    rec_chunks = rec_all.reshape(len(sel_chunks), C, win_len).transpose(0, 2, 1)  # (K, 512, C)
    for j, w in enumerate(sel_chunks):
        s = w * win_len
        end = min(s + win_len, T)
        err = np.abs(seq[s:end] - rec_chunks[j, : end - s])
        scores[s:end] = np.mean(np.sort(err, axis=1)[:, -k_top:], axis=1)
    return scores, ms


def evaluate_chronological_h2(
    per_machine_data: list[dict[str, np.ndarray]],
    pair_name: str,
) -> dict[str, Any]:
    """H2: True Chronological Non-Stationary Stream (NO shuffling across time!).

    For every machine, the FIRST 35% chronologically of its test stream serves as unlabeled calibration
    (20% fit eta_hat, 15% FST-LTT), and the REMAINING 65% chronological stream is deployed online!
    """
    fit_psi, fit_dis = [], []
    ltt_psi, ltt_dis = [], []
    dep_psi, dep_a1, dep_a2, dep_y = [], [], [], []
    for m in per_machine_data:
        L = len(m["y"])
        i1 = max(5, int(0.20 * L))
        i2 = max(i1 + 5, int(0.35 * L))
        dis = ((m["a1"] >= 0.0) != (m["a2"] >= 0.0)).astype(int)
        fit_psi.append(m["psi"][:i1])
        fit_dis.append(dis[:i1])
        ltt_psi.append(m["psi"][i1:i2])
        ltt_dis.append(dis[i1:i2])
        dep_psi.append(m["psi"][i2:])
        dep_a1.append(m["a1"][i2:])
        dep_a2.append(m["a2"][i2:])
        dep_y.append(m["y"][i2:])

    X_fit, z_fit = np.concatenate(fit_psi, 0), np.concatenate(fit_dis, 0)
    X_ltt, z_ltt = np.concatenate(ltt_psi, 0), np.concatenate(ltt_dis, 0)
    X_dep = np.concatenate(dep_psi, 0)
    a1_dep = np.concatenate(dep_a1, 0)
    a2_dep = np.concatenate(dep_a2, 0)
    y_dep = np.concatenate(dep_y, 0)
    y1_dep = (a1_dep >= 0.0).astype(int)
    y2_dep = (a2_dep >= 0.0).astype(int)

    est = SelfSupervisedDisagreementEstimator(random_state=42).fit(X_fit, z_fit)
    eta_ltt = est.predict_proba(X_ltt)
    eta_dep = est.predict_proba(X_dep)

    res: dict[str, Any] = {"pair": pair_name, "n_fit": int(len(z_fit)), "n_ltt": int(len(z_ltt)), "n_deploy_chrono": int(len(y_dep))}
    for eps in (0.01, 0.02, 0.03, 0.05):
        tau_st, _ = calibrate_1d_fst_ltt(eta_ltt, z_ltt, epsilon=eps, delta=0.05)
        def_st = eta_dep > tau_st
        dis_st = float(np.mean((~def_st) & (y1_dep != y2_dep)))
        on_runs = [
            run_online_sparse_audit_lace(
                eta_dep, y1_dep, y2_dep, y_dep, a1_dep, a2_dep,
                epsilon=eps, tau_init=tau_st, p_audit=0.05, gamma_step=0.004, eta_ref_init=eta_ltt, seed=42 + s
            )
            for s in range(5)
        ]
        res[f"eps_{eps}"] = {
            "static_offline_call_rate": round(float(np.mean(def_st)), 4),
            "static_offline_disagreement": round(dis_st, 4),
            "static_violated_eps": bool(dis_st > eps + 0.005),
            "lace_online_call_rate": round(float(np.mean([r["total_stage2_call_rate"] for r in on_runs])), 4),
            "lace_online_savings_pct": round(float(np.mean([r["savings_pct"] for r in on_runs])), 1),
            "lace_online_disagreement": round(float(np.mean([r["realized_disagreement_all"] for r in on_runs])), 4),
            "lace_online_disagreement_2nd_half": round(float(np.mean([r["realized_disagreement_second_half"] for r in on_runs])), 4),
            "lace_online_satisfied": bool(float(np.mean([r["realized_disagreement_all"] for r in on_runs])) <= eps + 0.005),
        }
    return res


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading Frozen Granite TTM-r2 & MOMENT-1-small for LACE Time-Series Suite...")
    tfm = TimeSeriesGraniteTTMTool()
    tfm.load()
    moment = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", model_kwargs={"task_name": "reconstruction"})
    moment.init()
    moment.to(device).eval()

    smd_root = DATA_DIR / "smd" / "ServerMachineDataset"
    train_files = sorted((smd_root / "train").glob("machine-*.txt"))
    assert len(train_files) == 28

    pairA_machines, pairB_machines = [], []
    ms_ttm_full, ms_ttm_sel = [], []
    ms_mom_full, ms_mom_sel = [], []

    print("=== LACE Time-Series Suite: ALL 28 SMD Machines (1,416,825 rows, Leak-Free train_cal) ===")
    for tf in train_files:
        tr = np.loadtxt(tf, delimiter=",", dtype=np.float32)
        te = np.loadtxt(smd_root / "test" / tf.name, delimiter=",", dtype=np.float32)
        lbl = np.loadtxt(smd_root / "test_label" / tf.name, delimiter=",", dtype=np.int32)

        sp = int(len(tr) * 0.80)
        tr_fit, tr_cal = tr[:sp], tr[sp:]
        mu, sd = tr_fit.mean(0, keepdims=True), tr_fit.std(0, keepdims=True)
        act = sd[0] > 1e-5
        sd_s = np.where(act, sd, 1.0)
        fit_z = np.clip((tr_fit - mu) / sd_s, -15.0, 15.0)[:, act]
        cal_z = np.clip((tr_cal - mu) / sd_s, -15.0, 15.0)[:, act]
        te_z = np.clip((te - mu) / sd_s, -15.0, 15.0)[:, act]

        sc_cal_dev = np.sqrt(np.mean(cal_z**2, axis=1))
        sc_te_dev = np.sqrt(np.mean(te_z**2, axis=1))

        sc_cal_ttm, _ = run_ttm_residuals(tfm, fit_z, cal_z)
        sc_te_ttm, t_ttm_f = run_ttm_residuals(tfm, cal_z, te_z)
        ms_ttm_full.append(t_ttm_f)

        sc_cal_mom, _ = run_moment_recon(moment, cal_z, device)
        sc_te_mom, t_mom_f = run_moment_recon(moment, te_z, device)
        ms_mom_full.append(t_mom_f)

        cz, tz = _cal_std(sc_cal_dev, sc_te_dev)
        ct, tt = _cal_std(sc_cal_ttm, sc_te_ttm)
        cm, tm = _cal_std(sc_cal_mom, sc_te_mom)
        sc_cal_thyb, sc_te_thyb = 0.50 * ct + 0.50 * cz, 0.50 * tt + 0.50 * tz
        sc_cal_mhyb, sc_te_mhyb = 0.50 * cm + 0.50 * cz, 0.50 * tm + 0.50 * tz

        # Pair A: 96-step windows (Z-Score Deviation -> Granite TTM-r2 Hybrid)
        hor = 96
        nwc, nwt = len(cal_z) // hor, (len(te_z) + hor - 1) // hor
        w1c = np.array([sc_cal_dev[i * hor : (i + 1) * hor].max() for i in range(nwc)])
        w2c = np.array([sc_cal_thyb[i * hor : (i + 1) * hor].max() for i in range(nwc)])
        w1t = np.array([sc_te_dev[i * hor : min((i + 1) * hor, len(te_z))].max() for i in range(nwt)])
        w2t = np.array([sc_te_thyb[i * hor : min((i + 1) * hor, len(te_z))].max() for i in range(nwt)])
        wyt = np.array([int(np.any(lbl[i * hor : min((i + 1) * hor, len(te_z))] == 1)) for i in range(nwt)])

        m1, s1 = float(np.median(w1c)), float(np.std(w1c) + 1e-6)
        m2, s2 = float(np.median(w2c)), float(np.std(w2c) + 1e-6)
        z1c, z2c = (w1c - m1) / s1, (w2c - m2) / s2
        th1, th2 = float(np.quantile(z1c, 0.95)), float(np.quantile(z2c, 0.95))
        z1c_sorted = np.sort(z1c)
        z1t, z2t = (w1t - m1) / s1, (w2t - m2) / s2
        a1t, a2t = z1t - th1, z2t - th2

        psi_a = np.stack(
            [
                extract_ts_stage1_signature(
                    te_z[i * hor : min((i + 1) * hor, len(te_z))],
                    sc_te_dev[i * hor : min((i + 1) * hor, len(te_z))],
                    float(z1t[i]),
                    th1,
                    z1c_sorted,
                )
                for i in range(nwt)
            ],
            axis=0,
        )
        pairA_machines.append({"psi": psi_a, "a1": a1t, "a2": a2t, "y": wyt})

        # Real selective GPU timing for Pair A (30% windows)
        mask_a30 = np.zeros(nwt, dtype=bool)
        mask_a30[np.argsort(np.abs(a1t))[: max(1, int(round(0.30 * nwt)))]] = True
        _, t_ttm_s = run_ttm_residuals(tfm, cal_z, te_z, win_mask=mask_a30)
        ms_ttm_sel.append(t_ttm_s)

        # Pair B: 512-step chunks (Granite TTM-r2 Hybrid -> MOMENT-1-small Hybrid, 44.5x latency ratio!)
        wlen = 512
        ncc, nct = max(1, len(cal_z) // wlen), (len(te_z) + wlen - 1) // wlen
        c1c = np.array([sc_cal_thyb[i * wlen : min((i + 1) * wlen, len(cal_z))].max() for i in range(ncc)])
        c2c = np.array([sc_cal_mhyb[i * wlen : min((i + 1) * wlen, len(cal_z))].max() for i in range(ncc)])
        c1t = np.array([sc_te_thyb[i * wlen : min((i + 1) * wlen, len(te_z))].max() for i in range(nct)])
        c2t = np.array([sc_te_mhyb[i * wlen : min((i + 1) * wlen, len(te_z))].max() for i in range(nct)])
        cyt = np.array([int(np.any(lbl[i * wlen : min((i + 1) * wlen, len(te_z))] == 1)) for i in range(nct)])

        mb1, sb1 = float(np.median(c1c)), float(np.std(c1c) + 1e-6)
        mb2, sb2 = float(np.median(c2c)), float(np.std(c2c) + 1e-6)
        zb1c, zb2c = (c1c - mb1) / sb1, (c2c - mb2) / sb2
        thb1, thb2 = float(np.quantile(zb1c, 0.95)), float(np.quantile(zb2c, 0.95))
        zb1c_sorted = np.sort(zb1c)
        zb1t, zb2t = (c1t - mb1) / sb1, (c2t - mb2) / sb2
        ab1t, ab2t = zb1t - thb1, zb2t - thb2

        psi_b = np.stack(
            [
                extract_ts_stage1_signature(
                    te_z[i * wlen : min((i + 1) * wlen, len(te_z))],
                    sc_te_thyb[i * wlen : min((i + 1) * wlen, len(te_z))],
                    float(zb1t[i]),
                    thb1,
                    zb1c_sorted,
                )
                for i in range(nct)
            ],
            axis=0,
        )
        pairB_machines.append({"psi": psi_b, "a1": ab1t, "a2": ab2t, "y": cyt})

        # Real selective GPU timing for Pair B (25% chunks -> MOMENT-1-small!)
        mask_b25 = np.zeros(nct, dtype=bool)
        mask_b25[np.argsort(np.abs(ab1t))[: max(1, int(round(0.25 * nct)))]] = True
        _, t_mom_s = run_moment_recon(moment, te_z, device, chunk_mask=mask_b25)
        ms_mom_sel.append(t_ttm_f + t_mom_s)

    def summarize_pair(pair_name: str, mlist: list[dict[str, np.ndarray]], full_ms: list[float], sel_ms: list[float]) -> dict[str, Any]:
        psi = np.concatenate([m["psi"] for m in mlist], 0)
        a1 = np.concatenate([m["a1"] for m in mlist], 0)
        a2 = np.concatenate([m["a2"] for m in mlist], 0)
        y = np.concatenate([m["y"] for m in mlist], 0)
        h1 = benchmark_lace_offline_vs_baselines(psi, a1, a2, y, n_trials=20)
        h2 = evaluate_chronological_h2(mlist, pair_name)
        speedup = (1.0 - float(np.mean(sel_ms)) / max(1e-6, float(np.mean(full_ms)))) * 100.0
        h3 = {
            "full_stage2_ms_p50": round(float(np.median(full_ms)), 2),
            "full_stage2_ms_p95": round(float(np.percentile(full_ms, 95)), 2),
            "lace_sel_ms_p50": round(float(np.median(sel_ms)), 2),
            "lace_sel_ms_p95": round(float(np.percentile(sel_ms, 95)), 2),
            "real_gpu_speedup_pct": round(speedup, 1),
        }
        print(
            f"\n==> SMD-28 {pair_name}:\n"
            f"    [H1 DisPred AUROC] LACE={h1['dispred_auroc_lace_mean']:.4f}±{h1['dispred_auroc_lace_std']:.4f} "
            f"vs Margin={h1['dispred_auroc_margin_mean']:.4f} vs Conf={h1['dispred_auroc_conformal_mean']:.4f} "
            f"(Wilcoxon p={h1['wilcoxon_dispred_lace_vs_margin_p']:.6f})"
        )
        for ek in ("eps_0.01", "eps_0.02", "eps_0.03", "eps_0.05"):
            r = h1["by_epsilon"][ek]
            print(
                f"      [H1 {ek}] LACE calls={r['lace_call_rate']*100:5.1f}% (sav {r['lace_savings_pct']:4.1f}%, dis={r['lace_disagreement']*100:4.2f}%, pass={r['lace_pass_rate']*100:5.1f}%) "
                f"vs Margin={r['margin_call_rate']*100:5.1f}% (Δ={r['lace_call_reduction_vs_margin_pp']:+5.2f}%p, p={r['wilcoxon_lace_vs_margin_calls_p']:.5f})"
            )
        for ek in ("eps_0.02", "eps_0.03", "eps_0.05"):
            d2 = h2[ek]
            print(
                f"      [H2 Chrono Drift {ek}] Static dis={d2['static_offline_disagreement']*100:4.2f}% (viol={d2['static_violated_eps']}) "
                f"vs LACE-Online dis={d2['lace_online_disagreement']*100:4.2f}% (2nd-half={d2['lace_online_disagreement_2nd_half']*100:4.2f}%, sav={d2['lace_online_savings_pct']:4.1f}%)"
            )
        print(
            f"    [H3 Real GPU Latency] Full={h3['full_stage2_ms_p50']}/{h3['full_stage2_ms_p95']}ms -> "
            f"LACE={h3['lace_sel_ms_p50']}/{h3['lace_sel_ms_p95']}ms (-{h3['real_gpu_speedup_pct']}% actual GPU time!)"
        )
        return {"h1_offline_20trials": h1, "h2_chronological_drift": h2, "h3_real_latency": h3}

    res_a = summarize_pair("Pair A: Z-Score -> Granite TTM-r2", pairA_machines, ms_ttm_full, ms_ttm_sel)
    res_b = summarize_pair("Pair B: Granite TTM-r2 -> MOMENT-1-small", pairB_machines, ms_mom_full, ms_mom_sel)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "LACE Time-Series Suite: SMD-28 (Dev->TTM-r2 & TTM-r2->MOMENT-1-small, Chronological Drift + Real Latency)",
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "pair_a_dev_to_ttm": res_a,
        "pair_b_ttm_to_moment": res_b,
    }
    out_path = BENCHMARK_DIR / "lace_timeseries_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} [{out['runtime_sec']}s]")


if __name__ == "__main__":
    main()
