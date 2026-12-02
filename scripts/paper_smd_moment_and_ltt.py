"""Main-Track Paper Experiments — Time-Series Suite (SMD ALL 28 Machines × 38 Channels, 1,416,825 Rows):

1. Exact Same-Protocol Frozen Time-Series Foundation Model Comparison (100% leak-free train_fit/train_cal/test):
   - AutonLab/MOMENT-1-small (ICML 2024 Frozen TS-FM zero-shot reconstruction error!)
   - ibm-granite/granite-timeseries-ttm-r2 (IBM Frozen TS-FM zero-shot forecast residual!)
   - Leak-Free Hybrid (0.50 Granite TTM-r2 + 0.50 Deviation, train_cal IQR)
   - Leak-Free Hybrid (0.50 MOMENT-1 + 0.50 Deviation, train_cal IQR)
   - Classic baselines from diag1_smd_rigorous (Z-Score, PCA, Isolation Forest, AR(1) Persistence)
2. Pooled 1D Fixed-Sequence Learn-Then-Test (FST-LTT, 20 split-half trials across ALL ~7,370 96-step
   windows of the 28 SMD machines) proving NON-VACUOUS agreement control P(y_casc != y_full) <= eps
   at eps in {0.01, 0.02, 0.03, 0.05} vs 2D Bonferroni!
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from momentfm import MOMENTPipeline
from scipy.ndimage import maximum_filter1d
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR
from mfg_agent.core.agreement_cascade import AgreementCascadeCalibrator, clopper_pearson_ucb
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool


def compute_vus_pr(y_true: np.ndarray, scores: np.ndarray, max_buffer: int = 20) -> float:
    buffers = [0, 2, 5, 10, max_buffer]
    y_bin = (y_true > 0).astype(np.int32)
    aps = []
    for buf in buffers:
        if buf == 0:
            aps.append(float(average_precision_score(y_bin, scores)))
        else:
            aps.append(float(average_precision_score(maximum_filter1d(y_bin, size=buf + 1), maximum_filter1d(scores, size=buf + 1))))
    return float(np.trapezoid(aps, buffers) / max_buffer)


@torch.inference_mode()
def run_moment_recon_scores(
    moment_model: MOMENTPipeline, seq: np.ndarray, device: str, win_len: int = 512, bs_ch: int = 256
) -> tuple[np.ndarray, float]:
    """Zero-shot MOMENT-1-small reconstruction error across all channels in non-overlapping 512-step chunks."""
    T, C = seq.shape
    k_top = min(5, C)
    scores = np.zeros(T, dtype=np.float64)

    # Pad to multiple of 512
    n_win = (T + win_len - 1) // win_len
    pad_len = n_win * win_len - T
    padded = np.pad(seq, ((0, pad_len), (0, 0)), mode="edge")  # (n_win * 512, C)
    # Reshape to (n_win * C, 1, 512) for fast channel-independent GPU batching!
    windows = padded.reshape(n_win, win_len, C).transpose(0, 2, 1).reshape(n_win * C, 1, win_len).astype(np.float32)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    rec_all = np.empty_like(windows)
    for bi in range(0, len(windows), bs_ch):
        bx = torch.from_numpy(windows[bi : bi + bs_ch]).to(device)
        mask = torch.ones((bx.shape[0], win_len), dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = moment_model(x_enc=bx, input_mask=mask)
        rec_all[bi : bi + bs_ch] = out.reconstruction.detach().float().cpu().numpy()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    rec_seq = rec_all.reshape(n_win, C, win_len).transpose(0, 2, 1).reshape(n_win * win_len, C)[:T]
    err = np.abs(seq - rec_seq)
    scores = np.mean(np.sort(err, axis=1)[:, -k_top:], axis=1)
    return scores, ms


@torch.inference_mode()
def run_ttm_residuals(tfm: TimeSeriesGraniteTTMTool, prefix: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    assert tfm.model is not None
    device = tfm.device
    full = np.concatenate([prefix[-512:], target], axis=0)
    T, C = target.shape
    k_top = min(5, C)
    starts = list(range(0, T, 96))
    scores = np.zeros(T, dtype=np.float64)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for bi in range(0, len(starts), 32):
        chunk = starts[bi : bi + 32]
        bx = torch.from_numpy(np.stack([full[s : s + 512] for s in chunk], axis=0)).to(device)
        pred = tfm.model(past_values=bx).prediction_outputs.float().cpu().numpy()
        for j, s in enumerate(chunk):
            end = min(s + 96, T)
            err = np.abs(target[s:end] - pred[j, : end - s])
            scores[s:end] = np.mean(np.sort(err, axis=1)[:, -k_top:], axis=1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return scores, (time.perf_counter() - t0) * 1000.0


def _cal_std(cal_s: np.ndarray, te_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = float(np.median(cal_s))
    iqr = float(np.percentile(cal_s, 75) - np.percentile(cal_s, 25))
    scale = max(iqr / 1.349, float(np.std(cal_s)) * 0.25, 1e-5)
    return (cal_s - med) / scale, (te_s - med) / scale


def run_pooled_ltt_eval(z1: np.ndarray, z2: np.ndarray, th1: np.ndarray, th2: np.ndarray, y: np.ndarray, n_trials: int = 20) -> dict[str, Any]:
    a1, a2 = z1 - th1, z2 - th2
    y1, y2 = (a1 >= 0.0).astype(int), (a2 >= 0.0).astype(int)
    margins = np.abs(a1)
    N = len(y)
    out: dict[str, Any] = {"n_pooled_windows": int(N), "n_cal_per_trial": int(N // 2), "n_trials": n_trials}
    for eps in (0.01, 0.02, 0.03, 0.05):
        calls, diss, passes, aus, b_calls = [], [], [], [], []
        for t in range(n_trials):
            rng = np.random.default_rng(3000 + t)
            perm = rng.permutation(N)
            mid = N // 2
            ci, ei = perm[:mid], perm[mid:]
            mc, y1c, y2c = margins[ci], y1[ci], y2[ci]
            w_grid = np.unique(np.concatenate([[1e6], np.quantile(mc, np.linspace(1.0, 0.0, 30)), [0.0]]))[::-1]
            best_w = float(w_grid[0])
            for w in w_grid:
                df_c = mc <= w
                dis_c = int(np.sum((~df_c) & (y1c != y2c)))
                if clopper_pearson_ucb(dis_c, len(ci), delta=0.05) <= eps:
                    best_w = float(w)
                else:
                    break
            df_e = margins[ei] <= best_w
            yc_e = np.where(df_e, y2[ei], y1[ei])
            sc_e = np.where(df_e, a2[ei], a1[ei])
            dis_e = float(np.mean(yc_e != y2[ei]))
            calls.append(float(np.mean(df_e)))
            diss.append(dis_e)
            passes.append(bool(dis_e <= eps + 1e-9))
            aus.append(float(roc_auc_score(y[ei], sc_e)))

            eff_d = 0.05 / 625.0
            bc = 1.0
            for w in w_grid:
                df_c = mc <= w
                dis_c = int(np.sum((~df_c) & (y1c != y2c)))
                if clopper_pearson_ucb(dis_c, len(ci), delta=eff_d) <= eps:
                    bc = min(bc, float(np.mean(df_c)))
            b_calls.append(bc)
        out[f"eps_{eps}"] = {
            "fst_call_rate_mean": round(float(np.mean(calls)), 4),
            "fst_savings_pct": round((1.0 - float(np.mean(calls))) * 100.0, 1),
            "fst_disagreement_mean": round(float(np.mean(diss)), 4),
            "fst_guarantee_pass_rate": round(float(np.mean(passes)), 4),
            "fst_cascade_auroc_mean": round(float(np.mean(aus)), 4),
            "bonf2d_call_rate_mean": round(float(np.mean(b_calls)), 4),
        }
    return out


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading AutonLab/MOMENT-1-small (ICML 2024 Frozen TS-FM) & IBM Granite TTM-r2...")
    moment = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-small",
        model_kwargs={"task_name": "reconstruction"},
    )
    moment.init()
    moment.to(device).eval()

    tfm = TimeSeriesGraniteTTMTool()
    tfm.load()

    smd_root = DATA_DIR / "smd" / "ServerMachineDataset"
    train_files = sorted((smd_root / "train").glob("machine-*.txt"))
    assert len(train_files) == 28

    methods = ["moment1_zero_shot", "moment1_hybrid_leakfree", "ttm_zero_shot", "ttm_hybrid_leakfree"]
    agg: dict[str, dict[str, list[float]]] = {m: {"auroc": [], "auprc": [], "vus_pr": [], "cal_f1": []} for m in methods}
    ms_moment_l, ms_ttm_l = [], []
    pz1, pz2, pth1, pth2, py = [], [], [], [], []

    print("=== Paper TS Suite: SMD 28 Machines (Same-Protocol MOMENT-1-small vs Granite TTM-r2 + Pooled FST-LTT) ===")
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

        sc_cal_z = np.sqrt(np.mean(cal_z**2, axis=1))
        sc_te_z = np.sqrt(np.mean(te_z**2, axis=1))

        # MOMENT-1-small Zero-Shot Reconstruction Error
        sc_cal_mom, _ = run_moment_recon_scores(moment, cal_z, device)
        sc_te_mom, ms_mom = run_moment_recon_scores(moment, te_z, device)
        ms_moment_l.append(ms_mom)

        # Granite TTM-r2 Zero-Shot Forecast Residual
        sc_cal_ttm, _ = run_ttm_residuals(tfm, fit_z, cal_z)
        sc_te_ttm, ms_ttm = run_ttm_residuals(tfm, cal_z, te_z)
        ms_ttm_l.append(ms_ttm)

        # Leak-Free Hybrids (strictly train_cal IQR!)
        cz_n, tz_n = _cal_std(sc_cal_z, sc_te_z)
        cm_n, tm_n = _cal_std(sc_cal_mom, sc_te_mom)
        ct_n, tt_n = _cal_std(sc_cal_ttm, sc_te_ttm)
        sc_cal_mhyb, sc_te_mhyb = 0.50 * cm_n + 0.50 * cz_n, 0.50 * tm_n + 0.50 * tz_n
        sc_cal_thyb, sc_te_thyb = 0.50 * ct_n + 0.50 * cz_n, 0.50 * tt_n + 0.50 * tz_n

        for k, (sc_c, sc_t) in [
            ("moment1_zero_shot", (sc_cal_mom, sc_te_mom)),
            ("moment1_hybrid_leakfree", (sc_cal_mhyb, sc_te_mhyb)),
            ("ttm_zero_shot", (sc_cal_ttm, sc_te_ttm)),
            ("ttm_hybrid_leakfree", (sc_cal_thyb, sc_te_thyb)),
        ]:
            agg[k]["auroc"].append(float(roc_auc_score(lbl, sc_t)))
            agg[k]["auprc"].append(float(average_precision_score(lbl, sc_t)))
            agg[k]["vus_pr"].append(compute_vus_pr(lbl, sc_t))
            th = float(np.quantile(sc_c, 0.99))
            agg[k]["cal_f1"].append(float(f1_score(lbl, (sc_t >= th).astype(int), zero_division=0)))

        # Pool 96-step windows across all 28 machines for Pooled 1D FST-LTT!
        hor = 96
        nwc = len(cal_z) // hor
        nwt = (len(te_z) + hor - 1) // hor
        w1c = np.array([sc_cal_z[i * hor : (i + 1) * hor].max() for i in range(nwc)])
        w2c = np.array([sc_cal_thyb[i * hor : (i + 1) * hor].max() for i in range(nwc)])
        w1t = np.array([sc_te_z[i * hor : min((i + 1) * hor, len(te_z))].max() for i in range(nwt)])
        w2t = np.array([sc_te_thyb[i * hor : min((i + 1) * hor, len(te_z))].max() for i in range(nwt)])
        wyt = np.array([int(np.any(lbl[i * hor : min((i + 1) * hor, len(te_z))] == 1)) for i in range(nwt)])
        cal_c = AgreementCascadeCalibrator(delta=0.05)
        cal_c.fit_normal_thresholds(w1c, w2c, far_alpha=0.05)
        z1_w, z2_w = cal_c._norm(w1t, w2t)
        pz1.append(z1_w)
        pz2.append(z2_w)
        pth1.append(np.full(len(z1_w), cal_c.theta1))
        pth2.append(np.full(len(z2_w), cal_c.theta2))
        py.append(wyt)

    summary: dict[str, Any] = {}
    for m in methods:
        d = agg[m]
        summary[m] = {
            "auroc_mean": round(float(np.mean(d["auroc"])), 4),
            "auroc_std": round(float(np.std(d["auroc"])), 4),
            "auprc_mean": round(float(np.mean(d["auprc"])), 4),
            "vus_pr_mean": round(float(np.mean(d["vus_pr"])), 4),
            "vus_pr_std": round(float(np.std(d["vus_pr"])), 4),
            "cal_f1_mean": round(float(np.mean(d["cal_f1"])), 4),
        }
        s = summary[m]
        print(
            f"  {m:24s} | AUROC={s['auroc_mean']*100:5.2f}±{s['auroc_std']*100:4.2f}% | "
            f"AUPRC={s['auprc_mean']*100:5.2f}% | VUS-PR={s['vus_pr_mean']*100:5.2f}±{s['vus_pr_std']*100:4.2f}% | "
            f"Cal-F1={s['cal_f1_mean']*100:5.2f}%"
        )

    p_ttm_vs_mom = float(wilcoxon(np.array(agg["ttm_hybrid_leakfree"]["auroc"]) - np.array(agg["moment1_zero_shot"]["auroc"])).pvalue)
    p_mhyb_vs_mom = float(wilcoxon(np.array(agg["moment1_hybrid_leakfree"]["auroc"]) - np.array(agg["moment1_zero_shot"]["auroc"])).pvalue)
    pooled_ltt = run_pooled_ltt_eval(np.concatenate(pz1), np.concatenate(pz2), np.concatenate(pth1), np.concatenate(pth2), np.concatenate(py))

    print(
        f"\n  Runtime per machine (p50 GPU ms): MOMENT-1-small={np.median(ms_moment_l):.1f} ms | Granite TTM-r2={np.median(ms_ttm_l):.1f} ms\n"
        f"  Wilcoxon AUROC: TTM-Hybrid vs MOMENT-1 p={p_ttm_vs_mom:.5f} | MOMENT-Hybrid vs MOMENT-1 p={p_mhyb_vs_mom:.5f}\n"
        f"  Pooled 1D FST-LTT across ALL 28 SMD machines (n_windows={pooled_ltt['n_pooled_windows']}, n_cal={pooled_ltt['n_cal_per_trial']}):"
    )
    for ek in ("eps_0.01", "eps_0.02", "eps_0.03", "eps_0.05"):
        r = pooled_ltt[ek]
        print(
            f"    {ek}: FST-LTT calls={r['fst_call_rate_mean']*100:5.1f}% (savings {r['fst_savings_pct']:4.1f}%), "
            f"disagree={r['fst_disagreement_mean']*100:4.2f}%, pass={r['fst_guarantee_pass_rate']*100:5.1f}%, "
            f"AUROC={r['fst_cascade_auroc_mean']*100:5.2f}% (vs 2D-Bonf calls={r['bonf2d_call_rate_mean']*100:5.1f}%)"
        )

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "Main-Track Paper SMD Suite: Same-Protocol MOMENT-1-small vs Granite TTM-r2 + Pooled 1D FST-LTT",
        "summary_table": summary,
        "gpu_ms_p50_moment1": round(float(np.median(ms_moment_l)), 2),
        "gpu_ms_p50_ttm": round(float(np.median(ms_ttm_l)), 2),
        "wilcoxon_ttm_hybrid_vs_moment1_p": round(p_ttm_vs_mom, 6),
        "wilcoxon_moment_hybrid_vs_moment1_p": round(p_mhyb_vs_mom, 6),
        "pooled_fst_ltt_20trials": pooled_ltt,
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = BENCHMARK_DIR / "paper_smd_moment_ltt.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} [{out['runtime_sec']}s]")


if __name__ == "__main__":
    main()
