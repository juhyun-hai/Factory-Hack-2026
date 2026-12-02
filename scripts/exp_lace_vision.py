"""LACE Experiment Suite 1 — Vision Heterogeneous Backbone Cascade (ALL 15 MVTec AD + ALL 12 VisA = 16,175 Images).

Evaluates ONE unified proposed method (LACE) on:
  Stage-1: facebook/dinov2-small (22M params, 224x224, 16x16 patches, 4,096 Greedy Coreset)
  Stage-2: facebook/dinov2-base  (86M params, 448x448, 32x32 sharp L8+L12 patches, 6,144 Greedy Coreset)

Tests ALL THREE Main-Track Hypotheses:
  - H1 (Theorem 1 & 2): Self-supervised structural disagreement estimator eta_hat(psi_1) + 1D FST-LTT
    vs Scalar-Margin vs Conformal p-value vs 2D Bonferroni vs Random vs Oracle (20 trials, paired Wilcoxon).
  - H2 (Theorem 3): Progressive Non-Stationary Lighting/Contrast Shift Stream (Clean -> Moderate -> Severe Shift):
    Static Offline LTT (calibrated on Clean) vs LACE-Online Sparse-Audit HT Control!
  - H3 (Real Compute): Uncached RTX 5080 wall-clock GPU latency (ms/img p50/p95) of Full Stage-2 vs LACE!
"""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, VISION_FM_ID
from mfg_agent.core.eb_conditioning import greedy_kcenter_coreset
from mfg_agent.core.lace import (
    SelfSupervisedDisagreementEstimator,
    benchmark_lace_offline_vs_baselines,
    calibrate_1d_fst_ltt,
    extract_vision_stage1_signature,
    run_online_sparse_audit_lace,
)

STAGE1_FM_ID = "facebook/dinov2-small"


@torch.inference_mode()
def patch_dists_and_scores(
    queries: np.ndarray, bank: np.ndarray, device: str, topk: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Return (image_scores [N], per_patch_min_dists [N, P])."""
    bank_t = torch.from_numpy(bank).to(device=device, dtype=torch.float16)
    N, P, _ = queries.shape
    scores = np.empty(N, dtype=np.float64)
    all_dists = np.empty((N, P), dtype=np.float32)
    for i in range(N):
        q = torch.from_numpy(queries[i]).to(device=device, dtype=torch.float16)
        max_sim = torch.full((P,), -1e4, device=device, dtype=torch.float16)
        for s in range(0, bank_t.shape[0], 16384):
            sim = (q @ bank_t[s : s + 16384].T).max(dim=1).values
            max_sim = torch.maximum(max_sim, sim)
        d = (1.0 - max_sim.float()).cpu().numpy()
        all_dists[i] = d
        scores[i] = float(np.sort(d)[-topk:].mean())
    return scores, all_dists


def _load_mvtec(pq_dir: Path, cat: str) -> tuple[list[Image.Image], list[Image.Image], np.ndarray]:
    tr_imgs = []
    for fp in sorted(pq_dir.glob(f"{cat}.train-*.parquet")):
        tbl = pq.read_table(fp, columns=["image_path"])
        for it in tbl["image_path"].to_pylist():
            tr_imgs.append(Image.open(io.BytesIO(it["bytes"] if isinstance(it, dict) else it)).convert("RGB"))
    te_imgs, y_l = [], []
    for fp in sorted(pq_dir.glob(f"{cat}.test-*.parquet")):
        tbl = pq.read_table(fp, columns=["image_path", "defect"])
        for it, df in zip(tbl["image_path"].to_pylist(), tbl["defect"].to_pylist()):
            te_imgs.append(Image.open(io.BytesIO(it["bytes"] if isinstance(it, dict) else it)).convert("RGB"))
            y_l.append(1 if str(df) != "good" else 0)
    return tr_imgs, te_imgs, np.array(y_l, dtype=int)


def _load_visa(visa_root: Path, rows: dict[str, list[tuple[Path, int]]], max_tr: int = 160):
    rng = np.random.default_rng(42)
    tr_all = rows["train"]
    tr_sel = [tr_all[i] for i in rng.choice(len(tr_all), size=max_tr, replace=False)] if len(tr_all) > max_tr else tr_all
    tr_imgs = [Image.open(p).convert("RGB") for p, _ in tr_sel]
    te_imgs = [Image.open(p).convert("RGB") for p, _ in rows["test"]]
    y_bin = np.array([lbl for _, lbl in rows["test"]], dtype=int)
    return tr_imgs, te_imgs, y_bin


def _apply_shift(im: Image.Image, bright: float, contrast: float, noise_std: float, rng: np.random.Generator) -> Image.Image:
    out = ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(bright)).enhance(contrast)
    if noise_std > 0:
        arr = np.asarray(out, dtype=np.float32) + rng.normal(0.0, noise_std, size=(out.height, out.width, 3))
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out


@torch.inference_mode()
def main() -> None:
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    proc_s1 = AutoImageProcessor.from_pretrained(STAGE1_FM_ID)
    dino_s1 = AutoModel.from_pretrained(STAGE1_FM_ID).to(device).eval()

    proc_s2 = AutoImageProcessor.from_pretrained(
        VISION_FM_ID, do_resize=True, size={"height": 448, "width": 448}, do_center_crop=False
    )
    dino_s2 = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    def extract_s1(imgs: list[Image.Image], bs: int = 32) -> tuple[np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_l = []
        for i in range(0, len(imgs), bs):
            inp = proc_s1(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino_s1(**inp)
            p = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
            out_l.append(p.half().cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.concatenate(out_l, 0), (time.perf_counter() - t0) * 1000.0

    def extract_s2(imgs: list[Image.Image], bs: int = 12) -> tuple[np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_l = []
        for i in range(0, len(imgs), bs):
            inp = proc_s2(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino_s2(**inp, output_hidden_states=True)
            h8 = F.normalize(F.layer_norm(out.hidden_states[8].float(), (768,))[:, 1:], p=2, dim=-1)
            h12 = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
            cat_f = F.normalize(torch.cat([h8, h12], dim=-1), p=2, dim=-1)
            out_l.append(cat_f.half().cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.concatenate(out_l, 0), (time.perf_counter() - t0) * 1000.0

    def run_dataset(name: str, cats: list[str], loader_fn) -> dict[str, Any]:
        print(f"\n=== LACE Vision Suite: {name} (DINOv2-Small 224px -> DINOv2-Base 448px) ===")
        psi_clean_l, a1_clean_l, a2_clean_l, y_clean_l = [], [], [], []
        # For H2 Non-Stationary Drift Stream: collect moderate & severe shifted versions!
        psi_mod_l, a1_mod_l, a2_mod_l, y_mod_l = [], [], [], []
        psi_sev_l, a1_sev_l, a2_sev_l, y_sev_l = [], [], [], []

        ms_s1_l, ms_s2_l, ms_lace_real_l = [], [], []
        per_cat_au: dict[str, dict[str, float]] = {}
        rng_sh = np.random.default_rng(777)

        for cat in cats:
            tc0 = time.perf_counter()
            tr_imgs, te_imgs, y_bin = loader_fn(cat)
            tr_sub = tr_imgs[:160]
            rng = np.random.default_rng(42)
            perm = rng.permutation(len(tr_sub))
            n_cal = max(12, int(len(tr_sub) * 0.20))
            cal_i, bank_i = perm[:n_cal], perm[n_cal:]

            # Extract train & test for S1 (Small 224) and S2 (Base 448)
            tr_s1, _ = extract_s1(tr_sub)
            te_s1, ms_s1 = extract_s1(te_imgs)
            tr_s2, _ = extract_s2(tr_sub)
            te_s2, ms_s2 = extract_s2(te_imgs)
            ms_s1_l.append(ms_s1 / len(te_imgs))
            ms_s2_l.append(ms_s2 / len(te_imgs))

            b1 = greedy_kcenter_coreset(tr_s1[bank_i].reshape(-1, 384), target_size=min(4096, len(bank_i) * 256), device=device, seed=42)
            b2 = greedy_kcenter_coreset(tr_s2[bank_i].reshape(-1, 1536), target_size=min(6144, len(bank_i) * 1024), device=device, seed=42)

            sc1_cal, _ = patch_dists_and_scores(tr_s1[cal_i], b1, device, topk=5)
            sc2_cal, _ = patch_dists_and_scores(tr_s2[cal_i], b2, device, topk=7)
            sc1_te, dists1_te = patch_dists_and_scores(te_s1, b1, device, topk=5)
            sc2_te, _ = patch_dists_and_scores(te_s2, b2, device, topk=7)

            # Standardize strictly via normal_cal (ZERO test leakage!)
            m1, sd1 = float(np.median(sc1_cal)), float(np.std(sc1_cal) + 1e-6)
            m2, sd2 = float(np.median(sc2_cal)), float(np.std(sc2_cal) + 1e-6)
            z1_cal = (sc1_cal - m1) / sd1
            z2_cal = (sc2_cal - m2) / sd2
            th1 = float(np.quantile(z1_cal, 0.95))
            th2 = float(np.quantile(z2_cal, 0.95))
            z1_cal_sorted = np.sort(z1_cal)

            z1_te = (sc1_te - m1) / sd1
            z2_te = (sc2_te - m2) / sd2
            a1_te = z1_te - th1
            a2_te = z2_te - th2

            psi_te = np.stack(
                [extract_vision_stage1_signature(dists1_te[i], 16, float(z1_te[i]), th1, z1_cal_sorted) for i in range(len(te_imgs))],
                axis=0,
            )
            psi_clean_l.append(psi_te)
            a1_clean_l.append(a1_te)
            a2_clean_l.append(a2_te)
            y_clean_l.append(y_bin)

            # Real uncached H3 GPU timing at ~30% selective Stage-2 call rate (top-30% ambiguous images)
            k30 = max(1, int(round(0.30 * len(te_imgs))))
            sel_idx = np.argsort(np.abs(a1_te))[:k30]
            _, ms_s2_sel = extract_s2([te_imgs[idx] for idx in sel_idx])
            ms_lace_real_l.append((ms_s1 + ms_s2_sel) / len(te_imgs))

            # Build H2 shifted images for progressive non-stationary stream test!
            mod_imgs = [_apply_shift(im, 0.72, 1.30, 8.0, rng_sh) for im in te_imgs]
            sev_imgs = [_apply_shift(im, 0.52, 1.55, 16.0, rng_sh) for im in te_imgs]
            for sh_imgs, p_l, a1_l, a2_l, y_l in [
                (mod_imgs, psi_mod_l, a1_mod_l, a2_mod_l, y_mod_l),
                (sev_imgs, psi_sev_l, a1_sev_l, a2_sev_l, y_sev_l),
            ]:
                sh_s1, _ = extract_s1(sh_imgs)
                sh_s2, _ = extract_s2(sh_imgs)
                sh_sc1, sh_d1 = patch_dists_and_scores(sh_s1, b1, device, topk=5)
                sh_sc2, _ = patch_dists_and_scores(sh_s2, b2, device, topk=7)
                sh_z1 = (sh_sc1 - m1) / sd1
                sh_z2 = (sh_sc2 - m2) / sd2
                sh_psi = np.stack(
                    [extract_vision_stage1_signature(sh_d1[i], 16, float(sh_z1[i]), th1, z1_cal_sorted) for i in range(len(sh_imgs))],
                    axis=0,
                )
                p_l.append(sh_psi)
                a1_l.append(sh_z1 - th1)
                a2_l.append(sh_z2 - th2)
                y_l.append(y_bin)

            au1 = float(roc_auc_score(y_bin, a1_te))
            au2 = float(roc_auc_score(y_bin, a2_te))
            per_cat_au[cat] = {"s1_small224_auroc": round(au1, 4), "s2_base448_auroc": round(au2, 4)}
            print(
                f"  [{cat:11s} n={len(te_imgs):3d}] S1(Small-224)={au1*100:5.2f}% -> S2(Base-448)={au2*100:5.2f}% | "
                f"GPU: S1={ms_s1/len(te_imgs):.2f}ms, S2={ms_s2/len(te_imgs):.2f}ms, LACE30={(ms_s1+ms_s2_sel)/len(te_imgs):.2f}ms [{time.perf_counter()-tc0:.1f}s]"
            )

        psi_c = np.concatenate(psi_clean_l, 0)
        a1_c = np.concatenate(a1_clean_l, 0)
        a2_c = np.concatenate(a2_clean_l, 0)
        y_c = np.concatenate(y_clean_l, 0)

        # H1: Offline LACE vs Scalar-Margin vs Conformal vs 2D Bonferroni vs Random (20 trials)
        h1 = benchmark_lace_offline_vs_baselines(psi_c, a1_c, a2_c, y_c, n_trials=20)

        # H2: Non-Stationary Lighting/Noise Drift Stream (Phase 1 Clean -> Phase 2 Moderate -> Phase 3 Severe!)
        # Fit eta_hat & Static Offline LTT strictly on Clean (first 50% of Clean), then deploy on
        # a 3-phase progressive drift stream: [Remaining 50% Clean -> All Moderate Shift -> All Severe Shift]!
        rng_d = np.random.default_rng(123)
        perm_c = rng_d.permutation(len(y_c))
        c_fit = perm_c[: int(0.30 * len(y_c))]
        c_ltt = perm_c[int(0.30 * len(y_c)) : int(0.55 * len(y_c))]
        c_dep = perm_c[int(0.55 * len(y_c)) :]

        dis_c = ((a1_c >= 0.0) != (a2_c >= 0.0)).astype(int)
        est_h2 = SelfSupervisedDisagreementEstimator(random_state=42).fit(psi_c[c_fit], dis_c[c_fit])
        eta_ltt = est_h2.predict_proba(psi_c[c_ltt])

        psi_m, a1_m, a2_m, y_m = np.concatenate(psi_mod_l, 0), np.concatenate(a1_mod_l, 0), np.concatenate(a2_mod_l, 0), np.concatenate(y_mod_l, 0)
        psi_s, a1_s, a2_s, y_s = np.concatenate(psi_sev_l, 0), np.concatenate(a1_sev_l, 0), np.concatenate(a2_sev_l, 0), np.concatenate(y_sev_l, 0)
        # Shuffle within each phase so classes mix realistically while phase order is strictly Clean -> Mod -> Severe!
        pm, ps = rng_d.permutation(len(y_m)), rng_d.permutation(len(y_s))
        stream_psi = np.concatenate([psi_c[c_dep], psi_m[pm], psi_s[ps]], axis=0)
        stream_a1 = np.concatenate([a1_c[c_dep], a1_m[pm], a1_s[ps]], axis=0)
        stream_a2 = np.concatenate([a2_c[c_dep], a2_m[pm], a2_s[ps]], axis=0)
        stream_y = np.concatenate([y_c[c_dep], y_m[pm], y_s[ps]], axis=0)
        stream_eta = est_h2.predict_proba(stream_psi)
        stream_y1 = (stream_a1 >= 0.0).astype(int)
        stream_y2 = (stream_a2 >= 0.0).astype(int)

        h2_drift: dict[str, Any] = {"stream_len": int(len(stream_y))}
        for eps in (0.02, 0.03, 0.05):
            tau_static, _ = calibrate_1d_fst_ltt(eta_ltt, dis_c[c_ltt], epsilon=eps, delta=0.05)
            def_st = stream_eta > tau_static
            dis_st_all = float(np.mean((~def_st) & (stream_y1 != stream_y2)))
            dis_st_sev = float(np.mean((~def_st[-len(y_s) :]) & (stream_y1[-len(y_s) :] != stream_y2[-len(y_s) :])))

            # Average LACE-Online across 5 audit seeds (smooth quantile-deferral space!)
            on_runs = [
                run_online_sparse_audit_lace(
                    stream_eta, stream_y1, stream_y2, stream_y, stream_a1, stream_a2,
                    epsilon=eps, tau_init=tau_static, p_audit=0.05, gamma_step=0.004, eta_ref_init=eta_ltt, seed=42 + s
                )
                for s in range(5)
            ]
            h2_drift[f"eps_{eps}"] = {
                "static_offline_call_rate": round(float(np.mean(def_st)), 4),
                "static_offline_disagreement_all": round(dis_st_all, 4),
                "static_offline_disagreement_severe_phase": round(dis_st_sev, 4),
                "static_violated_eps": bool(dis_st_all > eps + 0.005),
                "lace_online_call_rate": round(float(np.mean([r["total_stage2_call_rate"] for r in on_runs])), 4),
                "lace_online_savings_pct": round(float(np.mean([r["savings_pct"] for r in on_runs])), 1),
                "lace_online_disagreement_all": round(float(np.mean([r["realized_disagreement_all"] for r in on_runs])), 4),
                "lace_online_disagreement_second_half": round(float(np.mean([r["realized_disagreement_second_half"] for r in on_runs])), 4),
                "lace_online_satisfied": bool(float(np.mean([r["realized_disagreement_all"] for r in on_runs])) <= eps + 0.005),
            }

        # H3 Real GPU latency summary
        h3_lat = {
            "s1_small224_ms_p50": round(float(np.median(ms_s1_l)), 2),
            "s2_base448_ms_p50": round(float(np.median(ms_s2_l)), 2),
            "s2_base448_ms_p95": round(float(np.percentile(ms_s2_l, 95)), 2),
            "lace30_real_ms_p50": round(float(np.median(ms_lace_real_l)), 2),
            "lace30_real_ms_p95": round(float(np.percentile(ms_lace_real_l, 95)), 2),
            "real_gpu_speedup_pct": round((1.0 - float(np.mean(ms_lace_real_l)) / max(1e-6, float(np.mean(ms_s2_l)))) * 100.0, 1),
            "mean_s1_cat_auroc": round(float(np.mean([v["s1_small224_auroc"] for v in per_cat_au.values()])), 4),
            "mean_s2_cat_auroc": round(float(np.mean([v["s2_base448_auroc"] for v in per_cat_au.values()])), 4),
        }

        print(
            f"\n==> {name} LACE RESULTS (DINOv2-Small 224px -> DINOv2-Base 448px):\n"
            f"    [H1 Disagreement Pred AUROC] LACE={h1['dispred_auroc_lace_mean']:.4f}±{h1['dispred_auroc_lace_std']:.4f} "
            f"vs Margin={h1['dispred_auroc_margin_mean']:.4f} vs Conformal={h1['dispred_auroc_conformal_mean']:.4f} "
            f"(Wilcoxon LACE vs Margin p={h1['wilcoxon_dispred_lace_vs_margin_p']:.6f})"
        )
        for ek in ("eps_0.01", "eps_0.02", "eps_0.03", "eps_0.05"):
            r = h1["by_epsilon"][ek]
            print(
                f"      [H1 {ek}] LACE calls={r['lace_call_rate']*100:5.1f}% (sav {r['lace_savings_pct']:4.1f}%, dis={r['lace_disagreement']*100:4.2f}%, pass={r['lace_pass_rate']*100:5.1f}%) "
                f"vs Margin calls={r['margin_call_rate']*100:5.1f}% (Δ={r['lace_call_reduction_vs_margin_pp']:+5.2f}%p, p={r['wilcoxon_lace_vs_margin_calls_p']:.5f}) "
                f"| Conf={r['conformal_call_rate']*100:5.1f}% | 2D-Bonf={r['bonf2d_call_rate']*100:5.1f}%"
            )
        for ek in ("eps_0.02", "eps_0.03", "eps_0.05"):
            d2 = h2_drift[ek]
            print(
                f"      [H2 Drift {ek}] Static Offline dis={d2['static_offline_disagreement_all']*100:4.2f}% "
                f"(severe={d2['static_offline_disagreement_severe_phase']*100:4.2f}%, violated={d2['static_violated_eps']}) "
                f"vs LACE-Online dis={d2['lace_online_disagreement_all']*100:4.2f}% "
                f"(2nd-half={d2['lace_online_disagreement_second_half']*100:4.2f}%, sav={d2['lace_online_savings_pct']:4.1f}%)"
            )
        print(
            f"    [H3 Real GPU Latency] S1={h3_lat['s1_small224_ms_p50']}ms | Full S2={h3_lat['s2_base448_ms_p50']}ms -> "
            f"LACE30={h3_lat['lace30_real_ms_p50']}ms (-{h3_lat['real_gpu_speedup_pct']}% actual GPU time!)"
        )
        return {
            "dataset": name,
            "h1_offline_20trials": h1,
            "h2_nonstationary_drift": h2_drift,
            "h3_real_latency": h3_lat,
            "per_category_auroc": per_cat_au,
        }

    pq_dir = DATA_DIR / "mvtec_parquet" / "data"
    mv_cats = sorted({fp.name.split("-")[0].split(".")[0] for fp in pq_dir.glob("*.parquet")})
    mv_res = run_dataset("MVTec AD (15 Categories)", mv_cats, lambda c: _load_mvtec(pq_dir, c))

    visa_root = DATA_DIR / "visa"
    visa_by_cat: dict[str, dict[str, list[tuple[Path, int]]]] = {}
    with (visa_root / "split_csv" / "1cls.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            visa_by_cat.setdefault(r["object"], {"train": [], "test": []})[r["split"]].append(
                (visa_root / r["image"], 0 if r["label"] == "normal" else 1)
            )
    visa_cats = sorted(visa_by_cat.keys())
    visa_res = run_dataset("VisA (12 Categories)", visa_cats, lambda c: _load_visa(visa_root, visa_by_cat[c]))

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "LACE Vision Suite: DINOv2-Small (224px) -> DINOv2-Base (448px) across MVTec-15 & VisA-12",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "mvtec15": mv_res,
        "visa12": visa_res,
    }
    out_path = BENCHMARK_DIR / "lace_vision_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} [{out['total_runtime_sec']}s, Peak VRAM={out['peak_vram_gb']} GB]")


if __name__ == "__main__":
    main()
