"""LACE Experiment Suite 3 — TRUE Cross-Modal 3-Sensor Cascade on ICLR 2025 MulSen-AD!

Official ICLR 2025 MulSen-AD (ALL 15 Industrial Categories, 1,391 train + 644 test = 2,035 fully paired 3-modal samples):
  - Stage-1 (Low-Cost Single Sensor): 2D RGB Camera Only (facebook/dinov2-small, 224x224, 22M params)
  - Stage-2 (Full 3-Modal Inspection):
      2D RGB (dinov2-base 448px)
    + Thermal Infrared IR (dinov2-base 224px)
    + 3D Laser Point Cloud (.stl -> 224x224 Depth + Surface-Normal-X + Surface-Normal-Y map -> dinov2-base 224px)
    Fused strictly using normal_cal standardization (ZERO test leakage, ZERO FM fine-tuning, ZERO anomaly labels!).

Tests ALL THREE Main-Track Hypotheses on a TRUE Cross-Modal Industrial Benchmark:
  - H1 (Theorem 1 & 2): Self-supervised structural disagreement estimator eta_hat(psi_1) + 1D FST-LTT
    vs Scalar-Margin vs Conformal p-value vs 2D Bonferroni (20 splits, paired Wilcoxon).
  - H2 (Theorem 3 — Physically Realistic Cross-Modal Drift!):
    Visible RGB camera experiences progressive darkening/noise shift while Thermal IR & 3D Laser remain
    physically invariant to visible lighting! Static Offline LTT vs LACE-Online Sparse-Audit HT Control!
  - H3 (Real Compute): Real uncached RTX 5080 GPU + 3D .stl parsing/rendering wall-clock latency
    comparing Full 3-Modal Stage-2 vs LACE Selective Cross-Modal Escalation!
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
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
STL_DTYPE = np.dtype([("normal", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("v3", "<f4", 3), ("attr", "<u2")])


def stl_to_depth_normal_rgb(stl_path: Path, size: int = 224) -> Image.Image:
    """Fast pure-NumPy rasterization of binary 3D STL laser scan -> 224x224 [Z-Depth, Normal_X, Normal_Y] RGB image."""
    raw = stl_path.read_bytes()
    tris = np.frombuffer(raw[84:], dtype=STL_DTYPE)
    # Centroids & unit surface normals
    pts = (tris["v1"] + tris["v2"] + tris["v3"]) * (1.0 / 3.0)  # (M, 3)
    norms = tris["normal"]  # (M, 3), already unit-normalized
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    # Robust per-scan tight XY viewport preserving aspect ratio (no geometric distortion!)
    x0, x1 = float(np.percentile(x, 0.5)), float(np.percentile(x, 99.5))
    y0, y1 = float(np.percentile(y, 0.5)), float(np.percentile(y, 99.5))
    span = max(x1 - x0, y1 - y0, 1e-4)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    ix = np.clip(((x - (cx - 0.5 * span)) / span * (size - 1)).astype(np.int32), 0, size - 1)
    iy = np.clip(((y - (cy - 0.5 * span)) / span * (size - 1)).astype(np.int32), 0, size - 1)

    # Normalize Z robustly within scan height range (captures dents, bumps, missing material cleanly!)
    z0, z1 = float(np.percentile(z, 1.0)), float(np.percentile(z, 99.0))
    z_norm = np.clip((z - z0) / max(z1 - z0, 1e-4), 0.0, 1.0)
    nx_norm = np.clip(0.5 * (norms[:, 0] + 1.0), 0.0, 1.0)
    ny_norm = np.clip(0.5 * (norms[:, 1] + 1.0), 0.0, 1.0)

    # Sort ascending by z so highest surface (top-facing Z-buffer) overwrites lower occluded triangles
    order = np.argsort(z)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    ix_o, iy_o = ix[order], iy[order]
    img[iy_o, ix_o, 0] = (z_norm[order] * 255.0).astype(np.uint8)
    img[iy_o, ix_o, 1] = (nx_norm[order] * 255.0).astype(np.uint8)
    img[iy_o, ix_o, 2] = (ny_norm[order] * 255.0).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


@torch.inference_mode()
def patch_dists_and_scores(queries: np.ndarray, bank: np.ndarray, device: str, topk: int = 5) -> tuple[np.ndarray, np.ndarray]:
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


def _apply_rgb_shift(im: Image.Image, bright: float, contrast: float, noise_std: float, rng: np.random.Generator) -> Image.Image:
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

    proc_224 = AutoImageProcessor.from_pretrained(VISION_FM_ID)
    proc_448 = AutoImageProcessor.from_pretrained(
        VISION_FM_ID, do_resize=True, size={"height": 448, "width": 448}, do_center_crop=False
    )
    dino_b = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    def ext_s1(imgs: list[Image.Image], bs: int = 32) -> tuple[np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_l = []
        for i in range(0, len(imgs), bs):
            inp = proc_s1(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino_s1(**inp)
            out_l.append(F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1).half().cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.concatenate(out_l, 0), (time.perf_counter() - t0) * 1000.0

    def ext_b224(imgs: list[Image.Image], bs: int = 24) -> tuple[np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_l = []
        for i in range(0, len(imgs), bs):
            inp = proc_224(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino_b(**inp, output_hidden_states=True)
            h8 = F.normalize(F.layer_norm(out.hidden_states[8].float(), (768,))[:, 1:], p=2, dim=-1)
            h12 = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
            out_l.append(F.normalize(torch.cat([h8, h12], dim=-1), p=2, dim=-1).half().cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.concatenate(out_l, 0), (time.perf_counter() - t0) * 1000.0

    def ext_b448(imgs: list[Image.Image], bs: int = 12) -> tuple[np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_l = []
        for i in range(0, len(imgs), bs):
            inp = proc_448(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino_b(**inp, output_hidden_states=True)
            h8 = F.normalize(F.layer_norm(out.hidden_states[8].float(), (768,))[:, 1:], p=2, dim=-1)
            h12 = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
            out_l.append(F.normalize(torch.cat([h8, h12], dim=-1), p=2, dim=-1).half().cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.concatenate(out_l, 0), (time.perf_counter() - t0) * 1000.0

    root = DATA_DIR / "mulsen_ad" / "MulSen_AD"
    cats = sorted([p.name for p in root.iterdir() if p.is_dir()])
    assert len(cats) == 15

    print(f"=== LACE Cross-Modal 3-Sensor Suite: ICLR 2025 MulSen-AD (ALL {len(cats)} Categories, RGB -> RGB+IR+3D) ===")
    per_cat: dict[str, Any] = {}
    psi_c_l, a1_c_l, a2_c_l, y_c_l = [], [], [], []
    psi_m_l, a1_m_l, a2_m_l, y_m_l = [], [], [], []
    psi_s_l, a1_s_l, a2_s_l, y_s_l = [], [], [], []
    ms_s1_l, ms_s2_l, ms_lace30_l = [], [], []
    rng_sh = np.random.default_rng(777)

    for cat in cats:
        tc0 = time.perf_counter()
        cdir = root / cat

        # Load paired 3-modal Train & Test paths
        tr_ids = sorted([p.stem for p in (cdir / "RGB" / "train").glob("*.png")])
        tr_rgb = [Image.open(cdir / "RGB" / "train" / f"{i}.png").convert("RGB") for i in tr_ids]
        tr_ir = [Image.open(cdir / "Infrared" / "train" / f"{i}.png").convert("RGB") for i in tr_ids]
        tr_pc = [stl_to_depth_normal_rgb(cdir / "Pointcloud" / "train" / f"{i}.stl") for i in tr_ids]

        te_rgb_paths, te_ir_paths, te_pc_paths, y_l = [], [], [], []
        for ddir in sorted((cdir / "RGB" / "test").iterdir()):
            if ddir.is_dir():
                for p in sorted(ddir.glob("*.png")):
                    ir_p = cdir / "Infrared" / "test" / ddir.name / p.name
                    pc_p = cdir / "Pointcloud" / "test" / ddir.name / f"{p.stem}.stl"
                    if ir_p.exists() and pc_p.exists():
                        te_rgb_paths.append(p)
                        te_ir_paths.append(ir_p)
                        te_pc_paths.append(pc_p)
                        y_l.append(0 if ddir.name == "good" else 1)
        y_bin = np.array(y_l, dtype=int)
        te_rgb = [Image.open(p).convert("RGB") for p in te_rgb_paths]
        te_ir = [Image.open(p).convert("RGB") for p in te_ir_paths]

        # Time 3D STL parsing + rendering cleanly on Test (this is REAL Stage-2 sensor/compute cost!)
        t_stl0 = time.perf_counter()
        te_pc = [stl_to_depth_normal_rgb(p) for p in te_pc_paths]
        ms_stl_all = (time.perf_counter() - t_stl0) * 1000.0

        # Strict 80/20 train_bank / normal_cal split (ZERO test leakage!)
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(tr_ids))
        n_cal = max(12, int(len(tr_ids) * 0.20))
        cal_i, bank_i = perm[:n_cal], perm[n_cal:]

        # --- Stage-1: 2D RGB Only (DINOv2-Small 224px) ---
        tr_rgb_s1, _ = ext_s1(tr_rgb)
        te_rgb_s1, ms_s1 = ext_s1(te_rgb)
        b_s1 = greedy_kcenter_coreset(tr_rgb_s1[bank_i].reshape(-1, 384), target_size=min(4096, len(bank_i) * 256), device=device, seed=42)
        sc1_cal, _ = patch_dists_and_scores(tr_rgb_s1[cal_i], b_s1, device, topk=5)
        sc1_te, dists1_te = patch_dists_and_scores(te_rgb_s1, b_s1, device, topk=5)

        # --- Stage-2 Full 3-Modal: RGB (448px) + Thermal IR (224px) + 3D Laser Depth/Normal (224px) ---
        tr_rgb_b, _ = ext_b448(tr_rgb)
        te_rgb_b, ms_rgb_b = ext_b448(te_rgb)
        tr_ir_b, _ = ext_b224(tr_ir)
        te_ir_b, ms_ir_b = ext_b224(te_ir)
        tr_pc_b, _ = ext_b224(tr_pc)
        te_pc_b, ms_pc_b = ext_b224(te_pc)
        ms_s2_total = ms_stl_all + ms_rgb_b + ms_ir_b + ms_pc_b

        b_rgb = greedy_kcenter_coreset(tr_rgb_b[bank_i].reshape(-1, 1536), target_size=min(6144, len(bank_i) * 1024), device=device, seed=42)
        b_ir = greedy_kcenter_coreset(tr_ir_b[bank_i].reshape(-1, 1536), target_size=min(4096, len(bank_i) * 256), device=device, seed=42)
        b_pc = greedy_kcenter_coreset(tr_pc_b[bank_i].reshape(-1, 1536), target_size=min(4096, len(bank_i) * 256), device=device, seed=42)

        sr_cal, _ = patch_dists_and_scores(tr_rgb_b[cal_i], b_rgb, device, topk=7)
        sr_te, _ = patch_dists_and_scores(te_rgb_b, b_rgb, device, topk=7)
        si_cal, _ = patch_dists_and_scores(tr_ir_b[cal_i], b_ir, device, topk=5)
        si_te, _ = patch_dists_and_scores(te_ir_b, b_ir, device, topk=5)
        sp_cal, _ = patch_dists_and_scores(tr_pc_b[cal_i], b_pc, device, topk=5)
        sp_te, _ = patch_dists_and_scores(te_pc_b, b_pc, device, topk=5)

        # Standardize EACH modality strictly via normal_cal robust scale (0% test leakage!)
        # Soft-clip standardized z-scores to [-3, 12] so a single noisy sensor outlier cannot hijack fusion!
        def _std_cal(c_s: np.ndarray, t_s: np.ndarray):
            m = float(np.median(c_s))
            iqr = float(np.percentile(c_s, 75) - np.percentile(c_s, 25))
            sd = max(iqr / 1.349, float(np.std(c_s)) * 0.5, 1e-4)
            return np.clip((c_s - m) / sd, -3.0, 12.0), np.clip((t_s - m) / sd, -3.0, 12.0), m, sd

        zr_c, zr_t, mr, sdr = _std_cal(sr_cal, sr_te)
        zi_c, zi_t, _, _ = _std_cal(si_cal, si_te)
        zp_c, zp_t, _, _ = _std_cal(sp_cal, sp_te)

        # 3-Modal Stage-2 score: positive-excess sum (catches ANY sensor's true anomaly cleanly without negative cancellation!)
        sc2_cal = np.maximum(0.0, zr_c) + np.maximum(0.0, zi_c) + 0.7 * np.maximum(0.0, zp_c)
        sc2_te = np.maximum(0.0, zr_t) + np.maximum(0.0, zi_t) + 0.7 * np.maximum(0.0, zp_t)

        z1_c, z1_t, m1, sd1 = _std_cal(sc1_cal, sc1_te)
        z2_c, z2_t, m2, sd2 = _std_cal(sc2_cal, sc2_te)
        th1 = float(np.quantile(z1_c, 0.95))
        th2 = float(np.quantile(z2_c, 0.95))
        z1_c_sorted = np.sort(z1_c)

        a1_t, a2_t = z1_t - th1, z2_t - th2
        psi_t = np.stack(
            [extract_vision_stage1_signature(dists1_te[i], 16, float(z1_t[i]), th1, z1_c_sorted) for i in range(len(te_rgb))],
            axis=0,
        )
        psi_c_l.append(psi_t)
        a1_c_l.append(a1_t)
        a2_c_l.append(a2_t)
        y_c_l.append(y_bin)

        # H3 Real Uncached End-to-End Cross-Modal Timing (at 30% Stage-2 escalation!)
        k30 = max(1, int(round(0.30 * len(te_rgb))))
        sel = np.argsort(np.abs(a1_t))[:k30]
        t_sel0 = time.perf_counter()
        sel_pc_imgs = [stl_to_depth_normal_rgb(te_pc_paths[idx]) for idx in sel]
        ms_stl_sel = (time.perf_counter() - t_sel0) * 1000.0
        _, ms_r_sel = ext_b448([te_rgb[idx] for idx in sel])
        _, ms_i_sel = ext_b224([te_ir[idx] for idx in sel])
        _, ms_p_sel = ext_b224(sel_pc_imgs)
        ms_lace30_total = ms_s1 + ms_stl_sel + ms_r_sel + ms_i_sel + ms_p_sel

        ms_s1_l.append(ms_s1 / len(te_rgb))
        ms_s2_l.append(ms_s2_total / len(te_rgb))
        ms_lace30_l.append(ms_lace30_total / len(te_rgb))

        # H2 Physically Realistic Cross-Modal Drift:
        # Visible RGB camera darkens/degrades, while Thermal IR & 3D Laser Point Cloud are PHYSICALLY INVARIANT!
        for bright, cont, nstd, pl, a1l, a2l, yl in [
            (0.70, 1.35, 10.0, psi_m_l, a1_m_l, a2_m_l, y_m_l),
            (0.50, 1.60, 18.0, psi_s_l, a1_s_l, a2_s_l, y_s_l),
        ]:
            sh_rgb = [_apply_rgb_shift(im, bright, cont, nstd, rng_sh) for im in te_rgb]
            sh_s1, _ = ext_s1(sh_rgb)
            sh_sc1, sh_d1 = patch_dists_and_scores(sh_s1, b_s1, device, topk=5)
            sh_z1 = (sh_sc1 - m1) / sd1

            sh_rgb_b, _ = ext_b448(sh_rgb)
            sh_sr, _ = patch_dists_and_scores(sh_rgb_b, b_rgb, device, topk=7)
            sh_zr = np.clip((sh_sr - mr) / sdr, -3.0, 12.0)
            # IR (zi_t) and 3D Laser (zp_t) remain physically unaffected by visible light shift!
            sh_sc2 = np.maximum(0.0, sh_zr) + np.maximum(0.0, zi_t) + 0.7 * np.maximum(0.0, zp_t)
            sh_z2 = (sh_sc2 - m2) / sd2

            sh_psi = np.stack(
                [extract_vision_stage1_signature(sh_d1[i], 16, float(sh_z1[i]), th1, z1_c_sorted) for i in range(len(sh_rgb))],
                axis=0,
            )
            pl.append(sh_psi)
            a1l.append(sh_z1 - th1)
            a2l.append(sh_z2 - th2)
            yl.append(y_bin)

        au_s1 = float(roc_auc_score(y_bin, sc1_te))
        au_rgb448 = float(roc_auc_score(y_bin, sr_te))
        au_ir = float(roc_auc_score(y_bin, si_te))
        au_3d = float(roc_auc_score(y_bin, sp_te))
        au_3mod = float(roc_auc_score(y_bin, sc2_te))
        ap_3mod = float(average_precision_score(y_bin, sc2_te))

        per_cat[cat] = {
            "n_train": len(tr_ids),
            "n_test": len(te_rgb),
            "rgb_s1_auroc": round(au_s1, 4),
            "rgb_448_auroc": round(au_rgb448, 4),
            "ir_only_auroc": round(au_ir, 4),
            "pc3d_only_auroc": round(au_3d, 4),
            "fused_3modal_auroc": round(au_3mod, 4),
            "fused_3modal_ap": round(ap_3mod, 4),
            "ms_s1_rgb": round(ms_s1 / len(te_rgb), 2),
            "ms_s2_3modal": round(ms_s2_total / len(te_rgb), 2),
            "ms_lace30": round(ms_lace30_total / len(te_rgb), 2),
        }
        print(
            f"  [{cat:16s} n={len(te_rgb):2d}] RGB-S1={au_s1*100:5.1f}% | IR={au_ir*100:5.1f}% | 3D={au_3d*100:5.1f}% | "
            f"3-Modal(S2)={au_3mod*100:5.1f}% | Latency: S1={ms_s1/len(te_rgb):4.1f}ms, S2={ms_s2_total/len(te_rgb):5.1f}ms, "
            f"LACE30={ms_lace30_total/len(te_rgb):4.1f}ms [{time.perf_counter()-tc0:.1f}s]"
        )

    # Aggregate Modality Complementarity across ALL 15 Categories
    vals = list(per_cat.values())
    m_s1 = float(np.mean([v["rgb_s1_auroc"] for v in vals]))
    m_r448 = float(np.mean([v["rgb_448_auroc"] for v in vals]))
    m_ir = float(np.mean([v["ir_only_auroc"] for v in vals]))
    m_3d = float(np.mean([v["pc3d_only_auroc"] for v in vals]))
    m_3mod = float(np.mean([v["fused_3modal_auroc"] for v in vals]))
    p_3mod_vs_rgb = float(wilcoxon([v["fused_3modal_auroc"] - v["rgb_s1_auroc"] for v in vals]).pvalue)

    # H1: Offline LACE vs Baselines across ALL 644 pooled 3-modal test samples (20 splits)
    psi_c, a1_c, a2_c, y_c = np.concatenate(psi_c_l, 0), np.concatenate(a1_c_l, 0), np.concatenate(a2_c_l, 0), np.concatenate(y_c_l, 0)
    h1 = benchmark_lace_offline_vs_baselines(psi_c, a1_c, a2_c, y_c, n_trials=20)

    # H2: Physically Realistic RGB-Lighting Drift Stream (IR + 3D stay invariant!)
    rng_d = np.random.default_rng(123)
    perm_c = rng_d.permutation(len(y_c))
    c_fit = perm_c[: int(0.30 * len(y_c))]
    c_ltt = perm_c[int(0.30 * len(y_c)) : int(0.55 * len(y_c))]
    c_dep = perm_c[int(0.55 * len(y_c)) :]
    dis_c = ((a1_c >= 0.0) != (a2_c >= 0.0)).astype(int)
    est_h2 = SelfSupervisedDisagreementEstimator(random_state=42).fit(psi_c[c_fit], dis_c[c_fit])
    eta_ltt = est_h2.predict_proba(psi_c[c_ltt])

    psi_m, a1_m, a2_m, y_m = np.concatenate(psi_m_l, 0), np.concatenate(a1_m_l, 0), np.concatenate(a2_m_l, 0), np.concatenate(y_m_l, 0)
    psi_s, a1_s, a2_s, y_s = np.concatenate(psi_s_l, 0), np.concatenate(a1_s_l, 0), np.concatenate(a2_s_l, 0), np.concatenate(y_s_l, 0)
    pm, ps = rng_d.permutation(len(y_m)), rng_d.permutation(len(y_s))
    st_psi = np.concatenate([psi_c[c_dep], psi_m[pm], psi_s[ps]], 0)
    st_a1 = np.concatenate([a1_c[c_dep], a1_m[pm], a1_s[ps]], 0)
    st_a2 = np.concatenate([a2_c[c_dep], a2_m[pm], a2_s[ps]], 0)
    st_y = np.concatenate([y_c[c_dep], y_m[pm], y_s[ps]], 0)
    st_eta = est_h2.predict_proba(st_psi)
    st_y1, st_y2 = (st_a1 >= 0.0).astype(int), (st_a2 >= 0.0).astype(int)

    h2: dict[str, Any] = {"stream_len": int(len(st_y))}
    for eps in (0.02, 0.03, 0.05):
        tau_st, _ = calibrate_1d_fst_ltt(eta_ltt, dis_c[c_ltt], epsilon=eps, delta=0.05)
        def_st = st_eta > tau_st
        dis_st_all = float(np.mean((~def_st) & (st_y1 != st_y2)))
        dis_st_sev = float(np.mean((~def_st[-len(y_s) :]) & (st_y1[-len(y_s) :] != st_y2[-len(y_s) :])))
        on_runs = [
            run_online_sparse_audit_lace(
                st_eta, st_y1, st_y2, st_y, st_a1, st_a2,
                epsilon=eps, tau_init=tau_st, p_audit=0.05, gamma_step=0.005, eta_ref_init=eta_ltt, seed=42 + s
            )
            for s in range(5)
        ]
        h2[f"eps_{eps}"] = {
            "static_offline_call_rate": round(float(np.mean(def_st)), 4),
            "static_offline_disagreement_all": round(dis_st_all, 4),
            "static_offline_disagreement_severe_phase": round(dis_st_sev, 4),
            "static_violated_eps": bool(dis_st_all > eps + 0.005),
            "lace_online_call_rate": round(float(np.mean([r["total_stage2_call_rate"] for r in on_runs])), 4),
            "lace_online_savings_pct": round(float(np.mean([r["savings_pct"] for r in on_runs])), 1),
            "lace_online_disagreement_all": round(float(np.mean([r["realized_disagreement_all"] for r in on_runs])), 4),
            "lace_online_disagreement_2nd_half": round(float(np.mean([r["realized_disagreement_second_half"] for r in on_runs])), 4),
            "lace_online_satisfied": bool(float(np.mean([r["realized_disagreement_all"] for r in on_runs])) <= eps + 0.005),
        }

    h3 = {
        "s1_rgb_ms_p50": round(float(np.median(ms_s1_l)), 2),
        "s2_3modal_ms_p50": round(float(np.median(ms_s2_l)), 2),
        "s2_3modal_ms_p95": round(float(np.percentile(ms_s2_l, 95)), 2),
        "lace30_real_ms_p50": round(float(np.median(ms_lace30_l)), 2),
        "lace30_real_ms_p95": round(float(np.percentile(ms_lace30_l, 95)), 2),
        "real_end2end_speedup_pct": round((1.0 - float(np.mean(ms_lace30_l)) / max(1e-6, float(np.mean(ms_s2_l)))) * 100.0, 1),
    }

    print(
        f"\n==> FULL MULSEN-AD (ICLR 2025, 15 Categories, 2,035 Paired 3-Modal Samples):\n"
        f"    Modality I-AUROC: RGB-S1={m_s1*100:.2f}% | RGB-448={m_r448*100:.2f}% | IR={m_ir*100:.2f}% | "
        f"3D-Laser={m_3d*100:.2f}% | 3-Modal(Stage-2)={m_3mod*100:.2f}% (+{(m_3mod-m_s1)*100:.2f}%p vs RGB-S1, Wilcoxon p={p_3mod_vs_rgb:.5f})\n"
        f"    [H1 Cross-Modal DisPred AUROC] LACE={h1['dispred_auroc_lace_mean']:.4f}±{h1['dispred_auroc_lace_std']:.4f} "
        f"vs Margin={h1['dispred_auroc_margin_mean']:.4f} vs Conf={h1['dispred_auroc_conformal_mean']:.4f} "
        f"(Wilcoxon p={h1['wilcoxon_dispred_lace_vs_margin_p']:.6f})"
    )
    for ek in ("eps_0.01", "eps_0.02", "eps_0.03", "eps_0.05"):
        r = h1["by_epsilon"][ek]
        print(
            f"      [H1 {ek}] LACE calls={r['lace_call_rate']*100:5.1f}% (sav {r['lace_savings_pct']:4.1f}%, dis={r['lace_disagreement']*100:4.2f}%, pass={r['lace_pass_rate']*100:5.1f}%) "
            f"vs Margin={r['margin_call_rate']*100:5.1f}% (Δ={r['lace_call_reduction_vs_margin_pp']:+5.2f}%p, p={r['wilcoxon_lace_vs_margin_calls_p']:.5f}) | Conf={r['conformal_call_rate']*100:5.1f}% | 2D-Bonf={r['bonf2d_call_rate']*100:5.1f}%"
        )
    for ek in ("eps_0.02", "eps_0.03", "eps_0.05"):
        d2 = h2[ek]
        print(
            f"      [H2 RGB-Shift (IR+3D Inv) {ek}] Static dis={d2['static_offline_disagreement_all']*100:4.2f}% (sev={d2['static_offline_disagreement_severe_phase']*100:4.2f}%, viol={d2['static_violated_eps']}) "
            f"vs LACE-Online dis={d2['lace_online_disagreement_all']*100:4.2f}% (2nd-half={d2['lace_online_disagreement_2nd_half']*100:4.2f}%, sav={d2['lace_online_savings_pct']:4.1f}%)"
        )
    print(
        f"    [H3 Real End-to-End Latency (incl. 3D STL + IR + 3 FMs)] "
        f"RGB-S1={h3['s1_rgb_ms_p50']}ms | Full 3-Modal={h3['s2_3modal_ms_p50']}/{h3['s2_3modal_ms_p95']}ms -> "
        f"LACE30={h3['lace30_real_ms_p50']}/{h3['lace30_real_ms_p95']}ms (-{h3['real_end2end_speedup_pct']}% actual time!) [{time.perf_counter()-t_all:.1f}s]"
    )

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "LACE Cross-Modal 3-Sensor Suite: ICLR 2025 MulSen-AD (15 Categories, RGB -> RGB+IR+3D Laser)",
        "modality_summary": {
            "mean_rgb_s1_auroc": round(m_s1, 4),
            "mean_rgb_448_auroc": round(m_r448, 4),
            "mean_ir_only_auroc": round(m_ir, 4),
            "mean_pc3d_only_auroc": round(m_3d, 4),
            "mean_fused_3modal_auroc": round(m_3mod, 4),
            "wilcoxon_3modal_vs_rgb_s1_p": round(p_3mod_vs_rgb, 6),
        },
        "h1_offline_20trials": h1,
        "h2_rgb_shift_ir3d_invariant": h2,
        "h3_real_latency": h3,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "per_category": per_cat,
    }
    out_path = BENCHMARK_DIR / "lace_mulsen3modal_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
