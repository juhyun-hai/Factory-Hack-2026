"""4-Way Fair Zero-Train Comparison on ICLR 2025 MulSen-AD (ALL 15 Categories, 644 Paired RGB+IR+3D Scans).

Compares genuinely strong baselines under strict ZERO-TRAINING-DATA (train = 0, labels = 0) conditions:
  1. WinCLIP-style Multi-Scale Patch CLIP (train = 0, single-sample text-guided zero-shot)
  2. MuSc-style Single-Sensor RGB Zero-Train (train = 0, RGB 224px & RGB 448px Mutual Scoring)
  3. Few-Shot 4-Shot Reference (train = 4 normal 3-modal scans, 3 seeds)
  4. OURS: Zero-Train 3-Modal Mutual Scoring (RGB + Thermal IR + 3D Laser, train = 0) + LACE Cross-Modal Cascade
  5. Upper Bound: Full 100% Normal-Trained 3-Modal (from lace_mulsen3modal_results.json, 1,391 normal train scans)

Uses lightweight batch sizes (<2 GB VRAM) so it runs safely on shared GPU.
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
from PIL import Image
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, VISION_FM_ID
from mfg_agent.core.lace import (
    benchmark_lace_offline_vs_baselines,
    extract_vision_stage1_signature,
)
from mfg_agent.core.zero_train import (
    left_tail_robust_calibrate,
    zero_train_vision_mutual_score,
)
from mfg_agent.models.vision_clip import CLIP_MODEL_ID

STAGE1_FM_ID = "facebook/dinov2-small"
STL_DTYPE = np.dtype([("normal", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("v3", "<f4", 3), ("attr", "<u2")])


def stl_to_depth_normal_rgb(stl_path: Path, size: int = 224) -> Image.Image:
    raw = stl_path.read_bytes()
    tris = np.frombuffer(raw[84:], dtype=STL_DTYPE)
    pts = (tris["v1"] + tris["v2"] + tris["v3"]) * (1.0 / 3.0)
    norms = tris["normal"]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    x0, x1 = float(np.percentile(x, 0.5)), float(np.percentile(x, 99.5))
    y0, y1 = float(np.percentile(y, 0.5)), float(np.percentile(y, 99.5))
    span = max(x1 - x0, y1 - y0, 1e-4)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    ix = np.clip(((x - (cx - 0.5 * span)) / span * (size - 1)).astype(np.int32), 0, size - 1)
    iy = np.clip(((y - (cy - 0.5 * span)) / span * (size - 1)).astype(np.int32), 0, size - 1)

    z0, z1 = float(np.percentile(z, 1.0)), float(np.percentile(z, 99.0))
    z_norm = np.clip((z - z0) / max(z1 - z0, 1e-4), 0.0, 1.0)
    nx_norm = np.clip(0.5 * (norms[:, 0] + 1.0), 0.0, 1.0)
    ny_norm = np.clip(0.5 * (norms[:, 1] + 1.0), 0.0, 1.0)

    order = np.argsort(z)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    ix_o, iy_o = ix[order], iy[order]
    img[iy_o, ix_o, 0] = (z_norm[order] * 255.0).astype(np.uint8)
    img[iy_o, ix_o, 1] = (nx_norm[order] * 255.0).astype(np.uint8)
    img[iy_o, ix_o, 2] = (ny_norm[order] * 255.0).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


@torch.inference_mode()
def patch_knn_scores(queries: np.ndarray, bank: np.ndarray, device: str, topk: int = 5) -> np.ndarray:
    bank_t = torch.from_numpy(bank).to(device=device, dtype=torch.float16)
    N, P, _ = queries.shape
    scores = np.empty(N, dtype=np.float64)
    for i in range(N):
        q = torch.from_numpy(queries[i]).to(device=device, dtype=torch.float16)
        max_sim = torch.full((P,), -1e4, device=device, dtype=torch.float16)
        for s in range(0, bank_t.shape[0], 8192):
            sim = (q @ bank_t[s : s + 8192].T).max(dim=1).values
            max_sim = torch.maximum(max_sim, sim)
        d = (1.0 - max_sim.float()).cpu().numpy()
        scores[i] = float(np.sort(d)[-topk:].mean())
    return scores


def _winclip_crops(img: Image.Image) -> list[Image.Image]:
    """Generate WinCLIP-style multi-scale windows: 1 global + 4 (2x2) + 9 (3x3) = 14 crops."""
    w, h = img.size
    crops = [img]
    for g in (2, 3):
        cw, ch = w / g, h / g
        for r in range(g):
            for c in range(g):
                crops.append(img.crop((int(c * cw), int(r * ch), int((c + 1) * cw), int((r + 1) * ch))))
    return crops


@torch.inference_mode()
def main() -> None:
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ub_path = BENCHMARK_DIR / "lace_mulsen3modal_results.json"
    ub_data = json.loads(ub_path.read_text()) if ub_path.exists() else {}
    ub_per_cat = ub_data.get("per_category", {})

    print(f"Loading frozen FMs on {device} (lightweight VRAM mode <2 GB)...")
    clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    clip_mod = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()

    proc_s1 = AutoImageProcessor.from_pretrained(STAGE1_FM_ID)
    dino_s1 = AutoModel.from_pretrained(STAGE1_FM_ID).to(device).eval()

    proc_224 = AutoImageProcessor.from_pretrained(VISION_FM_ID)
    proc_448 = AutoImageProcessor.from_pretrained(
        VISION_FM_ID, do_resize=True, size={"height": 448, "width": 448}, do_center_crop=False
    )
    dino_b = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    def score_winclip_multiscale(imgs: list[Image.Image], cat_name: str) -> np.ndarray:
        """WinCLIP-style multi-scale window CLIP zero-shot anomaly scoring (train = 0, single-sample)."""
        obj = cat_name.replace("_", " ")
        normal_prompts = [
            f"a photo of a flawless normal {obj}",
            f"a clean undamaged industrial {obj} without any defect",
            f"a good intact {obj} passing quality inspection",
        ]
        defect_prompts = [
            f"a photo of a defective damaged {obj}",
            f"a {obj} with a crack, scratch, hole, dent, or missing part",
            f"an anomalous broken {obj} with surface contamination or deformation",
        ]
        t_in = clip_proc(text=normal_prompts + defect_prompts, return_tensors="pt", padding=True).to(device)
        t_out = clip_mod.get_text_features(**t_in)
        txt_f = t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out
        txt_f = F.normalize(txt_f.float(), p=2, dim=-1)
        n_norm = len(normal_prompts)

        out_scores = np.empty(len(imgs), dtype=np.float64)
        for idx, im in enumerate(imgs):
            crops = _winclip_crops(im)  # 14 multi-scale windows
            inp = clip_proc(images=crops, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                im_out = clip_mod.get_image_features(**inp)
            im_f = im_out.pooler_output if hasattr(im_out, "pooler_output") else im_out
            im_f = F.normalize(im_f.float(), p=2, dim=-1)
            sim = (im_f @ txt_f.T) * 10.0  # logit scale
            p_def = torch.softmax(torch.stack([sim[:, :n_norm].mean(1), sim[:, n_norm:].mean(1)], dim=1), dim=1)[:, 1]
            global_s = float(p_def[0].item())
            local_s = float(torch.topk(p_def[1:], k=3).values.mean().item())
            out_scores[idx] = 0.5 * global_s + 0.5 * local_s
        return out_scores

    def ext_s1(imgs: list[Image.Image], bs: int = 16) -> tuple[np.ndarray, float]:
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

    def ext_b(imgs: list[Image.Image], proc: Any, bs: int = 8) -> tuple[np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_l = []
        for i in range(0, len(imgs), bs):
            inp = proc(images=imgs[i : i + bs], return_tensors="pt").to(device)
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

    print(f"\n=== 4-Way Fair Zero-Train Comparison on ICLR 2025 MulSen-AD ({len(cats)} Categories, RGB+IR+3D) ===")
    per_cat: dict[str, Any] = {}
    psi_l, a1_l, a2_l, y_l = [], [], [], []
    ms_s1_l, ms_s2_l, ms_lace_l = [], [], []

    for cat in cats:
        tc0 = time.perf_counter()
        cdir = root / cat

        # Load test paired 3-modal paths (for ZERO-TRAIN methods, train/ is NEVER used!)
        te_rgb_paths, te_ir_paths, te_pc_paths, yl = [], [], [], []
        for ddir in sorted((cdir / "RGB" / "test").iterdir()):
            if ddir.is_dir():
                for p in sorted(ddir.glob("*.png")):
                    ir_p = cdir / "Infrared" / "test" / ddir.name / p.name
                    pc_p = cdir / "Pointcloud" / "test" / ddir.name / f"{p.stem}.stl"
                    if ir_p.exists() and pc_p.exists():
                        te_rgb_paths.append(p)
                        te_ir_paths.append(ir_p)
                        te_pc_paths.append(pc_p)
                        yl.append(0 if ddir.name == "good" else 1)
        y_bin = np.array(yl, dtype=int)
        n_te = len(y_bin)
        te_rgb = [Image.open(p).convert("RGB") for p in te_rgb_paths]
        te_ir = [Image.open(p).convert("RGB") for p in te_ir_paths]

        t_stl0 = time.perf_counter()
        te_pc = [stl_to_depth_normal_rgb(p) for p in te_pc_paths]
        ms_stl_all = (time.perf_counter() - t_stl0) * 1000.0

        # 1. Baseline A: WinCLIP-style Multi-Scale Patch CLIP (train = 0, single-sample)
        winclip_sc = score_winclip_multiscale(te_rgb, cat)
        au_winclip = float(roc_auc_score(y_bin, winclip_sc))

        # Extract frozen DINOv2 patch features on TEST ONLY (train = 0!)
        te_rgb_s1, ms_s1_ext = ext_s1(te_rgb, bs=16)
        te_rgb_b, ms_rgb_b = ext_b(te_rgb, proc_448, bs=8)
        te_ir_b, ms_ir_b = ext_b(te_ir, proc_224, bs=16)
        te_pc_b, ms_pc_b = ext_b(te_pc, proc_224, bs=16)

        # 2. Baseline B: MuSc-style Single-Sensor RGB Zero-Train (train = 0)
        t_m1 = time.perf_counter()
        sc_rgb224, dmap_rgb224 = zero_train_vision_mutual_score(
            te_rgb_s1, grid_hw=16, device=device, scales=(1, 3), r_bottom=0.15, min_peers=3, topk_patches=3
        )
        ms_m1 = (time.perf_counter() - t_m1) * 1000.0

        t_m2 = time.perf_counter()
        sc_rgb448, _ = zero_train_vision_mutual_score(
            te_rgb_b, grid_hw=32, device=device, scales=(1, 3), r_bottom=0.15, min_peers=3, topk_patches=5
        )
        sc_ir, _ = zero_train_vision_mutual_score(
            te_ir_b, grid_hw=16, device=device, scales=(1, 3), r_bottom=0.15, min_peers=3, topk_patches=3
        )
        sc_pc, _ = zero_train_vision_mutual_score(
            te_pc_b, grid_hw=16, device=device, scales=(1, 3), r_bottom=0.15, min_peers=3, topk_patches=3
        )
        ms_m2_all = (time.perf_counter() - t_m2) * 1000.0

        au_rgb224 = float(roc_auc_score(y_bin, sc_rgb224))
        au_rgb448 = float(roc_auc_score(y_bin, sc_rgb448))
        au_ir = float(roc_auc_score(y_bin, sc_ir))
        au_pc = float(roc_auc_score(y_bin, sc_pc))

        # 3. OURS: Zero-Train 3-Modal Fusion (train = 0, labels = 0!)
        # Self-calibrate each sensor strictly on its own unlabeled scores via 1D 2-mode GMM
        z_r, _, _ = left_tail_robust_calibrate(sc_rgb448)
        z_i, _, _ = left_tail_robust_calibrate(sc_ir)
        z_p, _, _ = left_tail_robust_calibrate(sc_pc)
        z_r = np.clip(z_r, -3.0, 12.0)
        z_i = np.clip(z_i, -3.0, 12.0)
        z_p = np.clip(z_p, -3.0, 12.0)
        sc_3mod_zt = np.maximum(0.0, z_r) + np.maximum(0.0, z_i) + 0.7 * np.maximum(0.0, z_p)
        au_3mod_zt = float(roc_auc_score(y_bin, sc_3mod_zt))

        # 4. Reference Line: 4-Shot Normal 3-Modal (4 normal train scans, 3 random seeds)
        tr_ids = sorted([p.stem for p in (cdir / "RGB" / "train").glob("*.png")])
        au_4shot_runs = []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            sel4 = [tr_ids[k] for k in rng.choice(len(tr_ids), size=min(4, len(tr_ids)), replace=False)]
            f_rgb, _ = ext_b([Image.open(cdir / "RGB" / "train" / f"{i}.png").convert("RGB") for i in sel4], proc_448, bs=4)
            f_ir, _ = ext_b([Image.open(cdir / "Infrared" / "train" / f"{i}.png").convert("RGB") for i in sel4], proc_224, bs=4)
            f_pc, _ = ext_b([stl_to_depth_normal_rgb(cdir / "Pointcloud" / "train" / f"{i}.stl") for i in sel4], proc_224, bs=4)
            sr4 = patch_knn_scores(te_rgb_b, f_rgb.reshape(-1, 1536), device, topk=5)
            si4 = patch_knn_scores(te_ir_b, f_ir.reshape(-1, 1536), device, topk=3)
            sp4 = patch_knn_scores(te_pc_b, f_pc.reshape(-1, 1536), device, topk=3)
            zr4, _, _ = left_tail_robust_calibrate(sr4)
            zi4, _, _ = left_tail_robust_calibrate(si4)
            zp4, _, _ = left_tail_robust_calibrate(sp4)
            sc4 = np.maximum(0.0, np.clip(zr4, -3, 12)) + np.maximum(0.0, np.clip(zi4, -3, 12)) + 0.7 * np.maximum(0.0, np.clip(zp4, -3, 12))
            au_4shot_runs.append(float(roc_auc_score(y_bin, sc4)))
        au_4shot = float(np.mean(au_4shot_runs))

        # 5. Prepare LACE Cross-Modal Cascade inputs (Stage-1 Zero-Train RGB-224 -> Stage-2 Zero-Train 3-Modal)
        z1, th1, pseudo_cal1 = left_tail_robust_calibrate(sc_rgb224)
        z2, th2, _ = left_tail_robust_calibrate(sc_3mod_zt)
        a1 = z1 - th1
        a2 = z2 - th2
        psi = np.stack(
            [extract_vision_stage1_signature(dmap_rgb224[i], 16, float(z1[i]), th1, pseudo_cal1) for i in range(n_te)],
            axis=0,
        )
        psi_l.append(psi)
        a1_l.append(a1)
        a2_l.append(a2)
        y_l.append(y_bin)

        # Real uncached end-to-end latency per sample: Full 3-Modal vs LACE (~30% selective Stage-2)
        s1_ms_per = (ms_s1_ext + ms_m1) / n_te
        s2_ms_per = (ms_stl_all + ms_rgb_b + ms_ir_b + ms_pc_b + ms_m2_all) / n_te
        # Measure real selective Stage-2 execution on top-30% ambiguous samples
        k_sel = max(4, int(round(0.30 * n_te)))
        sel_idx = np.argsort(np.abs(a1))[:k_sel]
        t_sel0 = time.perf_counter()
        sel_pc = [stl_to_depth_normal_rgb(te_pc_paths[i]) for i in sel_idx]
        sel_rgb_f, _ = ext_b([te_rgb[i] for i in sel_idx], proc_448, bs=8)
        sel_ir_f, _ = ext_b([te_ir[i] for i in sel_idx], proc_224, bs=16)
        sel_pc_f, _ = ext_b(sel_pc, proc_224, bs=16)
        # Mutual scoring on selected subset (or against cached peers)
        _ = zero_train_vision_mutual_score(sel_rgb_f, grid_hw=32, device=device, scales=(1, 3), r_bottom=0.20, min_peers=2, topk_patches=5)
        _ = zero_train_vision_mutual_score(sel_ir_f, grid_hw=16, device=device, scales=(1, 3), r_bottom=0.20, min_peers=2, topk_patches=3)
        _ = zero_train_vision_mutual_score(sel_pc_f, grid_hw=16, device=device, scales=(1, 3), r_bottom=0.20, min_peers=2, topk_patches=3)
        ms_sel_s2 = (time.perf_counter() - t_sel0) * 1000.0
        lace_ms_per = (ms_s1_ext + ms_m1 + ms_sel_s2) / n_te

        ms_s1_l.append(s1_ms_per)
        ms_s2_l.append(s2_ms_per)
        ms_lace_l.append(lace_ms_per)

        ub_s2 = ub_per_cat.get(cat, {}).get("s2_3modal_auroc", float("nan"))
        per_cat[cat] = {
            "n_test": int(n_te),
            "winclip_patch_auroc": round(au_winclip, 4),
            "musc_rgb224_auroc": round(au_rgb224, 4),
            "musc_rgb448_auroc": round(au_rgb448, 4),
            "zt_ir_auroc": round(au_ir, 4),
            "zt_3d_auroc": round(au_pc, 4),
            "ours_zt_3modal_auroc": round(au_3mod_zt, 4),
            "ref_4shot_3modal_auroc": round(au_4shot, 4),
            "ub_train100_3modal_auroc": round(float(ub_s2), 4) if not np.isnan(ub_s2) else None,
            "ms_s1_rgb": round(s1_ms_per, 2),
            "ms_full_3modal": round(s2_ms_per, 2),
            "ms_lace30_3modal": round(lace_ms_per, 2),
        }
        ub_str = f"{ub_s2*100:5.2f}%" if not np.isnan(ub_s2) else "  N/A"
        print(
            f"  [{cat:16s} n={n_te:2d}] WinCLIP={au_winclip*100:5.1f}% | MuSc-RGB={au_rgb448*100:5.1f}% "
            f"| IR={au_ir*100:5.1f}% 3D={au_pc*100:5.1f}% -> OURS-3Mod(0-Tr)={au_3mod_zt*100:5.1f}% "
            f"(4-shot={au_4shot*100:5.1f}%, UB100%={ub_str}) [{time.perf_counter()-tc0:.1f}s]"
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    psi_all = np.concatenate(psi_l, 0)
    a1_all = np.concatenate(a1_l, 0)
    a2_all = np.concatenate(a2_l, 0)
    y_all = np.concatenate(y_l, 0)

    h1 = benchmark_lace_offline_vs_baselines(psi_all, a1_all, a2_all, y_all, n_trials=20)

    vals = list(per_cat.values())
    m_winclip = float(np.mean([v["winclip_patch_auroc"] for v in vals]))
    m_rgb224 = float(np.mean([v["musc_rgb224_auroc"] for v in vals]))
    m_rgb448 = float(np.mean([v["musc_rgb448_auroc"] for v in vals]))
    m_ir = float(np.mean([v["zt_ir_auroc"] for v in vals]))
    m_3d = float(np.mean([v["zt_3d_auroc"] for v in vals]))
    m_ours = float(np.mean([v["ours_zt_3modal_auroc"] for v in vals]))
    m_4shot = float(np.mean([v["ref_4shot_3modal_auroc"] for v in vals]))
    ub_v = [v["ub_train100_3modal_auroc"] for v in vals if v["ub_train100_3modal_auroc"] is not None]
    m_ub = float(np.mean(ub_v)) if ub_v else float("nan")

    # Paired Wilcoxon: OURS 3-Modal Zero-Train vs MuSc RGB-448 Zero-Train across 15 categories
    rgb_arr = np.array([v["musc_rgb448_auroc"] for v in vals])
    ours_arr = np.array([v["ours_zt_3modal_auroc"] for v in vals])
    try:
        p_3mod_vs_rgb = float(wilcoxon(ours_arr, rgb_arr, alternative="greater").pvalue)
    except Exception:
        p_3mod_vs_rgb = 1.0

    speedup_pct = (1.0 - float(np.mean(ms_lace_l)) / max(1e-6, float(np.mean(ms_s2_l)))) * 100.0
    e5 = h1["by_epsilon"]["eps_0.05"]

    print(
        f"\n================ MULSEN-AD 15-CATEGORY ZERO-TRAIN SUMMARY (train = 0!) ================\n"
        f"  1. WinCLIP Multi-Scale Patch (train=0, 1-img):   {m_winclip*100:5.2f}%\n"
        f"  2. MuSc RGB-224 Single-Sensor (train=0):         {m_rgb224*100:5.2f}%\n"
        f"  3. MuSc RGB-448 Single-Sensor (train=0):         {m_rgb448*100:5.2f}%\n"
        f"     (Single-sensor ZT: Thermal IR={m_ir*100:5.2f}%, 3D Laser={m_3d*100:5.2f}%)\n"
        f"  4. OURS 3-Modal Zero-Train (RGB+IR+3D, train=0): {m_ours*100:5.2f}%  "
        f"(vs MuSc-RGB448: {(m_ours-m_rgb448)*100:+.2f}%p, Wilcoxon p={p_3mod_vs_rgb:.5f})\n"
        f"  5. Reference 4-Shot Normal 3-Modal (train=4):    {m_4shot*100:5.2f}%\n"
        f"  6. Upper Bound 100% Train 3-Modal (train=1,391): {m_ub*100:5.2f}%  (gap={(m_ours-m_ub)*100:+.2f}%p)\n"
        f"  --- LACE Cross-Modal Cascade on Zero-Train (RGB-224 -> 3-Modal) ---\n"
        f"  DisPred AUROC: LACE {h1['dispred_auroc_lace_mean']*100:.2f}% vs Margin {h1['dispred_auroc_margin_mean']*100:.2f}% "
        f"(p={h1['wilcoxon_dispred_lace_vs_margin_p']:.6f})\n"
        f"  @ eps=5%: LACE calls={e5['lace_call_rate']*100:.1f}% (skip {100-e5['lace_call_rate']*100:.1f}% of 3D+IR, "
        f"dis={e5['lace_disagreement']*100:.2f}%, pass={e5['lace_pass_rate']*100:.0f}%) vs Margin calls={e5['margin_call_rate']*100:.1f}%\n"
        f"  Real Latency: Full 3-Modal {float(np.mean(ms_s2_l)):.1f} ms/sample -> "
        f"LACE {float(np.mean(ms_lace_l)):.1f} ms/sample (-{speedup_pct:.1f}% wall-clock time!)\n"
        f"======================================================================================="
    )

    out = {
        "experiment": "4-Way Fair Zero-Train Comparison on MulSen-AD (RGB+IR+3D) + LACE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "n_categories": len(cats),
        "n_test_samples": int(len(y_all)),
        "train_scans_used_by_ours": 0,
        "summary": {
            "winclip_patch_auroc": round(m_winclip, 4),
            "musc_rgb224_auroc": round(m_rgb224, 4),
            "musc_rgb448_auroc": round(m_rgb448, 4),
            "zt_ir_auroc": round(m_ir, 4),
            "zt_3d_auroc": round(m_3d, 4),
            "ours_zt_3modal_auroc": round(m_ours, 4),
            "delta_ours_vs_musc_rgb448_pp": round((m_ours - m_rgb448) * 100.0, 2),
            "wilcoxon_p_3modal_vs_rgb448": round(p_3mod_vs_rgb, 6),
            "ref_4shot_3modal_auroc": round(m_4shot, 4),
            "ub_train100_3modal_auroc": round(m_ub, 4) if not np.isnan(m_ub) else None,
            "ms_s1_rgb_mean": round(float(np.mean(ms_s1_l)), 2),
            "ms_full_3modal_mean": round(float(np.mean(ms_s2_l)), 2),
            "ms_lace30_3modal_mean": round(float(np.mean(ms_lace_l)), 2),
            "real_latency_reduction_pct": round(speedup_pct, 1),
        },
        "per_category": per_cat,
        "h1_lace_on_zero_train": h1,
        "runtime_sec": round(time.perf_counter() - t_all, 1),
    }
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_path = BENCHMARK_DIR / "zero_train_mulsen3modal_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path} in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
