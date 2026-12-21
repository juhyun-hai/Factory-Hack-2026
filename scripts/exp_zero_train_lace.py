"""Zero-Train Self-Reference AD + LACE Benchmark (MVTec AD 15 + VisA 12 = 27 Categories, ZERO Train Data!).

Strictly loads ONLY unlabeled test batches (train/good = 0 images, labels = 0):
  1. Baseline A (Zero-Train): CLIP Zero-Shot (generic normal vs defect text prompts)
  2. Proposed Stage-1 (Zero-Train): DINOv2-Small 224px + LNAMD (1x1, 3x3) + Leave-One-Out Mutual Scoring (MSM)
  3. Proposed Stage-2 (Zero-Train): DINOv2-Base 448px (L8+L12) + LNAMD (1x1, 3x3, 5x5) + Leave-One-Out MSM
  4. Full LACE Cascade on top of Zero-Train Stage-1 -> Stage-2 (using 1D 2-mode GMM self-calibration!)
  5. Comparison against Full Supervised-Normal Upper Bound (100% train/good) from lace_vision_results.json!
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
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, VISION_FM_ID
from mfg_agent.models.vision_clip import CLIP_MODEL_ID as VISION_CLIP_ID
from mfg_agent.core.lace import (
    benchmark_lace_offline_vs_baselines,
    extract_vision_stage1_signature,
)
from mfg_agent.core.zero_train import (
    left_tail_robust_calibrate,
    zero_train_vision_mutual_score,
)

STAGE1_FM_ID = "facebook/dinov2-small"


def _load_mvtec_test_only(pq_dir: Path, cat: str) -> tuple[list[Image.Image], np.ndarray]:
    """Strictly load ONLY test split (ZERO train/good images!)."""
    te_imgs, y_l = [], []
    for fp in sorted(pq_dir.glob(f"{cat}.test-*.parquet")):
        tbl = pq.read_table(fp, columns=["image_path", "defect"])
        for it, df in zip(tbl["image_path"].to_pylist(), tbl["defect"].to_pylist()):
            te_imgs.append(Image.open(io.BytesIO(it["bytes"] if isinstance(it, dict) else it)).convert("RGB"))
            y_l.append(1 if str(df) != "good" else 0)
    return te_imgs, np.array(y_l, dtype=int)


def _load_visa_test_only(rows: list[tuple[Path, int]]) -> tuple[list[Image.Image], np.ndarray]:
    """Strictly load ONLY test split (ZERO train/good images!)."""
    te_imgs = [Image.open(p).convert("RGB") for p, _ in rows]
    y_bin = np.array([lbl for _, lbl in rows], dtype=int)
    return te_imgs, y_bin


@torch.inference_mode()
def main() -> None:
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load upper-bound results (with full train/good) for direct comparison
    ub_path = BENCHMARK_DIR / "lace_vision_results.json"
    ub_data = json.loads(ub_path.read_text()) if ub_path.exists() else {}

    print(f"Loading frozen FMs on {device}: {VISION_CLIP_ID}, {STAGE1_FM_ID}, {VISION_FM_ID}...")
    clip_proc = CLIPProcessor.from_pretrained(VISION_CLIP_ID)
    clip_mod = CLIPModel.from_pretrained(VISION_CLIP_ID).to(device).eval()

    proc_s1 = AutoImageProcessor.from_pretrained(STAGE1_FM_ID)
    dino_s1 = AutoModel.from_pretrained(STAGE1_FM_ID).to(device).eval()

    proc_s2 = AutoImageProcessor.from_pretrained(
        VISION_FM_ID, do_resize=True, size={"height": 448, "width": 448}, do_center_crop=False
    )
    dino_s2 = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    def score_clip_zeroshot(imgs: list[Image.Image], cat_name: str, bs: int = 32) -> np.ndarray:
        obj = cat_name.replace("_", " ")
        normal_prompts = [
            f"a photo of a normal flawless {obj}",
            f"a photo of a good undamaged {obj}",
            f"a clean intact {obj} without defects",
        ]
        defect_prompts = [
            f"a photo of a defective damaged {obj}",
            f"a photo of a {obj} with a scratch, crack, hole, or stain",
            f"a broken anomalous {obj} with surface defect",
        ]
        txt_inp = clip_proc(text=normal_prompts + defect_prompts, return_tensors="pt", padding=True).to(device)
        txt_out = clip_mod.get_text_features(**txt_inp)
        txt_f = txt_out.pooler_output if hasattr(txt_out, "pooler_output") else txt_out
        txt_f = F.normalize(txt_f.float(), p=2, dim=-1)
        n_norm = len(normal_prompts)

        scores = []
        for i in range(0, len(imgs), bs):
            inp = clip_proc(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                img_out = clip_mod.get_image_features(**inp)
            img_f = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out
            img_f = F.normalize(img_f.float(), p=2, dim=-1)
            sim = img_f @ txt_f.T  # (B, 6)
            # Softmax defect probability (WinCLIP-style ensemble prompt difference)
            s_norm = sim[:, :n_norm].mean(dim=1)
            s_def = sim[:, n_norm:].mean(dim=1)
            scores.append((s_def - s_norm).cpu().numpy())
        return np.concatenate(scores, axis=0)

    def extract_s1(imgs: list[Image.Image], bs: int = 32) -> tuple[np.ndarray, np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        patches_l, cls_l = [], []
        for i in range(0, len(imgs), bs):
            inp = proc_s1(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino_s1(**inp)
            h = out.last_hidden_state.float()
            cls_l.append(F.normalize(h[:, 0], p=2, dim=-1).cpu().numpy())
            patches_l.append(F.normalize(h[:, 1:], p=2, dim=-1).half().cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.concatenate(patches_l, 0), np.concatenate(cls_l, 0), (time.perf_counter() - t0) * 1000.0

    def extract_s2(imgs: list[Image.Image], bs: int = 12) -> tuple[np.ndarray, np.ndarray, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        patches_l, cls_l = [], []
        for i in range(0, len(imgs), bs):
            inp = proc_s2(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino_s2(**inp, output_hidden_states=True)
            h8 = F.normalize(F.layer_norm(out.hidden_states[8].float(), (768,))[:, 1:], p=2, dim=-1)
            h12 = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
            cat_f = F.normalize(torch.cat([h8, h12], dim=-1), p=2, dim=-1)
            cls_l.append(F.normalize(out.last_hidden_state.float()[:, 0], p=2, dim=-1).cpu().numpy())
            patches_l.append(cat_f.half().cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.concatenate(patches_l, 0), np.concatenate(cls_l, 0), (time.perf_counter() - t0) * 1000.0

    def run_suite(name: str, cats: list[str], loader_fn, ub_key: str) -> dict[str, Any]:
        print(f"\n=== Zero-Train Mutual Scoring + LACE: {name} (train/good = 0 IMAGES!) ===")
        ub_per_cat = ub_data.get(ub_key, {}).get("per_category_auroc", {})
        per_cat: dict[str, dict[str, float]] = {}
        psi_l, a1_l, a2_l, y_l = [], [], [], []
        ms_s1_l, ms_s2_l = [], []

        for cat in cats:
            tc0 = time.perf_counter()
            te_imgs, y_bin = loader_fn(cat)
            clip_sc = score_clip_zeroshot(te_imgs, cat)
            au_clip = float(roc_auc_score(y_bin, clip_sc))

            te_p1, te_c1, ms_s1 = extract_s1(te_imgs)
            te_p2, te_c2, ms_s2 = extract_s2(te_imgs)
            ms_s1_l.append(ms_s1 / len(te_imgs))
            ms_s2_l.append(ms_s2 / len(te_imgs))

            # Zero-Train Leave-One-Out Multi-Scale Mutual Scoring (ZERO train/good images!)
            t_m1 = time.perf_counter()
            sc1, dmap1 = zero_train_vision_mutual_score(
                te_p1, grid_hw=16, device=device, scales=(1, 3), r_bottom=0.10, min_peers=4, topk_patches=3, cls_embs=te_c1
            )
            ms_m1 = (time.perf_counter() - t_m1) * 1000.0 / len(te_imgs)

            t_m2 = time.perf_counter()
            sc2, _ = zero_train_vision_mutual_score(
                te_p2, grid_hw=32, device=device, scales=(1, 3), r_bottom=0.10, min_peers=4, topk_patches=5, cls_embs=te_c2
            )
            ms_m2 = (time.perf_counter() - t_m2) * 1000.0 / len(te_imgs)

            au1 = float(roc_auc_score(y_bin, sc1))
            au2 = float(roc_auc_score(y_bin, sc2))

            # Train-free 1D 2-mode GMM self-calibration for LACE
            z1, th1, pseudo_cal1 = left_tail_robust_calibrate(sc1)
            z2, th2, _ = left_tail_robust_calibrate(sc2)
            a1 = z1 - th1
            a2 = z2 - th2
            psi = np.stack(
                [extract_vision_stage1_signature(dmap1[i], 16, float(z1[i]), th1, pseudo_cal1) for i in range(len(te_imgs))],
                axis=0,
            )
            psi_l.append(psi)
            a1_l.append(a1)
            a2_l.append(a2)
            y_l.append(y_bin)

            ub_s2 = ub_per_cat.get(cat, {}).get("s2_base448_auroc", float("nan"))
            per_cat[cat] = {
                "n_test": int(len(te_imgs)),
                "defect_ratio": round(float(y_bin.mean()), 3),
                "clip_zeroshot_auroc": round(au_clip, 4),
                "zt_s1_small224_auroc": round(au1, 4),
                "zt_s2_base448_auroc": round(au2, 4),
                "upper_bound_train_s2_auroc": round(float(ub_s2), 4) if not np.isnan(ub_s2) else None,
                "ms_s1_total": round(ms_s1 / len(te_imgs) + ms_m1, 2),
                "ms_s2_total": round(ms_s2 / len(te_imgs) + ms_m2, 2),
            }
            ub_str = f"{ub_s2*100:5.2f}%" if not np.isnan(ub_s2) else "  N/A"
            print(
                f"  [{cat:11s} n={len(te_imgs):3d} def={y_bin.mean()*100:4.1f}%] "
                f"CLIP-ZS={au_clip*100:5.2f}% | ZT-S1(224)={au1*100:5.2f}% -> ZT-S2(448)={au2*100:5.2f}% "
                f"(Train100% UB={ub_str}) [{time.perf_counter()-tc0:.1f}s]"
            )

        psi_all = np.concatenate(psi_l, 0)
        a1_all = np.concatenate(a1_l, 0)
        a2_all = np.concatenate(a2_l, 0)
        y_all = np.concatenate(y_l, 0)

        h1 = benchmark_lace_offline_vs_baselines(psi_all, a1_all, a2_all, y_all, n_trials=20)
        mean_clip = float(np.mean([v["clip_zeroshot_auroc"] for v in per_cat.values()]))
        mean_zt1 = float(np.mean([v["zt_s1_small224_auroc"] for v in per_cat.values()]))
        mean_zt2 = float(np.mean([v["zt_s2_base448_auroc"] for v in per_cat.values()]))
        ub_vals = [v["upper_bound_train_s2_auroc"] for v in per_cat.values() if v["upper_bound_train_s2_auroc"] is not None]
        mean_ub = float(np.mean(ub_vals)) if ub_vals else float("nan")

        e5 = h1["by_epsilon"]["eps_0.05"]
        print(
            f"\n>>> {name} SUMMARY (train/good = 0):\n"
            f"    CLIP Zero-Shot:             {mean_clip*100:.2f}%\n"
            f"    Zero-Train DINOv2-S 224px:  {mean_zt1*100:.2f}%\n"
            f"    Zero-Train DINOv2-B 448px:  {mean_zt2*100:.2f}%  (vs Train-100% UB: {mean_ub*100:.2f}%, gap={(mean_zt2-mean_ub)*100:+.2f}%p)\n"
            f"    Zero-Train LACE DisPred:    {h1['dispred_auroc_lace_mean']*100:.2f}% vs Margin {h1['dispred_auroc_margin_mean']*100:.2f}% (p={h1['wilcoxon_dispred_lace_vs_margin_p']:.6f})\n"
            f"    Zero-Train LACE @ eps=5%:   calls={e5['lace_call_rate']*100:.1f}% (dis={e5['lace_disagreement']*100:.2f}%, pass={e5['lace_pass_rate']*100:.0f}%) "
            f"vs Margin calls={e5['margin_call_rate']*100:.1f}%"
        )
        return {
            "n_categories": len(cats),
            "n_test_images": int(len(y_all)),
            "train_images_used": 0,
            "mean_clip_zeroshot_auroc": round(mean_clip, 4),
            "mean_zt_s1_auroc": round(mean_zt1, 4),
            "mean_zt_s2_auroc": round(mean_zt2, 4),
            "mean_train100_upper_bound_auroc": round(mean_ub, 4) if not np.isnan(mean_ub) else None,
            "gap_vs_upper_bound": round(mean_zt2 - mean_ub, 4) if not np.isnan(mean_ub) else None,
            "per_category": per_cat,
            "h1_lace_on_zero_train": h1,
        }

    # 1. MVTec AD all 15 categories (ZERO train images)
    pq_dir = DATA_DIR / "mvtec_parquet" / "data"
    mv_cats = sorted({p.name.split("-")[0].split(".")[0] for p in pq_dir.glob("*.test-*.parquet")})
    mv_res = run_suite("MVTec AD (15 cats)", mv_cats, lambda c: _load_mvtec_test_only(pq_dir, c), "mvtec15")

    # 2. VisA all 12 categories (ZERO train images)
    visa_root = DATA_DIR / "visa"
    visa_rows: dict[str, list[tuple[Path, int]]] = {}
    with (visa_root / "split_csv" / "1cls.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                visa_rows.setdefault(row["object"], []).append(
                    (visa_root / row["image"], 0 if row["label"] == "normal" else 1)
                )
    visa_cats = sorted(visa_rows.keys())
    visa_res = run_suite("VisA (12 cats)", visa_cats, lambda c: _load_visa_test_only(visa_rows[c]), "visa12")

    out = {
        "experiment": "Zero-Train Self-Reference Mutual Scoring (LNAMD+MSM) + LACE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "train_images_used": 0,
        "anomaly_labels_used": 0,
        "runtime_sec": round(time.perf_counter() - t_all, 1),
        "mvtec15": mv_res,
        "visa12": visa_res,
    }
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_path = BENCHMARK_DIR / "zero_train_lace_vision_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Zero-Train + LACE benchmark to {out_path} in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
