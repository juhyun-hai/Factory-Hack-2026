"""Full MVTec AD Benchmark — ALL 15 Official Categories (CVPR 2019: 3,629 train + 1,725 test = 5,354 images).

Reads directly from official HuggingFace Parquet shards (data/mvtec_parquet/data/*.parquet).
Evaluates 100% frozen pretrained facebook/dinov2-base (0 defect training labels, 0 fine-tuning):
  1. Global CLS DINOv2 Baseline (224x224)
  2. Frozen DINOv2 PatchCore L12 (224x224, 16x16 patches)
  3. Multi-Layer PatchCore (L8 + L12 with 3x3 smoothing, 224x224)
  4. Dual-Scale PatchCore (L12 + ML train-LOO z-normalized, 224x224)
  5. High-Res Sharp Multi-Layer PatchCore (448x448 native 32x32=1,024 patches, L8+L12 unblurred, bf16)
Reports official CVPR/ICLR metrics: Image-AUROC, Average Precision (AP), F1-max, and Paired Wilcoxon p-value.
"""

from __future__ import annotations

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
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from transformers import AutoImageProcessor, AutoModel

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, VISION_FM_ID

TEXTURE_CATS = {"carpet", "grid", "leather", "tile", "wood"}


def _f1_max(y_true: np.ndarray, scores: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y_true, scores)
    return float(np.max(2 * prec * rec / (prec + rec + 1e-12)))


def _nn_patch_scores(
    queries: np.ndarray, bank: np.ndarray, device: str, topk: int = 5
) -> np.ndarray:
    """Exact GPU nearest-patch cosine distance (top-k mean anomaly score per image)."""
    bank_t = torch.from_numpy(bank).to(device=device, dtype=torch.float16)
    scores = []
    for i in range(len(queries)):
        q = torch.from_numpy(queries[i]).to(device=device, dtype=torch.float16)
        max_sim = torch.full((q.shape[0],), -1e4, device=device, dtype=torch.float16)
        for s in range(0, bank_t.shape[0], 16384):
            sim = (q @ bank_t[s : s + 16384].T).max(dim=1).values
            max_sim = torch.maximum(max_sim, sim)
        dists = (1.0 - max_sim.float()).cpu().numpy()
        scores.append(float(np.sort(dists)[-topk:].mean()))
    return np.array(scores, dtype=np.float64)


def _load_parquet_images(files: list[Path]) -> tuple[list[Image.Image], list[str]]:
    imgs: list[Image.Image] = []
    defects: list[str] = []
    for fp in sorted(files):
        tbl = pq.read_table(fp, columns=["image_path", "defect"])
        img_col = tbl["image_path"].to_pylist()
        def_col = tbl["defect"].to_pylist()
        for item, df in zip(img_col, def_col):
            raw = item["bytes"] if isinstance(item, dict) else item
            imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            defects.append(str(df))
    return imgs, defects


@torch.inference_mode()
def main() -> None:
    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc224 = AutoImageProcessor.from_pretrained(VISION_FM_ID)
    proc448 = AutoImageProcessor.from_pretrained(
        VISION_FM_ID,
        do_resize=True,
        size={"height": 448, "width": 448},
        do_center_crop=False,
    )
    dino = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    pq_dir = DATA_DIR / "mvtec_parquet" / "data"
    all_pqs = sorted(pq_dir.glob("*.parquet"))
    by_cat: dict[str, dict[str, list[Path]]] = {}
    for fp in all_pqs:
        # e.g., bottle.test-00000-of-00001.parquet
        head = fp.name.split("-")[0]
        cat, sp = head.split(".")
        by_cat.setdefault(cat, {"train": [], "test": []})[sp].append(fp)

    cats = sorted(by_cat.keys())
    print(f"=== Full MVTec AD Benchmark (Parquet): ALL {len(cats)} Categories (Zero Fine-Tuning) ===")
    assert len(cats) == 15, f"Expected 15 MVTec categories, found {len(cats)}: {cats}"

    def extract_224(imgs: list[Image.Image], bs: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cls_l, p12_l, pml_l = [], [], []
        for i in range(0, len(imgs), bs):
            inp = proc224(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino(**inp, output_hidden_states=True)
            h8 = F.layer_norm(out.hidden_states[8].float(), (768,))
            h12 = out.last_hidden_state.float()

            cls_v = F.normalize(h12[:, 0], p=2, dim=-1).cpu().numpy()
            p12 = F.normalize(h12[:, 1:], p=2, dim=-1)

            B = h12.shape[0]
            h8_g = F.normalize(h8[:, 1:], p=2, dim=-1).transpose(1, 2).reshape(B, 768, 16, 16)
            h12_g = p12.transpose(1, 2).reshape(B, 768, 16, 16)
            h8_s = F.avg_pool2d(h8_g, kernel_size=3, stride=1, padding=1)
            h12_s = F.avg_pool2d(h12_g, kernel_size=3, stride=1, padding=1)
            pml = F.normalize(torch.cat([h8_s, h12_s], dim=1).reshape(B, 1536, 256).transpose(1, 2), p=2, dim=-1)

            cls_l.append(cls_v)
            p12_l.append(p12.cpu().numpy())
            pml_l.append(pml.cpu().numpy())
        return np.concatenate(cls_l, 0), np.concatenate(p12_l, 0), np.concatenate(pml_l, 0)

    def extract_448_sharp(imgs: list[Image.Image], bs: int = 12) -> np.ndarray:
        """High-res 448x448 (32x32=1,024 patches) unblurred L8+L12 concat (1536-d)."""
        out_l = []
        for i in range(0, len(imgs), bs):
            inp = proc448(images=imgs[i : i + bs], return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino(**inp, output_hidden_states=True)
            h8 = F.normalize(F.layer_norm(out.hidden_states[8].float(), (768,))[:, 1:], p=2, dim=-1)
            h12 = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
            cat_feat = F.normalize(torch.cat([h8, h12], dim=-1), p=2, dim=-1)
            out_l.append(cat_feat.half().cpu().numpy())
        return np.concatenate(out_l, 0)

    rng = np.random.default_rng(42)
    per_cat: dict[str, Any] = {}
    total_train, total_test = 0, 0

    for cat in cats:
        t0 = time.perf_counter()
        tr_imgs, _ = _load_parquet_images(by_cat[cat]["train"])
        te_imgs, te_defects = _load_parquet_images(by_cat[cat]["test"])
        y_bin = np.array([1 if d != "good" else 0 for d in te_defects], dtype=int)
        total_train += len(tr_imgs)
        total_test += len(te_imgs)

        # 224x224 extraction
        tr_cls, tr_p12, tr_pml = extract_224(tr_imgs)
        te_cls, te_p12, te_pml = extract_224(te_imgs)

        flat12 = tr_p12.reshape(-1, 768)
        flatml = tr_pml.reshape(-1, 1536)
        if len(flat12) > 32768:
            idx = rng.choice(len(flat12), size=32768, replace=False)
            bank12, bankml = flat12[idx], flatml[idx]
        else:
            bank12, bankml = flat12, flatml

        c_mean = tr_cls.mean(axis=0)
        c_mean /= np.linalg.norm(c_mean) + 1e-8
        sc_cls = 1.0 - (te_cls @ c_mean)
        sc_p12 = _nn_patch_scores(te_p12, bank12, device, topk=5)
        sc_pml = _nn_patch_scores(te_pml, bankml, device, topk=5)

        half = len(tr_imgs) // 2
        ref_n = min(32, len(tr_imgs) - half)
        n_s12 = _nn_patch_scores(tr_p12[half : half + ref_n], tr_p12[:half].reshape(-1, 768), device, topk=5)
        n_sml = _nn_patch_scores(tr_pml[half : half + ref_n], tr_pml[:half].reshape(-1, 1536), device, topk=5)
        z_p12 = (sc_p12 - n_s12.mean()) / (n_s12.std() + 1e-6)
        z_pml = (sc_pml - n_sml.mean()) / (n_sml.std() + 1e-6)
        sc_dual = 0.55 * z_p12 + 0.45 * z_pml

        # 448x448 High-Res Sharp Multi-Layer extraction (coreset up to 160 normal train imgs -> 40,960 patches)
        tr_hr_imgs = (
            [tr_imgs[i] for i in rng.choice(len(tr_imgs), size=160, replace=False)]
            if len(tr_imgs) > 160
            else tr_imgs
        )
        tr_hr = extract_448_sharp(tr_hr_imgs)
        te_hr = extract_448_sharp(te_imgs)
        flat_hr = tr_hr.reshape(-1, 1536)
        if len(flat_hr) > 40960:
            bank_hr = flat_hr[rng.choice(len(flat_hr), size=40960, replace=False)]
        else:
            bank_hr = flat_hr
        sc_hr = _nn_patch_scores(te_hr, bank_hr, device, topk=7)

        au_cls = float(roc_auc_score(y_bin, sc_cls))
        au_p12 = float(roc_auc_score(y_bin, sc_p12))
        au_pml = float(roc_auc_score(y_bin, sc_pml))
        au_dual = float(roc_auc_score(y_bin, sc_dual))
        au_hr = float(roc_auc_score(y_bin, sc_hr))
        ap_hr = float(average_precision_score(y_bin, sc_hr))
        f1_hr = _f1_max(y_bin, sc_hr)
        ap_dual = float(average_precision_score(y_bin, sc_dual))
        f1_dual = _f1_max(y_bin, sc_dual)
        elapsed = time.perf_counter() - t0

        per_cat[cat] = {
            "group": "texture" if cat in TEXTURE_CATS else "object",
            "n_train": len(tr_imgs),
            "n_test": len(te_imgs),
            "n_anomalies": int(y_bin.sum()),
            "global_cls_auroc": round(au_cls, 4),
            "patchcore_l12_auroc": round(au_p12, 4),
            "patchcore_ml_auroc": round(au_pml, 4),
            "dual_scale_ours_auroc": round(au_dual, 4),
            "dual_scale_ours_ap": round(ap_dual, 4),
            "dual_scale_ours_f1max": round(f1_dual, 4),
            "highres_448_ours_auroc": round(au_hr, 4),
            "highres_448_ours_ap": round(ap_hr, 4),
            "highres_448_ours_f1max": round(f1_hr, 4),
            "elapsed_sec": round(elapsed, 2),
        }
        print(
            f"  [{cat:11s} ({per_cat[cat]['group']:7s}) n={len(te_imgs):3d}] "
            f"Global={au_cls*100:5.1f}% | L12={au_p12*100:5.1f}% | ML={au_pml*100:5.1f}% | "
            f"Dual224={au_dual*100:5.1f}% | HighRes448={au_hr*100:5.1f}% (AP={ap_hr*100:5.1f}%, F1={f1_hr*100:5.1f}%) [{elapsed:.1f}s]"
        )

    au_cls_all = [v["global_cls_auroc"] for v in per_cat.values()]
    au_p12_all = [v["patchcore_l12_auroc"] for v in per_cat.values()]
    au_pml_all = [v["patchcore_ml_auroc"] for v in per_cat.values()]
    au_dual_all = [v["dual_scale_ours_auroc"] for v in per_cat.values()]
    au_hr_all = [v["highres_448_ours_auroc"] for v in per_cat.values()]
    ap_hr_all = [v["highres_448_ours_ap"] for v in per_cat.values()]
    f1_hr_all = [v["highres_448_ours_f1max"] for v in per_cat.values()]
    ap_dual_all = [v["dual_scale_ours_ap"] for v in per_cat.values()]
    f1_dual_all = [v["dual_scale_ours_f1max"] for v in per_cat.values()]

    p_w_dual = float(wilcoxon(np.array(au_dual_all) - np.array(au_cls_all)).pvalue)
    p_w_hr = float(wilcoxon(np.array(au_hr_all) - np.array(au_cls_all)).pvalue)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "MVTec AD Full Official 15 Categories (CVPR 2019)",
        "model": VISION_FM_ID,
        "fine_tuned": False,
        "n_categories": len(cats),
        "total_train_images": total_train,
        "total_test_images": total_test,
        "mean_global_cls_auroc": round(float(np.mean(au_cls_all)), 4),
        "mean_patchcore_l12_auroc": round(float(np.mean(au_p12_all)), 4),
        "mean_patchcore_ml_auroc": round(float(np.mean(au_pml_all)), 4),
        "mean_dual_scale_ours_auroc": round(float(np.mean(au_dual_all)), 4),
        "mean_dual_scale_ours_ap": round(float(np.mean(ap_dual_all)), 4),
        "mean_dual_scale_ours_f1max": round(float(np.mean(f1_dual_all)), 4),
        "mean_highres_448_ours_auroc": round(float(np.mean(au_hr_all)), 4),
        "mean_highres_448_ours_ap": round(float(np.mean(ap_hr_all)), 4),
        "mean_highres_448_ours_f1max": round(float(np.mean(f1_hr_all)), 4),
        "wilcoxon_ours_vs_global_cls_p": round(p_w_dual, 6),
        "wilcoxon_highres_vs_global_cls_p": round(p_w_hr, 6),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "per_category": per_cat,
    }
    print(
        f"\n==> FULL MVTEC AD (15 Categories, {total_train} train + {total_test} test = {total_train+total_test} imgs):\n"
        f"    Global CLS={summary['mean_global_cls_auroc']*100:.2f}% | L12={summary['mean_patchcore_l12_auroc']*100:.2f}% | "
        f"ML={summary['mean_patchcore_ml_auroc']*100:.2f}% | Dual224={summary['mean_dual_scale_ours_auroc']*100:.2f}% | "
        f"HighRes448(Ours)={summary['mean_highres_448_ours_auroc']*100:.2f}% "
        f"(AP={summary['mean_highres_448_ours_ap']*100:.2f}%, F1-max={summary['mean_highres_448_ours_f1max']*100:.2f}%, Wilcoxon p={p_w_hr:.6f})"
    )
    out_path = BENCHMARK_DIR / "large_mvtec15_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
