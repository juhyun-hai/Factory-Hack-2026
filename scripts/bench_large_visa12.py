"""Full VisA Benchmark — ALL 12 Official Categories (ECCV 2022: 10,821 industrial images, 1-class split).

Evaluates 100% frozen pretrained facebook/dinov2-base (0 defect training labels, 0 fine-tuning)
using the exact same Dual-Scale PatchCore architecture (zero dataset-specific hyperparameter changes!).
"""

from __future__ import annotations

import csv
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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from transformers import AutoImageProcessor, AutoModel

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, VISION_FM_ID


def _f1_max(y_true: np.ndarray, scores: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y_true, scores)
    return float(np.max(2 * prec * rec / (prec + rec + 1e-12)))


def _nn_patch_scores(queries: np.ndarray, bank: np.ndarray, device: str, topk: int = 5) -> np.ndarray:
    bank_t = torch.from_numpy(bank).to(device)
    scores = []
    for i in range(len(queries)):
        q = torch.from_numpy(queries[i]).to(device)
        max_sim = torch.full((q.shape[0],), -1e9, device=device)
        for s in range(0, bank_t.shape[0], 16384):
            sim = (q @ bank_t[s : s + 16384].T).max(dim=1).values
            max_sim = torch.maximum(max_sim, sim)
        dists = (1.0 - max_sim).cpu().numpy()
        scores.append(float(np.sort(dists)[-topk:].mean()))
    return np.array(scores, dtype=np.float64)


@torch.inference_mode()
def main() -> None:
    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(VISION_FM_ID)
    dino = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    visa_root = DATA_DIR / "visa"
    split_csv = visa_root / "split_csv" / "1cls.csv"
    if not split_csv.exists():
        # Search recursively in case tar extracted under a subfolder
        found = list(visa_root.rglob("1cls.csv"))
        if not found:
            raise FileNotFoundError(f"VisA split_csv/1cls.csv not found under {visa_root}")
        split_csv = found[0]
        visa_root = split_csv.parents[1]

    by_cat: dict[str, dict[str, list[tuple[Path, int]]]] = {}
    with split_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cat = r["object"]
            sp = r["split"]
            lbl = 0 if r["label"] == "normal" else 1
            img_p = visa_root / r["image"]
            by_cat.setdefault(cat, {"train": [], "test": []})[sp].append((img_p, lbl))

    cats = sorted(by_cat.keys())
    print(f"=== Full VisA Benchmark (ECCV 2022): ALL {len(cats)} Categories (Zero Fine-Tuning) ===")

    def extract_tokens(paths: list[Path], bs: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cls_l, p12_l, pml_l = [], [], []
        for i in range(0, len(paths), bs):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + bs]]
            inp = proc(images=imgs, return_tensors="pt").to(device)
            out = dino(**inp, output_hidden_states=True)
            h8 = F.layer_norm(out.hidden_states[8], (768,))
            h12 = out.last_hidden_state

            cls_v = F.normalize(h12[:, 0], p=2, dim=-1).float().cpu().numpy()
            p12 = F.normalize(h12[:, 1:], p=2, dim=-1)

            B = h12.shape[0]
            h8_g = F.normalize(h8[:, 1:], p=2, dim=-1).transpose(1, 2).reshape(B, 768, 16, 16)
            h12_g = p12.transpose(1, 2).reshape(B, 768, 16, 16)
            h8_s = F.avg_pool2d(h8_g, kernel_size=3, stride=1, padding=1)
            h12_s = F.avg_pool2d(h12_g, kernel_size=3, stride=1, padding=1)
            pml = F.normalize(torch.cat([h8_s, h12_s], dim=1).reshape(B, 1536, 256).transpose(1, 2), p=2, dim=-1)

            cls_l.append(cls_v)
            p12_l.append(p12.float().cpu().numpy())
            pml_l.append(pml.float().cpu().numpy())
        return (
            np.concatenate(cls_l, axis=0),
            np.concatenate(p12_l, axis=0),
            np.concatenate(pml_l, axis=0),
        )

    rng = np.random.default_rng(42)
    per_cat: dict[str, Any] = {}
    total_train, total_test = 0, 0

    for cat in cats:
        t0 = time.perf_counter()
        tr_all = [p for p, _ in by_cat[cat]["train"]]
        te_pairs = by_cat[cat]["test"]
        te_paths = [p for p, _ in te_pairs]
        y_bin = np.array([lbl for _, lbl in te_pairs], dtype=int)
        total_train += len(tr_all)
        total_test += len(te_paths)

        # Coreset sample up to 200 normal train images (51,200 patches -> subsample 32,768) for memory efficiency
        if len(tr_all) > 200:
            tr_use = [tr_all[i] for i in rng.choice(len(tr_all), size=200, replace=False)]
        else:
            tr_use = tr_all

        tr_cls, tr_p12, tr_pml = extract_tokens(tr_use)
        te_cls, te_p12, te_pml = extract_tokens(te_paths)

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

        half = len(tr_use) // 2
        ref_n = min(32, len(tr_use) - half)
        n_s12 = _nn_patch_scores(tr_p12[half : half + ref_n], tr_p12[:half].reshape(-1, 768), device, topk=5)
        n_sml = _nn_patch_scores(tr_pml[half : half + ref_n], tr_pml[:half].reshape(-1, 1536), device, topk=5)
        z_p12 = (sc_p12 - n_s12.mean()) / (n_s12.std() + 1e-6)
        z_pml = (sc_pml - n_sml.mean()) / (n_sml.std() + 1e-6)
        sc_dual = 0.55 * z_p12 + 0.45 * z_pml

        au_cls = float(roc_auc_score(y_bin, sc_cls))
        au_p12 = float(roc_auc_score(y_bin, sc_p12))
        au_pml = float(roc_auc_score(y_bin, sc_pml))
        au_dual = float(roc_auc_score(y_bin, sc_dual))
        ap_dual = float(average_precision_score(y_bin, sc_dual))
        f1_dual = _f1_max(y_bin, sc_dual)
        elapsed = time.perf_counter() - t0

        per_cat[cat] = {
            "n_train_total": len(tr_all),
            "n_train_coreset": len(tr_use),
            "n_test": len(te_paths),
            "n_anomalies": int(y_bin.sum()),
            "global_cls_auroc": round(au_cls, 4),
            "patchcore_l12_auroc": round(au_p12, 4),
            "patchcore_ml_auroc": round(au_pml, 4),
            "dual_scale_ours_auroc": round(au_dual, 4),
            "dual_scale_ours_ap": round(ap_dual, 4),
            "dual_scale_ours_f1max": round(f1_dual, 4),
            "elapsed_sec": round(elapsed, 2),
        }
        print(
            f"  [VisA {cat:11s} n_te={len(te_paths):3d}] "
            f"Global={au_cls*100:5.1f}% | L12={au_p12*100:5.1f}% | ML={au_pml*100:5.1f}% | "
            f"Dual-Scale(Ours)={au_dual*100:5.1f}% (AP={ap_dual*100:5.1f}%, F1={f1_dual*100:5.1f}%) [{elapsed:.1f}s]"
        )

    au_cls_all = [v["global_cls_auroc"] for v in per_cat.values()]
    au_p12_all = [v["patchcore_l12_auroc"] for v in per_cat.values()]
    au_pml_all = [v["patchcore_ml_auroc"] for v in per_cat.values()]
    au_dual_all = [v["dual_scale_ours_auroc"] for v in per_cat.values()]
    ap_dual_all = [v["dual_scale_ours_ap"] for v in per_cat.values()]
    f1_dual_all = [v["dual_scale_ours_f1max"] for v in per_cat.values()]

    p_w = float(wilcoxon(np.array(au_dual_all) - np.array(au_cls_all)).pvalue)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "VisA Full Official 12 Categories (ECCV 2022, 1-Class Split)",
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
        "wilcoxon_ours_vs_global_cls_p": round(p_w, 6),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "per_category": per_cat,
    }
    print(
        f"\n==> FULL VISA (12 Categories, {total_train} train + {total_test} test = {total_train+total_test} imgs):\n"
        f"    Global CLS={summary['mean_global_cls_auroc']*100:.2f}% | L12={summary['mean_patchcore_l12_auroc']*100:.2f}% | "
        f"ML={summary['mean_patchcore_ml_auroc']*100:.2f}% | Dual-Scale(Ours)={summary['mean_dual_scale_ours_auroc']*100:.2f}% "
        f"(AP={summary['mean_dual_scale_ours_ap']*100:.2f}%, F1-max={summary['mean_dual_scale_ours_f1max']*100:.2f}%, Wilcoxon p={p_w:.6f})"
    )
    out_path = BENCHMARK_DIR / "large_visa12_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
