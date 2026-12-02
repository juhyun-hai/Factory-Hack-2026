"""Add High-Resolution 448x448 Sharp Multi-Layer (L8+L12 unblurred, 32x32=1,024 patches)
ablation to VisA-12 (ECCV 2022, ALL 12 categories, 10,821 images) — 100% Frozen DINOv2!
Updates results/benchmarks/large_visa12_report.json in place.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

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


def _nn_patch_scores(queries: np.ndarray, bank: np.ndarray, device: str, topk: int = 7) -> np.ndarray:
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


@torch.inference_mode()
def main() -> None:
    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc448 = AutoImageProcessor.from_pretrained(
        VISION_FM_ID,
        do_resize=True,
        size={"height": 448, "width": 448},
        do_center_crop=False,
    )
    dino = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    report_path = BENCHMARK_DIR / "large_visa12_report.json"
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    visa_root = DATA_DIR / "visa"
    split_csv = visa_root / "split_csv" / "1cls.csv"
    by_cat: dict[str, dict[str, list[tuple[Path, int]]]] = {}
    with split_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_cat.setdefault(r["object"], {"train": [], "test": []})[r["split"]].append(
                (visa_root / r["image"], 0 if r["label"] == "normal" else 1)
            )

    def extract_448(paths: list[Path], bs: int = 12) -> np.ndarray:
        out_l = []
        for i in range(0, len(paths), bs):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + bs]]
            inp = proc448(images=imgs, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dino(**inp, output_hidden_states=True)
            h8 = F.normalize(F.layer_norm(out.hidden_states[8].float(), (768,))[:, 1:], p=2, dim=-1)
            h12 = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
            cat_feat = F.normalize(torch.cat([h8, h12], dim=-1), p=2, dim=-1)
            out_l.append(cat_feat.half().cpu().numpy())
        return np.concatenate(out_l, 0)

    rng = np.random.default_rng(42)
    au_hr_all, ap_hr_all, f1_hr_all, au_cls_all = [], [], [], []
    print("=== Full VisA-12 High-Res 448x448 (1,024 sharp patches, L8+L12 unblurred, Frozen DINOv2) ===")
    for cat in sorted(by_cat.keys()):
        t0 = time.perf_counter()
        tr_all = [p for p, _ in by_cat[cat]["train"]]
        te_pairs = by_cat[cat]["test"]
        te_paths = [p for p, _ in te_pairs]
        y_bin = np.array([lbl for _, lbl in te_pairs], dtype=int)

        tr_use = (
            [tr_all[i] for i in rng.choice(len(tr_all), size=160, replace=False)]
            if len(tr_all) > 160
            else tr_all
        )
        tr_hr = extract_448(tr_use)
        te_hr = extract_448(te_paths)
        flat_hr = tr_hr.reshape(-1, 1536)
        bank_hr = flat_hr[rng.choice(len(flat_hr), size=40960, replace=False)] if len(flat_hr) > 40960 else flat_hr
        sc_hr = _nn_patch_scores(te_hr, bank_hr, device, topk=7)

        au_hr = float(roc_auc_score(y_bin, sc_hr))
        ap_hr = float(average_precision_score(y_bin, sc_hr))
        f1_hr = _f1_max(y_bin, sc_hr)
        rep["per_category"][cat]["highres_448_ours_auroc"] = round(au_hr, 4)
        rep["per_category"][cat]["highres_448_ours_ap"] = round(ap_hr, 4)
        rep["per_category"][cat]["highres_448_ours_f1max"] = round(f1_hr, 4)

        au_hr_all.append(au_hr)
        ap_hr_all.append(ap_hr)
        f1_hr_all.append(f1_hr)
        au_cls_all.append(rep["per_category"][cat]["global_cls_auroc"])
        print(
            f"  [VisA {cat:11s}] 224-L12={rep['per_category'][cat]['patchcore_l12_auroc']*100:5.1f}% -> "
            f"HighRes448={au_hr*100:5.1f}% (AP={ap_hr*100:5.1f}%, F1={f1_hr*100:5.1f}%) [{time.perf_counter()-t0:.1f}s]"
        )

    p_hr = float(wilcoxon(np.array(au_hr_all) - np.array(au_cls_all)).pvalue)
    rep["mean_highres_448_ours_auroc"] = round(float(np.mean(au_hr_all)), 4)
    rep["mean_highres_448_ours_ap"] = round(float(np.mean(ap_hr_all)), 4)
    rep["mean_highres_448_ours_f1max"] = round(float(np.mean(f1_hr_all)), 4)
    rep["wilcoxon_highres_vs_global_cls_p"] = round(p_hr, 6)
    report_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"\n==> FULL VISA-12 High-Res 448x448 (10,821 imgs): "
        f"Mean AUROC={rep['mean_highres_448_ours_auroc']*100:.2f}% | "
        f"AP={rep['mean_highres_448_ours_ap']*100:.2f}% | F1-max={rep['mean_highres_448_ours_f1max']*100:.2f}% "
        f"(Wilcoxon p={p_hr:.6f}) [{time.perf_counter()-t_start:.1f}s]"
    )


if __name__ == "__main__":
    main()
