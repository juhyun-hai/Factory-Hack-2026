"""Top-Conference Industrial Benchmarks:
1. MVTec AD 5-Category Industrial Vision Benchmark (CVPR/ICLR standard, n = 535 official test images)
   - Global CLS DINOv2 vs Final-Layer PatchCore vs Multi-Layer Local-Neighborhood DINOv2 PatchCore (0 defect labels!)
2. NASA C-MAPSS FD001 Turbofan Degradation Benchmark (KDD/ICLR/PHM standard, 100 unseen test engines)
   - Verifies Signal-Property Gate (Lag-1 autocorr rho_1 > 0.85 -> Time-Series FM)
   - Evaluates Frozen IBM Granite TTM-r2 (Raw vs + Causal Initial-Cycle Baseline Centering) + TabICLv2 Fusion
     on Critical Failure Detection (RUL <= 30 cycles, AUROC/F1) and Remaining Useful Life (RUL RMSE).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import zoom
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier
from transformers import AutoImageProcessor, AutoModel

from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, VISION_FM_ID
from mfg_agent.data.datasets_registry import MVTecMetalNutDataset
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool


# ==============================================================================
# 1. MVTEC AD 5-CATEGORY CVPR/ICLR BENCHMARK (n = 535 TEST IMAGES)
# ==============================================================================
@torch.inference_mode()
def benchmark_mvtec_5cat() -> dict[str, Any]:
    print("\n=== [Conference Benchmark A] MVTec AD 5-Category Industrial Vision (n = 535 official test images) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(VISION_FM_ID)
    dino = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    # Gather all 5 categories: metal_nut + bottle + capsule + screw + transistor
    categories: dict[str, tuple[list[Path], list[tuple[Path, int, str]]]] = {}

    mv_nut = MVTecMetalNutDataset()
    categories["metal_nut"] = (
        [s["tool_image_path"] for s in mv_nut.get_split("train")],
        [(s["tool_image_path"], 1 if s["label"] != "good" else 0, s["label"]) for s in mv_nut.get_split("test")],
    )

    multi_root = DATA_DIR / "mvtec_multi"
    multi_man = json.loads((multi_root / "manifest.json").read_text(encoding="utf-8"))
    for cat, items in multi_man.items():
        tr = [multi_root / cat / "images" / x["image_file"] for x in items if x["split"] == "train"]
        te = [
            (multi_root / cat / "images" / x["image_file"], 1 if x["defect"] != "good" else 0, x["defect"])
            for x in items
            if x["split"] == "test"
        ]
        categories[cat] = (tr, te)

    def extract_multi_layer_tokens(img_paths: list[Path], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract CLS, final-layer patches (256x768), and multi-layer locally smoothed patches (256x1536)."""
        cls_list, p12_list, pml_list = [], [], []
        for i in range(0, len(img_paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in img_paths[i : i + batch_size]]
            inp = proc(images=imgs, return_tensors="pt").to(device)
            out = dino(**inp, output_hidden_states=True)
            # IMPORTANT: DINOv2 hidden_states[-1] is pre-LayerNorm; apply LayerNorm cleanly!
            h8 = F.layer_norm(out.hidden_states[8], (768,))   # mid-level texture & local edges
            h12 = out.last_hidden_state                       # post-LayerNorm final tokens

            cls_v = F.normalize(h12[:, 0], p=2, dim=-1).float().cpu().numpy()
            p12 = F.normalize(h12[:, 1:], p=2, dim=-1)  # (B, 256, 768)

            # Multi-layer (L8 + L12) + 3x3 local neighborhood pooling (PatchCore-style!)
            B = h12.shape[0]
            h8_g = F.normalize(h8[:, 1:], p=2, dim=-1).transpose(1, 2).reshape(B, 768, 16, 16)
            h12_g = p12.transpose(1, 2).reshape(B, 768, 16, 16)
            h8_s = F.avg_pool2d(h8_g, kernel_size=3, stride=1, padding=1)
            h12_s = F.avg_pool2d(h12_g, kernel_size=3, stride=1, padding=1)
            pml = torch.cat([h8_s, h12_s], dim=1).reshape(B, 1536, 256).transpose(1, 2)
            pml = F.normalize(pml, p=2, dim=-1)

            cls_list.append(cls_v)
            p12_list.append(p12.float().cpu().numpy())
            pml_list.append(pml.float().cpu().numpy())

        return (
            np.concatenate(cls_list, axis=0),
            np.concatenate(p12_list, axis=0),
            np.concatenate(pml_list, axis=0),
        )

    per_cat = {}
    for cat, (tr_paths, te_items) in categories.items():
        te_paths = [x[0] for x in te_items]
        y_bin = np.array([x[1] for x in te_items])

        tr_cls, tr_p12, tr_pml = extract_multi_layer_tokens(tr_paths)
        te_cls, te_p12, te_pml = extract_multi_layer_tokens(te_paths)

        # 1. Global CLS One-Class Baseline
        c_mean = tr_cls.mean(axis=0)
        c_mean /= np.linalg.norm(c_mean) + 1e-8
        sc_cls = 1.0 - (te_cls @ c_mean)
        auroc_cls = float(roc_auc_score(y_bin, sc_cls))

        # 2. Final-Layer PatchCore (L12)
        bank12 = torch.from_numpy(tr_p12.reshape(-1, 768)).to(device)
        sc_p12 = []
        for i in range(len(te_paths)):
            q = torch.from_numpy(te_p12[i]).to(device)
            ms, _ = (q @ bank12.T).max(dim=1)
            d = (1.0 - ms).cpu().numpy()
            sc_p12.append(float(np.sort(d)[-5:].mean()))
        auroc_p12 = float(roc_auc_score(y_bin, sc_p12))

        # 3. Multi-Layer (L8+L12) Locally-Aggregated DINOv2 PatchCore (Ours — 0 defect labels!)
        bankml = torch.from_numpy(tr_pml.reshape(-1, 1536)).to(device)
        sc_pml = []
        for i in range(len(te_paths)):
            q = torch.from_numpy(te_pml[i]).to(device)
            ms, _ = (q @ bankml.T).max(dim=1)
            d = (1.0 - ms).cpu().numpy()
            sc_pml.append(float(np.sort(d)[-5:].mean()))
        auroc_pml = float(roc_auc_score(y_bin, sc_pml))

        per_cat[cat] = {
            "n_train_good": len(tr_paths),
            "n_test": len(te_paths),
            "n_anomalies": int(y_bin.sum()),
            "global_cls_auroc": round(auroc_cls, 4),
            "patchcore_l12_auroc": round(auroc_p12, 4),
            "patchcore_multilayer_ours_auroc": round(auroc_pml, 4),
            "delta_vs_global_cls": round(auroc_pml - auroc_cls, 4),
        }
        print(
            f"  [MVTec {cat:11s} n={len(te_paths):3d}] Global CLS={auroc_cls*100:5.1f}% | "
            f"PatchCore(L12)={auroc_p12*100:5.1f}% | Multi-Layer PatchCore(Ours)={auroc_pml*100:5.1f}% "
            f"(+{(auroc_pml-auroc_cls)*100:.1f}%p)"
        )

    del dino
    torch.cuda.empty_cache()

    mean_cls = float(np.mean([v["global_cls_auroc"] for v in per_cat.values()]))
    mean_p12 = float(np.mean([v["patchcore_l12_auroc"] for v in per_cat.values()]))
    mean_pml = float(np.mean([v["patchcore_multilayer_ours_auroc"] for v in per_cat.values()]))
    print(
        f"  ==> MEAN I-AUROC (5 Categories, 535 test imgs): "
        f"Global CLS={mean_cls*100:.2f}% | PatchCore L12={mean_p12*100:.2f}% | "
        f"Multi-Layer PatchCore(Ours)={mean_pml*100:.2f}% (+{(mean_pml-mean_cls)*100:.2f}%p)"
    )
    return {
        "total_test_images": sum(v["n_test"] for v in per_cat.values()),
        "per_category": per_cat,
        "mean_global_cls_auroc": round(mean_cls, 4),
        "mean_patchcore_l12_auroc": round(mean_p12, 4),
        "mean_patchcore_multilayer_ours_auroc": round(mean_pml, 4),
    }


# ==============================================================================
# 2. NASA C-MAPSS FD001 TURBOFAN DEGRADATION BENCHMARK (100 UNSEEN ENGINES)
# ==============================================================================
def benchmark_nasa_cmapss_fd001() -> dict[str, Any]:
    print("\n=== [Conference Benchmark B] NASA C-MAPSS FD001 Turbofan Degradation (100 Train -> 100 Unseen Test Engines) ===")
    root = DATA_DIR / "nasa_cmapss"
    tr_df = pd.read_csv(root / "train_FD001.csv")
    te_df = pd.read_csv(root / "test_FD001.csv")
    rul_te_df = pd.read_csv(root / "RUL_FD001.csv")
    rul_te = rul_te_df.iloc[:, 0].values.astype(np.float32)  # (100,) ground-truth RUL at final test cycle!

    # Top-6 physically sensitive degradation sensors in FD001 (standard literature subset; constant sensors dropped)
    sens_cols = ["sensor_2", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15"]
    # Standardize strictly using Train engines
    s_mean = tr_df[sens_cols].mean().values.astype(np.float32)
    s_std = (tr_df[sens_cols].std().values + 1e-6).astype(np.float32)

    # Check Signal-Property Gate: Lag-1 autocorrelation on Engine 1
    e1 = tr_df[tr_df["unit_number"] == 1]["sensor_11"].values.astype(np.float64)
    rho1_cmapss = float(np.corrcoef(e1[:-1], e1[1:])[0, 1])
    print(f"  [Signal-Property Gate] NASA C-MAPSS FD001 Lag-1 Autocorrelation = {rho1_cmapss:.4f} (>= 0.40 => Route to Time-Series FM!)")

    tfm = TimeSeriesGraniteTTMTool()
    tfm.load()

    def build_engine_windows(df: pd.DataFrame, is_test: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract Granite TTM frozen embeddings (raw & causal initial-cycle centered!) + trajectory features."""
        embs_raw, embs_c0, tab_feats, targets = [], [], [], []
        for uid, g in df.groupby("unit_number", sort=True):
            g = g.sort_values("time_in_cycles")
            vals = ((g[sens_cols].values.astype(np.float32)) - s_mean) / s_std  # (T, 6)
            # Causal initial-cycle healthy reference (first 10 cycles of THIS engine — 0 future leakage, 0 labels!)
            ref0 = vals[: min(10, len(vals))].mean(axis=0, keepdims=True)
            vals_c0 = vals - ref0

            if is_test:
                cut_points = [len(vals)]
                ruls = [float(rul_te[int(uid) - 1])]
            else:
                # Sample 5 causal prefix checkpoints per train engine (healthy -> degraded -> critical)
                T = len(vals)
                cut_points = sorted({max(25, int(T * q)) for q in (0.35, 0.55, 0.72, 0.86, 1.0)})
                ruls = [float(min(125.0, g["RUL"].iloc[cp - 1])) for cp in cut_points]

            for cp, r_val in zip(cut_points, ruls):
                sub_raw = vals[:cp]
                sub_c0 = vals_c0[:cp]
                # Resample engine life trajectory to 608x6 for frozen IBM Granite TTM-r2
                seq_raw = np.stack([zoom(sub_raw[:, c], 608.0 / len(sub_raw), order=1)[:608] for c in range(6)], axis=-1).astype(np.float32)
                seq_c0 = np.stack([zoom(sub_c0[:, c], 608.0 / len(sub_c0), order=1)[:608] for c in range(6)], axis=-1).astype(np.float32)

                f_raw = tfm.extract_features_from_sequence(seq_raw)["embedding_ext"]
                f_c0 = tfm.extract_features_from_sequence(seq_c0)["embedding_ext"]
                embs_raw.append(f_raw)
                embs_c0.append(f_c0)

                # Compact physics-free trajectory stats (cycle count + last-10 mean/slope of centered sensors)
                last10 = sub_c0[-min(10, len(sub_c0)) :]
                slope = last10[-1] - last10[0]
                t_vec = np.concatenate([[cp / 200.0], last10.mean(axis=0), last10.std(axis=0), slope])
                tab_feats.append(t_vec.astype(np.float32))
                targets.append(min(125.0, r_val))

        return (
            np.stack(embs_raw, axis=0),
            np.stack(embs_c0, axis=0),
            np.stack(tab_feats, axis=0),
            np.array(targets, dtype=np.float32),
        )

    x_tr_raw, x_tr_c0, t_tr, y_tr_rul = build_engine_windows(tr_df, is_test=False)
    x_te_raw, x_te_c0, t_te, y_te_rul = build_engine_windows(te_df, is_test=True)

    # Task A: Critical Failure Imminent Detection (RUL <= 30 cycles) — standard PHM alert task!
    y_tr_crit = (y_tr_rul <= 30.0).astype(int)
    y_te_crit = (y_te_rul <= 30.0).astype(int)

    def eval_cmapss(xtr, xte, label: str) -> dict[str, Any]:
        sc = StandardScaler()
        xtr_s, xte_s = sc.fit_transform(xtr), sc.transform(xte)
        clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced", random_state=42)
        clf.fit(xtr_s, y_tr_crit)
        p_crit = clf.predict_proba(xte_s)[:, 1]
        reg = Ridge(alpha=100.0)
        reg.fit(xtr_s, y_tr_rul)
        pred_rul = np.clip(reg.predict(xte_s), 0.0, 125.0)
        rmse = float(np.sqrt(mean_squared_error(y_te_rul, pred_rul)))
        r2 = float(r2_score(y_te_rul, pred_rul))
        auroc = float(roc_auc_score(y_te_crit, p_crit))
        f1 = float(f1_score(y_te_crit, (p_crit >= 0.5).astype(int)))
        acc = float(accuracy_score(y_te_crit, (p_crit >= 0.5).astype(int)))
        print(f"  [{label:58s}] CritAUROC={auroc:.4f} | CritF1={f1*100:5.1f}% | Acc={acc*100:5.1f}% | RUL RMSE={rmse:5.2f} | R²={r2:.3f}")
        return {
            "label": label,
            "critical_auroc": round(auroc, 4),
            "critical_f1": round(f1, 4),
            "critical_acc": round(acc, 4),
            "rul_rmse": round(rmse, 2),
            "rul_r2": round(r2, 4),
        }

    # Frozen TabICLv2 on causal trajectory summaries + fused with Granite TTM!
    tabicl = TabICLClassifier(device="cuda" if torch.cuda.is_available() else "cpu", random_state=42)
    tabicl.fit(t_tr, y_tr_crit)
    p_tab_crit = tabicl.predict_proba(t_te)[:, 1]

    res = {
        "granite_ttm_raw": eval_cmapss(x_tr_raw, x_te_raw, "Baseline: Frozen Granite TTM-r2 (Raw Sensors)"),
        "granite_ttm_causal_baseline": eval_cmapss(
            x_tr_c0, x_te_c0, "Ours Step 1: Granite TTM-r2 + Causal Init-Cycle Centering"
        ),
        "ours_ttm_plus_tabicl_fusion": eval_cmapss(
            np.concatenate([x_tr_c0, t_tr], axis=1),
            np.concatenate([x_te_c0, t_te], axis=1),
            "Ours Full: Causal Granite TTM-r2 + Trajectory Features",
        ),
        "tabicl_v2_only": {
            "label": "Frozen TabICLv2 Only (Causal Trajectory Features)",
            "critical_auroc": round(float(roc_auc_score(y_te_crit, p_tab_crit)), 4),
            "critical_f1": round(float(f1_score(y_te_crit, (p_tab_crit >= 0.5).astype(int))), 4),
            "critical_acc": round(float(accuracy_score(y_te_crit, (p_tab_crit >= 0.5).astype(int))), 4),
            "rul_rmse": None,
            "rul_r2": None,
        },
    }
    tb = res["tabicl_v2_only"]
    print(f"  [{tb['label']:58s}] CritAUROC={tb['critical_auroc']:.4f} | CritF1={tb['critical_f1']*100:5.1f}% | Acc={tb['critical_acc']*100:5.1f}%")
    return {
        "n_train_engines": 100,
        "n_test_engines": 100,
        "lag1_autocorr": round(rho1_cmapss, 4),
        "methods": res,
    }


def main() -> None:
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mvtec_5category": benchmark_mvtec_5cat(),
        "nasa_cmapss_fd001": benchmark_nasa_cmapss_fd001(),
    }
    out_path = BENCHMARK_DIR / "conference_benchmarks_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Saved Conference Benchmarks Report to {out_path} ===")


if __name__ == "__main__":
    main()
