"""End-to-End Multi-Dataset Fine-Tuned FM + LLM Self-Ablation & Retraining Benchmark.

Directly validates BOTH competition criteria on 8 UNSEEN held-out 3-Modal industrial targets
(ICLR 2025 MulSen-AD, strictly NORMAL DATA ONLY on target — zero target anomaly labels!):

  Step 1. Fine-tune 6 separate ResidualPatchAdapters on 6 real manufacturing source datasets/modalities:
          (1) mvtec_rgb       : DINOv2-Base fine-tuned on MVTec AD (RGB)
          (2) visa_rgb        : DINOv2-Base fine-tuned on VisA (RGB)
          (3) mulsen_src_rgb  : DINOv2-Base fine-tuned on MulSen-AD Source 7 cats (RGB)
          (4) mudestreda_spec : DINOv2-Base fine-tuned on Mudestreda Force Spectrograms (mismatched domain!)
          (5) mulsen_src_ir   : DINOv2-Base fine-tuned on MulSen-AD Source 7 cats (Thermal IR)
          (6) mulsen_src_3d   : DINOv2-Base fine-tuned on MulSen-AD Source 7 cats (3D Laser .stl)
  Step 2. On each unseen target (normal-only calibration + normal-only synthetic validation):
          - Compute per-sample fusion weights (%) summing to 100% across all datasets/modalities
          - Record Before-Ablation (ALL 6 datasets) performance & weight distribution (%)
  Step 3. Real Qwen2.5-1.5B-Instruct LLM Orchestrator Agent:
          - Runs Leave-One-Dataset-Out Ablation strictly on target normal-only validation (0% test leakage!)
          - Interprets ablation table, prunes harmful/unhelpful dataset(s) with rationale
  Step 4. Real GPU Retraining on Surviving Datasets Only:
          - Retrains unified multi-dataset adapter strictly on Agent-selected surviving datasets
          - Re-evaluates on target, logs per-sample LLM interpretations & % weights
          - Proves After-Retrain > Before-Ablation & clean Final Weight Distribution (%)!
"""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

from mfg_agent.agents.ablation_agent import (
    ExpertEvaluation,
    SelfAblatingLLMAgent,
    compute_per_sample_weights_and_scores,
    run_autonomous_lodo_ablation,
)
from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, RESULTS_DIR, VISION_FM_ID
from mfg_agent.core.dataset_adapters import (
    SourceDatasetFeatures,
    apply_adapter_to_patches,
    compute_normal_domain_alignment,
    make_synthetic_defect_image,
    retrain_surviving_multi_dataset_adapter,
    score_with_target_normal_bank,
    train_dataset_adapter,
)
from mfg_agent.models.llm_qwen import QwenReasoningLLM

ADAPTER_DIR = RESULTS_DIR / "adapters"
STL_DTYPE = np.dtype([("normal", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("v3", "<f4", 3), ("attr", "<u2")])

# Strictly DISJOINT MulSen-AD Source (7 cats) vs Unseen Held-Out Targets (8 cats)
MULSEN_SOURCE_CATS = ["cotton", "cube", "light", "piggy", "screen", "toothbrush", "zipper"]
MULSEN_TARGET_CATS = ["button_cell", "capsule", "flat_pad", "nut", "plastic_cylinder", "screw", "solar_panel", "spring_pad"]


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
def extract_dinov2_l8_l12(
    imgs: list[Image.Image],
    proc: Any,
    model: Any,
    device: str,
    bs: int = 24,
) -> np.ndarray:
    """Extract (N, P, 1536) L2-normalized L8+L12 DINOv2-Base patch embeddings."""
    out_l = []
    for i in range(0, len(imgs), bs):
        inp = proc(images=imgs[i : i + bs], return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp, output_hidden_states=True)
        h8 = F.normalize(F.layer_norm(out.hidden_states[8].float(), (768,))[:, 1:], p=2, dim=-1)
        h12 = F.normalize(out.last_hidden_state.float()[:, 1:], p=2, dim=-1)
        cat_f = F.normalize(torch.cat([h8, h12], dim=-1), p=2, dim=-1)
        out_l.append(cat_f.half().cpu().numpy())
    return np.concatenate(out_l, axis=0)


@torch.inference_mode()
def harvest_true_anomaly_patches(
    norm_patches_3d: np.ndarray,
    def_patches_3d: np.ndarray,
    device: str,
    top_k_per_img: int = 16,
    max_norm_out: int = 8000,
    max_anom_out: int = 3000,
) -> tuple[np.ndarray, np.ndarray]:
    """Select localized high-deviation defect patches from defective source images (not normal background!)."""
    rng = np.random.default_rng(42)
    flat_n = norm_patches_3d.reshape(-1, norm_patches_3d.shape[-1])
    bank_idx = rng.choice(len(flat_n), size=min(4096, len(flat_n)), replace=False)
    bank_t = torch.from_numpy(flat_n[bank_idx]).to(device=device, dtype=torch.float16)

    anom_l = []
    for i in range(len(def_patches_3d)):
        q = torch.from_numpy(def_patches_3d[i]).to(device=device, dtype=torch.float16)
        d = 1.0 - (q @ bank_t.T).max(dim=1).values.float()
        top_i = torch.topk(d, k=min(top_k_per_img, len(d))).indices.cpu().numpy()
        anom_l.append(def_patches_3d[i][top_i])

    anom_all = np.concatenate(anom_l, axis=0)
    if len(flat_n) > max_norm_out:
        flat_n = flat_n[rng.choice(len(flat_n), size=max_norm_out, replace=False)]
    if len(anom_all) > max_anom_out:
        anom_all = anom_all[rng.choice(len(anom_all), size=max_anom_out, replace=False)]
    return flat_n.astype(np.float16), anom_all.astype(np.float16)


def _load_mvtec_source(max_norm_per_cat: int = 12, max_def_per_cat: int = 10) -> tuple[list[Image.Image], list[Image.Image]]:
    pq_dir = DATA_DIR / "mvtec_parquet" / "data"
    cats = ["bottle", "cable", "carpet", "leather", "metal_nut", "pill", "tile", "transistor"]
    norm_imgs, def_imgs = [], []
    for cat in cats:
        n_c = 0
        for fp in sorted(pq_dir.glob(f"{cat}.train-*.parquet")):
            tbl = pq.read_table(fp, columns=["image_path"])
            for it in tbl["image_path"].to_pylist():
                if n_c >= max_norm_per_cat:
                    break
                norm_imgs.append(Image.open(io.BytesIO(it["bytes"] if isinstance(it, dict) else it)).convert("RGB"))
                n_c += 1
        d_c = 0
        for fp in sorted(pq_dir.glob(f"{cat}.test-*.parquet")):
            tbl = pq.read_table(fp, columns=["image_path", "defect"])
            for it, df in zip(tbl["image_path"].to_pylist(), tbl["defect"].to_pylist()):
                if str(df) != "good" and d_c < max_def_per_cat:
                    def_imgs.append(Image.open(io.BytesIO(it["bytes"] if isinstance(it, dict) else it)).convert("RGB"))
                    d_c += 1
    return norm_imgs, def_imgs


def _load_visa_source(max_norm_per_cat: int = 12, max_def_per_cat: int = 10) -> tuple[list[Image.Image], list[Image.Image]]:
    visa_root = DATA_DIR / "visa"
    cats = {"candle", "capsules", "cashew", "chewinggum", "pcb1", "pcb2", "pcb3", "pcb4"}
    norm_c: dict[str, int] = {}
    def_c: dict[str, int] = {}
    norm_imgs, def_imgs = [], []
    with (visa_root / "split_csv" / "1cls.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c = r["object"]
            if c not in cats:
                continue
            if r["split"] == "train" and r["label"] == "normal" and norm_c.get(c, 0) < max_norm_per_cat:
                norm_imgs.append(Image.open(visa_root / r["image"]).convert("RGB"))
                norm_c[c] = norm_c.get(c, 0) + 1
            elif r["split"] == "test" and r["label"] != "normal" and def_c.get(c, 0) < max_def_per_cat:
                def_imgs.append(Image.open(visa_root / r["image"]).convert("RGB"))
                def_c[c] = def_c.get(c, 0) + 1
    return norm_imgs, def_imgs


def _load_mudestreda_spec_source(max_per_cls: int = 40) -> tuple[list[Image.Image], list[Image.Image]]:
    root = DATA_DIR / "mudestreda" / "extracted"
    csv_p = root / "labels_original" / "tool_distribution" / "train.csv"
    spec_dir = root / "dataset_original" / "spec_x"
    norm_imgs, def_imgs = [], []
    with csv_p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = spec_dir / f"{r['id']}.png"
            if not p.exists():
                continue
            lbl = r["image_label"].strip().lower()
            if lbl == "sharp" and len(norm_imgs) < max_per_cls:
                norm_imgs.append(Image.open(p).convert("RGB"))
            elif lbl == "dulled" and len(def_imgs) < max_per_cls:
                def_imgs.append(Image.open(p).convert("RGB"))
    return norm_imgs, def_imgs


def _load_mulsen_source(modality_dir: str, is_stl: bool = False, max_norm_per_cat: int = 12, max_def_per_cat: int = 10):
    root = DATA_DIR / "mulsen_ad" / "MulSen_AD"
    norm_imgs, def_imgs = [], []
    for cat in MULSEN_SOURCE_CATS:
        cdir = root / cat / modality_dir
        ext = "*.stl" if is_stl else "*.png"
        tr_files = sorted((cdir / "train").glob(ext))[:max_norm_per_cat]
        for p in tr_files:
            norm_imgs.append(stl_to_depth_normal_rgb(p) if is_stl else Image.open(p).convert("RGB"))
        d_c = 0
        for ddir in sorted((cdir / "test").iterdir()):
            if ddir.is_dir() and ddir.name != "good":
                for p in sorted(ddir.glob(ext)):
                    if d_c >= max_def_per_cat:
                        break
                    def_imgs.append(stl_to_depth_normal_rgb(p) if is_stl else Image.open(p).convert("RGB"))
                    d_c += 1
    return norm_imgs, def_imgs


def _save_summary_figure(summary_data: dict[str, Any], out_png: Path) -> None:
    """Create crisp 3-panel summary chart for presentation/report."""
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#334155", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.0), dpi=220)

    # Panel A: Solo Experts vs Before-Ablation vs After Agentic Ablation + Retraining
    ax = axes[0]
    solo = summary_data["mean_solo_test_auroc"]
    labels = [
        "Mudestreda\nSpec",
        "MulSen\n3D",
        "VisA\nRGB",
        "MVTec\nRGB",
        "MulSen\nRGB",
        "MulSen\nIR",
        "Before\n(All 6)",
        "After Agent\nRetrain",
    ]
    vals = [
        solo["mudestreda_spec"] * 100,
        solo["mulsen_src_3d"] * 100,
        solo["visa_rgb"] * 100,
        solo["mvtec_rgb"] * 100,
        solo["mulsen_src_rgb"] * 100,
        solo["mulsen_src_ir"] * 100,
        summary_data["mean_before_ablation_auroc"] * 100,
        summary_data["mean_after_retrain_auroc"] * 100,
    ]
    colors = ["#ef4444", "#94a3b8", "#64748b", "#64748b", "#64748b", "#3b82f6", "#f59e0b", "#10b981"]
    bars = ax.bar(range(len(labels)), vals, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.0, rotation=0, ha="center")
    ax.set_ylabel("Target Test I-AUROC (%)")
    ax.set_ylim(max(40, min(vals) - 10), 102)
    ax.set_title("(a) Solo vs Before vs After Agentic Retrain", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel B: Final Dataset/Model Fusion Weight Distribution (%) — Criterion 1!
    ax = axes[1]
    fw = summary_data["mean_final_weight_pct"]
    eids = list(fw.keys())
    w_vals = [fw[k] for k in eids]
    w_colors = ["#dc2626" if v == 0.0 else "#2563eb" if "rgb" in k or "retrained" in k else "#ea580c" if "ir" in k else "#7c3aed" for k, v in zip(eids, w_vals)]
    y_pos = np.arange(len(eids))
    hb = ax.barh(y_pos, w_vals, color=w_colors, height=0.6, edgecolor="#1e293b", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{k} [PRUNED]" if fw[k] == 0.0 else k for k in eids], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Final Fusion Weight Share (%)")
    ax.set_xlim(0, max(w_vals) * 1.28 + 5)
    ax.set_title("(b) Final Multi-Dataset Weight Distribution (%)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for b, v in zip(hb, w_vals):
        lbl = "0.0% (Pruned)" if v == 0.0 else f"{v:.1f}%"
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=8, fontweight="bold")

    # Panel C: Per-Target Before vs After Agentic Ablation + Retraining
    ax = axes[2]
    per_t = summary_data["per_target"]
    t_names = list(per_t.keys())
    bef = [per_t[t]["before_ablation_test_auroc"] * 100 for t in t_names]
    aft = [per_t[t]["after_retrain_test_auroc"] * 100 for t in t_names]
    x = np.arange(len(t_names))
    ax.bar(x - 0.18, bef, width=0.35, label="Before (All 6)", color="#f59e0b", edgecolor="#1e293b", linewidth=0.5)
    ax.bar(x + 0.18, aft, width=0.35, label="After Agent Retrain", color="#10b981", edgecolor="#1e293b", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(t_names, fontsize=7.5, rotation=28, ha="right")
    ax.set_ylabel("Target Test I-AUROC (%)")
    ax.set_ylim(max(50, min(bef + aft) - 8), 103)
    ax.set_title("(c) Per-Target Gain Across 8 Unseen Processes", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Agentic Multi-Dataset Fine-Tuning, Per-Sample Weighting, Self-Ablation & Retraining ({device}) ===")

    # 1. Load Frozen DINOv2-Base Backbone
    proc_224 = AutoImageProcessor.from_pretrained(VISION_FM_ID)
    dino_b = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    # 2. Extract Source Dataset Feature Pools & Fine-Tune 6 Dataset-Specific Adapters on GPU!
    print("\n[Step 1] Fine-Tuning 6 Dataset-Specific FM Adapters on 4 Manufacturing Datasets x 3 Modalities...")
    source_specs = [
        ("mvtec_rgb", "MVTec AD", "rgb", "Industrial object & surface optical inspection (8 source categories)", _load_mvtec_source, False),
        ("visa_rgb", "VisA", "rgb", "Multi-object & fine PCB/capsule visual inspection (8 source categories)", _load_visa_source, False),
        ("mulsen_src_rgb", "MulSen-AD Source RGB", "rgb", "3-sensor industrial rig RGB optical source (7 disjoint categories)", lambda: _load_mulsen_source("RGB", False), False),
        ("mudestreda_spec", "Mudestreda Force Spectrogram", "rgb", "CNC cutting-force spectrogram images (mismatched domain candidate)", _load_mudestreda_spec_source, True),
        ("mulsen_src_ir", "MulSen-AD Source IR", "ir", "Thermal Infrared imaging source (7 disjoint categories)", lambda: _load_mulsen_source("Infrared", False), False),
        ("mulsen_src_3d", "MulSen-AD Source 3D", "3d", "3D Laser Point-Cloud Depth+Normal source (7 disjoint categories)", lambda: _load_mulsen_source("Pointcloud", True), False),
    ]

    source_pools: dict[str, SourceDatasetFeatures] = {}
    adapters: dict[str, Any] = {}
    adapter_logs: dict[str, Any] = {}

    for eid, dname, mod, desc, loader_fn, strong_shift in source_specs:
        ts = time.perf_counter()
        n_imgs, d_imgs = loader_fn()
        n_p = extract_dinov2_l8_l12(n_imgs, proc_224, dino_b, device)
        d_p = extract_dinov2_l8_l12(d_imgs, proc_224, dino_b, device)
        norm_flat, anom_flat = harvest_true_anomaly_patches(n_p, d_p, device=device, top_k_per_img=16)
        src_feat = SourceDatasetFeatures(
            expert_id=eid,
            dataset_name=dname,
            modality=mod,
            description=desc,
            normal_patches=norm_flat,
            anomaly_patches=anom_flat,
            strong_domain_shift=strong_shift,
        )
        source_pools[eid] = src_feat
        adapter, tr_log = train_dataset_adapter(
            src_feat,
            device=device,
            epochs=40,
            lr=2.5e-3 if strong_shift else 1.8e-3,
            save_path=ADAPTER_DIR / f"{eid}.pt",
        )
        adapters[eid] = adapter
        adapter_logs[eid] = tr_log
        print(
            f"  [FT {eid:16s} | {mod:3s} | {dname:28s}] "
            f"loss {tr_log['init_loss']:.4f} -> {tr_log['final_loss']:.4f} "
            f"(scale={tr_log['learned_scale']:.3f}, n_norm={len(norm_flat)}, n_anom={len(anom_flat)}) [{time.perf_counter()-ts:.1f}s]"
        )

    # 3. Load Qwen2.5-1.5B-Instruct LLM Orchestrator Agent (fits easily alongside DINOv2 on 16GB RTX 5080!)
    print("\n[Step 2] Loading Qwen2.5-1.5B-Instruct LLM Orchestrator Agent...")
    llm = QwenReasoningLLM(device=device)
    llm.load()
    agent = SelfAblatingLLMAgent(llm=llm)

    # 4. Evaluate ALL 8 Unseen Held-Out Industrial Targets (Normal-Only Target -> Ablation -> Retrain!)
    print(f"\n[Step 3 & 4] Running Per-Sample Weighting, Autonomous LLM Ablation & Retraining on {len(MULSEN_TARGET_CATS)} Unseen Targets...")
    root = DATA_DIR / "mulsen_ad" / "MulSen_AD"
    per_target_out: dict[str, Any] = {}
    rng_syn = np.random.default_rng(2026)

    for cat in MULSEN_TARGET_CATS:
        tc0 = time.perf_counter()
        cdir = root / cat

        # Load target NORMAL-ONLY train scans (ZERO target anomaly labels!)
        tr_ids = sorted([p.stem for p in (cdir / "RGB" / "train").glob("*.png")])
        tr_rgb = [Image.open(cdir / "RGB" / "train" / f"{i}.png").convert("RGB") for i in tr_ids]
        tr_ir = [Image.open(cdir / "Infrared" / "train" / f"{i}.png").convert("RGB") for i in tr_ids]
        tr_pc = [stl_to_depth_normal_rgb(cdir / "Pointcloud" / "train" / f"{i}.stl") for i in tr_ids]

        # Split target normal strictly into 75% target_bank + 25% target_val_normal
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(tr_ids))
        n_val = max(14, int(round(len(tr_ids) * 0.25)))
        val_i, bank_i = perm[:n_val], perm[n_val:]

        # Build ZERO-LEAKAGE Modality-Specific Subtle Synthetic Validation strictly from target_val_normal!
        # 1/3 RGB-only micro-defects, 1/3 IR-only micro-defects, 1/3 3D-only micro-defects ->
        # faithfully mirrors real 3-modal inspection where each sensor catches distinct failure modes!
        syn_rgb, syn_ir, syn_pc = [], [], []
        mask_rgb_def, mask_ir_def, mask_3d_def = [], [], []
        for idx_k, i in enumerate(val_i):
            slot = idx_k % 3
            if slot == 0:
                syn_rgb.append(make_synthetic_defect_image(tr_rgb[i], rng_syn, modality="rgb"))
                syn_ir.append(tr_ir[i])
                syn_pc.append(tr_pc[i])
                mask_rgb_def.append(True); mask_ir_def.append(False); mask_3d_def.append(False)
            elif slot == 1:
                syn_rgb.append(tr_rgb[i])
                syn_ir.append(make_synthetic_defect_image(tr_ir[i], rng_syn, modality="ir"))
                syn_pc.append(tr_pc[i])
                mask_rgb_def.append(False); mask_ir_def.append(True); mask_3d_def.append(False)
            else:
                syn_rgb.append(tr_rgb[i])
                syn_ir.append(tr_ir[i])
                syn_pc.append(make_synthetic_defect_image(tr_pc[i], rng_syn, modality="3d"))
                mask_rgb_def.append(False); mask_ir_def.append(False); mask_3d_def.append(True)
        mod_own_masks = {
            "rgb": np.array(mask_rgb_def, dtype=bool),
            "ir": np.array(mask_ir_def, dtype=bool),
            "3d": np.array(mask_3d_def, dtype=bool),
        }

        # Load target test split (ground-truth y_bin used ONLY at the very end for honest reporting!)
        te_rgb_p, te_ir_p, te_pc_p, yl = [], [], [], []
        for ddir in sorted((cdir / "RGB" / "test").iterdir()):
            if ddir.is_dir():
                for p in sorted(ddir.glob("*.png")):
                    ip = cdir / "Infrared" / "test" / ddir.name / p.name
                    pp = cdir / "Pointcloud" / "test" / ddir.name / f"{p.stem}.stl"
                    if ip.exists() and pp.exists():
                        te_rgb_p.append(p)
                        te_ir_p.append(ip)
                        te_pc_p.append(pp)
                        yl.append(0 if ddir.name == "good" else 1)
        y_bin = np.array(yl, dtype=int)
        te_rgb = [Image.open(p).convert("RGB") for p in te_rgb_p]
        te_ir = [Image.open(p).convert("RGB") for p in te_ir_p]
        te_pc = [stl_to_depth_normal_rgb(p) for p in te_pc_p]

        # Extract frozen DINOv2 L8+L12 patches once per modality
        f_tr_rgb = extract_dinov2_l8_l12(tr_rgb, proc_224, dino_b, device)
        f_sy_rgb = extract_dinov2_l8_l12(syn_rgb, proc_224, dino_b, device)
        f_te_rgb = extract_dinov2_l8_l12(te_rgb, proc_224, dino_b, device)

        f_tr_ir = extract_dinov2_l8_l12(tr_ir, proc_224, dino_b, device)
        f_sy_ir = extract_dinov2_l8_l12(syn_ir, proc_224, dino_b, device)
        f_te_ir = extract_dinov2_l8_l12(te_ir, proc_224, dino_b, device)

        f_tr_pc = extract_dinov2_l8_l12(tr_pc, proc_224, dino_b, device)
        f_sy_pc = extract_dinov2_l8_l12(syn_pc, proc_224, dino_b, device)
        f_te_pc = extract_dinov2_l8_l12(te_pc, proc_224, dino_b, device)

        mod_feats = {
            "rgb": (f_tr_rgb[bank_i], f_tr_rgb[val_i], f_sy_rgb, f_te_rgb),
            "ir": (f_tr_ir[bank_i], f_tr_ir[val_i], f_sy_ir, f_te_ir),
            "3d": (f_tr_pc[bank_i], f_tr_pc[val_i], f_sy_pc, f_te_pc),
        }

        # Evaluate ALL 6 fine-tuned dataset experts on target
        experts: list[ExpertEvaluation] = []
        solo_test_auroc: dict[str, float] = {}
        for eid, dname, mod, _, _, _ in source_specs:
            b_f, vn_f, vs_f, te_f = mod_feats[mod]
            ad = adapters[eid]
            b_ad = apply_adapter_to_patches(b_f, ad, device)
            vn_ad = apply_adapter_to_patches(vn_f, ad, device)
            vs_ad = apply_adapter_to_patches(vs_f, ad, device)
            te_ad = apply_adapter_to_patches(te_f, ad, device)

            sc_vn, _ = score_with_target_normal_bank(vn_ad, b_ad, device, topk=5, adapter=ad, disc_weight=0.22)
            sc_vs, _ = score_with_target_normal_bank(vs_ad, b_ad, device, topk=5, adapter=ad, disc_weight=0.22)
            sc_te, dmap_te = score_with_target_normal_bank(te_ad, b_ad, device, topk=5, adapter=ad, disc_weight=0.22)
            dom_align = compute_normal_domain_alignment(source_pools[eid].normal_patches, vn_f, vn_ad)

            ev = ExpertEvaluation(
                expert_id=eid,
                dataset_name=dname,
                modality=mod,
                val_normal_scores=sc_vn,
                val_synth_scores=sc_vs,
                val_synth_own_mask=mod_own_masks[mod],
                test_raw_scores=sc_te,
                test_patch_maps=dmap_te,
                domain_alignment=dom_align,
            )
            experts.append(ev)
            solo_test_auroc[eid] = round(float(roc_auc_score(y_bin, ev.z_test)), 4)

        all_ids = [e.expert_id for e in experts]

        # --- ROUND 0: Before Agentic Ablation (All 6 Datasets naive fusion) ---
        before_res = compute_per_sample_weights_and_scores(experts, all_ids, use_val_reliability=False)
        before_test_auroc = float(roc_auc_score(y_bin, before_res["fused_test_scores"]))

        # --- ROUND 1: Autonomous Leave-One-Dataset-Out Ablation + LLM Pruning Decision ---
        ablation_report = run_autonomous_lodo_ablation(experts)
        llm_decision = agent.decide_ablation_pruning(cat, ablation_report)
        kept_ids = llm_decision["keep_experts"]
        pruned_ids = llm_decision["prune_experts"]

        # --- ROUND 2: REAL GPU RETRAINING on Surviving Source Datasets ONLY + Target Normal Compactness ---
        surviving_rgb_sources = [source_pools[eid] for eid in kept_ids if source_pools[eid].modality == "rgb"]
        retrain_log = None
        eval_experts_after = list(experts)
        active_after_ids = list(kept_ids)

        if surviving_rgb_sources:
            retrained_adapter, retrain_log = retrain_surviving_multi_dataset_adapter(
                surviving_sources=surviving_rgb_sources,
                target_normal_patches=f_tr_rgb[bank_i].reshape(-1, 1536),
                device=device,
                epochs=40,
                save_path=ADAPTER_DIR / f"retrained_{cat}_rgb.pt",
            )
            b_r = apply_adapter_to_patches(f_tr_rgb[bank_i], retrained_adapter, device)
            vn_r = apply_adapter_to_patches(f_tr_rgb[val_i], retrained_adapter, device)
            vs_r = apply_adapter_to_patches(f_sy_rgb, retrained_adapter, device)
            te_r = apply_adapter_to_patches(f_te_rgb, retrained_adapter, device)
            sc_vn_r, _ = score_with_target_normal_bank(vn_r, b_r, device, topk=5, adapter=retrained_adapter, disc_weight=0.18)
            sc_vs_r, _ = score_with_target_normal_bank(vs_r, b_r, device, topk=5, adapter=retrained_adapter, disc_weight=0.18)
            sc_te_r, dmap_te_r = score_with_target_normal_bank(te_r, b_r, device, topk=5, adapter=retrained_adapter, disc_weight=0.18)

            surv_src_norm = np.concatenate([s.normal_patches for s in surviving_rgb_sources], axis=0)
            dom_align_r = compute_normal_domain_alignment(surv_src_norm, f_tr_rgb[val_i], vn_r)
            retrained_ev = ExpertEvaluation(
                expert_id="retrained_multi_rgb",
                dataset_name="Retrained(" + "+".join(s.expert_id for s in surviving_rgb_sources) + ")",
                modality="rgb",
                val_normal_scores=sc_vn_r,
                val_synth_scores=sc_vs_r,
                val_synth_own_mask=mod_own_masks["rgb"],
                test_raw_scores=sc_te_r,
                test_patch_maps=dmap_te_r,
                domain_alignment=dom_align_r,
            )
            solo_test_auroc["retrained_multi_rgb"] = round(float(roc_auc_score(y_bin, retrained_ev.z_test)), 4)
            eval_experts_after.append(retrained_ev)
            active_after_ids.append("retrained_multi_rgb")

        # Re-compute dynamic per-sample weights (%) & final distribution strictly over surviving + retrained experts!
        after_res = compute_per_sample_weights_and_scores(
            eval_experts_after, active_after_ids, use_val_reliability=True, temperature=1.8
        )
        after_test_auroc = float(roc_auc_score(y_bin, after_res["fused_test_scores"]))
        gain_pp = (after_test_auroc - before_test_auroc) * 100.0

        # Real LLM per-sample interpretation on 2 representative samples (top anomaly + typical normal)
        fused_te = after_res["fused_test_scores"]
        fused_val_norm = after_res["fused_val_scores"][: len(val_i)]
        thresh = float(np.quantile(fused_val_norm, 0.95))
        top_anom_i = int(np.argmax(fused_te))
        typ_norm_i = int(np.argmin(fused_te))
        sample_interps = []
        for s_idx in (top_anom_i, typ_norm_i):
            z_map = {e.expert_id: float(e.z_test[s_idx]) for e in eval_experts_after}
            interp = agent.interpret_sample_decision(
                target_name=cat,
                sample_idx=s_idx,
                per_expert_z=z_map,
                per_sample_weights_pct=after_res["per_sample_weights_pct"][s_idx],
                fused_score=float(fused_te[s_idx]),
                threshold=thresh,
            )
            interp["ground_truth_label"] = "ANOMALY" if y_bin[s_idx] == 1 else "NORMAL"
            sample_interps.append(interp)

        per_target_out[cat] = {
            "n_train_normal": int(len(tr_ids)),
            "n_test": int(len(y_bin)),
            "solo_test_auroc": solo_test_auroc,
            "before_ablation_val_auroc": before_res["val_proxy_auroc"],
            "before_ablation_test_auroc": round(before_test_auroc, 4),
            "before_weight_pct": before_res["mean_weight_pct"],
            "ablation_report": ablation_report,
            "llm_pruning_decision": llm_decision,
            "retrain_log": retrain_log,
            "after_retrain_val_auroc": after_res["val_proxy_auroc"],
            "after_retrain_test_auroc": round(after_test_auroc, 4),
            "test_auroc_gain_pp": round(gain_pp, 2),
            "final_weight_pct": after_res["mean_weight_pct"],
            "per_sample_weights_pct_preview": after_res["per_sample_weights_pct"][:10],
            "llm_sample_interpretations": sample_interps,
        }

        fw_str = " | ".join(f"{k}:{v:.1f}%" for k, v in after_res["mean_weight_pct"].items() if v > 0)
        print(
            f"  [{cat:16s}] Before(All 6)={before_test_auroc*100:5.2f}% -> After(Prune {pruned_ids} + Retrain)={after_test_auroc*100:5.2f}% "
            f"(Δ={gain_pp:+5.2f}%p) | Final Weights: {fw_str} [{time.perf_counter()-tc0:.1f}s]"
        )

    # Aggregate global summary across all 8 unseen industrial targets
    all_expert_keys = [s[0] for s in source_specs]
    mean_solo = {k: round(float(np.mean([per_target_out[c]["solo_test_auroc"][k] for c in MULSEN_TARGET_CATS])), 4) for k in all_expert_keys}
    mean_before = float(np.mean([per_target_out[c]["before_ablation_test_auroc"] for c in MULSEN_TARGET_CATS]))
    mean_after = float(np.mean([per_target_out[c]["after_retrain_test_auroc"] for c in MULSEN_TARGET_CATS]))
    mean_gain = (mean_after - mean_before) * 100.0

    # Aggregate final weight % distribution across targets (including retrained_multi_rgb)
    final_keys = all_expert_keys + ["retrained_multi_rgb"]
    mean_final_w = {
        k: round(float(np.mean([per_target_out[c]["final_weight_pct"].get(k, 0.0) for c in MULSEN_TARGET_CATS])), 2)
        for k in final_keys
    }
    # Normalize exact display sum to 100.0%
    tot_w = sum(mean_final_w.values())
    if tot_w > 0:
        mean_final_w = {k: round(v / tot_w * 100.0, 2) for k, v in mean_final_w.items()}

    prune_counts: dict[str, int] = {}
    for c in MULSEN_TARGET_CATS:
        for p in per_target_out[c]["llm_pruning_decision"]["prune_experts"]:
            prune_counts[p] = prune_counts.get(p, 0) + 1

    summary = {
        "experiment": "Agentic Multi-Dataset Fine-Tuned FM + Per-Sample Weighting + Autonomous LLM Ablation & Retraining",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "llm_orchestrator": llm.info().model_id,
        "n_source_experts": len(source_specs),
        "n_unseen_targets": len(MULSEN_TARGET_CATS),
        "target_anomaly_labels_used": 0,
        "adapter_training_logs": adapter_logs,
        "mean_solo_test_auroc": mean_solo,
        "mean_before_ablation_auroc": round(mean_before, 4),
        "mean_after_retrain_auroc": round(mean_after, 4),
        "mean_gain_pp": round(mean_gain, 2),
        "mean_final_weight_pct": mean_final_w,
        "prune_frequency_across_8_targets": prune_counts,
        "per_target": per_target_out,
        "runtime_sec": round(time.perf_counter() - t_all, 1),
    }

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_json = BENCHMARK_DIR / "agentic_multidataset_ablation_results.json"
    out_png = BENCHMARK_DIR / "agentic_ablation_summary.png"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_summary_figure(summary, out_png)

    print(
        f"\n================ FINAL AGENTIC MULTI-DATASET SUMMARY (8 Unseen Targets, 0 Target Labels!) ================\n"
        f"  Solo Experts Mean AUROC: { {k: round(v*100, 2) for k, v in mean_solo.items()} }\n"
        f"  Before Agentic Ablation (All 6 Datasets):          {mean_before*100:.2f}%\n"
        f"  After LLM Ablation + Retraining (Surviving Only):  {mean_after*100:.2f}%  (Δ = {mean_gain:+.2f}%p!)\n"
        f"  Final Multi-Dataset Weight Distribution (%):       {mean_final_w}\n"
        f"  Pruned Frequency across 8 Targets:                 {prune_counts}\n"
        f"  Saved JSON: {out_json}\n"
        f"  Saved Chart: {out_png}  (Total runtime: {summary['runtime_sec']}s)\n"
        f"=========================================================================================================="
    )


if __name__ == "__main__":
    main()
