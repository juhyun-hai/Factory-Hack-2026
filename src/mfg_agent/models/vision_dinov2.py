"""Vision Foundation Model wrapper: facebook/dinov2-base (Frozen, Apache-2.0).

Supports:
- Mudestreda (Train T1-T8 frozen-embedding probe + 2D PCA cluster map)
- MVTec AD metal_nut (Zero-shot one-class anomaly from Train/good frozen embeddings + 2D PCA map)
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

from mfg_agent.config import (
    CACHE_DIR,
    MUDESTREDA_CLASSES,
    VISION_FM_ID,
    VISION_FM_LICENSE,
)
from mfg_agent.models.base import FMInfo, FMModality, FMRequest, FMResult, FoundationModelTool


def _normalized_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    h = -float(np.sum(p * np.log(p)))
    return float(h / math.log(len(p)))


class VisionDINOv2Tool(FoundationModelTool):
    """Frozen pretrained DINOv2 Vision FM with spatial salience, 2D PCA map, and train-only readout."""

    def __init__(self, device: str | None = None, probe_path: Path | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.probe_path = probe_path or (CACHE_DIR / "vision_dinov2_probe.joblib")
        self.mvtec_ref_path = CACHE_DIR / "mvtec_dinov2_ref.joblib"
        self.processor: AutoImageProcessor | None = None
        self.model: AutoModel | None = None
        self.probe_bundle: dict[str, Any] | None = None
        self.mvtec_ref: dict[str, Any] | None = None
        self.mudestreda_pca: dict[str, Any] | None = None

    def load(self) -> None:
        if self.model is None:
            self.processor = AutoImageProcessor.from_pretrained(VISION_FM_ID)
            self.model = AutoModel.from_pretrained(VISION_FM_ID).to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        if self.probe_bundle is None and self.probe_path.exists():
            self.probe_bundle = joblib.load(self.probe_path)
        if self.mvtec_ref is None and self.mvtec_ref_path.exists():
            self.mvtec_ref = joblib.load(self.mvtec_ref_path)
        if self.mudestreda_pca is None:
            self._init_mudestreda_pca()

    def _init_mudestreda_pca(self) -> None:
        npz_path = CACHE_DIR / "mudestreda_frozen_embeddings.npz"
        if not npz_path.exists() or self.probe_bundle is None:
            return
        z = np.load(npz_path, allow_pickle=True)
        x_tr = self.probe_bundle["scaler"].transform(z["train_vision"])
        y_tr = [str(x) for x in z["train_labels"]]
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(x_tr)
        # Subsample cleanly (~180 points) for crisp fast Plotly scatter
        step = max(1, len(y_tr) // 180)
        pts_by_cls: dict[str, dict[str, list[float]]] = {}
        for c in MUDESTREDA_CLASSES:
            idxs = [i for i in range(0, len(y_tr), step) if y_tr[i] == c]
            pts_by_cls[c] = {
                "x": [round(float(coords[i, 0]), 3) for i in idxs],
                "y": [round(float(coords[i, 1]), 3) for i in idxs],
            }
        self.mudestreda_pca = {"pca": pca, "points_by_class": pts_by_cls}

    def info(self) -> FMInfo:
        return FMInfo(
            name="Vision FM (DINOv2-Base)",
            model_id=VISION_FM_ID,
            modality=FMModality.VISION,
            license=VISION_FM_LICENSE,
            parameters_approx="86.6M (frozen)",
            supported_outputs=[
                "embedding",
                "spatial_features",
                "embedding_2d_map",
                "classification",
                "anomaly_score",
                "uncertainty",
                "feature_attribution",
            ],
            device=self.device,
            loaded=self.model is not None,
            fine_tuned=False,
            auxiliary_probe_description=(
                "Mudestreda: Train T1-T8 frozen-embedding linear readout; "
                "MVTec: Zero-shot one-class cosine distance from normal metal_nut prototypes."
            ),
        )

    @torch.inference_mode()
    def extract_features_from_image(self, image_path: Path | str) -> dict[str, Any]:
        self.load()
        assert self.processor is not None and self.model is not None

        img = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        outputs = self.model(pixel_values=pixel_values)
        hidden = outputs.last_hidden_state[0]  # (257, 768)

        cls_vec = hidden[0].detach().float().cpu().numpy()
        patch_tokens = hidden[1:].detach().float().cpu().numpy()
        patch_mean = patch_tokens.mean(axis=0)
        embedding = np.concatenate([cls_vec, patch_mean], axis=0)  # 1536-dim

        patch_norms = np.linalg.norm(patch_tokens, axis=1)
        patch_unit = patch_tokens / (patch_norms[:, None] + 1e-8)
        side = int(round(math.sqrt(len(patch_norms))))
        grid = patch_norms.reshape(side, side)
        g_min, g_max = float(grid.min()), float(grid.max())
        grid_norm = (grid - g_min) / (g_max - g_min + 1e-8)

        mid = side // 2
        quadrants = {
            "top_left": float(grid_norm[:mid, :mid].mean()),
            "top_right": float(grid_norm[:mid, mid:].mean()),
            "bottom_left": float(grid_norm[mid:, :mid].mean()),
            "bottom_right": float(grid_norm[mid:, mid:].mean()),
        }
        dominant_quadrant = max(quadrants, key=quadrants.get)
        high_salience_ratio = float((grid_norm > 0.7).mean())

        return {
            "embedding": embedding,
            "patch_unit": patch_unit.astype(np.float32),
            "cls_norm": float(np.linalg.norm(cls_vec)),
            "patch_salience_grid": np.round(grid_norm, 4).tolist(),
            "spatial_features": {
                "grid_size": f"{side}x{side}",
                "dominant_quadrant": dominant_quadrant,
                "quadrant_salience": {k: round(v, 4) for k, v in quadrants.items()},
                "high_salience_patch_ratio": round(high_salience_ratio, 4),
                "patch_norm_mean": round(float(patch_norms.mean()), 4),
                "patch_norm_std": round(float(patch_norms.std()), 4),
            },
        }

    def fit_auxiliary_probe(
        self,
        train_embeddings: np.ndarray,
        train_labels: list[str],
        val_embeddings: np.ndarray | None = None,
        val_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(train_embeddings)
        y_tr = np.array([MUDESTREDA_CLASSES.index(lbl) for lbl in train_labels])

        best_c = 0.1
        best_val_acc = -1.0
        if val_embeddings is not None and val_labels is not None:
            x_val = scaler.transform(val_embeddings)
            y_val = np.array([MUDESTREDA_CLASSES.index(lbl) for lbl in val_labels])
            for c_val in (0.01, 0.05, 0.1, 0.5, 1.0, 2.0):
                clf_try = LogisticRegression(
                    C=c_val, max_iter=2000, class_weight="balanced", random_state=42
                )
                clf_try.fit(x_tr, y_tr)
                acc = float((clf_try.predict(x_val) == y_val).mean())
                if acc > best_val_acc:
                    best_val_acc = acc
                    best_c = c_val

        clf = LogisticRegression(
            C=best_c, max_iter=2000, class_weight="balanced", random_state=42
        )
        clf.fit(x_tr, y_tr)

        norms = np.linalg.norm(x_tr, axis=1, keepdims=True) + 1e-8
        x_unit = x_tr / norms
        centroids: dict[str, np.ndarray] = {}
        for idx, cname in enumerate(MUDESTREDA_CLASSES):
            c_vec = x_unit[y_tr == idx].mean(axis=0)
            centroids[cname] = c_vec / (np.linalg.norm(c_vec) + 1e-8)

        sharp_dists = 1.0 - (x_unit @ centroids["Sharp"])
        sharp_dist_p5 = float(np.percentile(sharp_dists[y_tr == 0], 5))
        sharp_dist_p95 = float(np.percentile(sharp_dists[y_tr == 2], 95))

        bundle = {
            "scaler": scaler,
            "clf": clf,
            "best_c": best_c,
            "val_acc": best_val_acc,
            "centroids": centroids,
            "sharp_dist_p5": sharp_dist_p5,
            "sharp_dist_p95": sharp_dist_p95,
            "classes": MUDESTREDA_CLASSES,
        }
        self.probe_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, self.probe_path)
        self.probe_bundle = bundle
        self._init_mudestreda_pca()
        return {"best_c": best_c, "val_acc": best_val_acc, "probe_path": str(self.probe_path)}

    def fit_mvtec_oneclass(self, good_embeddings: np.ndarray) -> dict[str, Any]:
        """Fit zero-defect one-class normal prototype & 2D PCA strictly on MVTec train/good images."""
        norms = np.linalg.norm(good_embeddings, axis=1, keepdims=True) + 1e-8
        unit = good_embeddings / norms
        centroid = unit.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-8
        good_dists = 1.0 - (unit @ centroid)
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(unit)
        ref = {
            "unit_good": unit,
            "centroid": centroid,
            "good_mean": float(good_dists.mean()),
            "good_std": float(good_dists.std() + 1e-4),
            "good_p95": float(np.percentile(good_dists, 95)),
            "pca": pca,
            "good_coords": coords,
        }
        joblib.dump(ref, self.mvtec_ref_path)
        self.mvtec_ref = ref
        return {"num_good_refs": len(good_embeddings), "good_p95_dist": ref["good_p95"]}

    def score_embedding(self, embedding: np.ndarray) -> dict[str, Any]:
        if self.probe_bundle is None:
            if self.probe_path.exists():
                self.probe_bundle = joblib.load(self.probe_path)
            else:
                raise RuntimeError("Vision auxiliary probe not fitted yet.")

        scaler: StandardScaler = self.probe_bundle["scaler"]
        clf: LogisticRegression = self.probe_bundle["clf"]
        centroids: dict[str, np.ndarray] = self.probe_bundle["centroids"]

        x = scaler.transform(embedding.reshape(1, -1))
        probs = clf.predict_proba(x)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = MUDESTREDA_CLASSES[pred_idx]
        confidence = float(probs[pred_idx])
        entropy = _normalized_entropy(probs)

        x_unit = x[0] / (np.linalg.norm(x[0]) + 1e-8)
        cos_sims = {c: round(float(np.dot(x_unit, vec)), 4) for c, vec in centroids.items()}

        sharp_dist = 1.0 - float(np.dot(x_unit, centroids["Sharp"]))
        p5 = self.probe_bundle["sharp_dist_p5"]
        p95 = self.probe_bundle["sharp_dist_p95"]
        dist_norm = float(np.clip((sharp_dist - p5) / (p95 - p5 + 1e-8), 0.0, 1.0))
        anomaly_score = float(np.clip(0.65 * float(probs[2]) + 0.35 * dist_norm, 0.0, 1.0))

        emb_2d = {}
        if self.mudestreda_pca is not None:
            xy = self.mudestreda_pca["pca"].transform(x)[0]
            emb_2d = {
                "title": "DINOv2-base 2D 임베딩 공간 (PCA) — 학습 분포 vs 현재 샘플 ★",
                "points_by_class": self.mudestreda_pca["points_by_class"],
                "current_sample": {"x": round(float(xy[0]), 3), "y": round(float(xy[1]), 3)},
            }

        return {
            "predicted_class": pred_class,
            "class_probabilities": {
                MUDESTREDA_CLASSES[i]: round(float(probs[i]), 4)
                for i in range(len(MUDESTREDA_CLASSES))
            },
            "confidence": round(confidence, 4),
            "uncertainty_entropy": round(entropy, 4),
            "anomaly_score": round(anomaly_score, 4),
            "embedding_2d_map": emb_2d,
            "feature_attribution": {
                "prototype_cosine_similarity": cos_sims,
                "distance_from_sharp_centroid": round(sharp_dist, 4),
                "normalized_drift_score": round(dist_norm, 4),
            },
        }

    def score_mvtec_oneclass(self, embedding: np.ndarray, sample_id: str) -> dict[str, Any]:
        assert self.mvtec_ref is not None
        x_unit = embedding / (np.linalg.norm(embedding) + 1e-8)
        # Nearest-neighbor + centroid cosine distance from MVTec train/good cluster
        cos_nn = float(np.max(self.mvtec_ref["unit_good"] @ x_unit))
        dist_centroid = 1.0 - float(np.dot(x_unit, self.mvtec_ref["centroid"]))
        z_score = (dist_centroid - self.mvtec_ref["good_mean"]) / self.mvtec_ref["good_std"]
        anom_prob = float(1.0 / (1.0 + math.exp(-(z_score - 2.0) * 0.85)))
        good_prob = float(1.0 - anom_prob)
        pred_class = "defect" if anom_prob >= 0.5 else "good"
        probs_arr = np.array([good_prob, anom_prob], dtype=np.float64)

        xy = self.mvtec_ref["pca"].transform(x_unit.reshape(1, -1))[0]
        coords = self.mvtec_ref["good_coords"]
        emb_2d = {
            "title": "DINOv2-base 정상 부품(good) 2D 임베딩 군집 vs 현재 부품 ★",
            "points_by_class": {
                "Normal (train/good)": {
                    "x": [round(float(coords[i, 0]), 3) for i in range(len(coords))],
                    "y": [round(float(coords[i, 1]), 3) for i in range(len(coords))],
                }
            },
            "current_sample": {"x": round(float(xy[0]), 3), "y": round(float(xy[1]), 3), "label": sample_id},
        }

        return {
            "predicted_class": pred_class,
            "class_probabilities": {"good": round(good_prob, 4), "defect": round(anom_prob, 4)},
            "confidence": round(max(good_prob, anom_prob), 4),
            "uncertainty_entropy": round(_normalized_entropy(probs_arr), 4),
            "anomaly_score": round(anom_prob, 4),
            "embedding_2d_map": emb_2d,
            "feature_attribution": {
                "nearest_good_cosine": round(cos_nn, 4),
                "distance_from_good_centroid": round(dist_centroid, 4),
                "anomaly_z_score": round(float(z_score), 2),
            },
        }

    def infer(self, request: FMRequest) -> FMResult:
        t0 = time.perf_counter()
        image_path = request.payload.get("tool_image_path")
        tool_image_url = request.payload.get("tool_image_url")
        dataset_id = request.metadata.get("dataset_id", "mudestreda")
        if not image_path:
            raise ValueError("VisionDINOv2Tool requires payload['tool_image_path']")

        feats = self.extract_features_from_image(image_path)
        if dataset_id == "mvtec_metal_nut" and self.mvtec_ref is not None:
            scores = self.score_mvtec_oneclass(feats["embedding"], request.sample_id)
            probe_note = "Zero-shot one-class anomaly detection using ONLY frozen DINOv2 embeddings of MVTec train/good normal parts."
        else:
            scores = self.score_embedding(feats["embedding"])
            probe_note = "Frozen DINOv2-base weights; lightweight L2 readout & Sharp-prototype scorer fit strictly on Train Tools T1-T8."

        latency_ms = (time.perf_counter() - t0) * 1000.0
        emb = feats["embedding"]
        emb_2d = scores.get("embedding_2d_map", {})
        if emb_2d and "current_sample" in emb_2d:
            emb_2d["current_sample"]["label"] = request.sample_id

        return FMResult(
            model_name="Vision FM (DINOv2-Base)",
            model_id=VISION_FM_ID,
            license=VISION_FM_LICENSE,
            modality=FMModality.VISION,
            sample_id=request.sample_id,
            latency_ms=round(latency_ms, 2),
            device=self.device,
            fine_tuned=False,
            auxiliary_probe_info=probe_note,
            raw_command={
                "tool": "vision_dinov2",
                "model_id": VISION_FM_ID,
                "dataset_id": dataset_id,
                "image_path": str(image_path),
                "requested_outputs": request.requested_outputs,
                "fine_tuned": False,
            },
            predicted_class=scores["predicted_class"],
            class_probabilities=scores["class_probabilities"],
            confidence=scores["confidence"],
            uncertainty_entropy=scores["uncertainty_entropy"],
            anomaly_score=scores["anomaly_score"],
            embedding_dim=int(emb.shape[0]),
            embedding_norm=round(float(np.linalg.norm(emb)), 4),
            embedding_preview=[round(float(v), 4) for v in emb[:8]],
            spatial_features=feats["spatial_features"],
            feature_attribution=scores["feature_attribution"],
            visualization_data={
                "tool_image_url": tool_image_url,
                "class_probabilities": scores["class_probabilities"],
                "patch_salience_grid": feats["patch_salience_grid"],
                "embedding_2d_map": emb_2d,
            },
        )
