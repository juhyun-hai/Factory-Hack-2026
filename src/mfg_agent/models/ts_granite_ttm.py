"""Time-Series Foundation Model wrapper: IBM Granite TinyTimeMixer r2 (Frozen, Apache-2.0).

Supports:
- Mudestreda (6-ch force energy & HF ratio, Train T1-T8 probe + 2D PCA map)
- AI4I 2020 (6-ch sensor telemetry window, Train rows 0..6499 5-class failure probe + 2D PCA map)
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

from mfg_agent.config import (
    CACHE_DIR,
    MUDESTREDA_CLASSES,
    TS_FM_ID,
    TS_FM_LICENSE,
    TS_FM_REVISION,
)
from mfg_agent.models.base import FMInfo, FMModality, FMRequest, FMResult, FoundationModelTool

MUDESTREDA_CHANNELS = [
    "Fx_energy",
    "Fy_energy",
    "Fz_energy",
    "Fx_hf_ratio",
    "Fy_hf_ratio",
    "Fz_hf_ratio",
]
AI4I_CLASSES = ["Normal", "TWF", "HDF", "PWF", "OSF"]


def _normalized_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    h = -float(np.sum(p * np.log(p)))
    return float(h / math.log(len(p)))


class TimeSeriesGraniteTTMTool(FoundationModelTool):
    """Frozen IBM Granite TTM-r2 (512->96) for multivariate forecasting, residuals, and 2D PCA embeddings."""

    CONTEXT_LEN = 512
    HORIZON_LEN = 96

    def __init__(self, device: str | None = None, probe_path: Path | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.probe_path = probe_path or (CACHE_DIR / "ts_granite_ttm_probe.joblib")
        self.ai4i_probe_path = CACHE_DIR / "ai4i_granite_ttm_probe.joblib"
        self.model: TinyTimeMixerForPrediction | None = None
        self.probe_bundle: dict[str, Any] | None = None
        self.ai4i_bundle: dict[str, Any] | None = None
        self.mudestreda_pca: dict[str, Any] | None = None

    def load(self) -> None:
        if self.model is None:
            self.model = (
                TinyTimeMixerForPrediction.from_pretrained(TS_FM_ID, revision=TS_FM_REVISION)
                .to(self.device)
                .eval()
            )
            for p in self.model.parameters():
                p.requires_grad_(False)
        if self.probe_bundle is None and self.probe_path.exists():
            self.probe_bundle = joblib.load(self.probe_path)
        if self.ai4i_bundle is None and self.ai4i_probe_path.exists():
            self.ai4i_bundle = joblib.load(self.ai4i_probe_path)
        if self.mudestreda_pca is None:
            self._init_mudestreda_pca()

    def _init_mudestreda_pca(self) -> None:
        npz_path = CACHE_DIR / "mudestreda_frozen_embeddings.npz"
        if not npz_path.exists() or self.probe_bundle is None:
            return
        z = np.load(npz_path, allow_pickle=True)
        x_tr = self.probe_bundle["scaler"].transform(z["train_ts"])
        y_tr = [str(x) for x in z["train_labels"]]
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(x_tr)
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
            name="Time-Series FM (IBM Granite TTM-r2)",
            model_id=TS_FM_ID,
            revision=TS_FM_REVISION,
            modality=FMModality.TIME_SERIES,
            license=TS_FM_LICENSE,
            parameters_approx="~0.8M (frozen, context=512, horizon=96)",
            supported_outputs=[
                "embedding",
                "embedding_2d_map",
                "forecast",
                "temporal_patterns",
                "classification",
                "anomaly_score",
                "uncertainty",
                "feature_attribution",
            ],
            device=self.device,
            loaded=self.model is not None,
            fine_tuned=False,
            auxiliary_probe_description=(
                "Frozen Granite TTM-r2 (512->96) weights; Train-only lightweight linear readout on "
                "TTM backbone embeddings + forecast residuals + scale anchors."
            ),
        )

    @torch.inference_mode()
    def extract_features_from_sequence(
        self, seq_608x6: np.ndarray, channel_names: list[str] | None = None
    ) -> dict[str, Any]:
        self.load()
        assert self.model is not None
        ch_names = channel_names or MUDESTREDA_CHANNELS

        context = seq_608x6[: self.CONTEXT_LEN].astype(np.float32)
        actual_future = seq_608x6[self.CONTEXT_LEN :].astype(np.float32)

        raw_mean = context.mean(axis=0)
        raw_std = context.std(axis=0)
        raw_drift = context[-128:].mean(axis=0) - context[:128].mean(axis=0)
        tail_mean = actual_future.mean(axis=0)

        past_tensor = torch.from_numpy(context).unsqueeze(0).to(self.device)
        out = self.model(past_values=past_tensor, output_hidden_states=True)

        pred_future = out.prediction_outputs[0].detach().float().cpu().numpy()
        backbone = out.backbone_hidden_state[0].detach().float().cpu().numpy()

        bb_mean = backbone.mean(axis=1).reshape(-1)
        bb_std = backbone.std(axis=1).reshape(-1)

        residuals = actual_future - pred_future
        channel_rmse = np.sqrt(np.mean(residuals**2, axis=0))
        overall_rmse = float(np.sqrt(np.mean(residuals**2)))
        overall_mae = float(np.mean(np.abs(residuals)))

        embedding = np.concatenate(
            [bb_mean, bb_std, channel_rmse, raw_mean, raw_std, raw_drift],
            axis=0,
        ).astype(np.float32)
        # Extended embedding with tail values for AI4I 5-mode probe
        embedding_ext = np.concatenate([embedding, tail_mean], axis=0).astype(np.float32)

        temporal_patterns = {
            "channel_mean_level": {ch_names[i]: round(float(raw_mean[i]), 4) for i in range(6)},
            "channel_pass_drift": {ch_names[i]: round(float(raw_drift[i]), 4) for i in range(6)},
            "dominant_force_axis": ch_names[int(np.argmax(np.abs(raw_mean[:3])))].split("_")[0],
            "mean_hf_wear_ratio": round(float(raw_mean[3:].mean()), 4),
        }
        forecast_metrics = {
            "context_length": self.CONTEXT_LEN,
            "prediction_horizon": self.HORIZON_LEN,
            "overall_rmse": round(overall_rmse, 4),
            "overall_mae": round(overall_mae, 4),
            "channel_rmse": {ch_names[i]: round(float(channel_rmse[i]), 4) for i in range(6)},
            "max_residual_channel": ch_names[int(np.argmax(channel_rmse))],
        }

        # Plot most informative primary channel (ch 0 for Mudestreda Fx, ch 3 Torque for AI4I)
        plot_ch = 3 if ch_names[0].startswith("AirTemp") else 0
        ctx_stride = 4
        return {
            "embedding": embedding,
            "embedding_ext": embedding_ext,
            "temporal_patterns": temporal_patterns,
            "forecast_metrics": forecast_metrics,
            "forecast_plot": {
                "channel_name": ch_names[plot_ch],
                "context_x": list(range(0, self.CONTEXT_LEN, ctx_stride)),
                "context_y": np.round(context[::ctx_stride, plot_ch], 4).tolist(),
                "future_x": list(range(self.CONTEXT_LEN, self.CONTEXT_LEN + self.HORIZON_LEN)),
                "actual_future": np.round(actual_future[:, plot_ch], 4).tolist(),
                "predicted_future": np.round(pred_future[:, plot_ch], 4).tolist(),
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
            for c_val in (0.005, 0.01, 0.05, 0.1, 0.5, 1.0):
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
        bundle = {
            "scaler": scaler,
            "clf": clf,
            "best_c": best_c,
            "val_acc": best_val_acc,
            "centroids": centroids,
            "sharp_dist_p5": float(np.percentile(sharp_dists[y_tr == 0], 5)),
            "sharp_dist_p95": float(np.percentile(sharp_dists[y_tr == 2], 95)),
            "classes": MUDESTREDA_CLASSES,
        }
        joblib.dump(bundle, self.probe_path)
        self.probe_bundle = bundle
        self._init_mudestreda_pca()
        return {"best_c": best_c, "val_acc": best_val_acc, "probe_path": str(self.probe_path)}

    def fit_ai4i_probe(self, train_embeddings: np.ndarray, train_labels: list[str]) -> dict[str, Any]:
        """Fit Train-only (rows 0..6499) 5-mode readout & 2D PCA on frozen Granite TTM embeddings."""
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(train_embeddings)
        y_tr = np.array([AI4I_CLASSES.index(lbl) for lbl in train_labels])
        clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced", random_state=42)
        clf.fit(x_tr, y_tr)

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(x_tr)
        pts_by_cls = {
            c: {
                "x": [round(float(coords[i, 0]), 3) for i in range(len(train_labels)) if train_labels[i] == c],
                "y": [round(float(coords[i, 1]), 3) for i in range(len(train_labels)) if train_labels[i] == c],
            }
            for c in AI4I_CLASSES
        }
        bundle = {
            "scaler": scaler,
            "clf": clf,
            "pca": pca,
            "points_by_class": pts_by_cls,
            "classes": AI4I_CLASSES,
        }
        joblib.dump(bundle, self.ai4i_probe_path)
        self.ai4i_bundle = bundle
        return {"num_train": len(train_labels), "probe_path": str(self.ai4i_probe_path)}

    def score_embedding(self, embedding: np.ndarray, overall_rmse: float) -> dict[str, Any]:
        assert self.probe_bundle is not None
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
                "title": "IBM Granite TTM-r2 시계열 2D 임베딩 공간 (PCA) — 학습 분포 vs 현재 샘플 ★",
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
                "ttm_forecast_rmse": round(overall_rmse, 4),
            },
        }

    def score_ai4i(self, embedding_ext: np.ndarray, overall_rmse: float, sample_id: str) -> dict[str, Any]:
        assert self.ai4i_bundle is not None
        x = self.ai4i_bundle["scaler"].transform(embedding_ext.reshape(1, -1))
        probs = self.ai4i_bundle["clf"].predict_proba(x)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = AI4I_CLASSES[pred_idx]
        confidence = float(probs[pred_idx])
        entropy = _normalized_entropy(probs)
        anomaly_score = float(np.clip(1.0 - probs[0], 0.0, 1.0))

        xy = self.ai4i_bundle["pca"].transform(x)[0]
        emb_2d = {
            "title": "IBM Granite TTM-r2 AI4I 5종 고장 2D 임베딩 공간 (PCA) vs 현재 설비 ★",
            "points_by_class": self.ai4i_bundle["points_by_class"],
            "current_sample": {"x": round(float(xy[0]), 3), "y": round(float(xy[1]), 3), "label": sample_id},
        }
        return {
            "predicted_class": pred_class,
            "class_probabilities": {
                AI4I_CLASSES[i]: round(float(probs[i]), 4) for i in range(len(AI4I_CLASSES))
            },
            "confidence": round(confidence, 4),
            "uncertainty_entropy": round(entropy, 4),
            "anomaly_score": round(anomaly_score, 4),
            "embedding_2d_map": emb_2d,
            "feature_attribution": {"ttm_forecast_rmse": round(overall_rmse, 4)},
        }

    def infer(self, request: FMRequest) -> FMResult:
        t0 = time.perf_counter()
        seq = request.payload.get("ts_sequence")
        ch_names = request.payload.get("ts_channel_names")
        dataset_id = request.metadata.get("dataset_id", "mudestreda")
        if seq is None:
            raise ValueError("TimeSeriesGraniteTTMTool requires payload['ts_sequence']")
        arr = np.asarray(seq, dtype=np.float32)

        feats = self.extract_features_from_sequence(arr, channel_names=ch_names)
        if dataset_id == "ai4i2020" and self.ai4i_bundle is not None:
            scores = self.score_ai4i(
                feats["embedding_ext"], feats["forecast_metrics"]["overall_rmse"], request.sample_id
            )
            probe_note = "Frozen Granite TTM-r2 weights; 5-mode readout fit strictly on AI4I Train rows [0..6499]."
        else:
            scores = self.score_embedding(
                feats["embedding"], feats["forecast_metrics"]["overall_rmse"]
            )
            probe_note = "Frozen Granite TTM-r2 weights; Train T1-T8 linear readout on backbone embeddings + residuals."

        latency_ms = (time.perf_counter() - t0) * 1000.0
        emb = feats["embedding"]
        emb_2d = scores.get("embedding_2d_map", {})
        if emb_2d and "current_sample" in emb_2d:
            emb_2d["current_sample"]["label"] = request.sample_id

        return FMResult(
            model_name="Time-Series FM (IBM Granite TTM-r2)",
            model_id=TS_FM_ID,
            license=TS_FM_LICENSE,
            modality=FMModality.TIME_SERIES,
            sample_id=request.sample_id,
            latency_ms=round(latency_ms, 2),
            device=self.device,
            fine_tuned=False,
            auxiliary_probe_info=probe_note,
            raw_command={
                "tool": "ts_granite_ttm",
                "model_id": TS_FM_ID,
                "revision": TS_FM_REVISION,
                "dataset_id": dataset_id,
                "input_shape": list(arr.shape),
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
            temporal_patterns=feats["temporal_patterns"],
            forecast_metrics=feats["forecast_metrics"],
            feature_attribution=scores["feature_attribution"],
            visualization_data={
                "class_probabilities": scores["class_probabilities"],
                "forecast_plot": feats["forecast_plot"],
                "channel_rmse": feats["forecast_metrics"]["channel_rmse"],
                "embedding_2d_map": emb_2d,
            },
        )
