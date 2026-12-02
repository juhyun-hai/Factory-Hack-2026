"""Tabular Foundation Model wrapper: TabICLv2 (jingang/TabICL-clf, BSD-3-Clause, Frozen In-Context Learning)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from tabicl import TabICLClassifier

from mfg_agent.models.base import FMInfo, FMModality, FMRequest, FMResult, FoundationModelTool
from mfg_agent.models.ts_granite_ttm import AI4I_CLASSES

TABICL_MODEL_ID = "jingang/TabICL-clf (TabICLv2)"


def _norm_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / math.log(max(2, len(p))))


class TabularTabICLTool(FoundationModelTool):
    """Frozen In-Context Tabular Foundation Model (TabICLv2) for non-autocorrelated numeric telemetry."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.clf: TabICLClassifier | None = None
        self._fitted_ai4i: bool = False
        self.feature_names = [
            "Grade (L/M/H)",
            "AirTemp [K]",
            "ProcTemp [K]",
            "Speed [rpm]",
            "Torque [Nm]",
            "ToolWear [min]",
        ]

    def load(self) -> None:
        if self.clf is None:
            self.clf = TabICLClassifier(device=self.device, random_state=42)

    def fit_ai4i_context(self, df: Any) -> dict[str, Any]:
        """Register strictly Train-only rows as In-Context support set (ZERO weight fine-tuning!)."""
        self.load()
        assert self.clf is not None
        type_map = {"L": 0.0, "M": 1.0, "H": 2.0}
        # Exclude held-out test catalog rows (4600..4900 and 8000..9999)
        train_df = df.iloc[list(range(0, 4600)) + list(range(4900, 8000))].copy()
        train_df["Type_num"] = train_df["Type"].map(type_map)
        cols = [
            "Type_num",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
        X_tr = train_df[cols].values.astype(np.float32)
        y_tr = np.array([AI4I_CLASSES.index(m) for m in train_df["failure_mode"]])

        # Keep ALL train failure cases + 2000 normal cases as in-context support
        fail_idx = np.where(y_tr > 0)[0]
        norm_idx = np.where(y_tr == 0)[0]
        rng = np.random.default_rng(42)
        ctx_idx = np.concatenate([fail_idx, rng.choice(norm_idx, size=min(2000, len(norm_idx)), replace=False)])
        self.clf.fit(X_tr[ctx_idx], y_tr[ctx_idx])
        self._fitted_ai4i = True
        return {"in_context_rows": int(len(ctx_idx)), "failure_rows": int(len(fail_idx))}

    def info(self) -> FMInfo:
        return FMInfo(
            name="Tabular FM (TabICLv2 — In-Context)",
            model_id=TABICL_MODEL_ID,
            modality=FMModality.TIME_SERIES,
            license="BSD-3-Clause",
            parameters_approx="TabICLv2 (frozen in-context learning, 0 weight updates)",
            supported_outputs=[
                "in_context_classification",
                "class_probabilities",
                "anomaly_score",
                "uncertainty",
            ],
            device=self.device,
            loaded=self._fitted_ai4i,
            fine_tuned=False,
            auxiliary_probe_description="Pure In-Context Learning on raw 6 physical sensor features (no weight fine-tuning).",
        )

    def infer(self, request: FMRequest) -> FMResult:
        t0 = time.perf_counter()
        raw_row = request.payload.get("tabular_features")
        if raw_row is None:
            raise ValueError("TabularTabICLTool requires payload['tabular_features']")
        assert self.clf is not None and self._fitted_ai4i

        x = np.asarray(raw_row, dtype=np.float32).reshape(1, -1)
        probs = self.clf.predict_proba(x)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = AI4I_CLASSES[pred_idx]
        conf = float(probs[pred_idx])
        entropy = _norm_entropy(probs)
        anom = float(np.clip(1.0 - probs[0], 0.0, 1.0))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        class_probs = {AI4I_CLASSES[i]: round(float(probs[i]), 4) for i in range(len(AI4I_CLASSES))}
        return FMResult(
            model_name="Tabular FM (TabICLv2 — In-Context)",
            model_id=TABICL_MODEL_ID,
            license="BSD-3-Clause",
            modality=FMModality.TIME_SERIES,
            sample_id=request.sample_id,
            latency_ms=round(latency_ms, 2),
            device=self.device,
            fine_tuned=False,
            auxiliary_probe_info="Pure In-Context Learning (TabICLv2) on 6 raw telemetry features; zero weight updates.",
            raw_command={
                "tool": "tabular_tabicl",
                "model_id": TABICL_MODEL_ID,
                "features": dict(zip(self.feature_names, [round(float(v), 2) for v in x[0]])),
                "fine_tuned": False,
            },
            predicted_class=pred_class,
            class_probabilities=class_probs,
            confidence=round(conf, 4),
            uncertainty_entropy=round(entropy, 4),
            anomaly_score=round(anom, 4),
            visualization_data={
                "class_probabilities": class_probs,
                "tabular_features": dict(zip(self.feature_names, [round(float(v), 2) for v in x[0]])),
            },
        )
