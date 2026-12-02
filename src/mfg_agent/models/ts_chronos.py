"""Time-Series Foundation Model 2: Amazon Chronos-Bolt-Tiny (Probabilistic Quantile Forecaster)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from chronos import BaseChronosPipeline

from mfg_agent.models.base import FMInfo, FMModality, FMRequest, FMResult, FoundationModelTool

CHRONOS_MODEL_ID = "amazon/chronos-bolt-tiny"


class TimeSeriesChronosTool(FoundationModelTool):
    """Frozen Amazon Chronos-Bolt-Tiny generating 10%/50%/90% probabilistic forecast bands & spike anomaly."""

    HORIZON = 24

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline: BaseChronosPipeline | None = None

    def load(self) -> None:
        if self.pipeline is None:
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            self.pipeline = BaseChronosPipeline.from_pretrained(
                CHRONOS_MODEL_ID,
                device_map=self.device,
                torch_dtype=dtype,
            )

    def info(self) -> FMInfo:
        return FMInfo(
            name="Probabilistic TS FM (Amazon Chronos-Bolt)",
            model_id=CHRONOS_MODEL_ID,
            modality=FMModality.TIME_SERIES,
            license="Apache-2.0",
            parameters_approx="9M (frozen, zero-shot probabilistic)",
            supported_outputs=[
                "probabilistic_forecast",
                "quantile_bands_p10_p50_p90",
                "uncertainty_band_width",
                "out_of_band_anomaly_score",
            ],
            device=self.device,
            loaded=self.pipeline is not None,
            fine_tuned=False,
            auxiliary_probe_description="Pure zero-shot probabilistic quantile forecasting (no fine-tuning or probe).",
        )

    @torch.inference_mode()
    def infer(self, request: FMRequest) -> FMResult:
        self.load()
        assert self.pipeline is not None

        t0 = time.perf_counter()
        raw_1d = request.payload.get("ts_raw_1d")
        if raw_1d is None:
            raise ValueError("TimeSeriesChronosTool requires payload['ts_raw_1d']")
        arr = np.asarray(raw_1d, dtype=np.float32).reshape(-1)
        if len(arr) <= self.HORIZON + 16:
            raise ValueError(f"1D series too short for Chronos: len={len(arr)}")

        context = arr[: -self.HORIZON]
        actual = arr[-self.HORIZON :]

        ctx_tensor = torch.from_numpy(context).unsqueeze(0)
        quantiles, _mean = self.pipeline.predict_quantiles(
            inputs=ctx_tensor,
            prediction_length=self.HORIZON,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        q_np = quantiles[0].detach().float().cpu().numpy()  # (HORIZON, 3)
        p10, p50, p90 = q_np[:, 0], q_np[:, 1], q_np[:, 2]

        # Compute out-of-band breach ratio & normalized residual
        band_width = np.maximum(p90 - p10, 1e-4)
        outside = (actual < p10) | (actual > p90)
        breach_ratio = float(outside.mean())
        abs_err = np.abs(actual - p50)
        norm_err = float(np.mean(abs_err / (band_width + 1e-4)))
        rmse = float(np.sqrt(np.mean((actual - p50) ** 2)))

        # Uncertainty & anomaly score purely from zero-shot forecast calibration
        series_std = float(np.std(context)) + 1e-4
        rel_band_width = float(np.mean(band_width) / series_std)
        anomaly_score = float(np.clip(0.55 * breach_ratio + 0.45 * min(1.0, norm_err / 1.5), 0.0, 1.0))
        uncertainty_entropy = float(np.clip(rel_band_width / 3.5, 0.08, 0.95))

        # Qualitative status label derived from probabilistic deviation
        if anomaly_score >= 0.55:
            status_pred = "Anomaly_High"
        elif anomaly_score >= 0.25:
            status_pred = "Drift_Moderate"
        else:
            status_pred = "Nominal"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        n_ctx = len(context)
        ctx_x = list(range(n_ctx))
        fut_x = list(range(n_ctx, n_ctx + self.HORIZON))

        return FMResult(
            model_name="Probabilistic TS FM (Amazon Chronos-Bolt)",
            model_id=CHRONOS_MODEL_ID,
            license="Apache-2.0",
            modality=FMModality.TIME_SERIES,
            sample_id=request.sample_id,
            latency_ms=round(latency_ms, 2),
            device=self.device,
            fine_tuned=False,
            auxiliary_probe_info="Pure zero-shot 10%/50%/90% quantile forecasting (no training).",
            raw_command={
                "tool": "ts_chronos",
                "model_id": CHRONOS_MODEL_ID,
                "context_len": n_ctx,
                "horizon_len": self.HORIZON,
                "quantiles": [0.1, 0.5, 0.9],
                "fine_tuned": False,
            },
            predicted_class=status_pred,
            class_probabilities={
                "Nominal": round(float(max(0.0, 1.0 - anomaly_score)), 4),
                "Anomaly_Risk": round(anomaly_score, 4),
            },
            confidence=round(float(max(anomaly_score, 1.0 - anomaly_score)), 4),
            uncertainty_entropy=round(uncertainty_entropy, 4),
            anomaly_score=round(anomaly_score, 4),
            forecast_metrics={
                "rmse": round(rmse, 4),
                "p10_p90_breach_ratio": round(breach_ratio, 4),
                "mean_band_width": round(float(np.mean(band_width)), 4),
                "relative_uncertainty": round(rel_band_width, 4),
            },
            temporal_patterns={
                "context_mean": round(float(context.mean()), 4),
                "actual_tail_mean": round(float(actual.mean()), 4),
                "tail_shift": round(float(actual.mean() - context.mean()), 4),
            },
            visualization_data={
                "chronos_fan": {
                    "context_x": ctx_x,
                    "context_y": np.round(context, 4).tolist(),
                    "future_x": fut_x,
                    "actual_y": np.round(actual, 4).tolist(),
                    "p10": np.round(p10, 4).tolist(),
                    "p50": np.round(p50, 4).tolist(),
                    "p90": np.round(p90, 4).tolist(),
                },
                "breach_ratio": round(breach_ratio, 4),
            },
        )
