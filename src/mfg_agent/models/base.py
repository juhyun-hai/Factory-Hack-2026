"""Standardized Foundation Model interface separating FMs from Agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class FMModality(str, Enum):
    VISION = "vision"
    TIME_SERIES = "time_series"
    TEXT = "text"


class FMInfo(BaseModel):
    name: str
    model_id: str
    modality: FMModality
    license: str
    revision: str | None = None
    parameters_approx: str
    supported_outputs: list[str]
    device: str
    loaded: bool = False
    fine_tuned: bool = False
    auxiliary_probe_description: str | None = None


class FMRequest(BaseModel):
    sample_id: str
    requested_outputs: list[str] = Field(
        default_factory=lambda: [
            "embedding",
            "classification",
            "anomaly_score",
            "uncertainty",
        ]
    )
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FMResult(BaseModel):
    model_name: str
    model_id: str
    license: str
    modality: FMModality
    sample_id: str
    latency_ms: float
    device: str
    fine_tuned: bool = False
    auxiliary_probe_info: str | None = None
    raw_command: dict[str, Any] = Field(default_factory=dict)

    # Structured outputs exposed to Agents
    predicted_class: str | None = None
    class_probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = None
    uncertainty_entropy: float | None = None
    anomaly_score: float | None = None  # higher = more anomalous / dulled

    # Compact summaries & rich diagnostics
    embedding_dim: int | None = None
    embedding_norm: float | None = None
    embedding_preview: list[float] = Field(default_factory=list)
    spatial_features: dict[str, Any] = Field(default_factory=dict)
    temporal_patterns: dict[str, Any] = Field(default_factory=dict)
    forecast_metrics: dict[str, Any] = Field(default_factory=dict)
    feature_attribution: dict[str, Any] = Field(default_factory=dict)

    # Visualization payloads for Plotly / UI Inspector
    visualization_data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class FoundationModelTool(ABC):
    """Base interface for independent, pretrained Foundation Model tools."""

    @abstractmethod
    def load(self) -> None:
        """Load pretrained weights onto the configured device."""

    @abstractmethod
    def info(self) -> FMInfo:
        """Return model metadata, license, supported outputs, and load status."""

    @abstractmethod
    def infer(self, request: FMRequest) -> FMResult:
        """Run pretrained FM inference and return structured outputs."""
