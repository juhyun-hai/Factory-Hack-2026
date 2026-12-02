"""Schemas for Multi-Agent Orchestration and Interactive Workflow Studio."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    TOOL_WEAR_SCREENING = "tool_wear_screening"
    TOOL_WEAR_DETECTION = "tool_wear_detection"
    ROOT_CAUSE_ANALYSIS = "root_cause_analysis"
    SENSOR_DRIFT_MONITORING = "sensor_drift_monitoring"
    VISUAL_FLANK_INSPECTION = "visual_flank_inspection"
    COUNTERMEASURE_RECOMMENDATION = "countermeasure_recommendation"


class ExecutionPolicy(str, Enum):
    AGENT_ADAPTIVE = "agent_adaptive"  # Experiment D: Task-aware dynamic selection & escalation
    VISION_ONLY = "vision_only"  # Baseline A
    TS_ONLY = "ts_only"  # Baseline B
    FIXED_FUSION = "fixed_fusion"  # Baseline C


class NodeStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING_STEP = "waiting_step"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    ERROR = "error"


class TaskSpec(BaseModel):
    task_type: TaskType
    title: str
    description: str
    default_modalities: list[str]
    supports_escalation: bool = False
    evaluation_type: str = "ground_truth_classification"


TASK_CATALOG: dict[TaskType, TaskSpec] = {
    TaskType.TOOL_WEAR_SCREENING: TaskSpec(
        task_type=TaskType.TOOL_WEAR_SCREENING,
        title="Adaptive Tool Wear Screening",
        description=(
            "Cost-aware screening: starts with Vision FM (DINOv2) and dynamically "
            "escalates to Time-Series FM (Granite TTM) only when confidence is low "
            "or anomaly risk is elevated."
        ),
        default_modalities=["vision", "time_series (conditional)"],
        supports_escalation=True,
        evaluation_type="ground_truth_classification",
    ),
    TaskType.TOOL_WEAR_DETECTION: TaskSpec(
        task_type=TaskType.TOOL_WEAR_DETECTION,
        title="Multimodal Tool Wear & Anomaly Detection",
        description=(
            "Full multimodal assessment fusing Vision FM (microscope tool image) "
            "and Time-Series FM (X/Y/Z force temporal profiles) to classify Sharp/Used/Dulled."
        ),
        default_modalities=["vision", "time_series"],
        supports_escalation=False,
        evaluation_type="ground_truth_classification",
    ),
    TaskType.ROOT_CAUSE_ANALYSIS: TaskSpec(
        task_type=TaskType.ROOT_CAUSE_ANALYSIS,
        title="Wear Evidence & Root-Cause Candidate Analysis",
        description=(
            "Extracts visual spatial wear features + multi-axis force temporal drift & "
            "TTM forecast residuals to distinguish observed anomalies from candidate causes."
        ),
        default_modalities=["vision", "time_series"],
        supports_escalation=False,
        evaluation_type="grounded_evidence_and_classification",
    ),
    TaskType.SENSOR_DRIFT_MONITORING: TaskSpec(
        task_type=TaskType.SENSOR_DRIFT_MONITORING,
        title="Force Sensor Drift & Forecast Monitoring",
        description=(
            "Time-series focused task: invokes IBM Granite TTM for multi-axis force "
            "forecasting, residual anomaly scoring, and band energy drift (skips Vision FM)."
        ),
        default_modalities=["time_series"],
        supports_escalation=False,
        evaluation_type="ground_truth_classification",
    ),
    TaskType.VISUAL_FLANK_INSPECTION: TaskSpec(
        task_type=TaskType.VISUAL_FLANK_INSPECTION,
        title="Optical Flank Surface Inspection",
        description=(
            "Vision focused task: invokes DINOv2 for tool flank embedding, spatial patch "
            "salience analysis, and visual wear classification (skips Time-Series FM)."
        ),
        default_modalities=["vision"],
        supports_escalation=False,
        evaluation_type="ground_truth_classification",
    ),
    TaskType.COUNTERMEASURE_RECOMMENDATION: TaskSpec(
        task_type=TaskType.COUNTERMEASURE_RECOMMENDATION,
        title="Diagnostic + Countermeasure & Action Plan",
        description=(
            "End-to-end multimodal diagnosis with structured maintenance actions, "
            "follow-up inspection plan, and uncertainty-qualified risk forecast."
        ),
        default_modalities=["vision", "time_series"],
        supports_escalation=False,
        evaluation_type="grounded_evidence_and_classification",
    ),
}


class ExecutionPlan(BaseModel):
    task_type: TaskType
    policy: ExecutionPolicy
    selected_fms: list[str]  # e.g., ["vision_fm", "ts_fm"]
    skipped_fms: list[str]
    vision_requested_outputs: list[str] = Field(default_factory=list)
    ts_requested_outputs: list[str] = Field(default_factory=list)
    conditional_escalation: bool = False
    escalation_uncertainty_threshold: float = 0.55
    escalation_anomaly_threshold: float = 0.45
    fusion_strategy: str = "uncertainty_weighted"
    planner_rationale: str = ""
    planner_model_used: str = "rule+qwen"


class NodeExecutionRecord(BaseModel):
    node_id: str
    node_type: str  # dataset | orchestrator | planner | vision_fm | ts_fm | fusion | reasoning | result
    label: str
    status: NodeStatus = NodeStatus.IDLE
    started_at: str | None = None
    ended_at: str | None = None
    latency_ms: float | None = None
    command: dict[str, Any] = Field(default_factory=dict)
    inputs_summary: dict[str, Any] = Field(default_factory=dict)
    outputs_summary: dict[str, Any] = Field(default_factory=dict)
    reasoning: str | None = None
    visualization: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class EdgeExecutionRecord(BaseModel):
    edge_id: str
    source: str
    target: str
    label: str = ""
    status: str = "idle"  # idle | active | completed | skipped
    data_summary: str = ""


class WorkflowEvent(BaseModel):
    event_id: int
    run_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    event_type: str  # run_started | node_waiting | node_started | node_completed | node_skipped | edge_activated | run_completed | run_error | run_paused | run_resumed
    node_id: str | None = None
    edge_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class WorkflowRunRecord(BaseModel):
    run_id: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    dataset: str = "mudestreda"
    sample_id: str
    ground_truth_label: str | None = None
    tool_id: str | None = None
    ride_id: int | None = None
    blade_id: int | None = None
    task_type: TaskType
    policy: ExecutionPolicy
    step_mode: bool = False
    use_llm_reasoning: bool = True
    status: str = "running"  # running | paused | waiting_step | completed | error
    total_latency_ms: float = 0.0
    fms_called: list[str] = Field(default_factory=list)
    fms_skipped: list[str] = Field(default_factory=list)
    escalated: bool = False
    plan: ExecutionPlan | None = None
    nodes: dict[str, NodeExecutionRecord] = Field(default_factory=dict)
    edges: dict[str, EdgeExecutionRecord] = Field(default_factory=dict)
    final_result: dict[str, Any] = Field(default_factory=dict)
    events: list[WorkflowEvent] = Field(default_factory=list)
