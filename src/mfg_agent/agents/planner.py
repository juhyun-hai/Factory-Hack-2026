"""Task Planning Agent: analyzes manufacturing task and determines FMs, outputs, and routing."""

from __future__ import annotations

from mfg_agent.agents.schemas import ExecutionPlan, ExecutionPolicy, TASK_CATALOG, TaskType


class TaskPlanningAgent:
    """Task-aware planner that selects modalities, FMs, extracted features, and escalation policy."""

    def __init__(
        self,
        escalation_uncertainty_threshold: float = 0.50,
        escalation_anomaly_threshold: float = 0.45,
    ) -> None:
        self.escalation_uncertainty_threshold = escalation_uncertainty_threshold
        self.escalation_anomaly_threshold = escalation_anomaly_threshold

    def plan(self, task_type: TaskType, policy: ExecutionPolicy) -> ExecutionPlan:
        spec = TASK_CATALOG[task_type]

        # 1. Explicit Baseline Policies (for rigorous comparative experiments A, B, C)
        if policy == ExecutionPolicy.VISION_ONLY:
            return ExecutionPlan(
                task_type=task_type,
                policy=policy,
                selected_fms=["vision_fm"],
                skipped_fms=["ts_fm"],
                vision_requested_outputs=[
                    "embedding",
                    "spatial_features",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                ],
                ts_requested_outputs=[],
                conditional_escalation=False,
                fusion_strategy="single_modality_vision",
                planner_rationale=(
                    "Baseline A (Vision FM Only): Policy restricts execution strictly to Vision FM "
                    "(facebook/dinov2-base). Time-Series FM is skipped."
                ),
                planner_model_used="policy_baseline_a",
            )

        if policy == ExecutionPolicy.TS_ONLY:
            return ExecutionPlan(
                task_type=task_type,
                policy=policy,
                selected_fms=["ts_fm"],
                skipped_fms=["vision_fm"],
                vision_requested_outputs=[],
                ts_requested_outputs=[
                    "embedding",
                    "forecast",
                    "temporal_patterns",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                ],
                conditional_escalation=False,
                fusion_strategy="single_modality_ts",
                planner_rationale=(
                    "Baseline B (Time-Series FM Only): Policy restricts execution strictly to "
                    "Time-Series FM (ibm-granite/granite-timeseries-ttm-r2). Vision FM is skipped."
                ),
                planner_model_used="policy_baseline_b",
            )

        if policy == ExecutionPolicy.FIXED_FUSION:
            return ExecutionPlan(
                task_type=task_type,
                policy=policy,
                selected_fms=["vision_fm", "ts_fm"],
                skipped_fms=[],
                vision_requested_outputs=[
                    "embedding",
                    "spatial_features",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                ],
                ts_requested_outputs=[
                    "embedding",
                    "forecast",
                    "temporal_patterns",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                ],
                conditional_escalation=False,
                fusion_strategy="fixed_equal_weight",
                planner_rationale=(
                    "Baseline C (Fixed Multimodal Fusion): Always invokes both Vision FM and "
                    "Time-Series FM unconditionally and fuses outputs with fixed equal weights (0.5/0.5)."
                ),
                planner_model_used="policy_baseline_c",
            )

        # 2. Experiment D: Agent-driven Task-aware Orchestration
        if task_type == TaskType.VISUAL_FLANK_INSPECTION:
            return ExecutionPlan(
                task_type=task_type,
                policy=policy,
                selected_fms=["vision_fm"],
                skipped_fms=["ts_fm"],
                vision_requested_outputs=[
                    "embedding",
                    "spatial_features",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                    "feature_attribution",
                ],
                ts_requested_outputs=[],
                conditional_escalation=False,
                fusion_strategy="single_modality_vision",
                planner_rationale=(
                    f"Task '{spec.title}' specifically targets optical microscope flank wear inspection. "
                    "Task Planner selects Vision FM (DINOv2-base) with spatial patch salience and "
                    "skips Time-Series FM to avoid unnecessary sensor inference."
                ),
                planner_model_used="task_aware_planner",
            )

        if task_type == TaskType.SENSOR_DRIFT_MONITORING:
            return ExecutionPlan(
                task_type=task_type,
                policy=policy,
                selected_fms=["ts_fm"],
                skipped_fms=["vision_fm"],
                vision_requested_outputs=[],
                ts_requested_outputs=[
                    "embedding",
                    "forecast",
                    "temporal_patterns",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                    "feature_attribution",
                ],
                conditional_escalation=False,
                fusion_strategy="single_modality_ts",
                planner_rationale=(
                    f"Task '{spec.title}' targets cutting-force temporal drift and forecasting residuals. "
                    "Task Planner selects Time-Series FM (IBM Granite TTM-r2) and skips Vision FM."
                ),
                planner_model_used="task_aware_planner",
            )

        if task_type == TaskType.TOOL_WEAR_SCREENING:
            return ExecutionPlan(
                task_type=task_type,
                policy=policy,
                selected_fms=["vision_fm"],
                skipped_fms=[],  # ts_fm decided dynamically at escalation gate!
                vision_requested_outputs=[
                    "embedding",
                    "spatial_features",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                ],
                ts_requested_outputs=[
                    "embedding",
                    "forecast",
                    "temporal_patterns",
                    "classification",
                    "anomaly_score",
                    "uncertainty",
                ],
                conditional_escalation=True,
                escalation_uncertainty_threshold=self.escalation_uncertainty_threshold,
                escalation_anomaly_threshold=self.escalation_anomaly_threshold,
                fusion_strategy="uncertainty_weighted",
                planner_rationale=(
                    f"Task '{spec.title}' uses cost-aware adaptive orchestration: invoke Vision FM "
                    "(DINOv2-base) first; escalate to Time-Series FM (Granite TTM-r2) ONLY if "
                    f"vision normalized entropy >= {self.escalation_uncertainty_threshold:.2f} OR "
                    f"anomaly score >= {self.escalation_anomaly_threshold:.2f}. Confident normal "
                    "samples exit early without paying second-FM latency."
                ),
                planner_model_used="task_aware_adaptive_planner",
            )

        # Full multimodal tasks: TOOL_WEAR_DETECTION, ROOT_CAUSE_ANALYSIS, COUNTERMEASURE_RECOMMENDATION
        return ExecutionPlan(
            task_type=task_type,
            policy=policy,
            selected_fms=["vision_fm", "ts_fm"],
            skipped_fms=[],
            vision_requested_outputs=[
                "embedding",
                "spatial_features",
                "classification",
                "anomaly_score",
                "uncertainty",
                "feature_attribution",
            ],
            ts_requested_outputs=[
                "embedding",
                "forecast",
                "temporal_patterns",
                "classification",
                "anomaly_score",
                "uncertainty",
                "feature_attribution",
            ],
            conditional_escalation=False,
            fusion_strategy="uncertainty_weighted",
            planner_rationale=(
                f"Task '{spec.title}' requires cross-modal diagnostic evidence. Task Planner "
                "selects BOTH Vision FM (DINOv2-base spatial flank features + wear state) and "
                "Time-Series FM (IBM Granite TTM-r2 force drift + zero-shot forecast residuals), "
                "fusing them via uncertainty-weighted evidence aggregation."
            ),
            planner_model_used="task_aware_planner",
        )
