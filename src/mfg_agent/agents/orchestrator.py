"""LangGraph-based Multi-Agent Orchestrator with real Step/Pause/Resume control and live event streaming."""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from mfg_agent.agents.planner import TaskPlanningAgent
from mfg_agent.agents.reasoning import ReasoningAgent
from mfg_agent.agents.run_store import RunStore
from mfg_agent.agents.schemas import (
    EdgeExecutionRecord,
    ExecutionPlan,
    ExecutionPolicy,
    NodeExecutionRecord,
    NodeStatus,
    TaskType,
    WorkflowEvent,
    WorkflowRunRecord,
)
from mfg_agent.config import MUDESTREDA_CLASSES
from mfg_agent.models.base import FMRequest, FMResult
from mfg_agent.models.llm_qwen import QwenReasoningLLM
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool
from mfg_agent.models.vision_dinov2 import VisionDINOv2Tool


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _entropy_norm(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / math.log(len(p)))


class ExecutionController:
    """Real async execution gate supporting Step, Pause, Resume, and Cancel per LangGraph node."""

    def __init__(self, step_mode: bool = False) -> None:
        self.step_mode = step_mode
        self.paused = step_mode
        self.cancelled = False
        self._step_once = False
        self._event = asyncio.Event()
        if not self.paused:
            self._event.set()

    async def wait_before_node(self, on_waiting: Callable[[], None]) -> None:
        if self.cancelled:
            raise asyncio.CancelledError("Workflow cancelled by user")
        if self.paused or self.step_mode:
            self._event.clear()
            on_waiting()
            await self._event.wait()
            if self.cancelled:
                raise asyncio.CancelledError("Workflow cancelled by user")
            if self._step_once:
                self._step_once = False
                self.paused = True
                self._event.clear()

    def step(self) -> None:
        self._step_once = True
        self.paused = False
        self._event.set()

    def pause(self) -> None:
        self.paused = True
        self._event.clear()

    def resume(self) -> None:
        self.step_mode = False
        self.paused = False
        self._step_once = False
        self._event.set()

    def cancel(self) -> None:
        self.cancelled = True
        self._event.set()


class GraphState(TypedDict, total=False):
    sample_id: str
    task_type: TaskType
    policy: ExecutionPolicy
    use_llm_reasoning: bool
    sample_data: dict[str, Any]
    plan: ExecutionPlan
    vision_result: FMResult | None
    ts_result: FMResult | None
    escalated: bool
    fused: dict[str, Any]
    reasoning_out: dict[str, Any]
    final_result: dict[str, Any]


NODE_META = [
    ("dataset", "dataset", "Dataset Loader"),
    ("orchestrator", "orchestrator", "Orchestrator Agent"),
    ("planner", "planner", "Task Planning Agent"),
    ("vision_fm", "vision_fm", "Vision FM (DINOv2)"),
    ("ts_fm", "ts_fm", "Time-Series FM (TTM)"),
    ("fusion", "fusion", "Multimodal Fusion"),
    ("reasoning", "reasoning", "Reasoning Agent"),
    ("result", "result", "Task Result"),
]

EDGE_DEFS = [
    ("dataset->orchestrator", "dataset", "orchestrator", "sample + metadata"),
    ("orchestrator->planner", "orchestrator", "planner", "task spec"),
    ("planner->vision_fm", "planner", "vision_fm", "RGB tool image"),
    ("planner->ts_fm", "planner", "ts_fm", "Fx/Fy/Fz profiles"),
    ("vision_fm->ts_fm", "vision_fm", "ts_fm", "escalate if uncertain"),
    ("vision_fm->fusion", "vision_fm", "fusion", "vision emb + probs"),
    ("ts_fm->fusion", "ts_fm", "fusion", "ts forecast + probs"),
    ("fusion->reasoning", "fusion", "reasoning", "fused evidence"),
    ("reasoning->result", "reasoning", "result", "diagnosis + actions"),
]


class ManufacturingOrchestrator:
    """LangGraph-powered Multi-Agent Orchestrator executing real pretrained FMs."""

    def __init__(
        self,
        dataset_loader: Any,
        vision_fm: VisionDINOv2Tool,
        ts_fm: TimeSeriesGraniteTTMTool,
        llm: QwenReasoningLLM | None = None,
        planner: TaskPlanningAgent | None = None,
        run_store: RunStore | None = None,
    ) -> None:
        self.dataset_loader = dataset_loader
        self.vision_fm = vision_fm
        self.ts_fm = ts_fm
        self.llm = llm
        self.planner = planner or TaskPlanningAgent()
        self.reasoning_agent = ReasoningAgent(llm=llm)
        self.run_store = run_store or RunStore()

    def create_initial_record(
        self,
        sample_id: str,
        task_type: TaskType,
        policy: ExecutionPolicy,
        step_mode: bool = False,
        use_llm_reasoning: bool = True,
    ) -> WorkflowRunRecord:
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        sample = self.dataset_loader.get_sample(sample_id)

        nodes = {
            nid: NodeExecutionRecord(node_id=nid, node_type=ntype, label=label)
            for nid, ntype, label in NODE_META
        }
        edges = {
            eid: EdgeExecutionRecord(edge_id=eid, source=src, target=dst, label=lbl)
            for eid, src, dst, lbl in EDGE_DEFS
        }
        return WorkflowRunRecord(
            run_id=run_id,
            sample_id=sample_id,
            ground_truth_label=sample.label,
            tool_id=sample.tool_id,
            ride_id=sample.ride_id,
            blade_id=sample.blade_id,
            task_type=task_type,
            policy=policy,
            step_mode=step_mode,
            use_llm_reasoning=use_llm_reasoning,
            status="waiting_step" if step_mode else "running",
            nodes=nodes,
            edges=edges,
        )

    async def execute_run(
        self,
        record: WorkflowRunRecord,
        controller: ExecutionController | None = None,
        emit_callback: Callable[[WorkflowRunRecord, str | None], Any] | None = None,
        save_to_disk: bool = True,
    ) -> WorkflowRunRecord:
        """Compile and run the LangGraph workflow with live state emission & step control."""
        ctrl = controller or ExecutionController(step_mode=False)
        event_counter = 0
        run_t0 = time.perf_counter()

        def emit(
            event_type: str,
            node_id: str | None = None,
            edge_id: str | None = None,
            payload: dict[str, Any] | None = None,
        ) -> None:
            nonlocal event_counter
            event_counter += 1
            record.events.append(
                WorkflowEvent(
                    event_id=event_counter,
                    run_id=record.run_id,
                    event_type=event_type,
                    node_id=node_id,
                    edge_id=edge_id,
                    payload=payload or {},
                )
            )
            record.total_latency_ms = round((time.perf_counter() - run_t0) * 1000.0, 2)
            if emit_callback is not None:
                emit_callback(record, node_id)

        def set_edge(edge_id: str, status: str, data_summary: str | None = None) -> None:
            if edge_id in record.edges:
                record.edges[edge_id].status = status
                if data_summary is not None:
                    record.edges[edge_id].data_summary = data_summary
                ev_map = {
                    "active": "edge_activated",
                    "completed": "edge_completed",
                    "skipped": "edge_skipped",
                }
                if status in ev_map:
                    emit(ev_map[status], edge_id=edge_id)

        async def gate(node_id: str) -> None:
            def _mark_waiting() -> None:
                record.status = "waiting_step"
                record.nodes[node_id].status = NodeStatus.WAITING_STEP
                emit("node_waiting", node_id=node_id)

            await ctrl.wait_before_node(_mark_waiting)
            record.status = "running"

        # --- LangGraph Node Implementations ---

        async def node_dataset(state: GraphState) -> GraphState:
            await gate("dataset")
            rec = record.nodes["dataset"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            rec.command = {
                "dataset": "mudestreda",
                "sample_id": state["sample_id"],
                "split_protocol": "tool_based (T1-T8 train, T9 val, T10 test)",
            }
            emit("node_started", node_id="dataset")
            t0 = time.perf_counter()

            sample_payload = await asyncio.to_thread(
                self.dataset_loader.load_sample_payload, state["sample_id"]
            )
            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {"sample_id": state["sample_id"]}
            rec.outputs_summary = {
                "sample_id": sample_payload["sample_id"],
                "split": sample_payload["split"],
                "tool_id": sample_payload["tool_id"],
                "ride_id": sample_payload["ride_id"],
                "blade_id": sample_payload["blade_id"],
                "ground_truth_label": sample_payload["label"],
                "image_size": sample_payload["image_size"],
                "ts_sequence_shape": list(sample_payload["ts_sequence"].shape),
            }
            rec.reasoning = (
                f"Loaded paired multimodal sample {sample_payload['sample_id']} "
                f"(Tool {sample_payload['tool_id']}, Ride {sample_payload['ride_id']}, "
                f"Blade {sample_payload['blade_id']}) linking RGB tool microscopy with "
                "synchronized 3-axis (Fx/Fy/Fz) force temporal profiles."
            )
            seq = sample_payload["ts_sequence"]
            rec.visualization = {
                "tool_image_url": sample_payload["tool_image_url"],
                "spec_x_url": sample_payload["spec_x_url"],
                "spec_y_url": sample_payload["spec_y_url"],
                "spec_z_url": sample_payload["spec_z_url"],
                "temporal_profiles": {
                    "fx_energy": np.round(seq[::4, 0], 4).tolist(),
                    "fy_energy": np.round(seq[::4, 1], 4).tolist(),
                    "fz_energy": np.round(seq[::4, 2], 4).tolist(),
                },
            }
            emit("node_completed", node_id="dataset")
            set_edge("dataset->orchestrator", "completed", f"{state['sample_id']} (RGB+TS)")
            return {"sample_data": sample_payload}

        async def node_orchestrator(state: GraphState) -> GraphState:
            await gate("orchestrator")
            rec = record.nodes["orchestrator"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            rec.command = {
                "action": "dispatch_task_planning",
                "task_type": state["task_type"].value,
                "policy": state["policy"].value,
                "step_mode": record.step_mode,
            }
            emit("node_started", node_id="orchestrator")
            t0 = time.perf_counter()
            await asyncio.sleep(0.01)

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {
                "sample_id": state["sample_id"],
                "task_type": state["task_type"].value,
                "policy": state["policy"].value,
            }
            rec.outputs_summary = {
                "workflow_engine": "LangGraph StateGraph",
                "next_agent": "Task Planning Agent",
                "available_fms": ["vision_fm (DINOv2-base)", "ts_fm (Granite TTM-r2)"],
            }
            rec.reasoning = (
                f"Orchestrator received task '{state['task_type'].value}' under policy "
                f"'{state['policy'].value}' for sample {state['sample_id']}. Delegating FM "
                "selection and output specification to Task Planning Agent."
            )
            emit("node_completed", node_id="orchestrator")
            set_edge("orchestrator->planner", "completed", state["task_type"].value)
            return {}

        async def node_planner(state: GraphState) -> GraphState:
            await gate("planner")
            rec = record.nodes["planner"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            rec.command = {
                "agent": "TaskPlanningAgent",
                "task_type": state["task_type"].value,
                "policy": state["policy"].value,
            }
            emit("node_started", node_id="planner")
            t0 = time.perf_counter()

            plan = self.planner.plan(state["task_type"], state["policy"])
            record.plan = plan

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {
                "task_type": state["task_type"].value,
                "policy": state["policy"].value,
            }
            rec.outputs_summary = {
                "selected_fms": plan.selected_fms,
                "skipped_fms": plan.skipped_fms,
                "conditional_escalation": plan.conditional_escalation,
                "fusion_strategy": plan.fusion_strategy,
                "vision_requested_outputs": plan.vision_requested_outputs,
                "ts_requested_outputs": plan.ts_requested_outputs,
            }
            rec.reasoning = plan.planner_rationale
            emit("node_completed", node_id="planner")

            # Mark explicitly skipped FMs and edges immediately so canvas reflects real path!
            if "vision_fm" not in plan.selected_fms:
                record.nodes["vision_fm"].status = NodeStatus.SKIPPED
                record.nodes["vision_fm"].reasoning = (
                    "Skipped by Task Planning Agent — not required for this task/policy."
                )
                if "vision_fm" not in record.fms_skipped:
                    record.fms_skipped.append("vision_fm")
                emit("node_skipped", node_id="vision_fm")
                set_edge("planner->vision_fm", "skipped")
                set_edge("vision_fm->ts_fm", "skipped")
                set_edge("vision_fm->fusion", "skipped")
            else:
                set_edge("planner->vision_fm", "active", "RGB tool image")

            if "ts_fm" not in plan.selected_fms and not plan.conditional_escalation:
                record.nodes["ts_fm"].status = NodeStatus.SKIPPED
                record.nodes["ts_fm"].reasoning = (
                    "Skipped by Task Planning Agent — not required for this task/policy."
                )
                if "ts_fm" not in record.fms_skipped:
                    record.fms_skipped.append("ts_fm")
                emit("node_skipped", node_id="ts_fm")
                set_edge("planner->ts_fm", "skipped")
                set_edge("vision_fm->ts_fm", "skipped")
                set_edge("ts_fm->fusion", "skipped")
            elif "ts_fm" in plan.selected_fms and not plan.conditional_escalation:
                set_edge("planner->ts_fm", "active", "Fx/Fy/Fz 608x6")
                set_edge("vision_fm->ts_fm", "skipped")

            return {"plan": plan, "vision_result": None, "ts_result": None, "escalated": False}

        async def node_vision_fm(state: GraphState) -> GraphState:
            await gate("vision_fm")
            plan = state["plan"]
            sdata = state["sample_data"]
            rec = record.nodes["vision_fm"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            req = FMRequest(
                sample_id=sdata["sample_id"],
                requested_outputs=plan.vision_requested_outputs,
                payload={
                    "tool_image_path": str(sdata["tool_image_path"]),
                    "tool_image_url": sdata["tool_image_url"],
                },
            )
            rec.command = {
                "model_id": self.vision_fm.info().model_id,
                "license": self.vision_fm.info().license,
                "fine_tuned": False,
                "requested_outputs": req.requested_outputs,
                "input_image": str(sdata["tool_image_path"].name),
            }
            emit("node_started", node_id="vision_fm")

            result = await asyncio.to_thread(self.vision_fm.infer, req)

            rec.latency_ms = result.latency_ms
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {
                "sample_id": sdata["sample_id"],
                "image_file": sdata["tool_image_path"].name,
                "image_size": sdata["image_size"],
            }
            rec.outputs_summary = {
                "model_id": result.model_id,
                "predicted_class": result.predicted_class,
                "confidence": result.confidence,
                "uncertainty_entropy": result.uncertainty_entropy,
                "anomaly_score": result.anomaly_score,
                "embedding_dim": result.embedding_dim,
                "embedding_norm": result.embedding_norm,
                "class_probabilities": result.class_probabilities,
                "spatial_features": result.spatial_features,
                "feature_attribution": result.feature_attribution,
                "auxiliary_probe_info": result.auxiliary_probe_info,
            }
            rec.visualization = result.visualization_data
            if "vision_fm" not in record.fms_called:
                record.fms_called.append("vision_fm")

            # Check adaptive conditional escalation rule!
            escalated = False
            if plan.conditional_escalation:
                ent = result.uncertainty_entropy or 0.0
                anom = result.anomaly_score or 0.0
                if (
                    ent >= plan.escalation_uncertainty_threshold
                    or anom >= plan.escalation_anomaly_threshold
                ):
                    escalated = True
                    record.escalated = True
                    rec.reasoning = (
                        f"Vision FM predicted '{result.predicted_class}' (conf={result.confidence:.2%}, "
                        f"entropy={ent:.3f}, anomaly={anom:.3f}). Threshold breached -> "
                        "Orchestrator ESCALATES to Time-Series FM (IBM Granite TTM-r2) for cross-modal verification."
                    )
                    set_edge("planner->vision_fm", "completed", "RGB 224²")
                    set_edge("planner->ts_fm", "skipped")
                    set_edge(
                        "vision_fm->ts_fm",
                        "active",
                        f"escalate (H={ent:.2f}, a={anom:.2f})",
                    )
                else:
                    rec.reasoning = (
                        f"Vision FM predicted '{result.predicted_class}' with high confidence "
                        f"({result.confidence:.2%}, entropy={ent:.3f} < {plan.escalation_uncertainty_threshold:.2f}, "
                        f"anomaly={anom:.3f} < {plan.escalation_anomaly_threshold:.2f}). "
                        "Early-exit approved: Time-Series FM skipped to save compute."
                    )
                    record.nodes["ts_fm"].status = NodeStatus.SKIPPED
                    record.nodes["ts_fm"].reasoning = (
                        "Skipped via adaptive early-exit: Vision FM confidence exceeded threshold "
                        "and anomaly risk remained below escalation bound."
                    )
                    if "ts_fm" not in record.fms_skipped:
                        record.fms_skipped.append("ts_fm")
                    set_edge("planner->vision_fm", "completed", "RGB 224²")
                    set_edge("planner->ts_fm", "skipped")
                    set_edge("vision_fm->ts_fm", "skipped")
                    set_edge("ts_fm->fusion", "skipped")
                    emit("node_skipped", node_id="ts_fm")
            else:
                rec.reasoning = (
                    f"Executed frozen {result.model_id} on {sdata['tool_image_path'].name} in "
                    f"{result.latency_ms:.1f} ms -> '{result.predicted_class}' "
                    f"(conf={result.confidence:.2%}, anomaly={result.anomaly_score:.3f})."
                )
                set_edge("planner->vision_fm", "completed", "RGB 224²")

            emit("node_completed", node_id="vision_fm")
            set_edge(
                "vision_fm->fusion",
                "completed",
                f"{result.predicted_class} ({result.confidence:.0%})",
            )
            return {"vision_result": result, "escalated": escalated}

        async def node_ts_fm(state: GraphState) -> GraphState:
            await gate("ts_fm")
            plan = state["plan"]
            sdata = state["sample_data"]
            rec = record.nodes["ts_fm"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            req = FMRequest(
                sample_id=sdata["sample_id"],
                requested_outputs=plan.ts_requested_outputs,
                payload={"ts_sequence": sdata["ts_sequence"]},
            )
            rec.command = {
                "model_id": self.ts_fm.info().model_id,
                "revision": self.ts_fm.info().revision,
                "license": self.ts_fm.info().license,
                "fine_tuned": False,
                "input_shape": list(sdata["ts_sequence"].shape),
                "requested_outputs": req.requested_outputs,
                "invoked_via_escalation": bool(state.get("escalated")),
            }
            emit("node_started", node_id="ts_fm")

            result = await asyncio.to_thread(self.ts_fm.infer, req)

            rec.latency_ms = result.latency_ms
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {
                "sample_id": sdata["sample_id"],
                "sequence_shape": list(sdata["ts_sequence"].shape),
                "context_horizon": "512 context + 96 future target",
            }
            rec.outputs_summary = {
                "model_id": result.model_id,
                "predicted_class": result.predicted_class,
                "confidence": result.confidence,
                "uncertainty_entropy": result.uncertainty_entropy,
                "anomaly_score": result.anomaly_score,
                "embedding_dim": result.embedding_dim,
                "class_probabilities": result.class_probabilities,
                "forecast_metrics": result.forecast_metrics,
                "temporal_patterns": result.temporal_patterns,
                "feature_attribution": result.feature_attribution,
                "auxiliary_probe_info": result.auxiliary_probe_info,
            }
            rec.visualization = result.visualization_data
            rec.reasoning = (
                f"Executed frozen {result.model_id} in {result.latency_ms:.1f} ms -> "
                f"'{result.predicted_class}' (conf={result.confidence:.2%}, "
                f"forecast RMSE={result.forecast_metrics.get('overall_rmse', 0):.4f}, "
                f"anomaly={result.anomaly_score:.3f})."
            )
            if "ts_fm" not in record.fms_called:
                record.fms_called.append("ts_fm")

            if state.get("escalated"):
                set_edge("vision_fm->ts_fm", "completed", "escalated ✓")
            else:
                set_edge("planner->ts_fm", "completed", "Fx/Fy/Fz 608x6")

            emit("node_completed", node_id="ts_fm")
            set_edge(
                "ts_fm->fusion",
                "completed",
                f"{result.predicted_class} ({result.confidence:.0%})",
            )
            return {"ts_result": result}

        async def node_fusion(state: GraphState) -> GraphState:
            await gate("fusion")
            plan = state["plan"]
            v_res = state.get("vision_result")
            t_res = state.get("ts_result")
            rec = record.nodes["fusion"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            rec.command = {
                "fusion_strategy": plan.fusion_strategy,
                "active_modalities": [
                    m
                    for m, r in (("vision", v_res), ("time_series", t_res))
                    if r is not None
                ],
            }
            emit("node_started", node_id="fusion")
            t0 = time.perf_counter()

            fused = _fuse_modalities(v_res, t_res, plan.fusion_strategy)

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {
                "vision_active": v_res is not None,
                "ts_active": t_res is not None,
                "fusion_strategy": plan.fusion_strategy,
            }
            rec.outputs_summary = {
                "predicted_class": fused["predicted_class"],
                "confidence": fused["confidence"],
                "uncertainty_entropy": fused["uncertainty_entropy"],
                "anomaly_score": fused["anomaly_score"],
                "modality_weights": fused["modality_weights"],
                "cross_modal_agreement": fused["cross_modal_agreement"],
                "class_probabilities": fused["class_probabilities"],
            }
            rec.reasoning = fused["fusion_rationale"]
            rec.visualization = {"modality_comparison": fused["comparison_series"]}
            emit("node_completed", node_id="fusion")
            set_edge(
                "fusion->reasoning",
                "completed",
                f"{fused['predicted_class']} (w={fused['weights_label']})",
            )
            return {"fused": fused}

        async def node_reasoning(state: GraphState) -> GraphState:
            await gate("reasoning")
            rec = record.nodes["reasoning"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            rec.command = {
                "agent": "ReasoningAgent",
                "task_type": state["task_type"].value,
                "use_llm": state["use_llm_reasoning"],
                "llm_model": self.llm.info().model_id if self.llm else None,
            }
            emit("node_started", node_id="reasoning")
            t0 = time.perf_counter()

            reasoning_out = await asyncio.to_thread(
                self.reasoning_agent.reason,
                state["task_type"],
                state["sample_data"],
                state["fused"],
                state.get("vision_result"),
                state.get("ts_result"),
                state["use_llm_reasoning"],
            )

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {
                "fused_prediction": state["fused"]["predicted_class"],
                "active_modalities": list(state["fused"]["modality_weights"].keys()),
                "use_llm": state["use_llm_reasoning"],
            }
            rec.outputs_summary = {
                "predicted_class": reasoning_out["predicted_class"],
                "confidence": reasoning_out["confidence"],
                "uncertainty_level": reasoning_out["uncertainty_level"],
                "anomaly_score": reasoning_out["anomaly_score"],
                "llm_used": reasoning_out.get("llm_used", False),
                "candidate_causes_count": len(reasoning_out.get("root_cause_candidates", [])),
                "observed_evidence": reasoning_out["observed_evidence"],
                "root_cause_candidates": reasoning_out["root_cause_candidates"],
                "recommended_actions": reasoning_out["recommended_actions"],
                "causal_disclaimer": reasoning_out["causal_disclaimer"],
            }
            rec.reasoning = reasoning_out["summary"]
            emit("node_completed", node_id="reasoning")
            set_edge("reasoning->result", "completed", reasoning_out["predicted_class"])
            return {"reasoning_out": reasoning_out}

        async def node_result(state: GraphState) -> GraphState:
            await gate("result")
            rec = record.nodes["result"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            emit("node_started", node_id="result")
            t0 = time.perf_counter()

            r_out = state["reasoning_out"]
            gt = state["sample_data"]["label"]
            pred = r_out["predicted_class"]
            matches_gt = pred == gt

            final_result = {
                "sample_id": state["sample_id"],
                "task_type": state["task_type"].value,
                "policy": state["policy"].value,
                "predicted_class": pred,
                "ground_truth_label": gt,
                "matches_ground_truth": matches_gt,
                "confidence": r_out["confidence"],
                "uncertainty_entropy": r_out["uncertainty_entropy"],
                "uncertainty_level": r_out["uncertainty_level"],
                "anomaly_score": r_out["anomaly_score"],
                "class_probabilities": r_out["class_probabilities"],
                "fms_called": list(record.fms_called),
                "fms_skipped": list(record.fms_skipped),
                "escalated": record.escalated,
                "summary": r_out["summary"],
                "observed_evidence": r_out["observed_evidence"],
                "root_cause_candidates": r_out["root_cause_candidates"],
                "recommended_actions": r_out["recommended_actions"],
                "causal_disclaimer": r_out["causal_disclaimer"],
            }
            record.final_result = final_result

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {"fms_called": list(record.fms_called)}
            rec.outputs_summary = final_result
            rec.reasoning = (
                f"Final Diagnosis: {pred} (GT: {gt} — {'MATCH' if matches_gt else 'MISMATCH'}). "
                f"FMs called: {record.fms_called}, Skipped: {record.fms_skipped}."
            )
            emit("node_completed", node_id="result")
            return {"final_result": final_result}

        # --- Routing Functions ---
        def route_after_planner(state: GraphState) -> str:
            plan = state["plan"]
            if "vision_fm" in plan.selected_fms:
                return "vision_fm"
            return "ts_fm"

        def route_after_vision(state: GraphState) -> str:
            plan = state["plan"]
            if plan.conditional_escalation:
                return "ts_fm" if state.get("escalated") else "fusion"
            if "ts_fm" in plan.selected_fms:
                return "ts_fm"
            return "fusion"

        # --- Build & Run LangGraph StateGraph ---
        builder = StateGraph(GraphState)
        builder.add_node("dataset", node_dataset)
        builder.add_node("orchestrator", node_orchestrator)
        builder.add_node("planner", node_planner)
        builder.add_node("vision_fm", node_vision_fm)
        builder.add_node("ts_fm", node_ts_fm)
        builder.add_node("fusion", node_fusion)
        builder.add_node("reasoning", node_reasoning)
        builder.add_node("result", node_result)

        builder.add_edge(START, "dataset")
        builder.add_edge("dataset", "orchestrator")
        builder.add_edge("orchestrator", "planner")
        builder.add_conditional_edges(
            "planner",
            route_after_planner,
            {"vision_fm": "vision_fm", "ts_fm": "ts_fm"},
        )
        builder.add_conditional_edges(
            "vision_fm",
            route_after_vision,
            {"ts_fm": "ts_fm", "fusion": "fusion"},
        )
        builder.add_edge("ts_fm", "fusion")
        builder.add_edge("fusion", "reasoning")
        builder.add_edge("reasoning", "result")
        builder.add_edge("result", END)

        graph = builder.compile()

        try:
            emit("run_started")
            await graph.ainvoke(
                {
                    "sample_id": record.sample_id,
                    "task_type": record.task_type,
                    "policy": record.policy,
                    "use_llm_reasoning": record.use_llm_reasoning,
                }
            )
            record.status = "completed"
            record.total_latency_ms = round((time.perf_counter() - run_t0) * 1000.0, 2)
            emit("run_completed")
        except asyncio.CancelledError:
            record.status = "error"
            emit("run_error", payload={"error": "Cancelled"})
        except Exception as exc:
            record.status = "error"
            for n in record.nodes.values():
                if n.status == NodeStatus.RUNNING:
                    n.status = NodeStatus.ERROR
                    n.error = str(exc)
            emit("run_error", payload={"error": str(exc)})
            raise
        finally:
            if save_to_disk:
                self.run_store.save(record)

        return record


def _fuse_modalities(
    v_res: FMResult | None,
    t_res: FMResult | None,
    strategy: str,
) -> dict[str, Any]:
    """Fuse active FM probability distributions & anomaly scores cleanly."""
    classes = MUDESTREDA_CLASSES
    comparison_series: list[dict[str, Any]] = []

    if v_res is not None and t_res is None:
        probs = np.array([v_res.class_probabilities[c] for c in classes], dtype=np.float64)
        comparison_series.append(
            {"name": "Vision FM (DINOv2)", "classes": classes, "probs": probs.tolist()}
        )
        return {
            "predicted_class": v_res.predicted_class,
            "class_probabilities": v_res.class_probabilities,
            "confidence": v_res.confidence,
            "uncertainty_entropy": v_res.uncertainty_entropy,
            "anomaly_score": v_res.anomaly_score,
            "modality_weights": {"vision_fm": 1.0},
            "weights_label": "V=1.0",
            "cross_modal_agreement": 1.0,
            "fusion_rationale": "Single-modality pass-through: only Vision FM was executed.",
            "comparison_series": comparison_series,
        }

    if t_res is not None and v_res is None:
        probs = np.array([t_res.class_probabilities[c] for c in classes], dtype=np.float64)
        comparison_series.append(
            {"name": "Time-Series FM (TTM)", "classes": classes, "probs": probs.tolist()}
        )
        return {
            "predicted_class": t_res.predicted_class,
            "class_probabilities": t_res.class_probabilities,
            "confidence": t_res.confidence,
            "uncertainty_entropy": t_res.uncertainty_entropy,
            "anomaly_score": t_res.anomaly_score,
            "modality_weights": {"ts_fm": 1.0},
            "weights_label": "TS=1.0",
            "cross_modal_agreement": 1.0,
            "fusion_rationale": "Single-modality pass-through: only Time-Series FM was executed.",
            "comparison_series": comparison_series,
        }

    assert v_res is not None and t_res is not None
    pv = np.array([v_res.class_probabilities[c] for c in classes], dtype=np.float64)
    pt = np.array([t_res.class_probabilities[c] for c in classes], dtype=np.float64)

    if strategy == "fixed_equal_weight":
        wv, wt = 0.5, 0.5
        rationale = "Fixed equal-weight multimodal fusion (Vision=0.50, Time-Series=0.50)."
    else:
        # Uncertainty-weighted fusion: lower normalized entropy receives higher weight!
        hv = float(v_res.uncertainty_entropy or 0.5)
        ht = float(t_res.uncertainty_entropy or 0.5)
        # Mild squared certainty sharpness gives clear preference to the more confident modality
        sv = max(0.08, (1.0 - hv) ** 1.5)
        st = max(0.08, (1.0 - ht) ** 1.5)
        wv = sv / (sv + st)
        wt = st / (sv + st)
        rationale = (
            f"Uncertainty-weighted fusion based on normalized entropy "
            f"(H_vision={hv:.3f} -> w_V={wv:.2f}, H_ts={ht:.3f} -> w_TS={wt:.2f})."
        )

    pf = wv * pv + wt * pt
    pf = pf / (pf.sum() + 1e-12)
    pred_idx = int(np.argmax(pf))
    pred_class = classes[pred_idx]
    confidence = float(pf[pred_idx])
    entropy = _entropy_norm(pf)

    # Anomaly score fused with matching weights
    anom_v = float(v_res.anomaly_score or 0.0)
    anom_t = float(t_res.anomaly_score or 0.0)
    fused_anom = float(np.clip(wv * anom_v + wt * anom_t, 0.0, 1.0))

    # Cross-modal agreement (1 - 0.5 * L1 distance between distributions)
    agreement = float(1.0 - 0.5 * np.sum(np.abs(pv - pt)))

    comparison_series = [
        {"name": "Vision FM (DINOv2)", "classes": classes, "probs": np.round(pv, 4).tolist()},
        {"name": "Time-Series FM (TTM)", "classes": classes, "probs": np.round(pt, 4).tolist()},
        {"name": "Fused Posterior", "classes": classes, "probs": np.round(pf, 4).tolist()},
    ]

    return {
        "predicted_class": pred_class,
        "class_probabilities": {classes[i]: round(float(pf[i]), 4) for i in range(len(classes))},
        "confidence": round(confidence, 4),
        "uncertainty_entropy": round(entropy, 4),
        "anomaly_score": round(fused_anom, 4),
        "modality_weights": {"vision_fm": round(wv, 4), "ts_fm": round(wt, 4)},
        "weights_label": f"V={wv:.2f}/TS={wt:.2f}",
        "cross_modal_agreement": round(agreement, 4),
        "fusion_rationale": rationale,
        "comparison_series": comparison_series,
    }
