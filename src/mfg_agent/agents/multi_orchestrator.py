"""Multi-Dataset, 5-FM + Retrieval Agent LangGraph Orchestrator with Step/Pause/Resume & Full Pipeline Viz."""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from mfg_agent.agents.orchestrator import ExecutionController
from mfg_agent.agents.reasoning import ReasoningAgent
from mfg_agent.agents.run_store import RunStore
from mfg_agent.agents.schemas import (
    EdgeExecutionRecord,
    ExecutionPolicy,
    NodeExecutionRecord,
    NodeStatus,
    TaskType,
    WorkflowEvent,
    WorkflowRunRecord,
)
from mfg_agent.data.datasets_registry import DATASET_METADATA, MultiDatasetRegistry
from mfg_agent.models.base import FMRequest, FMResult
from mfg_agent.models.llm_qwen import QwenReasoningLLM
from mfg_agent.models.log_bge import LogBGETool
from mfg_agent.models.tabular_tabicl import TabularTabICLTool
from mfg_agent.models.ts_chronos import TimeSeriesChronosTool
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool
from mfg_agent.models.vision_clip import VisionCLIPTool
from mfg_agent.models.vision_dinov2 import VisionDINOv2Tool


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _entropy_norm(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / math.log(max(2, len(p))))


MULTI_NODE_META = [
    ("dataset", "dataset", "1. 입력 데이터 (Dataset)"),
    ("retrieval", "retrieval", "2. 유사 공정 탐색 (Retrieval Agent)"),
    ("planner", "planner", "3. 작업 지휘 & FM 선택 (Planner)"),
    ("vision_dinov2", "vision_fm", "Vision FM 1 · DINOv2-base"),
    ("vision_clip", "vision_fm", "Vision FM 2 · CLIP Zero-Shot"),
    ("ts_ttm", "ts_fm", "TS FM 1 · IBM Granite TTM-r2"),
    ("ts_chronos", "ts_fm", "TS FM 2 · Amazon Chronos-Bolt"),
    ("log_bge", "log_fm", "Log FM · BGE-Small"),
    ("fusion", "fusion", "4. 멀티모달 신뢰도 융합"),
    ("reasoning", "reasoning", "5. 원인 추론 & 최종 진단 (Qwen2.5)"),
]

MULTI_EDGE_DEFS = [
    ("dataset->retrieval", "dataset", "retrieval", "공정 메타 & 모달리티"),
    ("retrieval->planner", "retrieval", "planner", "유사 공정 & FM 후보"),
    ("planner->vision_dinov2", "planner", "vision_dinov2", "RGB 이미지"),
    ("planner->vision_clip", "planner", "vision_clip", "RGB + 결함 프롬프트"),
    ("planner->ts_ttm", "planner", "ts_ttm", "다변량 시계열(608×6)"),
    ("planner->ts_chronos", "planner", "ts_chronos", "1D 센서 확률예측"),
    ("planner->log_bge", "planner", "log_bge", "공정/설비 로그"),
    ("vision_dinov2->ts_ttm", "vision_dinov2", "ts_ttm", "불확실성 에스컬레이션"),
    ("vision_dinov2->fusion", "vision_dinov2", "fusion", "임베딩+Salience"),
    ("vision_clip->fusion", "vision_clip", "fusion", "제로샷 유사도"),
    ("ts_ttm->fusion", "ts_ttm", "fusion", "예측잔차+확률"),
    ("ts_chronos->fusion", "ts_chronos", "fusion", "P10-P90 이탈도"),
    ("log_bge->fusion", "log_bge", "fusion", "유사 이력 매칭"),
    ("fusion->reasoning", "fusion", "reasoning", "융합 증거 패키지"),
]

ALL_FM_IDS = ["vision_dinov2", "vision_clip", "ts_ttm", "ts_chronos", "log_bge"]

PROCESS_PROFILES = {
    "mudestreda": "CNC shaft milling flank tool wear monitoring with optical microscope RGB images and 3-axis cutting force dynamometer signals",
    "ai4i2020": "Industrial milling equipment predictive maintenance with air temperature, process temperature, rotational speed RPM, torque, tool wear sensors and machine failure logs",
    "mvtec_metal_nut": "Optical quality inspection of manufactured metal hex nuts for surface scratch, bent deformation, color stain, and flip orientation defects",
}

PRESET_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "mudestreda_rescue",
        "title": "① CNC 밀링 오탐 구제 (Adaptive 에스컬레이션)",
        "badge": "Vision 오탐 → TS FM 구제",
        "description": "정상 공구(T10R1B2)를 DINOv2가 치명 마모로 오탐하자, Agent가 Granite TTM·Chronos·Log FM을 자동 추가 호출해 정상으로 구제하는 멀티모달 에스컬레이션 시나리오",
        "dataset_id": "mudestreda",
        "sample_id": "T10R1B2",
        "task_type": TaskType.TOOL_WEAR_SCREENING.value,
        "policy": ExecutionPolicy.AGENT_ADAPTIVE.value,
        "use_llm_reasoning": False,
    },
    {
        "id": "mudestreda_full5",
        "title": "② CNC 밀링 치명 마모 — 5개 FM 풀가동 원인분석",
        "badge": "5개 FM 전체 동시 활용",
        "description": "치명 마모 공구(T10R14B4)에 대해 Vision 2종(DINOv2+CLIP) + 시계열 2종(Granite TTM+Chronos) + 로그 FM(BGE) + Qwen2.5 추론까지 전 모달리티를 총동원",
        "dataset_id": "mudestreda",
        "sample_id": "T10R14B4",
        "task_type": TaskType.ROOT_CAUSE_ANALYSIS.value,
        "policy": ExecutionPolicy.AGENT_ADAPTIVE.value,
        "use_llm_reasoning": True,
    },
    {
        "id": "ai4i_hdf",
        "title": "③ 설비 5종 고장진단 (AI4I 2020 · 방열/과부하)",
        "badge": "카메라 없음 → Vision 자동 스킵",
        "description": "카메라가 없는 산업 설비 라인(AI4I 2020)에서 Retrieval Agent가 모달리티를 파악해 Vision 2종을 자동 생략하고 Granite TTM + Chronos + Log FM으로 실제 고장원인(HDF)을 진단",
        "dataset_id": "ai4i2020",
        "sample_id": None,  # dynamically resolved to first HDF sample
        "preferred_label": "HDF",
        "task_type": TaskType.ROOT_CAUSE_ANALYSIS.value,
        "policy": ExecutionPolicy.AGENT_ADAPTIVE.value,
        "use_llm_reasoning": True,
    },
    {
        "id": "mvtec_scratch",
        "title": "④ 금속 부품 표면결함 제로샷 검사 (MVTec AD)",
        "badge": "센서 없음 → Vision 2종(DINOv2+CLIP)",
        "description": "광학 검사 스테이션(MVTec metal_nut)에서 시계열/로그 FM을 자동 생략하고 DINOv2 정상군집 이상탐지 + CLIP 제로샷 결함분류(scratch)를 융합",
        "dataset_id": "mvtec_metal_nut",
        "sample_id": None,  # dynamically resolved to first scratch sample
        "preferred_label": "scratch",
        "task_type": TaskType.TOOL_WEAR_DETECTION.value,
        "policy": ExecutionPolicy.AGENT_ADAPTIVE.value,
        "use_llm_reasoning": True,
    },
]


class MultiState(TypedDict, total=False):
    dataset_id: str
    sample_id: str
    task_type: TaskType
    policy: ExecutionPolicy
    use_llm_reasoning: bool
    sample_data: dict[str, Any]
    retrieval_out: dict[str, Any]
    selected_fms: list[str]
    conditional_escalation: bool
    escalated: bool
    fm_results: dict[str, FMResult]
    fused: dict[str, Any]
    reasoning_out: dict[str, Any]


class MultiFMOrchestrator:
    """LangGraph Multi-Agent Orchestrator over 3 real datasets & 5 frozen FMs + Qwen2.5 LLM."""

    def __init__(
        self,
        registry: MultiDatasetRegistry,
        vision_dinov2: VisionDINOv2Tool,
        vision_clip: VisionCLIPTool,
        ts_ttm: TimeSeriesGraniteTTMTool,
        ts_chronos: TimeSeriesChronosTool,
        log_bge: LogBGETool,
        tabular_tabicl: TabularTabICLTool | None = None,
        llm: QwenReasoningLLM | None = None,
        run_store: RunStore | None = None,
        escalation_uncertainty_threshold: float = 0.60,
        escalation_anomaly_threshold: float = 0.50,
    ) -> None:
        self.registry = registry
        self.vision_dinov2 = vision_dinov2
        self.vision_clip = vision_clip
        self.ts_ttm = ts_ttm
        self.ts_chronos = ts_chronos
        self.log_bge = log_bge
        self.tabular_tabicl = tabular_tabicl
        self.llm = llm
        self.reasoning_agent = ReasoningAgent(llm=llm)
        self.run_store = run_store or RunStore()
        self.u_th = escalation_uncertainty_threshold
        self.a_th = escalation_anomaly_threshold

        # Precompute process profile embeddings for Retrieval Agent using BGE-Small
        self._process_embs: dict[str, np.ndarray] = {}

    def initialize_indices(self) -> None:
        """Build real BGE-Small historical log corpora & process retrieval embeddings."""
        self.log_bge.load()
        # 1. Process signature embeddings for Retrieval Agent
        keys = list(PROCESS_PROFILES.keys())
        embs = self.log_bge.encode_texts([PROCESS_PROFILES[k] for k in keys])
        for k, e in zip(keys, embs):
            self._process_embs[k] = e

        # 2. Historical AI4I train logs (strictly rows 0..6499)
        ai4i_docs = self.registry.ai4i.get_train_logs(max_per_class=22)
        self.log_bge.build_index("ai4i2020", ai4i_docs)

        # 3. Historical Mudestreda train process logs (strictly Train Tools T1-T8)
        mud_docs = []
        counts: dict[str, int] = {}
        for s in self.registry.mudestreda.get_split("train"):
            if counts.get(s.label, 0) >= 24:
                continue
            counts[s.label] = counts.get(s.label, 0) + 1
            mud_docs.append(
                {
                    "id": s.sample_id,
                    "label": s.label,
                    "text": (
                        f"CNC Milling DMG MORI HSC 55 | Tool={s.tool_id}, Pass Ride={s.ride_id}, "
                        f"Blade={s.blade_id} | Flank Wear State={s.label} | Material=C45 Steel"
                    ),
                }
            )
        self.log_bge.build_index("mudestreda", mud_docs)

    def resolve_presets(self) -> list[dict[str, Any]]:
        resolved = []
        for p in PRESET_SCENARIOS:
            item = dict(p)
            if item["sample_id"] is None:
                samples = self.registry.list_samples(item["dataset_id"], split="test")
                pref = item.get("preferred_label")
                match = next((s for s in samples if s["label"] == pref), samples[0])
                item["sample_id"] = match["sample_id"]
            resolved.append(item)
        return resolved

    def create_initial_record(
        self,
        dataset_id: str,
        sample_id: str,
        task_type: TaskType,
        policy: ExecutionPolicy,
        step_mode: bool = False,
        use_llm_reasoning: bool = True,
    ) -> WorkflowRunRecord:
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        sample_preview = self.registry.load_sample(dataset_id, sample_id)
        nodes = {
            nid: NodeExecutionRecord(node_id=nid, node_type=ntype, label=label)
            for nid, ntype, label in MULTI_NODE_META
        }
        edges = {
            eid: EdgeExecutionRecord(edge_id=eid, source=src, target=dst, label=lbl)
            for eid, src, dst, lbl in MULTI_EDGE_DEFS
        }
        return WorkflowRunRecord(
            run_id=run_id,
            dataset=dataset_id,
            sample_id=sample_id,
            ground_truth_label=sample_preview["label"],
            tool_id=sample_preview.get("tool_id") or sample_preview.get("product_id") or dataset_id,
            ride_id=sample_preview.get("ride_id"),
            blade_id=sample_preview.get("blade_id"),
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

        def mark_skipped(fm_id: str, reason: str) -> None:
            record.nodes[fm_id].status = NodeStatus.SKIPPED
            record.nodes[fm_id].reasoning = reason
            if fm_id not in record.fms_skipped:
                record.fms_skipped.append(fm_id)
            emit("node_skipped", node_id=fm_id)
            set_edge(f"planner->{fm_id}", "skipped")
            set_edge(f"{fm_id}->fusion", "skipped")

        async def gate(node_id: str) -> None:
            def _mark_waiting() -> None:
                record.status = "waiting_step"
                record.nodes[node_id].status = NodeStatus.WAITING_STEP
                emit("node_waiting", node_id=node_id)

            await ctrl.wait_before_node(_mark_waiting)
            record.status = "running"

        # --- Node 1: Dataset ---
        async def node_dataset(state: MultiState) -> MultiState:
            await gate("dataset")
            rec = record.nodes["dataset"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            emit("node_started", node_id="dataset")
            t0 = time.perf_counter()

            sdata = await asyncio.to_thread(
                self.registry.load_sample, state["dataset_id"], state["sample_id"]
            )
            meta = DATASET_METADATA[state["dataset_id"]]

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.command = {
                "dataset": meta["title"],
                "source": meta["source"],
                "sample_id": state["sample_id"],
                "modalities": sdata["modalities"],
            }
            rec.inputs_summary = {"dataset_id": state["dataset_id"], "sample_id": state["sample_id"]}
            rec.outputs_summary = {
                "데이터셋": meta["title"],
                "샘플 ID": state["sample_id"],
                "실제 정답 (GT)": sdata.get("label_kr", sdata["label"]),
                "가용 모달리티": ", ".join(sdata["modalities"]),
                "sample_id": state["sample_id"],
                "ground_truth_label": sdata["label"],
                "modalities": sdata["modalities"],
            }
            rec.reasoning = (
                f"[{meta['title']}] 샘플 '{state['sample_id']}'을 불러왔습니다. "
                f"가용 모달리티는 [{', '.join(sdata['modalities'])}]이며, "
                f"실제 정답 상태는 '{sdata.get('label_kr', sdata['label'])}'입니다."
            )

            viz: dict[str, Any] = {
                "dataset_id": state["dataset_id"],
                "modalities": sdata["modalities"],
                "log_text": sdata.get("log_text"),
            }
            if sdata.get("tool_image_url"):
                viz["tool_image_url"] = sdata["tool_image_url"]
            if sdata.get("spec_x_url"):
                viz["spec_x_url"] = sdata["spec_x_url"]
                viz["spec_y_url"] = sdata["spec_y_url"]
                viz["spec_z_url"] = sdata["spec_z_url"]
            if state["dataset_id"] == "mudestreda" and sdata.get("ts_sequence") is not None:
                seq = sdata["ts_sequence"]
                viz["temporal_profiles"] = {
                    "title": "3축 절삭력(Fx/Fy/Fz) 스펙트럼 에너지 입력 시계열",
                    "series": [
                        {"name": "Fx 힘 에너지", "y": np.round(seq[::4, 0], 4).tolist(), "color": "#38bdf8"},
                        {"name": "Fy 힘 에너지", "y": np.round(seq[::4, 1], 4).tolist(), "color": "#f59e0b"},
                        {"name": "Fz 힘 에너지", "y": np.round(seq[::4, 2], 4).tolist(), "color": "#ec4899"},
                    ],
                }
            elif state["dataset_id"] == "ai4i2020" and sdata.get("raw_telemetry_window"):
                w = sdata["raw_telemetry_window"]
                viz["temporal_profiles"] = {
                    "title": "AI4I 2020 설비 다변량 센서 윈도우 (최근 128 사이클)",
                    "series": [
                        {"name": "토크 Torque [Nm]", "y": w["torque_nm"], "color": "#38bdf8"},
                        {"name": "공정온도 ProcTemp [K]", "y": w["proc_temp_k"], "color": "#f97316"},
                        {"name": "공구마모 Wear [min]", "y": w["tool_wear_min"], "color": "#a855f7"},
                    ],
                }
                viz["current_telemetry"] = sdata["current_telemetry"]

            rec.visualization = viz
            emit("node_completed", node_id="dataset")
            set_edge("dataset->retrieval", "completed", f"{state['sample_id']} ({'+'.join(sdata['modalities'])})")
            return {"sample_data": sdata}

        # --- Node 2: Retrieval Agent ---
        async def node_retrieval(state: MultiState) -> MultiState:
            await gate("retrieval")
            rec = record.nodes["retrieval"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            emit("node_started", node_id="retrieval")
            t0 = time.perf_counter()

            sdata = state["sample_data"]
            did = state["dataset_id"]
            meta = DATASET_METADATA[did]
            query_desc = (
                f"Manufacturing process: {meta['domain']}. Modalities: {', '.join(sdata['modalities'])}. "
                f"{sdata.get('log_text') or meta['description']}"
            )
            q_emb = await asyncio.to_thread(lambda: self.log_bge.encode_texts([query_desc])[0])
            sims = {
                DATASET_METADATA[k]["title"]: round(float(np.dot(q_emb, e)), 4)
                for k, e in self._process_embs.items()
            }

            avail_mods = set(sdata["modalities"])
            recommended_pool = []
            if "vision" in avail_mods:
                recommended_pool.extend(["vision_dinov2", "vision_clip"])
            if "time_series" in avail_mods:
                recommended_pool.extend(["ts_ttm", "ts_chronos"])
            if "text_log" in avail_mods:
                recommended_pool.append("log_bge")

            best_proc_key = max(sims, key=lambda k: sims[k]) if sims else meta["title"]
            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.command = {
                "agent": "RetrievalAgent",
                "encoder": "BAAI/bge-small-en-v1.5",
                "registered_processes": list(PROCESS_PROFILES.keys()),
            }
            rec.inputs_summary = {"domain": meta["domain"], "modalities": sdata["modalities"]}
            rec.outputs_summary = {
                "최적 매칭 공정 (argmax)": best_proc_key,
                "감지된 모달리티": ", ".join(sdata["modalities"]),
                "추천 FM 풀": ", ".join(recommended_pool),
                "process_similarities": sims,
                "recommended_pool": recommended_pool,
            }
            rec.reasoning = (
                f"신규 입력 공정의 모달리티({', '.join(sdata['modalities'])})와 공정 시그니처를 "
                f"BGE-Small 임베딩으로 검색한 결과, '{best_proc_key}' 공정과 가장 높은 코사인 유사도({sims.get(best_proc_key, 0.0):.3f})를 보였습니다. "
                f"호환 가능한 전문 FM 풀로 [{', '.join(recommended_pool)}] ({len(recommended_pool)}종)을 추천합니다."
            )
            rec.visualization = {
                "process_similarity_bar": {
                    "labels": list(sims.keys()),
                    "scores": list(sims.values()),
                },
                "available_modalities": sdata["modalities"],
                "recommended_pool": recommended_pool,
            }
            emit("node_completed", node_id="retrieval")
            set_edge("retrieval->planner", "completed", f"추천 FM {len(recommended_pool)}종")
            return {"retrieval_out": {"recommended_pool": recommended_pool, "sims": sims}}

        # --- Node 3: Orchestrator & Task Planner ---
        async def node_planner(state: MultiState) -> MultiState:
            await gate("planner")
            rec = record.nodes["planner"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            emit("node_started", node_id="planner")
            t0 = time.perf_counter()

            did = state["dataset_id"]
            tt = state["task_type"]
            pol = state["policy"]
            pool = set(state["retrieval_out"]["recommended_pool"])

            selected: list[str] = []
            conditional_esc = False

            if pol == ExecutionPolicy.VISION_ONLY:
                selected = [m for m in ["vision_dinov2", "vision_clip"] if m in pool]
                if not selected:
                    selected = list(pool)
                rationale = "Baseline A (Vision Only 정책): 카메라 기반 Vision FM만 호출하고 시계열/로그 FM은 생략합니다."
            elif pol == ExecutionPolicy.TS_ONLY:
                selected = [m for m in ["ts_ttm", "ts_chronos"] if m in pool]
                if not selected:
                    selected = list(pool)
                rationale = "Baseline B (Time-Series Only 정책): 센서 시계열 FM만 호출하고 Vision/로그 FM은 생략합니다."
            elif pol == ExecutionPolicy.FIXED_FUSION:
                selected = [m for m in ALL_FM_IDS if m in pool]
                rationale = f"Baseline C (고정 멀티모달 융합): 가용한 모든 FM({len(selected)}종)을 조건 없이 일괄 호출합니다."
            else:
                # Data-Driven Modality & Signal-Property Gate (ZERO dataset_id branching!)
                avail_mods = set(state["sample_data"].get("modalities") or [])
                has_vision = "vision" in avail_mods
                has_ts = "time_series" in avail_mods
                has_tabular = "tabular_features" in state["sample_data"]
                rho1 = state["sample_data"].get("lag1_autocorr")

                if has_vision and not has_ts:
                    selected = [m for m in ["vision_dinov2", "vision_clip"] if m in pool]
                    rationale = (
                        "관측 모달리티가 광학 비전 전용(시계열/로그 미존재)으로 감지되었습니다. "
                        "따라서 시계열/로그 FM 3종을 자동 스킵하고, DINOv2(정상 패치 이상탐지) + CLIP(제로샷 결함 분류) 2종을 선택합니다."
                    )
                elif (not has_vision) and has_ts:
                    if (
                        rho1 is not None
                        and float(rho1) < 0.40
                        and has_tabular
                        and self.tabular_tabicl is not None
                    ):
                        selected = ["ts_ttm"]
                        rationale = (
                            f"[신호 특성 게이트(Signal-Property Gate) 작동] 데이터셋 ID를 참조하지 않고 관측 신호의 "
                            f"Lag-1 자기상관 ρ₁={float(rho1):.3f} (< 0.40) 및 테이블 피처 존재를 감지했습니다. "
                            "부적합한 Vision·시계열 예측·로그 FM을 자동 스킵하고 Frozen Tabular FM (TabICLv2)으로 라우팅합니다."
                        )
                    else:
                        selected = [m for m in ["ts_ttm", "ts_chronos", "log_bge"] if m in pool]
                        rationale = (
                            f"관측 모달리티가 연속 다변량 센서/로그(ρ₁={rho1 if rho1 is not None else 'N/A'})로 감지되었습니다. "
                            "Vision FM을 스킵하고 시계열/로그 FM을 조합합니다."
                        )
                else:
                    # Multimodal (Vision + Time-Series available)
                    if tt == TaskType.VISUAL_FLANK_INSPECTION:
                        selected = [m for m in ["vision_dinov2", "vision_clip"] if m in pool]
                        rationale = "광학 마모 검사 Task이므로 Vision FM 2종(DINOv2 + CLIP)만 선택하고 시계열/로그 FM은 생략합니다."
                    elif tt == TaskType.SENSOR_DRIFT_MONITORING:
                        selected = [m for m in ["ts_ttm", "ts_chronos"] if m in pool]
                        rationale = "절삭력 드리프트 모니터링 Task이므로 시계열 FM 2종(Granite TTM + Chronos-Bolt)만 선택합니다."
                    elif tt == TaskType.TOOL_WEAR_SCREENING:
                        selected = ["vision_dinov2"]
                        conditional_esc = True
                        rationale = (
                            f"적응형 고속 스크리닝(Adaptive Screening): 먼저 DINOv2(Vision FM 1)로 빠르게 1차 판별한 뒤, "
                            f"불확실성 ≥ {self.u_th:.2f} 또는 이상점수 ≥ {self.a_th:.2f}인 경우에만 "
                            "Granite TTM · Chronos-Bolt · BGE Log FM으로 동적 에스컬레이션합니다."
                        )
                    else:
                        selected = [m for m in ALL_FM_IDS if m in pool]
                        rationale = (
                            f"정밀 진단·원인분석({tt.value}) Task이므로 가용한 5개 전문 FM "
                            "(Vision 2종 + Time-Series 2종 + Log FM 1종)을 모두 동원해 다각도 증거를 확보합니다."
                        )

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.command = {
                "task_type": tt.value,
                "policy": pol.value,
                "selected_fms": selected,
                "conditional_escalation": conditional_esc,
            }
            rec.inputs_summary = {"task": tt.value, "policy": pol.value, "recommended_pool": list(pool)}
            rec.outputs_summary = {
                "선택된 FM": ", ".join(selected),
                "조건부 에스컬레이션": "활성 (불확실/이상 시 추가 호출)" if conditional_esc else "비활성",
                "selected_fms": selected,
                "skipped_fms": [m for m in ALL_FM_IDS if m not in selected and not conditional_esc],
            }
            rec.reasoning = rationale

            # Selection matrix for UI visualization
            plan_rows = []
            for fid in ALL_FM_IDS:
                if fid in selected:
                    st = "선택됨 (ACTIVE)"
                elif conditional_esc and fid in ("ts_ttm", "ts_chronos", "log_bge") and fid in pool:
                    st = "조건부 대기 (ESCALATION)"
                else:
                    st = "미사용 (SKIPPED)"
                plan_rows.append({"fm_id": fid, "status": st})
            rec.visualization = {"fm_selection_matrix": plan_rows}
            emit("node_completed", node_id="planner")

            # Visually mark permanently skipped FMs right away!
            for fid in ALL_FM_IDS:
                if fid not in selected and not (conditional_esc and fid in ("ts_ttm", "ts_chronos", "log_bge") and fid in pool):
                    mark_skipped(fid, f"현재 데이터셋({did}) 또는 작업({tt.value})에 필요하지 않아 생략되었습니다.")
                elif fid in selected:
                    set_edge(f"planner->{fid}", "active")

            if not conditional_esc:
                set_edge("vision_dinov2->ts_ttm", "skipped")

            return {
                "selected_fms": selected,
                "conditional_escalation": conditional_esc,
                "escalated": False,
                "fm_results": {},
            }

        # --- Helper to execute one FM node ---
        async def run_fm_node(
            node_id: str,
            fm_tool: Any,
            state: MultiState,
            build_req: Callable[[dict[str, Any]], FMRequest],
            kr_summary_fn: Callable[[FMResult], str],
            is_escalation_target: bool = False,
        ) -> FMResult | None:
            selected = state["selected_fms"]
            if node_id not in selected:
                return None

            await gate(node_id)
            rec = record.nodes[node_id]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            sdata = state["sample_data"]
            req = build_req(sdata)
            rec.command = {
                "model_id": fm_tool.info().model_id,
                "license": fm_tool.info().license,
                "fine_tuned": False,
                "dataset_id": state["dataset_id"],
                "sample_id": state["sample_id"],
            }
            emit("node_started", node_id=node_id)

            res: FMResult = await asyncio.to_thread(fm_tool.infer, req)

            rec.latency_ms = res.latency_ms
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.inputs_summary = {"sample_id": state["sample_id"], "dataset": state["dataset_id"]}
            rec.outputs_summary = {
                "모델": res.model_id,
                "예측 상태": res.predicted_class,
                "확신도": f"{(res.confidence or 0)*100:.1f}%",
                "이상 점수": round(res.anomaly_score or 0.0, 3),
                "불확실성(엔트로피)": round(res.uncertainty_entropy or 0.0, 3),
                "predicted_class": res.predicted_class,
                "confidence": res.confidence,
                "anomaly_score": res.anomaly_score,
                "uncertainty_entropy": res.uncertainty_entropy,
                "class_probabilities": res.class_probabilities,
                "auxiliary_probe_info": res.auxiliary_probe_info,
            }
            rec.reasoning = kr_summary_fn(res)
            rec.visualization = res.visualization_data
            if node_id not in record.fms_called:
                record.fms_called.append(node_id)

            if is_escalation_target and state.get("escalated"):
                set_edge("vision_dinov2->ts_ttm", "completed", "에스컬레이션 완료")
                set_edge(f"planner->{node_id}", "skipped")
            else:
                set_edge(f"planner->{node_id}", "completed")

            emit("node_completed", node_id=node_id)
            set_edge(
                f"{node_id}->fusion",
                "completed",
                f"{res.predicted_class} ({(res.confidence or 0)*100:.0f}%)",
            )
            return res

        # --- Node 4a: Vision FM 1 (DINOv2) + Escalation Decision ---
        async def node_vision_dinov2(state: MultiState) -> MultiState:
            res = await run_fm_node(
                "vision_dinov2",
                self.vision_dinov2,
                state,
                lambda s: FMRequest(
                    sample_id=s["sample_id"],
                    payload={"tool_image_path": str(s["tool_image_path"]), "tool_image_url": s["tool_image_url"]},
                    metadata={"dataset_id": state["dataset_id"]},
                ),
                lambda r: (
                    f"동결된 DINOv2-base가 이미지에서 1536차원 특징과 16×16 공간 패치 활성도(주목 영역: "
                    f"{r.spatial_features.get('dominant_quadrant', '-')})를 추출해 '{r.predicted_class}' "
                    f"(확신도 {(r.confidence or 0)*100:.1f}%, 이상점수 {(r.anomaly_score or 0):.2f})로 판정했습니다."
                ),
            )
            fm_results = dict(state.get("fm_results") or {})
            selected = list(state["selected_fms"])
            escalated = False

            if res is not None:
                fm_results["vision_dinov2"] = res
                if state.get("conditional_escalation"):
                    ent = res.uncertainty_entropy or 0.0
                    anom = res.anomaly_score or 0.0
                    if ent >= self.u_th or anom >= self.a_th:
                        escalated = True
                        record.escalated = True
                        for extra in ("ts_ttm", "ts_chronos", "log_bge"):
                            if extra in state["retrieval_out"]["recommended_pool"] and extra not in selected:
                                selected.append(extra)
                        record.nodes["vision_dinov2"].reasoning += (
                            f"\n⚡ [동적 에스컬레이션 발동] 이상점수({anom:.2f}) 또는 불확실성({ent:.2f})이 임계치를 초과하여 "
                            "Time-Series FM(Granite TTM · Chronos-Bolt)과 Log FM(BGE)을 추가로 호출해 교차 검증합니다!"
                        )
                        set_edge("vision_dinov2->ts_ttm", "active", f"이상점수 {anom:.2f} → 추가 검증")
                    else:
                        record.nodes["vision_dinov2"].reasoning += (
                            f"\n✅ [조기 종료 승인] 확신도가 높고 이상점수({anom:.2f})가 낮아 추가 시계열/로그 FM 호출을 생략합니다."
                        )
                        set_edge("vision_dinov2->ts_ttm", "skipped")
                        for extra in ("ts_ttm", "ts_chronos", "log_bge"):
                            if extra not in selected:
                                mark_skipped(extra, "1차 DINOv2 스크리닝 확신도가 충분해 연산 절감을 위해 생략했습니다.")
            return {"fm_results": fm_results, "selected_fms": selected, "escalated": escalated}

        async def node_vision_clip(state: MultiState) -> MultiState:
            res = await run_fm_node(
                "vision_clip",
                self.vision_clip,
                state,
                lambda s: FMRequest(
                    sample_id=s["sample_id"],
                    payload={"tool_image_path": str(s["tool_image_path"]), "tool_image_url": s["tool_image_url"]},
                    metadata={"dataset_id": state["dataset_id"]},
                ),
                lambda r: (
                    f"CLIP ViT-B/32가 별도 학습 없이 텍스트 결함 설명과 이미지를 직접 비교(Zero-Shot)한 결과 "
                    f"'{r.predicted_class}' 설명과 가장 높은 유사도(확률 {(r.confidence or 0)*100:.1f}%)를 보였습니다."
                ),
            )
            fm_results = dict(state.get("fm_results") or {})
            if res is not None:
                fm_results["vision_clip"] = res
            return {"fm_results": fm_results}

        async def node_ts_ttm(state: MultiState) -> MultiState:
            # Purely data-driven Signal-Property Gate (ZERO dataset_id hardcoding!):
            # Route to Frozen TabICLv2 strictly when rho_1 < 0.40 and tabular_features are present.
            sdata_local = state["sample_data"]
            rho1_val = sdata_local.get("lag1_autocorr")
            use_tabular_gate = (
                rho1_val is not None
                and float(rho1_val) < 0.40
                and "tabular_features" in sdata_local
                and self.tabular_tabicl is not None
                and self.tabular_tabicl._fitted_ai4i
            )
            if use_tabular_gate:
                res = await run_fm_node(
                    "ts_ttm",
                    self.tabular_tabicl,
                    state,
                    lambda s: FMRequest(
                        sample_id=s["sample_id"],
                        payload={"tabular_features": s["tabular_features"]},
                        metadata={"dataset_id": state["dataset_id"]},
                    ),
                    lambda r: (
                        f"[신호 특성 게이트 작동: Lag-1 자기상관 ρ₁={state['sample_data'].get('lag1_autocorr', 0):.3f} < 0.40 → 비연속 테이블 물리 데이터] "
                        f"시계열 예측 대신 Frozen Tabular FM(TabICLv2, In-Context Learning)으로 라우팅하여 "
                        f"'{r.predicted_class}' (확신도 {(r.confidence or 0)*100:.1f}%, 이상점수 {(r.anomaly_score or 0):.2f})로 판정했습니다."
                    ),
                    is_escalation_target=True,
                )
            else:
                res = await run_fm_node(
                    "ts_ttm",
                    self.ts_ttm,
                    state,
                    lambda s: FMRequest(
                        sample_id=s["sample_id"],
                        payload={
                            "ts_sequence": s["ts_sequence"],
                            "ts_channel_names": s.get("ts_channel_names"),
                        },
                        metadata={"dataset_id": state["dataset_id"]},
                    ),
                    lambda r: (
                        f"IBM Granite TTM-r2가 512스텝 컨텍스트로 96스텝 다변량 센서 예측을 수행했습니다 "
                        f"(예측 오차 RMSE={r.forecast_metrics.get('overall_rmse', 0):.4f}, 최대 잔차 채널="
                        f"{r.forecast_metrics.get('max_residual_channel', '-')}) → 상태 '{r.predicted_class}' "
                        f"(확신도 {(r.confidence or 0)*100:.1f}%)."
                    ),
                    is_escalation_target=True,
                )
            fm_results = dict(state.get("fm_results") or {})
            if res is not None:
                fm_results["ts_ttm"] = res
            return {"fm_results": fm_results}

        async def node_ts_chronos(state: MultiState) -> MultiState:
            res = await run_fm_node(
                "ts_chronos",
                self.ts_chronos,
                state,
                lambda s: FMRequest(
                    sample_id=s["sample_id"],
                    payload={"ts_raw_1d": s["ts_raw_1d"]},
                    metadata={"dataset_id": state["dataset_id"]},
                ),
                lambda r: (
                    f"Amazon Chronos-Bolt가 미래 24스텝의 10%~90% 확률 신뢰구간을 제로샷 예측했습니다. "
                    f"실제 신호가 90% 신뢰구간을 이탈한 비율은 {r.forecast_metrics.get('p10_p90_breach_ratio', 0)*100:.1f}%이며, "
                    f"확률적 이상 위험도는 {(r.anomaly_score or 0):.2f}({r.predicted_class})입니다."
                ),
            )
            fm_results = dict(state.get("fm_results") or {})
            if res is not None:
                fm_results["ts_chronos"] = res
            return {"fm_results": fm_results}

        async def node_log_bge(state: MultiState) -> MultiState:
            res = await run_fm_node(
                "log_bge",
                self.log_bge,
                state,
                lambda s: FMRequest(
                    sample_id=s["sample_id"],
                    payload={"log_text": s["log_text"]},
                    metadata={"dataset_id": state["dataset_id"]},
                ),
                lambda r: (
                    f"BGE-Small이 현재 공정/설비 로그를 384차원 벡터로 임베딩해 과거 이력과 비교한 결과, "
                    f"'{r.predicted_class}' 패턴의 과거 사례들과 가장 유사합니다 (확신도 {(r.confidence or 0)*100:.1f}%)."
                ),
            )
            fm_results = dict(state.get("fm_results") or {})
            if res is not None:
                fm_results["log_bge"] = res
            return {"fm_results": fm_results}

        # --- Node 5: Multimodal Fusion ---
        async def node_fusion(state: MultiState) -> MultiState:
            await gate("fusion")
            rec = record.nodes["fusion"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            emit("node_started", node_id="fusion")
            t0 = time.perf_counter()

            did = state["dataset_id"]
            fm_results = state.get("fm_results") or {}
            fused = _fuse_multi_fms(did, fm_results, state["policy"])

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.command = {
                "active_fms": list(fm_results.keys()),
                "fusion_method": fused["method"],
            }
            rec.inputs_summary = {"active_fms": list(fm_results.keys())}
            rec.outputs_summary = {
                "융합 최종 판정": fused["predicted_class_kr"],
                "최종 확신도": f"{fused['confidence']*100:.1f}%",
                "융합 이상 점수": fused["anomaly_score"],
                "모달리티 일치도": f"{fused['cross_modal_agreement']*100:.1f}%",
                "predicted_class": fused["predicted_class"],
                "confidence": fused["confidence"],
                "uncertainty_entropy": fused["uncertainty_entropy"],
                "anomaly_score": fused["anomaly_score"],
                "class_probabilities": fused["class_probabilities"],
                "modality_weights": fused["modality_weights"],
            }
            rec.reasoning = fused["rationale_kr"]
            rec.visualization = {
                "modality_comparison": fused["comparison_series"],
                "modality_weights": fused["modality_weights"],
                "cross_modal_agreement": fused["cross_modal_agreement"],
            }
            emit("node_completed", node_id="fusion")
            set_edge("fusion->reasoning", "completed", f"{fused['predicted_class']} ({fused['confidence']*100:.0f}%)")
            return {"fused": fused}

        # --- Node 6: Reasoning & Final Result ---
        async def node_reasoning(state: MultiState) -> MultiState:
            await gate("reasoning")
            rec = record.nodes["reasoning"]
            rec.status = NodeStatus.RUNNING
            rec.started_at = _now_iso()
            emit("node_started", node_id="reasoning")
            t0 = time.perf_counter()

            did = state["dataset_id"]
            sdata = state["sample_data"]
            fused = state["fused"]
            fm_results = state.get("fm_results") or {}
            meta = DATASET_METADATA[did]

            out = await asyncio.to_thread(
                _build_reasoning_report,
                did,
                state["task_type"],
                sdata,
                fused,
                fm_results,
                self.llm if state["use_llm_reasoning"] else None,
            )

            gt = sdata["label"]
            pred = fused["predicted_class"]
            matches_gt = pred == gt

            final_result = {
                "dataset_id": did,
                "dataset_title": meta["title"],
                "sample_id": state["sample_id"],
                "task_type": state["task_type"].value,
                "policy": state["policy"].value,
                "predicted_class": pred,
                "predicted_class_kr": fused["predicted_class_kr"],
                "ground_truth_label": gt,
                "ground_truth_label_kr": meta["class_kr"].get(gt, gt),
                "matches_ground_truth": matches_gt,
                "confidence": fused["confidence"],
                "uncertainty_entropy": fused["uncertainty_entropy"],
                "uncertainty_level": out["uncertainty_level"],
                "anomaly_score": fused["anomaly_score"],
                "class_probabilities": fused["class_probabilities"],
                "fms_called": list(record.fms_called),
                "fms_skipped": list(record.fms_skipped),
                "escalated": record.escalated,
                "summary": out["summary"],
                "observed_evidence": out["observed_evidence"],
                "root_cause_candidates": out["root_cause_candidates"],
                "recommended_actions": out["recommended_actions"],
                "causal_disclaimer": out["causal_disclaimer"],
                "llm_used": out["llm_used"],
            }
            record.final_result = final_result

            rec.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec.ended_at = _now_iso()
            rec.status = NodeStatus.COMPLETED
            rec.command = {
                "agent": "ReasoningAgent",
                "llm_model": self.llm.info().model_id if (self.llm and state["use_llm_reasoning"]) else "deterministic_grounded",
                "fms_fused": list(record.fms_called),
            }
            rec.inputs_summary = {"fms_called": list(record.fms_called), "fused_class": pred}
            rec.outputs_summary = final_result
            rec.reasoning = out["summary"]
            rec.visualization = {
                "final_class_probabilities": fused["class_probabilities"],
                "diagnosis_card": {
                    "predicted_kr": fused["predicted_class_kr"],
                    "gt_kr": meta["class_kr"].get(gt, gt),
                    "matches_gt": matches_gt,
                    "confidence": fused["confidence"],
                    "anomaly_score": fused["anomaly_score"],
                    "uncertainty_level": out["uncertainty_level"],
                    "fms_called": list(record.fms_called),
                    "escalated": record.escalated,
                },
            }
            emit("node_completed", node_id="reasoning")
            return {"reasoning_out": final_result}

        # --- Build & Run LangGraph StateGraph ---
        builder = StateGraph(MultiState)
        builder.add_node("dataset", node_dataset)
        builder.add_node("retrieval", node_retrieval)
        builder.add_node("planner", node_planner)
        builder.add_node("vision_dinov2", node_vision_dinov2)
        builder.add_node("vision_clip", node_vision_clip)
        builder.add_node("ts_ttm", node_ts_ttm)
        builder.add_node("ts_chronos", node_ts_chronos)
        builder.add_node("log_bge", node_log_bge)
        builder.add_node("fusion", node_fusion)
        builder.add_node("reasoning", node_reasoning)

        builder.add_edge(START, "dataset")
        builder.add_edge("dataset", "retrieval")
        builder.add_edge("retrieval", "planner")
        builder.add_edge("planner", "vision_dinov2")
        builder.add_edge("vision_dinov2", "vision_clip")
        builder.add_edge("vision_clip", "ts_ttm")
        builder.add_edge("ts_ttm", "ts_chronos")
        builder.add_edge("ts_chronos", "log_bge")
        builder.add_edge("log_bge", "fusion")
        builder.add_edge("fusion", "reasoning")
        builder.add_edge("reasoning", END)

        graph = builder.compile()
        try:
            emit("run_started")
            await graph.ainvoke(
                {
                    "dataset_id": record.dataset,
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


def _fuse_multi_fms(
    dataset_id: str,
    fm_results: dict[str, FMResult],
    policy: ExecutionPolicy,
) -> dict[str, Any]:
    meta = DATASET_METADATA[dataset_id]
    classes = meta["classes"]
    class_kr = meta["class_kr"]

    # Special fusion for MVTec: DINOv2 predicts (good vs defect anomaly), CLIP predicts exact 5 defect classes!
    if dataset_id == "mvtec_metal_nut":
        v_dino = fm_results.get("vision_dinov2")
        v_clip = fm_results.get("vision_clip")
        comparison_series = []
        weights: dict[str, float] = {}

        if v_clip is not None:
            p_clip = np.array([v_clip.class_probabilities.get(c, 0.0) for c in classes], dtype=np.float64)
            comparison_series.append({"name": "CLIP Zero-Shot", "classes": classes, "probs": np.round(p_clip, 4).tolist()})
        else:
            p_clip = np.ones(len(classes)) / len(classes)

        if v_dino is not None:
            p_good_d = float(v_dino.class_probabilities.get("good", 0.5))
            p_def_d = float(1.0 - p_good_d)
            # Hierarchical Bayes fusion: DINOv2 determines P(good) vs P(defect),
            # while CLIP ranks conditional P(defect_type | defect) with sharp temperature!
            defect_mask = np.array([0.0 if c == "good" else 1.0 for c in classes])
            clip_def_raw = p_clip * defect_mask
            # Sharpen conditional defect distribution so top CLIP defect type stands out cleanly
            clip_def = np.power(clip_def_raw + 1e-6, 2.0) * defect_mask
            clip_def_sum = float(clip_def.sum())
            pf = np.zeros(len(classes), dtype=np.float64)
            for i, c in enumerate(classes):
                if c == "good":
                    pf[i] = p_good_d
                else:
                    pf[i] = p_def_d * (clip_def[i] / clip_def_sum if clip_def_sum > 1e-9 else 1.0 / (len(classes) - 1))
            comparison_series.append({"name": "DINOv2+CLIP 계층융합", "classes": classes, "probs": np.round(pf, 4).tolist()})
            weights = {"vision_dinov2 (이상탐지)": 0.65, "vision_clip (결함유형)": 0.35}
            anom = float(0.75 * (v_dino.anomaly_score or 0.0) + 0.25 * (v_clip.anomaly_score or 0.0 if v_clip else 0.0))
            agreement = float(1.0 - 0.5 * np.sum(np.abs(pf - p_clip)))
            rationale_kr = (
                f"계층적 멀티-비전 융합: DINOv2 정상군집 이탈도로 이상 확률({p_def_d*100:.1f}%)을 먼저 산정하고, "
                "CLIP Zero-Shot 텍스트 매칭으로 구체적 결함 유형(bent/color/flip/scratch)의 조건부 확률을 결합했습니다."
            )
        else:
            pf = p_clip
            weights = {"vision_clip": 1.0}
            anom = float(v_clip.anomaly_score or 0.0) if v_clip else 0.0
            agreement = 1.0
            rationale_kr = "CLIP 제로샷 단일 모달리티 결과를 사용했습니다."

        pf = pf / (pf.sum() + 1e-12)
        comparison_series.append({"name": "최종 융합 결과", "classes": classes, "probs": np.round(pf, 4).tolist()})
        pred = classes[int(np.argmax(pf))]
        return {
            "method": "anomaly_guided_zero_shot_fusion",
            "predicted_class": pred,
            "predicted_class_kr": class_kr.get(pred, pred),
            "class_probabilities": {classes[i]: round(float(pf[i]), 4) for i in range(len(classes))},
            "confidence": round(float(pf.max()), 4),
            "uncertainty_entropy": round(_entropy_norm(pf), 4),
            "anomaly_score": round(float(np.clip(anom, 0.0, 1.0)), 4),
            "modality_weights": weights,
            "cross_modal_agreement": round(agreement, 4),
            "comparison_series": comparison_series,
            "rationale_kr": rationale_kr,
        }

    # General multi-FM entropy-weighted fusion for Mudestreda & AI4I 2020
    # Reliability priors prevent zero-shot noisy CLIP/Log from overpowering calibrated primary FMs while preserving genuine contribution
    prior_reliability = {
        "vision_dinov2": 1.0,
        "ts_ttm": 1.0,
        "log_bge": 0.90 if dataset_id == "ai4i2020" else 0.35,
        "vision_clip": 0.25,
    }
    fm_names_kr = {
        "vision_dinov2": "Vision 1 (DINOv2)",
        "vision_clip": "Vision 2 (CLIP)",
        "ts_ttm": "TS 1 (Granite TTM)",
        "log_bge": "Log (BGE-Small)",
    }

    active_cls_fms: list[tuple[str, FMResult, np.ndarray, float]] = []
    comparison_series = []
    for fid in ("vision_dinov2", "vision_clip", "ts_ttm", "log_bge"):
        res = fm_results.get(fid)
        if res is None:
            continue
        if not all(c in res.class_probabilities for c in classes):
            continue
        p = np.array([res.class_probabilities[c] for c in classes], dtype=np.float64)
        h = float(res.uncertainty_entropy or 0.5)
        if policy == ExecutionPolicy.FIXED_FUSION:
            raw_w = prior_reliability.get(fid, 0.5)
        else:
            raw_w = prior_reliability.get(fid, 0.5) * max(0.08, (1.0 - h) ** 1.5)
        active_cls_fms.append((fid, res, p, raw_w))
        comparison_series.append(
            {"name": fm_names_kr.get(fid, fid), "classes": classes, "probs": np.round(p, 4).tolist()}
        )

    total_w = sum(x[3] for x in active_cls_fms) + 1e-12
    weights = {fid: round(w / total_w, 4) for fid, _, _, w in active_cls_fms}

    pf = np.zeros(len(classes), dtype=np.float64)
    anom = 0.0
    for fid, res, p, w in active_cls_fms:
        nw = w / total_w
        pf += nw * p
        anom += nw * float(res.anomaly_score or 0.0)

    # Blend Chronos-Bolt probabilistic anomaly risk into final anomaly score if active
    chronos_res = fm_results.get("ts_chronos")
    if chronos_res is not None:
        anom = 0.82 * anom + 0.18 * float(chronos_res.anomaly_score or 0.0)
        weights["ts_chronos_risk"] = 0.18

    pf = pf / (pf.sum() + 1e-12)
    comparison_series.append(
        {"name": "최종 융합 확률", "classes": classes, "probs": np.round(pf, 4).tolist()}
    )

    # Pairwise cross-modal agreement
    if len(active_cls_fms) >= 2:
        agrees = []
        for i in range(len(active_cls_fms)):
            for j in range(i + 1, len(active_cls_fms)):
                agrees.append(1.0 - 0.5 * float(np.sum(np.abs(active_cls_fms[i][2] - active_cls_fms[j][2]))))
        agreement = float(np.mean(agrees))
    else:
        agreement = 1.0

    pred = classes[int(np.argmax(pf))]
    w_str = ", ".join(f"{k}:{v*100:.0f}%" for k, v in weights.items())
    rationale_kr = (
        f"활성화된 {len(fm_results)}개 FM의 불확실성(엔트로피)을 반영해 신뢰도가 높은 모델에 더 큰 가중치를 부여했습니다 "
        f"({w_str}). 융합 결과 '{class_kr.get(pred, pred)}' (확신도 {pf.max()*100:.1f}%, 모달리티 일치도 {agreement*100:.0f}%)."
    )

    return {
        "method": "uncertainty_weighted_multi_fm" if policy != ExecutionPolicy.FIXED_FUSION else "fixed_fusion",
        "predicted_class": pred,
        "predicted_class_kr": class_kr.get(pred, pred),
        "class_probabilities": {classes[i]: round(float(pf[i]), 4) for i in range(len(classes))},
        "confidence": round(float(pf.max()), 4),
        "uncertainty_entropy": round(_entropy_norm(pf), 4),
        "anomaly_score": round(float(np.clip(anom, 0.0, 1.0)), 4),
        "modality_weights": weights,
        "cross_modal_agreement": round(agreement, 4),
        "comparison_series": comparison_series,
        "rationale_kr": rationale_kr,
    }


def _build_reasoning_report(
    dataset_id: str,
    task_type: TaskType,
    sdata: dict[str, Any],
    fused: dict[str, Any],
    fm_results: dict[str, FMResult],
    llm: QwenReasoningLLM | None,
) -> dict[str, Any]:
    meta = DATASET_METADATA[dataset_id]
    pred = fused["predicted_class"]
    pred_kr = fused["predicted_class_kr"]
    ent = fused["uncertainty_entropy"]
    unc_lvl = "낮음 (안정)" if ent < 0.35 else ("중간 (주의)" if ent < 0.65 else "높음 (재검증 권장)")

    evidence: list[str] = [
        f"최종 융합 판정: '{pred_kr}' (확신도 {fused['confidence']*100:.1f}%, 이상 점수 {fused['anomaly_score']:.2f}, 불확실성 {unc_lvl})."
    ]
    if "vision_dinov2" in fm_results:
        r = fm_results["vision_dinov2"]
        evidence.append(
            f"[Vision 1 · DINOv2-base] '{r.predicted_class}' (확신도 {(r.confidence or 0)*100:.1f}%, 이상점수 {(r.anomaly_score or 0):.2f}) — "
            f"16×16 공간 활성도가 '{r.spatial_features.get('dominant_quadrant', '-')}' 영역에 집중됨."
        )
    if "vision_clip" in fm_results:
        r = fm_results["vision_clip"]
        evidence.append(
            f"[Vision 2 · CLIP Zero-Shot] 텍스트 결함 설명 직접 매칭 결과 '{r.predicted_class}'가 최상위 ({(r.confidence or 0)*100:.1f}%)."
        )
    if "ts_ttm" in fm_results:
        r = fm_results["ts_ttm"]
        evidence.append(
            f"[TS 1 · IBM Granite TTM-r2] 다변량 예측 결과 '{r.predicted_class}' ({(r.confidence or 0)*100:.1f}%), "
            f"예측 잔차 RMSE={r.forecast_metrics.get('overall_rmse', 0):.4f} (최대 이탈 채널: {r.forecast_metrics.get('max_residual_channel', '-')})."
        )
    if "ts_chronos" in fm_results:
        r = fm_results["ts_chronos"]
        evidence.append(
            f"[TS 2 · Amazon Chronos-Bolt] 10%~90% 확률 신뢰구간 이탈률 {r.forecast_metrics.get('p10_p90_breach_ratio', 0)*100:.1f}% "
            f"(이상 위험도 {(r.anomaly_score or 0):.2f})."
        )
    if "log_bge" in fm_results:
        r = fm_results["log_bge"]
        top_logs = r.feature_attribution.get("top_similar_logs", [])
        top_hint = f"최유사 과거 이력: {top_logs[0]['id']} ({top_logs[0]['label']}, 유사도 {top_logs[0]['similarity']:.2f})" if top_logs else ""
        evidence.append(
            f"[Log FM · BGE-Small] 로그 벡터 검색 판정 '{r.predicted_class}' ({(r.confidence or 0)*100:.1f}%). {top_hint}"
        )

    # Dataset-specific grounded root-cause candidates & actions
    candidates: list[dict[str, str]] = []
    actions: list[str] = []
    if dataset_id == "ai4i2020":
        tel = sdata.get("current_telemetry", {})
        mode_causes = {
            "HDF": ("냉각/방열 부족 및 저회전 운전 (공정-공기 온도차 협소)", "높음", f"dT={tel.get('temp_diff_k')}K, RPM={tel.get('rpm')}"),
            "OSF": ("공구 마모 누적 상태에서의 과도한 절삭 토크 (과응력)", "높음", f"Torque={tel.get('torque_nm')}Nm, Wear={tel.get('tool_wear_min')}min"),
            "PWF": ("스핀들 구동 전력 허용 범위(3.5~9kW) 이탈", "높음", f"Torque={tel.get('torque_nm')}Nm, RPM={tel.get('rpm')}"),
            "TWF": ("공구 수명 한계(>=200분) 도달에 따른 마모 고장", "높음", f"ToolWear={tel.get('tool_wear_min')}min"),
            "Normal": ("모든 설비 센서 및 열/전력 조건 정상 범위 유지", "높음", f"dT={tel.get('temp_diff_k')}K, Torque={tel.get('torque_nm')}Nm"),
        }
        hyp, conf_str, ev_str = mode_causes.get(pred, ("설비 이상 패턴 관측", "중간", "센서/로그 이상"))
        candidates.append({"hypothesis": hyp, "confidence": conf_str, "evidence": ev_str})
        if pred == "Normal":
            actions = ["현행 운전 조건을 유지하고 주기적 시계열 모니터링을 지속하세요."]
        else:
            actions = [
                f"즉시 설비 점검 알람({pred_kr})을 발령하고 해당 공정의 운전 파라미터를 조정하세요.",
                "Granite TTM 최대 잔차 채널 및 BGE 유사 과거 고장 이력의 정비 조치서를 참조해 예방 정비를 수행하세요.",
            ]
        disclaimer = "AI4I 2020은 5종 물리적 고장원인 레이블(TWF/HDF/PWF/OSF)을 포함한 데이터셋입니다."
    elif dataset_id == "mvtec_metal_nut":
        defect_desc = {
            "good": ("정상 금속 너트 외관 및 형상 확인", "높음", "DINOv2 정상 군집 내부 위치 + CLIP 정상 매칭"),
            "scratch": ("기계적 접촉/이송 중 발생한 금속 표면 스크래치 결함", "중간", "DINOv2 국소 패치 활성 상승 + CLIP 'scratch' 최상위 매칭"),
            "bent": ("압착 또는 충격에 의한 너트 외곽 굽힘/변형 불량", "중간", "DINOv2 형상 임베딩 이탈 + CLIP 'bent' 매칭"),
            "color": ("도장 오염·산화 또는 이물질 부착에 의한 변색 불량", "중간", "CLIP 'color' 텍스트 매칭 및 DINOv2 정상군집 이탈"),
            "flip": ("피더 공급 단계의 부품 뒤집힘(자세 오류) 불량", "중간", "CLIP 'flip' 매칭 및 비전 대칭 특징 변화"),
        }
        hyp, conf_str, ev_str = defect_desc.get(pred, ("표면 외관 이상", "중간", "비전 이상점수 상승"))
        candidates.append({"hypothesis": hyp, "confidence": conf_str, "evidence": ev_str})
        actions = (
            ["정상 부품으로 양품 통과 처리합니다."]
            if pred == "good"
            else [
                f"불량 부품('{pred_kr}')을 즉시 라인에서 리젝트(분류 배출)하세요.",
                "DINOv2 16×16 히트맵 강조 영역을 확인해 동일 불량 연속 발생 시 피더/가공 지그를 점검하세요.",
            ]
        )
        disclaimer = "MVTec AD metal_nut은 결함 유형 레이블을 제공하지만 공정 상류 원인은 추정 가설입니다."
    else:
        # Mudestreda
        if pred == "Dulled":
            candidates.append({
                "hypothesis": "플랭크 마모 110 µm 초과 — 연마/응착 마모 심화 가설",
                "confidence": "높음",
                "evidence": "DINOv2 마모 공간 활성 + Granite TTM 예측 잔차 증가 및 고주파 대역 상승",
            })
            actions = [
                "다음 밀링 패스 진입 전 공구를 즉시 교체/인덱싱하여 가공품 손상을 방지하세요.",
                "현미경 계측으로 플랭크 마모폭(>=110 µm)을 최종 확인하고 공구 수명 이력을 기록하세요.",
            ]
        elif pred == "Used":
            candidates.append({
                "hypothesis": "중간 수명 마모 진행 구간(71~110 µm) 진입 가설",
                "confidence": "중간",
                "evidence": "임베딩 공간상 Sharp와 Dulled 군집의 중간 전이 영역에 위치",
            })
            actions = [
                "예비 공구를 대기시키고 다음 1~2회 가공 패스에서 멀티모달 집중 모니터링을 유지하세요.",
                "Fx/Fy/Fz 고주파 에너지 상승 추세를 추적해 급격한 마모 전이를 조기 감지하세요.",
            ]
        else:
            candidates.append({
                "hypothesis": "절삭날 정상 상태(<71 µm) 유지 — 건강한 가공 조건",
                "confidence": "높음",
                "evidence": "Sharp 프로토타입 근접 및 절삭력 시계열 안정",
            })
            actions = ["표준 CNC 절삭 조건을 유지하고 고속 스크리닝 모드로 효율적 감시를 이어가세요."]
        disclaimer = "Mudestreda는 마모 상태 레이블만 제공하므로 원인 항목은 관측 근거 기반 가설(비인과)입니다."

    summary = (
        f"[{meta['title']}] {len(fm_results)}개 전문 FM 결과를 신뢰도 가중 융합한 결과 "
        f"'{pred_kr}'(확신도 {fused['confidence']*100:.1f}%, 이상점수 {fused['anomaly_score']:.2f})로 진단했습니다."
    )

    llm_used = False
    if llm is not None:
        try:
            parsed, _raw, _lat = llm.generate_json(
                "You are a concise manufacturing AI expert. Write a clear 2-sentence Korean summary of the multimodal diagnosis and uncertainty. Reply ONLY with JSON: {\"summary_kr\": \"...\"}",
                f"Dataset: {meta['title']}\nDiagnosis: {pred_kr} (conf={fused['confidence']:.2%}, anomaly={fused['anomaly_score']:.2f})\nEvidence:\n"
                + "\n".join(evidence),
                max_new_tokens=180,
            )
            if parsed and isinstance(parsed.get("summary_kr"), str) and len(parsed["summary_kr"]) > 10:
                summary = parsed["summary_kr"]
                llm_used = True
        except Exception:
            pass

    return {
        "summary": summary,
        "uncertainty_level": unc_lvl,
        "observed_evidence": evidence,
        "root_cause_candidates": candidates,
        "recommended_actions": actions,
        "causal_disclaimer": disclaimer,
        "llm_used": llm_used,
    }
