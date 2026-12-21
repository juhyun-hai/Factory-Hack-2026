"""FastAPI + WebSocket backend serving the Multi-Dataset 5-FM LangGraph Orchestrator & Studio UI."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mfg_agent.agents.multi_orchestrator import MultiFMOrchestrator
from mfg_agent.agents.orchestrator import ExecutionController
from mfg_agent.agents.run_store import RunStore
from mfg_agent.agents.schemas import (
    ExecutionPolicy,
    TASK_CATALOG,
    TaskType,
    WorkflowRunRecord,
)
from mfg_agent.config import BENCHMARK_DIR, DATA_DIR, MUDESTREDA_EXTRACTED_DIR, PROJECT_ROOT
from mfg_agent.data.datasets_registry import MultiDatasetRegistry
from mfg_agent.models.llm_qwen import QwenReasoningLLM
from mfg_agent.models.log_bge import LogBGETool
from mfg_agent.models.tabular_tabicl import TabularTabICLTool
from mfg_agent.models.ts_chronos import TimeSeriesChronosTool
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool
from mfg_agent.models.vision_clip import VisionCLIPTool
from mfg_agent.models.vision_dinov2 import VisionDINOv2Tool


class StartRunRequest(BaseModel):
    dataset_id: str = "mudestreda"
    sample_id: str
    task_type: TaskType = TaskType.TOOL_WEAR_SCREENING
    policy: ExecutionPolicy = ExecutionPolicy.AGENT_ADAPTIVE
    step_mode: bool = False
    use_llm_reasoning: bool = True


class ControlRunRequest(BaseModel):
    action: str  # step | pause | resume | cancel


class StudioRuntime:
    def __init__(self) -> None:
        self.registry: MultiDatasetRegistry | None = None
        self.vision_dinov2: VisionDINOv2Tool | None = None
        self.vision_clip: VisionCLIPTool | None = None
        self.ts_ttm: TimeSeriesGraniteTTMTool | None = None
        self.ts_chronos: TimeSeriesChronosTool | None = None
        self.log_bge: LogBGETool | None = None
        self.tabular_tabicl: TabularTabICLTool | None = None
        self.llm: QwenReasoningLLM | None = None
        self.orchestrator: MultiFMOrchestrator | None = None
        self.run_store = RunStore()

        self.active_runs: dict[str, WorkflowRunRecord] = {}
        self.controllers: dict[str, ExecutionController] = {}
        self.tasks: dict[str, asyncio.Task[Any]] = {}
        self.subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}

    def initialize(self) -> None:
        self.registry = MultiDatasetRegistry()
        self.vision_dinov2 = VisionDINOv2Tool()
        self.vision_clip = VisionCLIPTool()
        self.ts_ttm = TimeSeriesGraniteTTMTool()
        self.ts_chronos = TimeSeriesChronosTool()
        self.log_bge = LogBGETool()
        self.tabular_tabicl = TabularTabICLTool()
        self.llm = QwenReasoningLLM()

        # Preload lightweight FMs at startup (total ~1.3 GB VRAM — safe & blazing fast!)
        self.vision_dinov2.load()
        self.vision_clip.load()
        self.ts_ttm.load()
        self.ts_chronos.load()
        self.log_bge.load()
        self.tabular_tabicl.fit_ai4i_context(self.registry.ai4i.df)

        u_th, a_th = 0.60, 0.50
        bench_file = BENCHMARK_DIR / "phase1_benchmark.json"
        if bench_file.exists():
            try:
                tuned = json.loads(bench_file.read_text(encoding="utf-8")).get("tuned_thresholds")
                if tuned:
                    u_th = float(tuned.get("uncertainty_threshold", u_th))
                    a_th = float(tuned.get("anomaly_threshold", a_th))
            except Exception:
                pass

        self.orchestrator = MultiFMOrchestrator(
            registry=self.registry,
            vision_dinov2=self.vision_dinov2,
            vision_clip=self.vision_clip,
            ts_ttm=self.ts_ttm,
            ts_chronos=self.ts_chronos,
            log_bge=self.log_bge,
            tabular_tabicl=self.tabular_tabicl,
            llm=self.llm,
            run_store=self.run_store,
            escalation_uncertainty_threshold=u_th,
            escalation_anomaly_threshold=a_th,
        )
        self.orchestrator.initialize_indices()

    def broadcast(self, record: WorkflowRunRecord, active_node_id: str | None) -> None:
        msg = {
            "type": "state_snapshot",
            "active_node_id": active_node_id,
            "run": record.model_dump(mode="json"),
        }
        for q in self.subscribers.get(record.run_id, []):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass


runtime = StudioRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.initialize()
    yield


app = FastAPI(
    title="MfgAgent Multi-FM Interactive Workflow Studio API",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount media folders for Mudestreda & MVTec metal_nut
_ds_orig = MUDESTREDA_EXTRACTED_DIR / "dataset_original"
if _ds_orig.exists():
    app.mount("/media", StaticFiles(directory=str(_ds_orig)), name="media_mudestreda")

_mvtec_imgs = DATA_DIR / "mvtec_metal_nut" / "images"
if _mvtec_imgs.exists():
    app.mount("/media_mvtec", StaticFiles(directory=str(_mvtec_imgs)), name="media_mvtec")


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    assert runtime.registry and runtime.vision_dinov2 and runtime.ts_ttm
    return {
        "status": "ok",
        "datasets": runtime.registry.list_datasets(),
        "models": get_models(),
    }


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    assert (
        runtime.vision_dinov2
        and runtime.vision_clip
        and runtime.ts_ttm
        and runtime.ts_chronos
        and runtime.log_bge
        and runtime.llm
    )
    return {
        "vision_dinov2": runtime.vision_dinov2.info().model_dump(),
        "vision_clip": runtime.vision_clip.info().model_dump(),
        "ts_ttm": runtime.ts_ttm.info().model_dump(),
        "ts_chronos": runtime.ts_chronos.info().model_dump(),
        "log_bge": runtime.log_bge.info().model_dump(),
        "reasoning_llm": runtime.llm.info().model_dump(),
    }


@app.get("/api/datasets")
def get_datasets() -> list[dict[str, Any]]:
    assert runtime.registry is not None
    return runtime.registry.list_datasets()


@app.get("/api/presets")
def get_presets() -> list[dict[str, Any]]:
    assert runtime.orchestrator is not None
    return runtime.orchestrator.resolve_presets()


@app.get("/api/tasks")
def get_tasks() -> list[dict[str, Any]]:
    return [spec.model_dump() for spec in TASK_CATALOG.values()]


@app.get("/api/datasets/{dataset_id}/samples")
def get_dataset_samples(dataset_id: str, split: str = "test") -> dict[str, Any]:
    assert runtime.registry is not None
    try:
        items = runtime.registry.list_samples(dataset_id, split=split)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"dataset_id": dataset_id, "split": split, "total": len(items), "samples": items}


@app.post("/api/runs")
async def start_run(req: StartRunRequest) -> dict[str, Any]:
    assert runtime.orchestrator is not None
    try:
        record = runtime.orchestrator.create_initial_record(
            dataset_id=req.dataset_id,
            sample_id=req.sample_id,
            task_type=req.task_type,
            policy=req.policy,
            step_mode=req.step_mode,
            use_llm_reasoning=req.use_llm_reasoning,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    controller = ExecutionController(step_mode=req.step_mode)
    runtime.active_runs[record.run_id] = record
    runtime.controllers[record.run_id] = controller
    runtime.subscribers.setdefault(record.run_id, [])

    async def _runner() -> None:
        assert runtime.orchestrator is not None
        try:
            await asyncio.sleep(0.15)
            await runtime.orchestrator.execute_run(
                record=record,
                controller=controller,
                emit_callback=runtime.broadcast,
                save_to_disk=True,
            )
        finally:
            runtime.controllers.pop(record.run_id, None)

    runtime.tasks[record.run_id] = asyncio.create_task(_runner())
    return {"run_id": record.run_id, "run": record.model_dump(mode="json")}


@app.get("/api/runs")
def list_runs(limit: int = 50) -> list[dict[str, Any]]:
    return runtime.run_store.list_runs(limit=limit)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    if run_id in runtime.active_runs:
        return runtime.active_runs[run_id].model_dump(mode="json")
    rec = runtime.run_store.load(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return rec.model_dump(mode="json")


@app.post("/api/runs/{run_id}/control")
def control_run(run_id: str, req: ControlRunRequest) -> dict[str, Any]:
    ctrl = runtime.controllers.get(run_id)
    record = runtime.active_runs.get(run_id)
    if ctrl is None or record is None:
        raise HTTPException(status_code=404, detail=f"No active run '{run_id}'")

    action = req.action.lower()
    if action == "step":
        ctrl.step()
    elif action == "pause":
        ctrl.pause()
        record.status = "paused"
        runtime.broadcast(record, None)
    elif action == "resume":
        ctrl.resume()
        record.status = "running"
        runtime.broadcast(record, None)
    elif action == "cancel":
        ctrl.cancel()
    else:
        raise HTTPException(status_code=400, detail=f"Unknown control action '{req.action}'")
    return {"status": record.status, "run_id": run_id, "action": action}


@app.get("/api/benchmarks/latest")
def get_latest_benchmark() -> dict[str, Any]:
    path = BENCHMARK_DIR / "phase1_benchmark.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/benchmarks/revision")
def get_revision_benchmark() -> dict[str, Any]:
    path = BENCHMARK_DIR / "revision_ablation_report.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/benchmarks/iclr")
def get_iclr_benchmark() -> dict[str, Any]:
    path = BENCHMARK_DIR / "iclr_benchmark_report.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/benchmarks/conference")
def get_conference_benchmark() -> dict[str, Any]:
    path = BENCHMARK_DIR / "conference_benchmarks_report.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/benchmarks/large_scale")
def get_large_scale_benchmark() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, fname in [
        ("mvtec15", "large_mvtec15_report.json"),
        ("visa12", "large_visa12_report.json"),
        ("timeseries", "large_timeseries_report.json"),
        ("diag1_smd", "diag1_smd_rigorous.json"),
        ("diag2_vision", "diag2_vision_rigorous.json"),
        ("diag3_cmapss", "diag3_cmapss_rigorous.json"),
        ("paper_vision_sota", "paper_vision_sota_ltt.json"),
        ("paper_smd_moment", "paper_smd_moment_ltt.json"),
        ("lace_vision", "lace_vision_results.json"),
        ("lace_timeseries", "lace_timeseries_results.json"),
        ("lace_mulsen3modal", "lace_mulsen3modal_results.json"),
        ("agentic_ablation", "agentic_multidataset_ablation_results.json"),
    ]:
        p = BENCHMARK_DIR / fname
        if p.exists():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                out[key] = {}
        else:
            out[key] = {}
    return out


@app.get("/api/benchmarks/agentic_ablation")
def get_agentic_ablation_benchmark() -> dict[str, Any]:
    path = BENCHMARK_DIR / "agentic_multidataset_ablation_results.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.websocket("/ws/runs/{run_id}")
async def ws_run_stream(websocket: WebSocket, run_id: str) -> None:
    await websocket.accept()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
    runtime.subscribers.setdefault(run_id, []).append(queue)
    try:
        rec = runtime.active_runs.get(run_id) or runtime.run_store.load(run_id)
        if rec is not None:
            await websocket.send_json(
                {"type": "state_snapshot", "active_node_id": None, "run": rec.model_dump(mode="json")}
            )
            if rec.status in ("completed", "error"):
                return
        while True:
            msg = await queue.get()
            await websocket.send_json(msg)
            if msg.get("run", {}).get("status") in ("completed", "error"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        subs = runtime.subscribers.get(run_id, [])
        if queue in subs:
            subs.remove(queue)


_frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if _frontend_dist.exists():
    _assets_dir = _frontend_dist / "assets"
    if _assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="frontend_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        target = _frontend_dist / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(_frontend_dist / "index.html"))
