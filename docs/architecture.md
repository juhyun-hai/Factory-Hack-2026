# System Architecture: Agentic Adaptive Manufacturing Intelligence (Phase 1 PoC)

## 1. High-Level Architecture

The system strictly separates **independent, frozen pretrained Foundation Models (FM Tools)** from the **Task-aware Multi-Agent Orchestration Layer (LangGraph)** and exposes real-time state streaming and step-level execution control to an **n8n-style Interactive Workflow Studio UI (React + TypeScript + React Flow + Plotly)**.

```mermaid
flowchart LR
    UI["n8n-style Workflow Studio UI<br/>React Flow + Plotly + Inspector"] <-->|"REST + WebSocket<br/>(Run / Step / Pause / Resume / Replay)"| API["FastAPI Backend<br/>StudioRuntime + ExecutionController"]
    API --> ORCH["Orchestrator Agent<br/>(LangGraph StateGraph)"]

    DATA["Dataset Loader<br/>Mudestreda (Zenodo 8238653)<br/>Tool-based Split T1-T8 / T9 / T10"] --> ORCH
    ORCH --> PLAN["Task Planning Agent<br/>(Task -> Modalities, FMs, Outputs, Escalation)"]

    PLAN -->|"Visual / Screening / Full"| VFM["Vision FM Tool (Frozen)<br/>facebook/dinov2-base<br/>(CLS + 16x16 Spatial Patches)"]
    PLAN -->|"Sensor / Full"| TFM["Time-Series FM Tool (Frozen)<br/>ibm-granite/granite-timeseries-ttm-r2<br/>(512->96 Forecast + Backbone Emb)"]
    VFM -.->|"Adaptive Escalation Gate<br/>(H >= th_u OR anomaly >= th_a)"| TFM

    VFM --> FUSE["Multimodal Fusion<br/>(Uncertainty-Weighted / Fixed / Pass-through)"]
    TFM --> FUSE
    FUSE --> REASON["Reasoning Agent<br/>Qwen/Qwen2.5-1.5B-Instruct<br/>(Evidence vs Causal Hypotheses + Actions)"]
    REASON --> RES["Task Result & RunStore<br/>(results/runs/*.json)"]
    RES --> API
```

---

## 2. Core Design Principles Implemented

1. **No FM Fine-Tuning in Phase 1**:
   - `facebook/dinov2-base` (Apache-2.0) and `ibm-granite/granite-timeseries-ttm-r2` (Apache-2.0) are loaded with **100% frozen pretrained weights** (`requires_grad_(False)`).
   - Lightweight auxiliary readout heads (L2 `LogisticRegression` + Sharp-centroid cosine anomaly scorer) are fitted **strictly on Train tools T1–T8** using frozen FM representations, with regularization `C` tuned on Validation tool T9 and **Test tool T10 strictly held out**.
2. **No Learned Cross-Modal Alignment**:
   - Vision and Time-Series modalities are processed independently by their respective FMs.
   - Sample-level linkage (`T{tool}R{ride}B{blade}`) connects each RGB microscope image with its synchronized Fx/Fy/Fz cutting-force profiles.
   - Structured outputs (`predicted_class`, `class_probabilities`, `uncertainty_entropy`, `anomaly_score`, `spatial_features`, `forecast_metrics`, `temporal_patterns`, `feature_attribution`) are fused at the decision/evidence level by the Agent layer.
3. **FM-as-Tool Separation**:
   - All FMs implement `FoundationModelTool` (`load()`, `info()`, `infer(FMRequest) -> FMResult`) in [base.py](file:///home/juhyun/projects/Factory%20Hack%202026/src/mfg_agent/models/base.py).
4. **Honest Evidence vs. Causal Hypotheses**:
   - Because Mudestreda provides wear-state labels (`Sharp`, `Used`, `Dulled`) without ground-truth root-cause labels, the Reasoning Agent explicitly separates **Observed Multimodal Evidence** from **Candidate Root Causes (Hypotheses)** and attaches an explicit causal disclaimer.

---

## 3. Agent Role Specifications (Phase 1)

| Agent / Node | Module | Responsibility | Key Inputs | Key Outputs |
|---|---|---|---|---|
| **Dataset Loader** | `data/mudestreda.py` | Loads paired multimodal sample (`T{t}R{r}B{b}`) and converts border-free Fx/Fy/Fz spectrograms into 608×6 temporal profiles | `sample_id` | RGB image path/URL, 608×6 force profiles, tool/ride/blade metadata |
| **Orchestrator Agent** | `agents/orchestrator.py` | Manages LangGraph `StateGraph`, enforces real `ExecutionController` Step/Pause/Resume gates, routes conditional escalation, streams WebSocket snapshots, persists runs | `sample_id`, `task_type`, `policy`, `step_mode` | Full `WorkflowRunRecord`, live `WorkflowEvent` stream |
| **Task Planning Agent** | `agents/planner.py` | Maps manufacturing Task & Policy to active/skipped FMs, requested FM outputs, fusion strategy, and adaptive escalation bounds | `TaskType`, `ExecutionPolicy` | `ExecutionPlan` (`selected_fms`, `skipped_fms`, `conditional_escalation`, rationale) |
| **Vision FM Tool** | `models/vision_dinov2.py` | Runs frozen `facebook/dinov2-base`; computes 1536-d embedding, 16×16 spatial patch salience, wear probabilities, entropy, Sharp-prototype anomaly | `FMRequest` (RGB tool image) | `FMResult` + Plotly heatmap & probability payloads |
| **Time-Series FM Tool** | `models/ts_granite_ttm.py` | Runs frozen `ibm-granite/granite-timeseries-ttm-r2` (512→96); computes zero-shot forecast, per-channel RMSE residuals, backbone embeddings, wear probabilities | `FMRequest` (608×6 temporal profiles) | `FMResult` + Plotly forecast vs actual & RMSE payloads |
| **Multimodal Fusion** | `agents/orchestrator.py` | Fuses active FM posteriors via entropy-based uncertainty weighting (`w_m ∝ (1 - H_m)^1.5`), equal weights (Baseline C), or single-FM pass-through | Active `FMResult`(s) | Fused class/probabilities/anomaly, modality weights, cross-modal agreement |
| **Reasoning Agent** | `agents/reasoning.py` | Synthesizes observed evidence, non-causal root-cause hypotheses, uncertainty interpretation, and countermeasures using `Qwen/Qwen2.5-1.5B-Instruct` | Fused state + FM outputs + process context | Structured diagnosis, evidence bullets, candidate causes, actions |
| **Task Result** | `agents/orchestrator.py` | Finalizes diagnosis, checks GT match when available, records total latency & FM calls, persists JSON trace | Reasoning output + run telemetry | Persisted `results/runs/{run_id}.json` |

---

## 4. Standardized FM Interface (`FMRequest` / `FMResult`)

Every Foundation Model wrapper conforms to:
- **Input (`FMRequest`)**: `sample_id`, `requested_outputs` (`embedding`, `spatial_features`, `forecast`, `temporal_patterns`, `classification`, `anomaly_score`, `uncertainty`, `feature_attribution`), `payload`, `metadata`.
- **Output (`FMResult`)**:
  - Provenance: `model_name`, `model_id`, `license`, `modality`, `device`, `latency_ms`, `fine_tuned=False`, `auxiliary_probe_info`, `raw_command`.
  - Decision/Uncertainty: `predicted_class`, `class_probabilities`, `confidence`, `uncertainty_entropy`, `anomaly_score`.
  - Rich Representations: `embedding_dim`, `embedding_norm`, `embedding_preview`, `spatial_features`, `temporal_patterns`, `forecast_metrics`, `feature_attribution`.
  - UI Visualization Payload: `visualization_data` (consumed directly by Plotly charts in the right-side Inspector panel).

---

## 5. Interactive Workflow Studio Architecture

- **Frontend (`frontend/`)**: React 18 + TypeScript + `@xyflow/react` (React Flow v12) + `plotly.js-dist-min` + `lucide-react`.
- **Real Step/Pause/Resume Control**:
  - Each LangGraph node awaits `ExecutionController.wait_before_node()` before running.
  - In `step_mode=True`, the backend emits `node_waiting`, marks the node `waiting_step` on the canvas, and suspends coroutine execution until `POST /api/runs/{run_id}/control` receives `{"action": "step"}` or `{"action": "resume"}`.
  - Skipped FMs are never invoked and are rendered dimmed/dashed (`status: skipped`) with skipped edges hidden/muted.
- **Replay & History Comparison**:
  - Every run saves its complete `WorkflowRunRecord` + ordered `WorkflowEvent[]` to `results/runs/*.json`.
  - Users can replay any run's timeline on the canvas or select multiple historical runs for side-by-side comparison alongside the Phase 1 benchmark results.
