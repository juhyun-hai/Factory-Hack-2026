# Phase 1 PoC Report: Agentic Adaptive Manufacturing Intelligence

## 1. Execution Environment & Hardware

- **OS / CPU**: Ubuntu 24.04 Linux (`6.14.0-33-generic`), Intel Core i7-14700KF (28 threads), 62 GiB RAM
- **GPU**: NVIDIA GeForce RTX 5080 (16 GiB VRAM; ~11.6 GiB available alongside an external process), CUDA 13.2
- **Runtime**: Python 3.11.15 (`.venv` managed via `uv`), PyTorch `2.15.0+cu132`, Transformers `4.57.6`, `granite-tsfm 0.3.1`, LangGraph `1.2.25`, FastAPI `0.165.0`, Node.js `v24.15.0`, React 18 + TypeScript + `@xyflow/react` + `plotly.js-dist-min`.

---

## 2. Public Multimodal Manufacturing Dataset Investigation & Selection

### 2.1 Candidate Comparison

| Criterion | Mudestreda (Zenodo 8238653) — **SELECTED** | Future Factories (arXiv:2502.05020) | KIT CNC Milling (DOI: 10.35097/hvvwn1kfwf7qt48z) | NSF DED Multimodal (Zenodo 21285367) |
|---|---|---|---|---|
| **Direct Public Download** | Yes (open Zenodo API, no login) | No (multi-part Kaggle archives; unauthenticated curl → 404) | Yes (open RADAR4KIT tar) | Yes (open Zenodo API) |
| **License** | GPL-3.0-or-later | CC BY-SA 4.0 | CC BY 4.0 | CC BY 4.0 |
| **Size** | 223 MB (`dataset_original.zip`) | Multi-GB across 3+ Kaggle splits | 44.6 GB single `.tar` | 636.6 MB |
| **Modalities** | RGB microscope tool image + 3-axis (Fx/Fy/Fz) force spectrograms | PLC 36-ch analog time-series + cameras + text logs | CNC controller JSON + external force/accel `.mat` (no vision) | Thermal video + SEM + height maps |
| **Instance-Level Linkage** | Yes (`T{tool}R{ride}B{blade}`) | Yes (synchronized cycles) | Yes (per trial, sensor-only) | Yes (spatial coordinate window) |
| **Ground-Truth Labels** | Tool wear states (`Sharp`, `Used`, `Dulled`) + per-blade visual labels | Assembly anomalies / missing parts | Milling anomaly types | Geometry regression targets |
| **Zero-Leakage Split** | Official Tool-based split (`T1–T8` / `T9` / `T10`) | Cycle-based | Trial-based | Track-based |
| **Phase 1 Suitability** | **Optimal** (compact, paired vision+force, unseen-tool split) | Phase 2 candidate (requires Kaggle API) | Phase 2 sensor-scaling candidate | Phase 2 additive-mfg candidate |

### 2.2 Downloaded Mudestreda Dataset Verification

- **Location**: `data/mudestreda/raw/` (`dataset_original.zip` 223 MB, `labels_original.zip` 4.7 KB, `README.md`), extracted to `data/mudestreda/extracted/` after passing `unzip -t` integrity checks.
- **Total Samples**: **512 paired multimodal observations** across 10 shaft milling tools (`T1`–`T10`), 10–15 rides per tool, 4 blades per ride (`T{t}R{r}B{b}`):
  - `tool/`: 512 RGB `.jpg` microscope images (`1550 × 500`)
  - `spec_x/`, `spec_y/`, `spec_z/`: 512 border-free RGBA `.png` force spectrograms (`495 × 368`) derived from 10 kHz Kistler 9257B Fx/Fy/Fz dynamometer recordings
- **Leakage-Free Tool-Based Split (`labels_original/tool_distribution/`)**:
  - **Train (`T1–T8`)**: 404 samples (`Sharp`: 148, `Used`: 124, `Dulled`: 132) — 59 samples have `image_label != tool_label`
  - **Validation (`T9`)**: 52 samples (`Sharp`: 20, `Used`: 24, `Dulled`: 8) — 5 samples have `image_label != tool_label`
  - **Test (`T10`, strictly unseen tool)**: 56 samples (`Sharp`: 24, `Used`: 20, `Dulled`: 12) — 7 samples have `image_label != tool_label`
- **Important Data Representation Transparency Note**:
  - Mudestreda stores its 10 kHz force signals as border-free colormap spectrograms (`368 freq × 495 time`). To evaluate a real Time-Series Foundation Model without misrepresenting spectrograms as raw waveforms, our loader (`src/mfg_agent/data/mudestreda.py`) deterministically extracts **6 synchronized temporal channels** using monotonic perceptual luminance (`0.2126R + 0.7152G + 0.0722B`): total spectral energy (`Fx/Fy/Fz`) and upper-half high-frequency energy ratio (`Fx/Fy/Fz`), resampled to length `608` (`512` context + `96` future target horizon for IBM Granite TTM-r2).

---

## 3. Selected Pretrained Foundation Models (Zero FM Fine-Tuning)

All three Foundation Models are open, non-gated, **Apache-2.0 licensed**, loaded directly from Hugging Face, and executed with **100% frozen pretrained weights**:

| Modality | Model ID | License | Params | Extracted Outputs Used by Agents | Auxiliary Readout (Explicitly Recorded) |
|---|---|---|---|---|---|
| **Vision FM** | `facebook/dinov2-base` | Apache-2.0 | 86.6M (frozen) | 1536-d CLS+PatchMean embedding, 16×16 spatial patch salience heatmap, quadrant concentration, Sharp-prototype cosine distance | L2 `LogisticRegression` (`C=0.5`, tuned on Val T9) fit **only on Train T1–T8 frozen embeddings** |
| **Time-Series FM** | `ibm-granite/granite-timeseries-ttm-r2` (`main`, 512→96) | Apache-2.0 | ~0.8M (frozen) | Zero-shot 96-step multivariate forecast, per-channel forecast RMSE residuals, frozen backbone hidden states `(6, 8, 192)`, pass drift & HF ratio | L2 `LogisticRegression` (`C=0.005`, tuned on Val T9) fit **only on Train T1–T8 frozen TTM embeddings + residuals + raw scale anchors** |
| **Reasoning LLM** | `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 | 1.54B (bf16, frozen) | Structured JSON synthesis of observed evidence, non-causal root-cause hypotheses, uncertainty qualification, and maintenance countermeasures | None (zero-shot instruction following) |

---

## 4. Quantitative Comparative Results (Unseen Tool T10, n = 56)

All configurations were evaluated on the exact same held-out unseen tool **T10 (`n = 56`)** under identical preprocessing. Adaptive escalation thresholds (`uncertainty_threshold = 0.60`, `anomaly_threshold = 0.50`) were tuned **strictly on Validation Tool T9 (`n = 52`)** prior to evaluating T10.

| Configuration | Accuracy | Macro F1 | Sharp F1 | Used F1 | Dulled F1 | Dulled AUROC | Avg FM Calls | Total FM Calls | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline A: Vision FM Only (`DINOv2-base`)** | 75.0% (42/56) | 72.05% | 0.863 | 0.571 | 0.727 | 0.956 | 1.00 | 56 | 45.4 ms |
| **Baseline B: Time-Series FM Only (`Granite TTM-r2`)** | 60.7% (34/56) | 55.26% | 0.808 | 0.450 | 0.400 | 0.835 | 1.00 | 56 | 32.2 ms |
| **Baseline C: Fixed Multimodal Fusion (0.5 / 0.5)** | 82.1% (46/56) | 79.58% | 0.941 | 0.688 | 0.759 | 0.945 | 2.00 | 112 | 52.2 ms |
| **Experiment D: Agent Adaptive Screening** | **83.9% (47/56)** | **81.70%** | **0.941** | **0.710** | **0.800** | **0.966** | **1.48** | **83 (-25.9%)** | **48.8 ms** |
| **Experiment D2: Agent Uncertainty-Weighted Fusion** | **83.9% (47/56)** | **81.70%** | **0.941** | **0.710** | **0.800** | **0.966** | 2.00 | 112 | 52.2 ms |

*(See `results/benchmarks/phase1_benchmark.json` and `results/benchmarks/phase1_comparison.png` for raw numbers and plots.)*

### Key Quantitative Takeaways

1. **Strong Multimodal Synergy Even Without FM Fine-Tuning**:
   - Combining frozen DINOv2 (75.0% acc) and frozen Granite TTM-r2 (60.7% acc) raised unseen-tool accuracy by **+8.9 percentage points** (to **83.9%**) and Macro-F1 by **+9.65 points** (to **81.70%**).
2. **Uncertainty-Weighted Fusion Outperforms Fixed 0.5/0.5 Fusion on Critical Failures**:
   - Fixed 0.5/0.5 fusion missed 1 critical `Dulled` sample (11/12 recall, AUROC 0.945) because a high-entropy TS prediction diluted a high-confidence Vision prediction.
   - Entropy-weighted Agent Fusion achieved **100% recall on `Sharp` (24/24)** and **100% recall on critical `Dulled` (12/12)** with **Dulled AUROC = 0.966**.
3. **Adaptive Escalation Delivers Same Peak Accuracy at 25.9% Fewer Total FM Calls**:
   - On `tool_wear_screening`, the Orchestrator called Time-Series FM on only **48.2% (27/56)** of samples (1.48 avg FM calls vs 2.00 for Fixed Fusion), skipping TS FM on confident normal passes while achieving identical **83.9% accuracy / 0.966 AUROC**.
4. **Task-Aware Routing Verified Across All 6 Tasks**:
   - `visual_flank_inspection` → invoked `vision_fm` only (`ts_fm` skipped).
   - `sensor_drift_monitoring` → invoked `ts_fm` only (`vision_fm` skipped).
   - `tool_wear_screening` → dynamically skipped `ts_fm` on confident `T10R1B1` (`Sharp`, `conf=99.8%`) and escalated to `ts_fm` on ambiguous `T10R7B1`.
   - `root_cause_analysis` & `countermeasure_recommendation` → invoked both FMs + Uncertainty-Weighted Fusion + Qwen2.5-1.5B-Instruct synthesis.

---

## 5. Success Cases, Failure Cases & Honest Limitations

### 5.1 Concrete Success Cases (Unseen Tool T10)

- **Multimodal Rescue of Vision False Alarms (`T10R1B2`, `T10R1B4`, GT = `Sharp`)**:
  - Vision FM alone falsely flagged both early-ride blades as `Dulled` (`conf=0.94` / `0.87`, high anomaly).
  - Because Vision's anomaly score exceeded the escalation bound (`0.50`), **Experiment D escalated to Granite TTM-r2**, which measured nominal cutting force (`Sharp`, `conf=0.99` / `0.97`, ultra-low entropy). Uncertainty-weighted fusion **corrected both false alarms to `Sharp`**.
- **Adaptive Compute Savings (`T10R2B2`, `T10R6B3`, `T10R6B4`, `T10R7B2`)**:
  - Vision FM was confident and low-anomaly; Experiment D exited early (`esc=False`), avoiding both extra TS compute and TS FM's `Used`/`Sharp` confusion.

### 5.2 Failure Case Analysis (9/56 Errors in Experiment D)

Remarkably, **100% of Experiment D's 9 errors occur on the transitional middle class `Used`** (`Sharp`: 24/24, `Dulled`: 12/12):
1. **Blade-vs-Tool Label Divergence (5 of 9 errors: `T10R7B1`, `T10R7B3`, `T10R7B4`, `T10R8B3`, `T10R11B4`)**:
   - On these 5 samples, the dataset's per-blade optical label (`blade_image_label`) literally differs from the overall 4-blade tool state (`tool_label`) — e.g., `T10R7B3` and `T10R7B4` have `blade=Sharp` while `tool=Used`, and `T10R11B4` has `blade=Dulled` while `tool=Used`. Inspecting a single blade photo cannot uniquely resolve whole-tool ride wear without aggregating across blades `B1–B4` or prior ride history.
2. **Un-calibrated Probe Over-Confidence (`T10R11B3`)**:
   - On `T10R11B3` (`GT=Used`), high-dimensional LogisticRegression on frozen DINOv2 produced `Dulled (conf=1.00)` while Granite TTM correctly predicted `Used (conf=0.56)`. Over-confident linear-probe entropy caused Vision to dominate fusion. Adding **post-hoc Temperature Scaling** on Validation T9 will directly improve cross-modal weighting.

### 5.3 Honest Limitations of Phase 1

- **Dataset Limitations**:
  - Mudestreda contains only 512 original samples across 10 tools and pre-converts raw 10 kHz force waveforms into spectrograms (losing phase information and exact physical Newton units).
  - No ground-truth root-cause or countermeasure-effect labels exist; therefore root-cause outputs are strictly **evidence-grounded hypotheses**, not validated causal diagnoses.
- **Model Limitations**:
  - Frozen general-domain DINOv2 is sensitive to lighting/glare artifacts on metallic tool edges (explaining `T10R1B2`/`T10R1B4` false alarms).
  - Frozen Granite TTM-r2 uses internal RevIN instance normalization optimized for forecasting shape rather than absolute amplitude; raw scale anchors had to be concatenated for wear progression tracking.
  - Local `Qwen2.5-1.5B-Instruct` adds ~4–5 s latency per LLM reasoning step and requires concise JSON formatting constraints to avoid truncation.
- **Fine-Tuning Necessity Assessment**:
  - Phase 1 proves frozen FMs + Agentic Orchestration already reach **83.9% unseen-tool accuracy** and **0.966 Dulled AUROC**.
  - However, resolving transitional `Used` boundary ambiguity (`Used F1 = 0.710`), metallic glare invariance, and raw high-frequency vibration/force dynamics clearly justifies **Phase 3 Manufacturing Domain Adaptation (LoRA / lightweight adapter fine-tuning on multi-dataset corpora)** once multi-dataset ingestion (Phase 2) is in place.

---

## 6. Post-Phase 1 Expansion Roadmap (Phases 2–5)

1. **Phase 2 — Multi-Dataset Standardization & Cross-Process Evaluation**:
   - Integrate **Future Factories Multimodal Dataset** (assembly line PLC 36-ch raw time-series + cameras + cycle logs via Kaggle API) and **KIT CNC Milling** (44.6 GB raw 500 Hz controller JSON + external force/accel `.mat`) plus maintenance log datasets.
   - Maintain strict separation between *Instance-level Multimodal Fusion* (synchronized same-process streams) and *Dataset-level Integration* (cross-process pretraining/retrieval).
2. **Phase 3 — Manufacturing Domain Adaptation**:
   - Apply parameter-efficient adaptation (LoRA/adapters for Vision FM on industrial surface/tool datasets; domain-continued pretraining for Time-Series FM on multi-machine vibration/force streams) with temperature-calibrated uncertainty heads.
3. **Phase 4 — Retrieval Agent & Adaptation Agent**:
   - **Retrieval Agent**: Embeds new process metadata + sample statistics into a process-signature vector store, retrieves nearest historical manufacturing processes, and estimates transferability score (MMD / domain shift distance).
   - **Adaptation Agent**: Automatically selects zero-shot vs few-shot adapter fine-tuning based on label budget and transferability, benchmarks before/after adaptation on held-out runs, and registers versioned FM adapters in a model registry.
4. **Phase 5 — Integrated MVP & Countermeasure Simulation**:
   - Add a **Countermeasure / Simulation Agent** backed by physics-informed wear progression models or sequential ride-level RUL estimators to predict post-action quality and remaining tool life, exposed inside the n8n Workflow Studio UI with visual node editing.
