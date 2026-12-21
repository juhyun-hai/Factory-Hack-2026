# LACE: Label-Free Disagreement-Aware Online Cascades for Frozen Foundation Models

[![Paper PDF](https://img.shields.io/badge/Paper-main.pdf-b31b1b.svg)](paper/main.pdf)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776ab.svg)](pyproject.toml)
[![Zero FM Fine-Tuning](https://img.shields.io/badge/FM%20Fine--Tuning-0%25%20(Frozen)-009e73.svg)](src/mfg_agent/core/lace.py)

Official codebase, reproducible benchmark scripts, compiled manuscript ([`paper/main.pdf`](paper/main.pdf)), and interactive **Multi-FM Workflow Studio** for **LACE** (*Label-Free Disagreement-Aware Online Cascades for Frozen Foundation Models in Unsupervised Anomaly Detection*).

---

## Agentic Multi-Dataset Fine-Tuning, Per-Sample Weighting (%) & Autonomous LLM Ablation/Retraining

In addition to frozen-FM LACE cascading, this repository implements an end-to-end **Self-Ablating Multi-Dataset Multimodal Agent** ([`dataset_adapters.py`](src/mfg_agent/core/dataset_adapters.py), [`ablation_agent.py`](src/mfg_agent/agents/ablation_agent.py), [`exp_agentic_multidataset_ablation.py`](scripts/exp_agentic_multidataset_ablation.py)) evaluated on **8 completely unseen 3-modal industrial targets** (`ICLR 2025 MulSen-AD`: `button_cell`, `capsule`, `flat_pad`, `nut`, `plastic_cylinder`, `screw`, `solar_panel`, `spring_pad`) using **target normal data only (0 target anomaly labels)**:

1. **Per-Dataset FM Adapter Fine-Tuning (`6 Experts × 4 Datasets × 3 Modalities`)**: Real PyTorch AdamW fine-tuning of `ResidualPatchAdapter + PatchAnomalyDiscriminator` on `MVTec AD` (RGB), `VisA` (RGB), `MulSen-AD Source` (RGB / Thermal IR / 3D Laser, strictly disjoint 7 categories), and `Mudestreda Force Spectrogram` (domain-mismatched source).
2. **Per-Sample Multi-Dataset Weighting (%)**: Computes explicit normalized fusion weights summing to `100%` for every sample and reports the final weight distribution across all datasets/modalities (`13.5%–18.7%` balanced across surviving multi-dataset/multimodal experts; `0.0%` on pruned harmful sources).
3. **Autonomous `Qwen2.5-1.5B-Instruct` LLM Ablation → Pruning → GPU Retraining**: Runs modality-balanced Leave-One-Dataset-Out ablation strictly on normal-only target validation (0% test leakage), prunes negative-transfer `mudestreda_spec` on **8/8 unseen targets**, and retrains a unified adapter strictly on surviving datasets—raising mean target Test I-AUROC from **`92.38% → 95.98%` (`+3.60%p`; up to `+20.00%p` on `solar_panel`)**, beating the strongest single dataset (`VisA-RGB 91.31%`) by **`+4.67%p`**.

<p align="center">
  <img src="results/benchmarks/agentic_ablation_summary.png" width="95%" alt="Agentic Multi-Dataset Ablation, Final Weight Distribution (%), and Per-Target Gain" />
</p>

```bash
# Reproduce Multi-Dataset Adapter Fine-Tuning + Qwen2.5 Autonomous Ablation & Retraining
PYTHONPATH=src .venv/bin/python scripts/exp_agentic_multidataset_ablation.py
```

---

## Core Idea (One Unified Method, Zero Anomaly Labels, Zero FM Fine-Tuning)

Deploying frozen pretrained Foundation Models (FMs) in industrial anomaly detection faces a tight compute–accuracy tradeoff, yet standard supervised cascades cannot be trained when **zero anomaly labels** exist and break under non-stationary streaming drift.

**LACE** ([`src/mfg_agent/core/lace.py`](src/mfg_agent/core/lace.py)) solves this for **any** frozen two-stage detector pair $(f_1 \to f_2)$ with a single three-part procedure:

1. **Self-Supervised Structural Disagreement Estimator $\hat\eta(\psi_1(x))$ (Theorem 1 — Neyman-Pearson Compute Optimality)**  
   Extracts a zero-extra-FM-cost structural signature $\psi_1(x)$ from Stage-1 (spatial patch concentration/entropy/gradients for vision; channel peak ratio/burstiness/high-frequency energy for time series) and estimates $\hat\eta(\psi_1) \approx \mathbb{P}(\hat y_1 \neq \hat y_2 \mid \psi_1)$ strictly from unlabeled $(f_1, f_2)$ decision disagreements—**zero ground-truth anomaly labels**.
2. **Offline 1D Fixed-Sequence Learn-Then-Test (Theorem 2 — Zero-Bonferroni Finite-Sample Guarantee)**  
   Calibrates a single nested threshold $\hat\tau$ on $\hat\eta(\psi_1)$ in fixed order with exact Clopper-Pearson upper confidence bounds, guaranteeing $\mathbb{P}(R(\hat\tau) \le \epsilon) \ge 1 - \delta$ without Bonferroni multiplicity collapse.
3. **Quantile-Space Sparse-Audit Online Control (Theorem 3 — Distribution-Free Drift Robustness)**  
   Under arbitrary non-stationary drift (camera darkening or chronological server drift), audits early exits with small probability $p_0$, forms unbiased Horvitz-Thompson disagreement estimates $\tilde Z_t$, and updates a smooth running deferral quantile $q_{t+1} = \mathrm{clip}(q_t + \gamma(\tilde Z_t - \epsilon), 0, 1)$, guaranteeing $O(T^{-1/2})$ long-run agreement control **without i.i.d. or exchangeability assumptions**.

---

## Headline Empirical Results (5 Heterogeneous Frozen-FM Cascades)

All results are strictly leak-free, zero-fine-tuning, measured on a single NVIDIA RTX 5080 (peak Vision VRAM `1.77 GB`), with uncached wall-clock GPU/sensor timing.

| Cascade Pair (Fixed Frozen Experts — Policy Comparison Only) | Domain & Scale | H1: Disagreement AUROC (`LACE` vs Margin) | H1: Stage-2 Call Reduction vs Margin | H2: Drift Control (Static vs `LACE-Online`) | H3: Real End-to-End Speedup |
|---|---|---:|---:|---|---:|
| **SMD-28 Pair A** (`Z-Score → Granite TTM-r2`) | Time-Series (`1.41M` rows) | **96.67%** vs 83.84% (`p=2e-6`) | **−24.2%p** at ε=1% (`23.0%` vs `47.2%`, 100% pass) | Chrono ε=5%: Static **8.17% (fail)** → **LACE 4.75%** (`81.6%` skipped) | **−68.4%** (`72.4 → 24.2 ms`) |
| **MulSen-AD (ICLR 2025)** (`2D RGB → RGB+IR+3D`) | **3-Modal Cross-Modal** (`2,035` scans, 15 cats) | **94.62%** vs 86.56% (`p=2e-6`) | **−13.6%p** at ε=5% (`17.9%` vs `31.5%`, `82.1%` 3D+IR skipped) | RGB shift (IR+3D inv.) ε=3%: **LACE 0.24%** (`75.2%` skipped) | **−48.7%** (`34.2 → 17.2 ms`) |
| **VisA-12 (ECCV 2022)** (`DINOv2-S 224 → B 448`) | Vision (`10,821` imgs, 12 cats) | **80.96%** vs 78.65% (`p=4e-6`) | **−2.8%p** at ε=1% (`77.1%` vs `79.8%`, vs 2D-Bonf `86.3%`) | Lighting shift ε=3%: **LACE 2.82%** (`44.4%` skipped) | **−22.4%** (`17.0 → 13.4 ms`) |
| **SMD-28 Pair B** (`Granite TTM-r2 → MOMENT-1`) | Time-Series (`1.41M` rows) | **93.02%** vs 90.96% (`p=1e-4`) | −1.2%p at ε=2% (`17.8%` vs `19.0%`, 90% pass) | Chrono ε=5%: **LACE 2.77%** (`85.9%` skipped) | **−72.8%** (`3265 → 901 ms`) |
| **MVTec AD (CVPR 2019)** (`DINOv2-S 224 → B 448`) | Vision (`5,354` imgs, 15 cats) | 89.97% vs **90.86%** *(~40 cal positives)* | 14.6% at ε=5% (`85.4%` skipped, 95% pass) | Lighting shift ε=3%: **LACE 1.86%** (`75.2%` skipped) | **−30.5%** (`15.0 → 10.6 ms`) |

> On **ICLR 2025 MulSen-AD** (15 industrial categories), frozen 3-modal Stage-2 fusion (`RGB 448px + Infrared + 3D Laser .stl`) boosts mean I-AUROC from **88.59%** (RGB Stage-1) to **97.46%** (`p=0.034`, 10/15 categories at `100%`), while **LACE** skips **68%–82%** of expensive 3D+IR inspections.

<p align="center">
  <img src="paper/figures/lace_fig1_h1_dispred_calls.png" width="90%" alt="LACE H1 Disagreement Prediction and Stage-2 Call Savings" />
</p>
<p align="center">
  <img src="paper/figures/lace_fig3_h3_real_latency.png" width="90%" alt="MulSen-AD 3-Modal Complementarity and Real GPU Speedup" />
</p>

---

## Repository Structure

```text
.
├── paper/
│   ├── main.pdf                         # Compiled 7-page 2-column manuscript
│   ├── main.tex                         # LaTeX source (Theorems 1-3 + Proofs + Tables)
│   ├── references.bib                   # BibTeX bibliography
│   └── figures/                         # 300-DPI vector PDF & PNG figures
├── src/mfg_agent/
│   ├── core/
│   │   ├── lace.py                      # Unified LACE algorithm (H1/H2/H3 core)
│   │   ├── dataset_adapters.py          # Per-dataset ResidualPatchAdapter + Discriminator FT & Retraining
│   │   ├── zero_train.py                # Zero-train Mutual Scoring (LNAMD + MSM) & GMM self-calibration
│   │   ├── agreement_cascade.py         # 1D FST-LTT calibration utilities
│   │   └── eb_conditioning.py           # GPU Greedy k-Center Coreset & EB shrinkage
│   ├── models/                          # Frozen FM wrappers (DINOv2, CLIP, Granite TTM, Chronos, BGE, TabICL, Qwen)
│   ├── agents/                          # LangGraph Orchestrator + Qwen2.5 Self-Ablation & Retrain Agent
│   ├── data/                            # Dataset registry & loaders
│   └── api/main.py                      # FastAPI + WebSocket backend for Studio UI
├── scripts/
│   ├── exp_agentic_multidataset_ablation.py # Multi-dataset FT + LLM Per-Sample Weights + Self-Ablation + Retrain
│   ├── exp_lace_vision.py               # LACE Vision Suite (MVTec-15 + VisA-12)
│   ├── exp_lace_mulsen3modal.py         # LACE Cross-Modal Suite (ICLR 2025 MulSen-AD)
│   ├── exp_lace_timeseries.py           # LACE Time-Series Suite (SMD-28 Pair A & B)
│   ├── generate_lace_figures.py         # Reproduces paper/figures/lace_fig*.pdf/.png
│   └── start_studio.sh                  # Launches the interactive Workflow Studio
├── results/benchmarks/                  # Saved JSON metrics for all experiments
├── frontend/                            # React + TypeScript + React Flow + Plotly Studio UI
└── docs/                                # Detailed diagnostic & architecture reports
```

---

## Quick Start & Reproducibility

### 1. Environment Setup
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python --no-deps momentfm huggingface-hub
```

### 2. Download Public Benchmark Datasets (`data/` is gitignored)
- **MVTec AD (15 cats, 5,354 imgs)**: HuggingFace `TheoM55/mvtec_all_objects_split` → `data/mvtec_parquet/`
- **VisA (12 cats, 10,821 imgs)**: `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar` → `data/visa/`
- **MulSen-AD (ICLR 2025, 15 cats, 2,035 RGB+IR+3D scans)**: HuggingFace `orgjy314159/MulSen_AD` (`MulSen_AD_new.zip`) → `data/mulsen_ad/MulSen_AD/`
- **SMD (28 machines × 38 ch, 1.41M rows)**: OmniAnomaly `ServerMachineDataset` → `data/smd/ServerMachineDataset/`

### 3. Reproduce All LACE Experiments & Paper Figures
```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/exp_lace_vision.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/exp_lace_mulsen3modal.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/exp_lace_timeseries.py

# Regenerate figures & compile paper/main.pdf
.venv/bin/python scripts/generate_lace_figures.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### 4. Optional: Launch Interactive Multi-FM Workflow Studio UI
An interactive n8n-style React Flow + Plotly + FastAPI studio for stepping through multimodal FM execution and viewing benchmark dashboards:
```bash
cd frontend && npm install && npm run build && cd ..
./scripts/start_studio.sh
# Open http://127.0.0.1:8000
```

---

## Additional Documentation
- [`paper/main.pdf`](paper/main.pdf) — Complete 7-page LACE manuscript
- [`docs/main_track_diagnostics.md`](docs/main_track_diagnostics.md) — Rigorous protocol audit (Pixel-AUPRO, VUS-PR, C-MAPSS RevIN negative finding)
- [`docs/large_scale_benchmarks.md`](docs/large_scale_benchmarks.md) — Full per-category benchmark tables
- [`docs/architecture.md`](docs/architecture.md) — Interactive Workflow Studio architecture
