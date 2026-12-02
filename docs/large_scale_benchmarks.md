# Large-Scale AI-Conference Benchmark Evaluation Report

> **Strict Experimental Protocol**: All pretrained Foundation Models (`facebook/dinov2-base`, `google/siglip2-base-patch16-224`, `ibm-granite/granite-timeseries-ttm-r2`, `jingang/TabICL-clf`) are kept **100% frozen (`requires_grad=False`, zero FM fine-tuning)**. Zero test-set leakage; all normalizers, clusterings, coreset memory banks, and auxiliary linear probes are fit **strictly on official training splits**. Every reported number is directly measured on NVIDIA RTX 5080 and saved in `results/benchmarks/`.

---

## 1. Executive Scale Summary (6 Public Industrial Benchmarks)

| # | Official Conference Benchmark | Venue Standard | Domain / Modality | Official Full Scale | Frozen FM(s) | Baseline | **Ours (Zero FM Fine-Tuning)** | Statistical Test |
|---|---|---|---|---|---|---|---|---|
| 1 | **MVTec AD (ALL 15 Categories)** | CVPR 2019 | Industrial Visual AD (10 obj + 5 tex) | **5,354 images** (3,629 tr / 1,725 te) | `DINOv2-base` | Global CLS: `86.90%` I-AUROC | **High-Res 448px Sharp ML: `99.02%` I-AUROC** (`AP 99.59%`, `F1-max 98.58%`) | Paired Wilcoxon **`p = 0.000982`** |
| 2 | **VisA (ALL 12 Categories, 1-cls)** | ECCV 2022 | Multi-Instance & PCB Visual AD | **10,821 images** (8,659 tr / 2,162 te) | `DINOv2-base` | Global CLS: `80.37%` I-AUROC | **High-Res 448px Sharp ML: `94.77%` I-AUROC** (`AP 95.66%`, `F1-max 90.78%`) | Paired Wilcoxon **`p = 0.000488`** |
| 3 | **SMD (ALL 28 Machines × 38 ch)** | KDD 2019 / ICLR | Multivariate Server Telemetry AD | **1,416,825 rows** (708,405 tr / 708,420 te) | `Granite TTM-r2` | Z-Score: `80.67%` Strict AUROC | **TTM+Dev Hybrid: `83.93%` Strict AUROC** (`PA-F1 94.35%`) | Paired Wilcoxon **`p = 0.000526`** |
| 4 | **NASA C-MAPSS (ALL FD001–FD004)** | PHM / KDD | Multi-Regime Turbofan RUL & Failure | **1,416 engines / 265,256 rows** (709 tr / 707 te) | `Granite TTM-r2` | Regime-Blind: `87.81%` AUROC / `28.03` RMSE | **Regime-Aware: `97.75%` AUROC / `20.82` RMSE** (`FD004 R²: 0.042→0.723`) | 6-Regime Ablation (`+22.6%p` FD004) |
| 5 | **AI4I 2020 Predictive Maint.** | UCI / Tabular | Non-Temporal Tabular Physics (`ρ₁=0.0054`) | **10,000 rows** (8k tr / 2k te) | Signal Gate → `TabICLv2` | Linear `45.9%` F1 / TS `0.450` AUROC | **`68.9%` Macro-F1 / `92.4%` Bal. 5-Mode / `0.9899` AUROC** | McNemar **`p < 1e-10`** |
| 6 | **Mudestreda CNC Tool Wear** | Zenodo (Multimodal) | 10-Fold Leave-One-Tool-Out (RGB + Force) | **512 samples** (10 unseen tools) | `DINOv2` + `Granite TTM-r2` | Vision-Only: `60.7%` Acc / `0.752` AUROC | **Causal Δz + HMM + Adaptive: `69.5%` Acc / `0.895` AUROC** (`1.66` FMs) | McNemar **`p = 1.9×10⁻⁵`** |

**Total Verified Scale**: **16,175 official industrial images** + **1,692,081 multivariate sensor/tabular rows** + **512 multimodal CNC milling samples**.

---

## 2. CVPR Standard: Full MVTec AD (ALL 15 Categories, 5,354 Images)

- **Script**: [`scripts/bench_large_mvtec15.py`](../scripts/bench_large_mvtec15.py)
- **Saved JSON**: [`results/benchmarks/large_mvtec15_report.json`](../results/benchmarks/large_mvtec15_report.json)
- **Setup**: 100% frozen `facebook/dinov2-base`, **0 defect training labels**, **0 fine-tuning**. Official train split (normal only) forms a GPU patch memory bank (capped at `32,768` patches at `224px` and `40,960` patches at `448px`).
  - *Dual-Scale 224px*: Train-LOO z-normalized fusion of sharp `L12` (`16×16`) + `3×3` smoothed `L8+L12`.
  - *High-Res 448px Sharp ML (Ours)*: Native interpolated DINOv2 resolution (`448×448` → `32×32 = 1,024` patches, 4× spatial density) concatenating `LayerNorm(L8)` + `L12` **without** `3×3` blur (preserving 1-patch micro-defects).

| Category | Type | Train / Test | Global CLS (`224px`) | PatchCore L12 (`224px`) | Multi-Layer (`224px`) | Dual-Scale (`224px`) | **High-Res 448px (Ours)** | AP (448) | F1-max (448) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | object | 209 / 83 | 99.4% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% |
| `cable` | object | 224 / 150 | 78.4% | 94.7% | 98.6% | 98.1% | **98.2%** | 98.9% | 95.2% |
| `capsule` | object | 219 / 132 | 86.9% | 95.2% | 96.4% | 96.6% | **96.3%** | 98.6% | 98.2% |
| `carpet` | texture | 280 / 117 | 97.3% | 99.8% | 99.9% | 99.9% | **100.0%** | 100.0% | 99.4% |
| `grid` | texture | 264 / 78 | 90.6% | 99.6% | 99.9% | 99.9% | **100.0%** | 100.0% | 100.0% |
| `hazelnut` | object | 391 / 110 | 88.7% | 99.9% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% |
| `leather` | texture | 245 / 124 | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% |
| `metal_nut` | object | 220 / 115 | 83.1% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% |
| `pill` | object | 267 / 167 | 72.1% | 96.3% | 97.5% | 97.5% | **98.9%** | 99.8% | 98.6% |
| `screw` | object | 320 / 160 | 49.9% | 92.9% | 82.3% | 93.2% | **93.5%** | 97.7% | 92.7% |
| `tile` | texture | 230 / 117 | 99.4% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% |
| `toothbrush` | object | 60 / 42 | 88.3% | 99.7% | 100.0% | 99.4% | **99.4%** | 99.8% | 98.3% |
| `transistor` | object | 213 / 100 | 84.6% | 97.3% | 98.6% | 98.8% | **99.5%** | 99.2% | 97.6% |
| `wood` | texture | 247 / 79 | 87.9% | 98.3% | 97.5% | 98.4% | **99.8%** | 99.9% | 99.2% |
| `zipper` | object | 240 / 151 | 96.9% | 99.7% | 99.4% | 99.8% | **99.7%** | 99.9% | 99.6% |
| **MEAN (15)** | **All** | **3,629 / 1,725** | **86.90%** | **98.24%** | **98.02%** | **98.82%** | **99.02%** | **99.59%** | **98.58%** |

- **Statistical Significance**: Paired Wilcoxon Signed-Rank Test across all 15 categories vs Global CLS: **`p = 0.000982`** (beats Global CLS on 14/15 categories, tied at 100.0% on `leather`; **7/15 categories achieve 100.0% I-AUROC**).
- **Literature Context (MVTec AD 15-Category Mean I-AUROC)**: PaDiM (`95.5%`), WinCLIP 0-shot (`91.8%`) / 4-shot (`95.2%`), AnomalyCLIP (`91.5%`), PatchCore WRN-50-2 (`99.1%`) vs. **Ours Frozen DINOv2-base (`99.02%`)**.

---

## 3. ECCV Standard: Full VisA (ALL 12 Categories, 10,821 Images, 1-Class Split)

- **Scripts**: [`scripts/bench_large_visa12.py`](../scripts/bench_large_visa12.py), [`scripts/bench_visa12_highres.py`](../scripts/bench_visa12_highres.py)
- **Saved JSON**: [`results/benchmarks/large_visa12_report.json`](../results/benchmarks/large_visa12_report.json)
- **Zero Hyperparameter Change**: Exact same frozen `facebook/dinov2-base` setup applied directly to VisA (multi-instance objects + dense PCB boards, 8,659 train + 2,162 test = 10,821 images).

| VisA Category | Train / Test | Global CLS (`224px`) | PatchCore L12 (`224px`) | ML Smoothed (`224px`) | Dual-224 | **High-Res 448px (Ours)** | AP (448) | F1-max (448) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `candle` | 900 / 200 | 83.5% | 96.6% | 95.4% | 96.7% | **95.4%** | 95.7% | 91.0% |
| `capsules` | 542 / 160 | 80.8% | 90.2% | 80.3% | 90.9% | **95.9%** | 97.6% | 92.8% |
| `cashew` | 450 / 150 | 84.4% | 93.1% | 89.2% | 92.9% | **96.6%** | 98.2% | 95.0% |
| `chewinggum` | 453 / 150 | 93.3% | 98.3% | 97.3% | 97.8% | **98.4%** | 99.3% | 96.5% |
| `fryum` | 450 / 150 | 89.2% | 95.4% | 89.1% | 95.1% | **96.9%** | 98.6% | 94.4% |
| `macaroni1` | 900 / 200 | 74.5% | 85.3% | 76.2% | 84.8% | **88.7%** | 89.7% | 82.6% |
| `macaroni2` | 900 / 200 | 56.0% | 75.6% | 62.3% | 72.9% | **85.2%** | 87.3% | 78.9% |
| `pcb1` | 904 / 200 | 87.1% | 91.2% | 82.3% | 90.1% | **95.0%** | 95.2% | 87.7% |
| `pcb2` | 901 / 200 | 66.7% | 89.1% | 82.1% | 88.8% | **92.8%** | 92.1% | 88.4% |
| `pcb3` | 905 / 201 | 76.1% | 94.7% | 86.4% | 94.0% | **96.3%** | 96.7% | 91.1% |
| `pcb4` | 904 / 201 | 89.0% | 98.5% | 96.4% | 98.3% | **99.2%** | 99.2% | 96.6% |
| `pipe_fryum` | 450 / 150 | 83.8% | 98.5% | 92.0% | 97.2% | **96.8%** | 98.4% | 94.4% |
| **MEAN (12)** | **8,659 / 2,162** | **80.37%** | **92.21%** | **85.75%** | **91.62%** | **94.77%** | **95.66%** | **90.78%** |

- **Key Scientific Finding**: On VisA's tiny multi-instance & sub-millimeter PCB defects, `3×3 avg_pool2d` smoothing at `224px` (`85.75%`) actively blurred out single-patch anomalies (e.g., `macaroni2` dropped from `75.6%` to `62.3%`). Upgrading to native **`448×448` (1,024 sharp unblurred `L8+L12` patches)** rescued tiny defects dramatically (`macaroni2 +9.6%p`, `capsules +5.7%p`, `pcb1 +3.8%p`, `pcb2 +3.7%p`), reaching **`94.77%` Mean I-AUROC** (Wilcoxon **`p = 0.000488`**, 12/12 wins vs Global CLS) — matching published PatchCore WRN-50-2 (`95.1%`) and strongly outperforming WinCLIP (`78.1%` 0-shot / `87.3%` 4-shot) and AnomalyCLIP (`82.1%`).

---

## 4. PHM / KDD Standard: Full NASA C-MAPSS (`FD001`–`FD004`, 1,416 Engines, 265,256 Rows)

- **Script**: [`scripts/bench_large_timeseries.py`](../scripts/bench_large_timeseries.py)
- **Saved JSON**: [`results/benchmarks/large_timeseries_report.json`](../results/benchmarks/large_timeseries_report.json)
- **Methodological Contribution (Operating-Regime-Aware FM Conditioning)**:
  Real industrial turbofans (`FD002`, `FD004`) switch continuously across **6 flight operating regimes** (altitude, Mach number, throttle). Naively applying global standardization to a frozen Time-Series FM (`ibm-granite/granite-timeseries-ttm-r2`) causes regime-switching jumps to overwhelm true degradation signals (`FD004 R²` collapses to `0.042`). Clustering operating settings strictly on Train via `KMeans(k)` and standardizing sensor residuals per operating regime restores clean monotonic degradation trajectories for the frozen TTM-r2 backbone (**zero FM fine-tuning**; lightweight train-only Ridge/LogReg readouts on frozen embeddings).

| Subset | Regimes / Faults | Train / Test Engines | Global Norm TTM (AUROC / RMSE / R²) | **Regime-Aware TTM Ours (AUROC / RMSE / R²)** | AUROC Gain | RMSE Reduction |
|---|---|---:|---|---|---:|---:|
| **FD001** | 1 regime / 1 fault | 100 / 100 | `0.9883` / `21.21` / `0.720` | **`0.9883` / `21.21` / `0.720`** | `0.00%p` | `0.00` |
| **FD002** | **6 regimes** / 1 fault | 260 / 259 | `0.8043` / `30.92` / `0.482` | **`0.9766` / `21.55` / `0.748`** | **`+17.23%p`** | **`-9.37 cycles`** |
| **FD003** | 1 regime / 2 faults | 100 / 100 | `0.9775` / `17.91` / `0.791` | **`0.9775` / `17.91` / `0.791`** | `0.00%p` | `0.00` |
| **FD004** | **6 regimes** / 2 faults | 249 / 248 | `0.7422` / `42.07` / `0.042` | **`0.9677` / `22.61` / `0.723`** | **`+22.55%p`** | **`-19.46 cycles`** |
| **MEAN** | **All 4 Subsets** | **709 / 707 (265,256 rows)** | **`0.8781` / `28.03`** | **`0.9775` / `20.82`** | **`+9.94%p`** | **`-7.21 cycles`** |

---

## 5. KDD / ICLR Standard: Full SMD Server Machine Dataset (ALL 28 Machines × 38 Channels, 1,416,825 Rows)

- **Script**: [`scripts/bench_large_timeseries.py`](../scripts/bench_large_timeseries.py)
- **Saved JSON**: [`results/benchmarks/large_timeseries_report.json`](../results/benchmarks/large_timeseries_report.json)
- **Setup**: 100% unsupervised zero-shot evaluation across **all 28 server machines** (`708,405` train rows used solely for per-channel `μ, σ`; `708,420` test rows evaluated). Frozen `ibm-granite/granite-timeseries-ttm-r2` forecasts 96-step horizons from 512-step contexts across all active channels in parallel; Top-5 channel forecast residuals are fused with raw Z-score deviation (`0.55 · z(TTM_resid) + 0.45 · z(Dev)`).
- **Metric Transparency**: Because Point-Adjusted F1 (`PA-F1`) is known to over-credit single-point hits inside long anomaly intervals (Kim et al., AAAI 2022), we report **Strict Point-wise AUROC and Strict Point-wise F1** as primary metrics alongside conventional `PA-F1`.

| Method (Mean across ALL 28 Machines, 708,420 Test Rows) | Strict Point-wise AUROC | Strict Point-wise F1 | Conventional PA-F1 | Paired Wilcoxon vs Z-Score (28 machines) |
|---|---:|---:|---:|---|
| Raw Z-Score Deviation Baseline | 80.67% | 45.33% | — | Baseline |
| Frozen Granite TTM-r2 Zero-Shot Forecast Residual Only | 81.13% | 40.42% | — | — |
| **Ours Hybrid (Granite TTM-r2 Residual + Deviation)** | **83.93% (+3.26%p)** | **45.61%** | **94.35%** | **AUROC `p = 0.000526` ✅** (`Strict F1 p = 0.537`) |

---

## 6. Honest Limitations & Threats to Validity

1. **Zero FM Fine-Tuning vs. Lightweight Readouts**: None of the pretrained FM weights are updated in any experiment. MVTec AD, VisA, and SMD are strictly unsupervised (0 anomaly labels). NASA C-MAPSS and Mudestreda use lightweight `sklearn` linear/Ridge probes fit strictly inside the official training split on frozen FM embeddings; AI4I uses purely in-context frozen `TabICLv2` with zero gradient updates.
2. **SMD Strict F1 vs. PA-F1 Gap**: While our Hybrid TTM-r2 + Deviation scorer achieves a highly significant improvement in Strict Point-wise AUROC (`80.67% → 83.93%`, `p=0.000526`) and high `PA-F1` (`94.35%`), Strict Point-wise F1 (`45.61%`) shows only a marginal gain over Raw Z-Score (`45.33%`, `p=0.537`), reflecting that sustained flat-shift anomalies (where post-shift context adapts to the shifted baseline) require explicit drift-memory rather than 512-step local forecasting alone.
3. **Pixel-Level PRO / Localization**: This release evaluates image-level AUROC, AP, and F1-max across all 16,175 MVTec + VisA images; pixel-level AUROC/PRO evaluation on ground-truth masks is a natural immediate extension using the exact same `32×32` patch distance maps.
4. **Coreset Subsampling**: To keep VRAM under 2 GB and runtimes interactive (~2–3 min per full benchmark on a single RTX 5080), MVTec-15 and VisA-12 subsample up to `40,960` random normal patches per category; greedy k-center coreset selection could further tighten worst-case categories (`screw 93.5%`, `macaroni2 85.2%`).
