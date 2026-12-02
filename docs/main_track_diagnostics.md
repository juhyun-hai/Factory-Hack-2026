# Main-Track AI Conference Rigorous Diagnostics & Go/No-Go Audit

> **Origin**: Following an adversarial tri-agent Senior Area Chair (SAC) audit by **Claude (`claude-opus-5-5`)**, **Codex (`gpt-6-astra`)**, and **Antigravity**, every protocol defect identified in Round 1/2 was fixed in code, unified into `src/mfg_agent/core/` (`eb_conditioning.py`, `agreement_cascade.py`) and `multi_orchestrator.py` (removing `dataset_id` hardcoding), and evaluated through **3 strict Go/No-Go diagnostic benchmarks** on NVIDIA RTX 5080.
>
> **Strict Scientific Policy**: Zero test-set leakage, zero FM fine-tuning, multi-seed variance reporting, standard domain metrics (`Pixel-AUROC`, `Pixel-AUPRO@0.30`, `VUS-PR`, `NASA Score`), real GPU wall-clock latency without cached skipping, and **100% transparent reporting of negative findings**.

---

## 1. Executive Go/No-Go Verdict Matrix

| Diagnostic | Dataset / Scale | Protocol Fixes Applied | Key Measured Result | Go / No-Go Gate Verdict |
|---|---|---|---|---|
| **Diag 1B/2B (Vision)** | **MVTec AD (15 cats, 5,354 imgs) + VisA (12 cats, 10,821 imgs) = 16,175 imgs** | Strict 80/20 `train_bank/normal_cal` split; 3-seed GPU Greedy k-Center Coreset vs Random; official `Pixel-AUROC` & `Pixel-AUPRO@0.30`; real GPU `224→448` latency (no caching); lighting+5% contamination stress test | **MVTec-15**: `99.12%` I-AUROC (`+0.67%p` Greedy vs Rand), **`98.11%` P-AUROC**, **`95.48%` AUPRO@0.30**, `DisPred=0.9225`, `OracleSav=94.3%`, **`-23.2%` real GPU time**.<br>**VisA-12**: `94.96%` I-AUROC (`+0.88%p` Greedy vs Rand), **`98.63%` P-AUROC**, **`93.70%` AUPRO@0.30**, `DisPred=0.8256`, `OracleSav=86.3%`, `-13.9%` GPU time. | **CORE AD + LOCALIZATION: STRONG GO ✅**<br>**CASCADE HEADROOM: GO ✅**<br>**CENTROID-TRIM STRESS TEST: NEGATIVE FINDING ⚠️** (kNN-density needed instead of global centroid distance) |
| **Diag 1A/2A (TSAD)** | **SMD (ALL 28 machines × 38 ch, 1,416,825 rows)** | Removed transductive test `median/std` completely; strict 80/20 temporal `train_fit/train_cal`; added **PCA, IForest, AR(1) Persistence**; replaced PA-F1 with **VUS-PR (TSB-AD)**, Strict AUROC/AUPRC, `train_cal` 99%-th F1, Event Recall; real selective GPU latency | **Leak-Free Hybrid**: **`83.71%` AUROC** (`p=0.00003` vs Z-Score, `p=0.00097` vs PCA, `p=0.00266` vs IForest/AR1), **`52.12%` VUS-PR** (`+13.7%p` vs PCA, `+17.6%p` vs IForest, `+7.5%p` vs AR1), `30.79%` Cal-F1, `93.7%` EvRec.<br>**Cascade**: `DisPred=0.8837`, `OracleSav=90.6%`, **`-64.4%` real GPU time** (`71.8→25.5 ms`). | **LEAK-FREE HYBRID TSAD: STRONG GO ✅**<br>**CASCADE LATENCY: GO ✅** (Note: Margin controls *decision disagreement*, not full-curve ranking AUROC) |
| **Diag 3 (C-MAPSS RUL)** | **NASA C-MAPSS `FD001–FD004` (1,416 engines, 265,256 rows)** | Separated **Pure Frozen TTM-r2** vs **Handcrafted Stats (`raw_stats`)**; removed oracle `K=1/6` → **Auto-BIC + Closed-Form EB Shrinkage $\gamma_c$**; added **Official PHM NASA Score** & 5-seed small-N stress test | Auto-BIC + EB $\gamma_c$ recovered exact `K*=(1,6,1,6)` on **4/4** datasets (`γ=0.00` under spurious `K=8` on FD001).<br>**CRITICAL NEGATIVE FINDING**: `RawStats+Ridge` achieved **`17.25` RMSE / `822.7` NASA** vs **Pure Frozen TTM-r2 `22.89` RMSE / `2806.3` NASA**! | **AUTO-BIC EB $\gamma_c$: GO ✅**<br>**PURE TTM-r2 ON RUL: HONEST NO-GO ❌** (RevIN strips DC degradation level → **drop C-MAPSS from FM-superiority claim; report as diagnostic finding!**) |

---

## 2. Diagnostic 1B & 2B: Full Vision AD (27 Categories, 16,175 Images, 3 Seeds)

- **Script**: [`scripts/diag2_vision_rigorous.py`](../scripts/diag2_vision_rigorous.py)
- **Saved JSON**: [`results/benchmarks/diag2_vision_rigorous.json`](../results/benchmarks/diag2_vision_rigorous.json)
- **Hardware / Peak VRAM**: NVIDIA RTX 5080, **Peak VRAM = `1.69 GB`**, total runtime = `501.4 s` across all 27 categories × 3 seeds + pixel localization + real cascade timing.

### 2.1 Detection & Pixel-Level Localization Summary (3-Seed Mean, 0 Defect Labels, 0 Fine-Tuning)

| Benchmark | Categories | Total Imgs | Global CLS | 224px Greedy | 448px Random | **448px Greedy (Ours)** | Greedy vs 224 `p` | **Pixel-AUROC** | **Pixel-AUPRO@0.30** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MVTec AD** | 15 | 5,354 | 86.90% | 98.30% | 98.45% | **99.12%** | `0.00604` | **98.11%** | **95.48%** |
| **VisA** | 12 | 10,821 | 80.37% | 93.09% | 94.08% | **94.96%** | `0.00684` | **98.63%** | **93.70%** |

- **Key Finding**: GPU Greedy k-Center Coreset (`6,144` patches at `448px`) consistently outperforms size-matched Random Subsampling (`+0.67%p` on MVTec, `+0.88%p` on VisA; notably `screw +3.60%p`, `transistor +2.64%p`, `cable +2.40%p`, `pcb2 +2.31%p`, `pcb3 +1.99%p`), achieving **99.12% I-AUROC / 95.48% AUPRO@0.30** on MVTec AD and **94.96% I-AUROC / 93.70% AUPRO@0.30** on VisA with a single 100% frozen `facebook/dinov2-base` backbone.

### 2.2 Real `224px → 448px` Agreement-Controlled Cascade Pareto & GPU Latency

| Benchmark | `DisPred` AUROC | Oracle Max Savings | Budget 25% Margin vs Rand | Budget 50% Margin vs Rand (Disagreement / Recall Drop) | Real GPU p50/p95 (`448px → Casc30`) |
|---|---:|---:|---|---|---|
| **MVTec AD (15)** | **0.9225** | **94.3%** | `98.39%` vs `98.43%` (`1.70%` dis.) | **`99.00%` vs `98.60%`** (`0.36%` dis. / **`-0.15%` recall drop**) | `14.75/15.05 ms` → **`11.53/11.74 ms` (`-23.2%`)** |
| **VisA (12)** | **0.8256** | **86.3%** | **`93.91%` vs `93.53%`** (= Oracle `93.91%`) | **`94.56%` vs `94.14%`** (`2.05%` dis. / **`0.42%` recall drop**) | `16.60/16.76 ms` → **`14.31/14.44 ms` (`-13.9%`)** |

### 2.3 Two Honest Technical Findings Discovered During Diagnostic 1B/2B
1. **Finite-Sample LTT Multiplicity Trap (Fixed in `agreement_cascade.py`)**: On single-category split-half calibration (`n_cal ≈ 50`), a 2D `25×25 = 625`-cell Bonferroni grid yields vacuous Clopper-Pearson bounds (`UCB = 0.172 > 0.05` even at 0 errors!), forcing `call_rate = 1.0`. Replacing the 2D Bonferroni grid with **1D Fixed-Sequence Learn-Then-Test** (`agreement_cascade.py:87-125`, Angelopoulos et al. 2021) removes the `625×` multiplicity penalty cleanly.
2. **Global Centroid Trimming Fails Under 5% Contamination**: Under lighting shift + 5% anomaly contamination, global centroid distance trimming (`> med + 3·MAD`) helped on `cashew` (`92.16% → 95.20%`) and `capsule` (`82.74% → 83.15%`), but hurt on `carpet` (`99.59% → 97.07%`) and `candle` (`94.01% → 92.17%`) because legitimate edge/corner normal patches lie far from the global mean. Robust bank filtering requires **local kNN-density**, not global centroid distance.

---

## 3. Diagnostic 1A & 2A: Leak-Free SMD 28 Machines (1,416,825 Rows)

- **Script**: [`scripts/diag1_smd_rigorous.py`](../scripts/diag1_smd_rigorous.py)
- **Saved JSON**: [`results/benchmarks/diag1_smd_rigorous.json`](../results/benchmarks/diag1_smd_rigorous.json)
- **Leakage Elimination**: Strict 80/20 temporal split (`train_fit` → `train_cal`). ALL score normalizers (median/IQR) and operating thresholds (99th percentile) are fit strictly on `train_cal` — **0% test-set statistics used**.

| Method (Mean ± Std across ALL 28 Machines) | Strict AUROC | Strict AUPRC | **VUS-PR (TSB-AD)** | Cal-F1 (99% th) | Event Recall | Wilcoxon vs Ours (AUROC / VUS-PR) |
|---|---:|---:|---:|---:|---:|---|
| PCA Reconstruction Error | 76.30 ± 17.39% | 34.09% | 38.46 ± 21.20% | 18.42% | 84.8% | `p = 0.00097` / `p = 0.00003` |
| Isolation Forest (100 trees) | 77.64 ± 11.65% | 29.11% | 34.51 ± 22.00% | 21.48% | 74.8% | `p = 0.00266` / `p < 0.00001` |
| AR(1) Linear Persistence Residual | 78.77 ± 11.70% | 32.47% | 44.65 ± 14.46% | 28.13% | 92.3% | `p = 0.00266` / `p = 0.00117` |
| Raw Z-Score L2 Deviation | 79.72 ± 12.43% | 40.17% | 49.97 ± 20.55% | 22.44% | 89.0% | **`p = 0.00003`** / `p = 0.30523` |
| Frozen Granite TTM-r2 Residual Only | 80.86 ± 11.21% | 34.55% | 46.43 ± 15.10% | 29.93% | 93.9% | Beats AR(1) on all 5 metrics |
| **Leak-Free Hybrid (`0.50 TTM + 0.50 Dev`)** | **83.71 ± 10.56%** | **42.46%** | **52.12 ± 18.23%** | **30.79%** | **93.7%** | **Best across all 4 core metrics** |

- **Real Selective GPU Cascade (`Z-Score → Granite TTM-r2`)**:
  - `Disagreement Predictor AUROC = 0.8837` (passes `>= 0.80`), `Oracle Max Savings = 90.6%` (passes `>= 30%`).
  - Real GPU execution time per machine (p50 / p95): Full `71.83 / 89.00 ms` → Selective 35% Cascade **`25.47 / 33.67 ms` (`-64.4%` actual GPU time)**.

---

## 4. Diagnostic 3: NASA C-MAPSS `FD001–FD004` 2×2 Factorial (Honest Negative Finding!)

- **Script**: [`scripts/diag3_cmapss_rigorous.py`](../scripts/diag3_cmapss_rigorous.py)
- **Saved JSON**: [`results/benchmarks/diag3_cmapss_rigorous.json`](../results/benchmarks/diag3_cmapss_rigorous.json)

| Subset | Auto-BIC `K*` (Oracle) | `mean γ_c` | **Handcrafted Stats + Auto-EB** (RMSE / NASA) | Pure Frozen TTM-r2 + Auto-EB (RMSE / NASA) | Combined (RMSE) |
|---|---:|---:|---|---|---:|
| **FD001** | `1` (`1`) | `0.000` | **`17.63` / `475.6`** | `23.04` / `850.8` | `21.21` |
| **FD002** | `6` (`6`) | `1.000` | **`16.51` / `1110.2`** | `24.13` / `3300.1` | `21.09` |
| **FD003** | `1` (`1`) | `0.000` | **`16.57` / `404.6`** | `18.91` / `752.5` | `17.91` |
| **FD004** | `6` (`6`) | `1.000` | **`18.31` / `1300.3`** | `25.47` / `6321.9` | `22.86` |
| **MEAN** | **4/4 Exact** | — | **`17.25` / `822.7`** | `22.89` / `2806.3` | `20.77` |

- **Scientific Takeaway**:
  1. **Auto-BIC + Closed-Form EB Shrinkage ($\gamma_c$)** recovered the exact ground-truth regime count on **4/4 datasets** without oracle `K` and automatically set `γ = 0.00` under forced spurious over-clustering (`K=8` on `FD001`, preventing variance inflation).
  2. **Critical RevIN Failure Mode**: Pure Frozen Granite TTM-r2 loses to simple 24-dim handcrafted statistics (`22.89` vs `17.25` RMSE) because TTM's built-in RevIN instance normalization removes the absolute DC degradation level required for RUL estimation. Per the Tri-Agent Committee decision, **C-MAPSS is excluded from FM-superiority claims** and reported strictly as an honest diagnostic failure mode of RevIN-based TS-FMs.

---

## 5. Strategic Next Steps Toward Submission (ICLR 2028 Main / NeurIPS 2027 ED)

1. **Scope Locked to 3 Pure Unsupervised Industrial AD Benchmarks**: **MVTec AD (15 cats)** + **VisA (12 cats)** + **SMD (28 machines)** — all strictly zero-label, leak-free, with `Pixel-AUPRO@0.30` and `VUS-PR`. (C-MAPSS RevIN failure mode moves to a focused Discussion/Failure-Analysis subsection; AI4I, Mudestreda, Qwen, and Studio UI move to Appendix/Demo.)
2. **Immediate Next Paper Experiments**:
   - Re-run pooled 1D Fixed-Sequence LTT calibration across the full MVTec-15 (`n=1,725`) and VisA-12 (`n=2,162`) streams to obtain non-vacuous finite-sample agreement bounds (`eps = 0.01, 0.03, 0.05`) alongside real GPU savings.
   - Replace centroid trimming with **local kNN-density EB shrinkage** for the 5% bank-contamination stress test.
   - Add same-protocol re-runs of **PatchCore (WRN-50-2)**, **AnomalyDINO**, and **MOMENT** (TSAD) plus a **supervised/fine-tuned upper bound** (e.g., Dinomaly / PatchTST) so every claim rests on same-protocol numbers.
