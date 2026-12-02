"""Central configuration for Agentic Adaptive Manufacturing Intelligence."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MUDESTREDA_DIR = DATA_DIR / "mudestreda"
MUDESTREDA_RAW_DIR = MUDESTREDA_DIR / "raw"
MUDESTREDA_EXTRACTED_DIR = MUDESTREDA_DIR / "extracted"

RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CACHE_DIR = RESULTS_DIR / "feature_cache"
BENCHMARK_DIR = RESULTS_DIR / "benchmarks"

# Pretrained Foundation Models (all open, non-gated, Apache-2.0)
VISION_FM_ID = "facebook/dinov2-base"
VISION_FM_LICENSE = "Apache-2.0"

TS_FM_ID = "ibm-granite/granite-timeseries-ttm-r2"
TS_FM_REVISION = "main"  # 512-96 pretrained TinyTimeMixer r2
TS_FM_LICENSE = "Apache-2.0"

LLM_FM_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_FM_LICENSE = "Apache-2.0"

# Mudestreda domain metadata
MUDESTREDA_CLASSES = ["Sharp", "Used", "Dulled"]
MUDESTREDA_CLASS_DESCRIPTIONS = {
    "Sharp": "Flank wear [0, 71) um — normal cutting edge condition",
    "Used": "Flank wear [71, 110) um — progressive wear, monitor closely",
    "Dulled": "Flank wear [110, +inf) um — critical wear / anomaly state requiring replacement",
}

for _d in (RESULTS_DIR, RUNS_DIR, CACHE_DIR, BENCHMARK_DIR):
    _d.mkdir(parents=True, exist_ok=True)
