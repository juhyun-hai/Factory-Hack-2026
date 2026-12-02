"""CLI entrypoint to run the full Phase 1 comparative PoC benchmark."""

from __future__ import annotations

import json
from mfg_agent.experiments.benchmark import run_benchmark_sync


def main() -> None:
    summary = run_benchmark_sync()
    print("\n=== Phase 1 Benchmark Saved to results/benchmarks/phase1_benchmark.json ===")
    print(json.dumps(summary["experiments"], indent=2))


if __name__ == "__main__":
    main()
