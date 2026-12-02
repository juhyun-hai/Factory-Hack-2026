"""Persistent run history store for Workflow Studio runs and comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mfg_agent.agents.schemas import WorkflowRunRecord
from mfg_agent.config import RUNS_DIR


class RunStore:
    """Stores and retrieves WorkflowRunRecord artifacts on disk as JSON."""

    def __init__(self, runs_dir: Path = RUNS_DIR) -> None:
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        safe_id = "".join(c for c in run_id if c.isalnum() or c in "-_")
        return self.runs_dir / f"{safe_id}.json"

    def save(self, record: WorkflowRunRecord) -> Path:
        path = self._path(record.run_id)
        path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, run_id: str) -> WorkflowRunRecord | None:
        path = self._path(run_id)
        if not path.exists():
            return None
        return WorkflowRunRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        files = sorted(
            self.runs_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:limit]
        summaries: list[dict[str, Any]] = []
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                final = data.get("final_result") or {}
                summaries.append(
                    {
                        "run_id": data.get("run_id"),
                        "created_at": data.get("created_at"),
                        "dataset": data.get("dataset"),
                        "sample_id": data.get("sample_id"),
                        "tool_id": data.get("tool_id"),
                        "ground_truth_label": data.get("ground_truth_label"),
                        "task_type": data.get("task_type"),
                        "policy": data.get("policy"),
                        "status": data.get("status"),
                        "total_latency_ms": data.get("total_latency_ms", 0.0),
                        "fms_called": data.get("fms_called", []),
                        "fms_skipped": data.get("fms_skipped", []),
                        "escalated": data.get("escalated", False),
                        "predicted_class": final.get("predicted_class"),
                        "confidence": final.get("confidence"),
                        "anomaly_score": final.get("anomaly_score"),
                        "correct": (
                            final.get("predicted_class") == data.get("ground_truth_label")
                            if final.get("predicted_class") and data.get("ground_truth_label")
                            else None
                        ),
                    }
                )
            except Exception:
                continue
        return summaries
