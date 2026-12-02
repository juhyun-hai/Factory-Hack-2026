"""Phase 1 Comparative Benchmark: Baseline A (Vision), B (TS), C (Fixed Fusion) vs Exp D (Agent Adaptive)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from mfg_agent.agents.orchestrator import ManufacturingOrchestrator
from mfg_agent.agents.planner import TaskPlanningAgent
from mfg_agent.agents.schemas import ExecutionPolicy, TaskType
from mfg_agent.config import BENCHMARK_DIR, MUDESTREDA_CLASSES
from mfg_agent.data.mudestreda import MudestredaDataset
from mfg_agent.models.base import FMRequest
from mfg_agent.models.llm_qwen import QwenReasoningLLM
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool
from mfg_agent.models.vision_dinov2 import VisionDINOv2Tool


def _tune_escalation_thresholds_on_val(
    ds: MudestredaDataset,
    vision_fm: VisionDINOv2Tool,
    ts_fm: TimeSeriesGraniteTTMTool,
) -> dict[str, Any]:
    """Select adaptive escalation thresholds strictly on Validation Tool T9 (zero Test T10 leakage)."""
    val_samples = ds.get_split("val")
    v_results = []
    t_results = []
    y_true = []

    for s in val_samples:
        p = ds.load_sample_payload(s.sample_id)
        vr = vision_fm.infer(
            FMRequest(
                sample_id=s.sample_id,
                payload={"tool_image_path": str(p["tool_image_path"])},
            )
        )
        tr = ts_fm.infer(
            FMRequest(
                sample_id=s.sample_id,
                payload={"ts_sequence": p["ts_sequence"]},
            )
        )
        v_results.append(vr)
        t_results.append(tr)
        y_true.append(s.label)

    # Grid search thresholds on Val T9 maximizing (Macro-F1 - 0.08 * avg_extra_calls)
    best_score = -1e9
    best_cfg = {"uncertainty_threshold": 0.45, "anomaly_threshold": 0.40}

    for u_th in (0.30, 0.40, 0.50, 0.60, 0.70):
        for a_th in (0.30, 0.40, 0.50, 0.60):
            preds = []
            extra_calls = 0
            for vr, tr in zip(v_results, t_results):
                if (vr.uncertainty_entropy or 0.0) >= u_th or (vr.anomaly_score or 0.0) >= a_th:
                    extra_calls += 1
                    hv = float(vr.uncertainty_entropy or 0.5)
                    ht = float(tr.uncertainty_entropy or 0.5)
                    sv, st = max(0.08, (1.0 - hv) ** 1.5), max(0.08, (1.0 - ht) ** 1.5)
                    wv, wt = sv / (sv + st), st / (sv + st)
                    pv = np.array([vr.class_probabilities[c] for c in MUDESTREDA_CLASSES])
                    pt = np.array([tr.class_probabilities[c] for c in MUDESTREDA_CLASSES])
                    pf = wv * pv + wt * pt
                    preds.append(MUDESTREDA_CLASSES[int(np.argmax(pf))])
                else:
                    preds.append(vr.predicted_class)
            f1 = f1_score(y_true, preds, labels=MUDESTREDA_CLASSES, average="macro")
            call_rate = extra_calls / len(val_samples)
            # Encourage genuinely selective routing (prefer 20%-80% escalation if F1 is strong)
            obj = f1 - 0.06 * call_rate
            if obj > best_score:
                best_score = obj
                best_cfg = {
                    "uncertainty_threshold": u_th,
                    "anomaly_threshold": a_th,
                    "val_macro_f1": round(float(f1), 4),
                    "val_escalation_rate": round(float(call_rate), 4),
                }

    return best_cfg


def _compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [r["ground_truth"] for r in records]
    y_pred = [r["predicted_class"] for r in records]
    dulled_true = [1 if y == "Dulled" else 0 for y in y_true]
    dulled_scores = [r["anomaly_score"] for r in records]
    dulled_prob = [r["class_probabilities"]["Dulled"] for r in records]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=MUDESTREDA_CLASSES, average="macro"))
    per_class_f1 = f1_score(y_true, y_pred, labels=MUDESTREDA_CLASSES, average=None)
    cm = confusion_matrix(y_true, y_pred, labels=MUDESTREDA_CLASSES).tolist()
    auroc_anom = float(roc_auc_score(dulled_true, dulled_scores))
    auroc_prob = float(roc_auc_score(dulled_true, dulled_prob))

    fm_calls = [len(r["fms_called"]) for r in records]
    latencies = [r["total_latency_ms"] for r in records]
    escalated_cnt = sum(1 for r in records if r["escalated"])

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {
            MUDESTREDA_CLASSES[i]: round(float(per_class_f1[i]), 4)
            for i in range(len(MUDESTREDA_CLASSES))
        },
        "dulled_auroc": round(auroc_anom, 4),
        "dulled_prob_auroc": round(auroc_prob, 4),
        "confusion_matrix": cm,
        "avg_fm_calls": round(float(np.mean(fm_calls)), 3),
        "total_fm_calls": int(np.sum(fm_calls)),
        "escalation_rate": round(escalated_cnt / max(1, len(records)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "median_latency_ms": round(float(np.median(latencies)), 2),
        "num_correct": int(sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)),
        "num_total": len(records),
    }


async def run_phase1_benchmark(run_llm_case_studies: bool = True) -> dict[str, Any]:
    ds = MudestredaDataset()
    vision_fm = VisionDINOv2Tool()
    ts_fm = TimeSeriesGraniteTTMTool()
    vision_fm.load()
    ts_fm.load()

    # Warm up CUDA kernels so latency measurements reflect steady-state inference
    warm_sample = ds.get_split("val")[0]
    warm_p = ds.load_sample_payload(warm_sample.sample_id)
    vision_fm.infer(FMRequest(sample_id=warm_sample.sample_id, payload={"tool_image_path": str(warm_p["tool_image_path"])}))
    ts_fm.infer(FMRequest(sample_id=warm_sample.sample_id, payload={"ts_sequence": warm_p["ts_sequence"]}))

    # 1. Tune adaptive escalation thresholds ONLY on Validation Tool T9
    tuned = _tune_escalation_thresholds_on_val(ds, vision_fm, ts_fm)
    print("Tuned escalation thresholds on Val T9:", tuned)

    planner = TaskPlanningAgent(
        escalation_uncertainty_threshold=tuned["uncertainty_threshold"],
        escalation_anomaly_threshold=tuned["anomaly_threshold"],
    )
    orch = ManufacturingOrchestrator(
        dataset_loader=ds,
        vision_fm=vision_fm,
        ts_fm=ts_fm,
        llm=None,
        planner=planner,
    )

    test_samples = ds.get_split("test")  # 56 unseen Tool T10 samples

    configs = [
        (
            "baseline_a_vision_only",
            "Baseline A: Vision FM Only",
            TaskType.TOOL_WEAR_DETECTION,
            ExecutionPolicy.VISION_ONLY,
        ),
        (
            "baseline_b_ts_only",
            "Baseline B: Time-Series FM Only",
            TaskType.TOOL_WEAR_DETECTION,
            ExecutionPolicy.TS_ONLY,
        ),
        (
            "baseline_c_fixed_fusion",
            "Baseline C: Fixed Multimodal Fusion",
            TaskType.TOOL_WEAR_DETECTION,
            ExecutionPolicy.FIXED_FUSION,
        ),
        (
            "exp_d_agent_adaptive",
            "Experiment D: Agent Adaptive Screening",
            TaskType.TOOL_WEAR_SCREENING,
            ExecutionPolicy.AGENT_ADAPTIVE,
        ),
        (
            "exp_d_agent_multimodal",
            "Experiment D2: Agent Uncertainty-Weighted Fusion",
            TaskType.TOOL_WEAR_DETECTION,
            ExecutionPolicy.AGENT_ADAPTIVE,
        ),
    ]

    experiments_out: dict[str, Any] = {}
    per_sample_table: dict[str, dict[str, Any]] = {
        s.sample_id: {
            "sample_id": s.sample_id,
            "ground_truth": s.label,
            "blade_image_label": s.blade_image_label,
            "ride_id": s.ride_id,
            "blade_id": s.blade_id,
        }
        for s in test_samples
    }

    for exp_key, exp_label, task_type, policy in configs:
        run_rows: list[dict[str, Any]] = []
        for s in test_samples:
            rec = orch.create_initial_record(
                sample_id=s.sample_id,
                task_type=task_type,
                policy=policy,
                step_mode=False,
                use_llm_reasoning=False,
            )
            done = await orch.execute_run(rec, save_to_disk=False)
            fr = done.final_result
            row = {
                "sample_id": s.sample_id,
                "ground_truth": s.label,
                "blade_image_label": s.blade_image_label,
                "predicted_class": fr["predicted_class"],
                "confidence": fr["confidence"],
                "uncertainty_entropy": fr["uncertainty_entropy"],
                "anomaly_score": fr["anomaly_score"],
                "class_probabilities": fr["class_probabilities"],
                "fms_called": done.fms_called,
                "fms_skipped": done.fms_skipped,
                "escalated": done.escalated,
                "total_latency_ms": done.total_latency_ms,
                "correct": fr["predicted_class"] == s.label,
            }
            run_rows.append(row)
            per_sample_table[s.sample_id][exp_key] = {
                "pred": fr["predicted_class"],
                "conf": fr["confidence"],
                "fms_called": done.fms_called,
                "escalated": done.escalated,
                "correct": row["correct"],
            }

        metrics = _compute_metrics(run_rows)
        metrics["label"] = exp_label
        metrics["task_type"] = task_type.value
        metrics["policy"] = policy.value
        metrics["sample_records"] = run_rows
        experiments_out[exp_key] = metrics
        print(
            f"[{exp_label:48s}] Acc={metrics['accuracy']*100:5.1f}% | "
            f"MacroF1={metrics['macro_f1']*100:5.1f}% | "
            f"DulledAUROC={metrics['dulled_auroc']:.3f} | "
            f"AvgFMs={metrics['avg_fm_calls']:.2f} | "
            f"Latency={metrics['avg_latency_ms']:.1f}ms"
        )

    # 2. Task-Aware Routing Audit across all 6 TaskTypes on representative T10 samples (WITH real Qwen2.5 LLM!)
    task_audit: list[dict[str, Any]] = []
    if run_llm_case_studies:
        llm = QwenReasoningLLM()
        llm.load()
        orch_llm = ManufacturingOrchestrator(
            dataset_loader=ds,
            vision_fm=vision_fm,
            ts_fm=ts_fm,
            llm=llm,
            planner=planner,
        )
        # Pick 1 Sharp (early ride), 1 Used (mid ride), 1 Dulled (late ride)
        rep_sharp = next(s for s in test_samples if s.label == "Sharp")
        rep_used = next(s for s in test_samples if s.label == "Used")
        rep_dulled = next(s for s in reversed(test_samples) if s.label == "Dulled")

        audit_cases = [
            (rep_sharp.sample_id, TaskType.VISUAL_FLANK_INSPECTION, ["vision_fm"]),
            (rep_dulled.sample_id, TaskType.SENSOR_DRIFT_MONITORING, ["ts_fm"]),
            (rep_sharp.sample_id, TaskType.TOOL_WEAR_SCREENING, None),  # adaptive
            (rep_used.sample_id, TaskType.TOOL_WEAR_SCREENING, None),  # adaptive
            (rep_dulled.sample_id, TaskType.ROOT_CAUSE_ANALYSIS, ["vision_fm", "ts_fm"]),
            (rep_dulled.sample_id, TaskType.COUNTERMEASURE_RECOMMENDATION, ["vision_fm", "ts_fm"]),
        ]
        for sid, tt, expected_fms in audit_cases:
            rec = orch_llm.create_initial_record(
                sample_id=sid,
                task_type=tt,
                policy=ExecutionPolicy.AGENT_ADAPTIVE,
                step_mode=False,
                use_llm_reasoning=True,
            )
            done = await orch_llm.execute_run(rec, save_to_disk=True)
            task_audit.append(
                {
                    "run_id": done.run_id,
                    "sample_id": sid,
                    "ground_truth": done.ground_truth_label,
                    "task_type": tt.value,
                    "expected_fms": expected_fms,
                    "fms_called": done.fms_called,
                    "fms_skipped": done.fms_skipped,
                    "escalated": done.escalated,
                    "predicted_class": done.final_result.get("predicted_class"),
                    "confidence": done.final_result.get("confidence"),
                    "llm_used": done.nodes["reasoning"].outputs_summary.get("llm_used"),
                    "total_latency_ms": done.total_latency_ms,
                    "summary": done.final_result.get("summary"),
                }
            )

    # 3. Identify concrete Success Cases (multimodal/agent rescues unimodal error) & Failure Cases
    success_cases = []
    failure_cases = []
    for sid, row in per_sample_table.items():
        va = row["baseline_a_vision_only"]
        tb = row["baseline_b_ts_only"]
        ed = row["exp_d_agent_adaptive"]
        ed2 = row["exp_d_agent_multimodal"]
        if (not va["correct"] or not tb["correct"]) and ed2["correct"]:
            success_cases.append(row)
        if not ed["correct"]:
            failure_cases.append(row)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "Mudestreda (Zenodo 8238653)",
        "split": "Tool-based zero-shot split (Train: T1-T8 [404], Val: T9 [52], Test: T10 [56])",
        "num_test_samples": len(test_samples),
        "tuned_thresholds": tuned,
        "models": {
            "vision_fm": vision_fm.info().model_dump(),
            "ts_fm": ts_fm.info().model_dump(),
        },
        "experiments": {
            k: {mk: mv for mk, mv in v.items() if mk != "sample_records"}
            for k, v in experiments_out.items()
        },
        "task_routing_audit": task_audit,
        "success_cases_multimodal_rescue": success_cases[:10],
        "failure_cases_exp_d": failure_cases[:10],
    }

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_json = BENCHMARK_DIR / "phase1_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save detailed per-sample predictions separately
    (BENCHMARK_DIR / "phase1_per_sample.json").write_text(
        json.dumps(list(per_sample_table.values()), indent=2), encoding="utf-8"
    )

    _plot_benchmark_chart(summary, BENCHMARK_DIR / "phase1_comparison.png")
    return summary


def _plot_benchmark_chart(summary: dict[str, Any], out_path: Path) -> None:
    exps = summary["experiments"]
    keys = list(exps.keys())
    labels = [exps[k]["label"].replace(": ", "\n") for k in keys]
    accs = [exps[k]["accuracy"] for k in keys]
    f1s = [exps[k]["macro_f1"] for k in keys]
    aurocs = [exps[k]["dulled_auroc"] for k in keys]
    calls = [exps[k]["avg_fm_calls"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    x = np.arange(len(keys))
    w = 0.25

    axes[0].bar(x - w, accs, w, label="Accuracy", color="#6366f1")
    axes[0].bar(x, f1s, w, label="Macro F1", color="#10b981")
    axes[0].bar(x + w, aurocs, w, label="Dulled AUROC", color="#f59e0b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Unseen Tool T10 Performance (Mudestreda)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, calls, 0.45, color="#06b6d4")
    for idx, c in enumerate(calls):
        axes[1].text(idx, c + 0.04, f"{c:.2f}", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylim(0, 2.35)
    axes[1].set_ylabel("Average Pretrained FM Calls / Sample")
    axes[1].set_title("Compute Efficiency Trade-off")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def run_benchmark_sync() -> dict[str, Any]:
    return asyncio.run(run_phase1_benchmark(run_llm_case_studies=True))
