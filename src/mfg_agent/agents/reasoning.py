"""Reasoning Agent: fuses FM evidence, forms non-causal root-cause hypotheses, and recommends actions."""

from __future__ import annotations

import json
from typing import Any

from mfg_agent.agents.schemas import TaskType
from mfg_agent.config import MUDESTREDA_CLASS_DESCRIPTIONS
from mfg_agent.models.base import FMResult
from mfg_agent.models.llm_qwen import QwenReasoningLLM


SYSTEM_PROMPT = """You are a Manufacturing Reasoning Agent analyzing outputs from pretrained Vision (DINOv2) and Time-Series (IBM Granite TTM-r2) Foundation Models on CNC milling tool wear data (Mudestreda: Sharp / Used / Dulled).

STRICT SCIENTIFIC RULES:
1. Distinguish OBSERVED EVIDENCE (directly measured by FMs) from CANDIDATE ROOT CAUSES (hypotheses).
2. Mudestreda does NOT contain ground-truth causal labels (e.g., coolant failure or feed-rate error). NEVER assert a root cause as proven fact — phrase causes strictly as hypotheses with confidence levels ("low", "medium", "high").
3. Express uncertainty explicitly based on model entropy and cross-modal agreement.
4. Be concise (each string under 28 words) so the JSON stays compact and complete.
5. Reply ONLY with a single valid JSON object matching this exact schema:
{
  "summary": "2-3 concise sentences explaining the diagnosis and uncertainty",
  "root_cause_candidates": [
    {"hypothesis": "short hypothesis", "confidence": "low|medium|high", "evidence": "which observed signal supports it"}
  ],
  "recommended_actions": ["action 1", "action 2", "action 3"]
}"""


class ReasoningAgent:
    """Synthesizes multimodal FM findings with optional Qwen2.5-1.5B-Instruct reasoning."""

    def __init__(self, llm: QwenReasoningLLM | None = None) -> None:
        self.llm = llm

    def reason(
        self,
        task_type: TaskType,
        sample_meta: dict[str, Any],
        fused: dict[str, Any],
        vision_result: FMResult | None,
        ts_result: FMResult | None,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        observed_evidence = self._build_observed_evidence(
            sample_meta, fused, vision_result, ts_result
        )
        fallback = self._deterministic_synthesis(
            task_type, sample_meta, fused, vision_result, ts_result, observed_evidence
        )

        llm_used = False
        llm_latency_ms = 0.0
        llm_raw = None

        if use_llm and self.llm is not None:
            compact_context = {
                "task": task_type.value,
                "sample_id": sample_meta.get("sample_id"),
                "tool_id": sample_meta.get("tool_id"),
                "ride_id": sample_meta.get("ride_id"),
                "fused_prediction": fused["predicted_class"],
                "fused_confidence": fused["confidence"],
                "fused_uncertainty_entropy": fused["uncertainty_entropy"],
                "fused_anomaly_score": fused["anomaly_score"],
                "cross_modal_agreement": fused.get("cross_modal_agreement"),
                "observed_evidence": observed_evidence,
            }
            user_prompt = (
                "Analyze this multimodal CNC milling inspection evidence and return the JSON object:\n"
                + json.dumps(compact_context, indent=2)
            )
            try:
                parsed, raw_text, llm_latency_ms = self.llm.generate_json(
                    SYSTEM_PROMPT, user_prompt, max_new_tokens=512
                )
                llm_raw = raw_text
                if parsed and isinstance(parsed.get("summary"), str):
                    llm_used = True
                    candidates = parsed.get("root_cause_candidates")
                    actions = parsed.get("recommended_actions")
                    return {
                        "predicted_class": fused["predicted_class"],
                        "class_probabilities": fused["class_probabilities"],
                        "confidence": fused["confidence"],
                        "uncertainty_entropy": fused["uncertainty_entropy"],
                        "uncertainty_level": self._uncertainty_level(fused["uncertainty_entropy"]),
                        "anomaly_score": fused["anomaly_score"],
                        "summary": parsed["summary"],
                        "observed_evidence": observed_evidence,
                        "root_cause_candidates": (
                            candidates
                            if isinstance(candidates, list) and len(candidates) > 0
                            else fallback["root_cause_candidates"]
                        ),
                        "recommended_actions": (
                            actions
                            if isinstance(actions, list) and len(actions) > 0
                            else fallback["recommended_actions"]
                        ),
                        "llm_used": llm_used,
                        "llm_model_id": self.llm.info().model_id,
                        "llm_latency_ms": llm_latency_ms,
                        "llm_raw_output": llm_raw,
                        "causal_disclaimer": (
                            "Root-cause items are evidence-grounded hypotheses only; "
                            "Mudestreda contains wear-state labels without causal ground-truth annotations."
                        ),
                    }
            except Exception as exc:
                fallback["llm_error"] = str(exc)

        fallback["llm_used"] = llm_used
        fallback["llm_latency_ms"] = llm_latency_ms
        return fallback

    @staticmethod
    def _uncertainty_level(entropy: float) -> str:
        if entropy < 0.35:
            return "low"
        if entropy < 0.65:
            return "moderate"
        return "high"

    @staticmethod
    def _build_observed_evidence(
        sample_meta: dict[str, Any],
        fused: dict[str, Any],
        vision_result: FMResult | None,
        ts_result: FMResult | None,
    ) -> list[str]:
        ev: list[str] = []
        pred = fused["predicted_class"]
        ev.append(
            f"Fused tool wear estimate: '{pred}' ({MUDESTREDA_CLASS_DESCRIPTIONS.get(pred, '')}) "
            f"with confidence {fused['confidence']:.2%}, normalized entropy {fused['uncertainty_entropy']:.3f}, "
            f"and anomaly score {fused['anomaly_score']:.3f}."
        )
        if vision_result is not None:
            dom_q = vision_result.spatial_features.get("dominant_quadrant", "unknown")
            hi_ratio = vision_result.spatial_features.get("high_salience_patch_ratio", 0.0)
            ev.append(
                f"Vision FM (DINOv2-base): predicted '{vision_result.predicted_class}' "
                f"(conf={vision_result.confidence:.2%}, anomaly={vision_result.anomaly_score:.3f}); "
                f"spatial patch salience concentrated in {dom_q} (high-salience ratio={hi_ratio:.2%})."
            )
        if ts_result is not None:
            rmse = ts_result.forecast_metrics.get("overall_rmse", 0.0)
            max_ch = ts_result.forecast_metrics.get("max_residual_channel", "unknown")
            dom_ax = ts_result.temporal_patterns.get("dominant_force_axis", "unknown")
            hf_ratio = ts_result.temporal_patterns.get("mean_hf_wear_ratio", 0.0)
            ev.append(
                f"Time-Series FM (IBM Granite TTM-r2): predicted '{ts_result.predicted_class}' "
                f"(conf={ts_result.confidence:.2%}, anomaly={ts_result.anomaly_score:.3f}); "
                f"zero-shot forecast RMSE={rmse:.4f} (peak residual on {max_ch}), "
                f"dominant force axis={dom_ax}, high-frequency band ratio={hf_ratio:.3f}."
            )
        if vision_result is not None and ts_result is not None:
            agree = fused.get("cross_modal_agreement")
            if vision_result.predicted_class == ts_result.predicted_class:
                ev.append(
                    f"Cross-modal consistency: Vision FM and Time-Series FM AGREE on "
                    f"'{vision_result.predicted_class}' (agreement score={agree:.3f})."
                )
            else:
                ev.append(
                    f"Cross-modal discrepancy: Vision FM predicts '{vision_result.predicted_class}' "
                    f"while Time-Series FM predicts '{ts_result.predicted_class}' "
                    f"(agreement score={agree:.3f}) — elevates diagnostic uncertainty."
                )
        if sample_meta.get("ride_id") is not None:
            ev.append(
                f"Process context: Tool {sample_meta.get('tool_id')}, Ride {sample_meta.get('ride_id')}, "
                f"Blade {sample_meta.get('blade_id')}."
            )
        return ev

    def _deterministic_synthesis(
        self,
        task_type: TaskType,
        sample_meta: dict[str, Any],
        fused: dict[str, Any],
        vision_result: FMResult | None,
        ts_result: FMResult | None,
        observed_evidence: list[str],
    ) -> dict[str, Any]:
        pred = fused["predicted_class"]
        unc_lvl = self._uncertainty_level(fused["uncertainty_entropy"])
        candidates: list[dict[str, str]] = []
        actions: list[str] = []

        if pred == "Dulled":
            candidates.append(
                {
                    "hypothesis": "Progressive abrasive/adhesive flank wear exceeding 110 um threshold",
                    "confidence": "high" if unc_lvl == "low" else "medium",
                    "evidence": "High Dulled posterior probability and elevated distance from Sharp prototype.",
                }
            )
            if ts_result is not None:
                candidates.append(
                    {
                        "hypothesis": "Elevated cutting resistance or high-frequency chatter from worn edge",
                        "confidence": "medium",
                        "evidence": (
                            f"Granite TTM forecast RMSE={ts_result.forecast_metrics.get('overall_rmse', 0):.4f} "
                            f"with max residual on {ts_result.forecast_metrics.get('max_residual_channel', 'N/A')}."
                        ),
                    }
                )
            actions = [
                "Schedule immediate tool indexing/replacement before next milling pass to prevent workpiece damage.",
                "Verify flank wear width optically with microscope metrology (>= 110 um critical band).",
                "Inspect workpiece surface finish on the latest pass and log tool life endpoint for Tool "
                f"{sample_meta.get('tool_id', '?')}.",
            ]
        elif pred == "Used":
            candidates.append(
                {
                    "hypothesis": "Normal mid-lifecycle flank wear progression (71-110 um operating band)",
                    "confidence": "medium",
                    "evidence": "Intermediate embedding proximity between Sharp and Dulled tool prototypes.",
                }
            )
            if vision_result and ts_result and vision_result.predicted_class != ts_result.predicted_class:
                candidates.append(
                    {
                        "hypothesis": "Localized blade edge wear not yet uniformly reflected across force axes",
                        "confidence": "low",
                        "evidence": (
                            f"Vision ({vision_result.predicted_class}) vs Time-Series ({ts_result.predicted_class}) divergence."
                        ),
                    }
                )
            actions = [
                "Continue machining under heightened monitoring; prepare replacement tool on standby.",
                "Trigger multimodal verification (Vision + Force TS) on the next 1-2 milling rides.",
                "Track Fx/Fy/Fz high-frequency energy trend for accelerated wear onset.",
            ]
        else:  # Sharp
            candidates.append(
                {
                    "hypothesis": "Healthy cutting edge geometry within nominal Sharp tolerance (< 71 um)",
                    "confidence": "high" if unc_lvl == "low" else "medium",
                    "evidence": "Close cosine proximity to Sharp training prototypes and low anomaly score.",
                }
            )
            actions = [
                "Maintain standard CNC milling feed/spindle parameters.",
                "Keep fast single-FM screening active; escalate to multimodal check only if entropy rises.",
            ]

        summary = (
            f"Diagnosed tool state as '{pred}' (confidence {fused['confidence']:.1%}, "
            f"{unc_lvl} uncertainty, anomaly score {fused['anomaly_score']:.2f}) for sample "
            f"{sample_meta.get('sample_id')} under task '{task_type.value}'."
        )

        return {
            "predicted_class": pred,
            "class_probabilities": fused["class_probabilities"],
            "confidence": fused["confidence"],
            "uncertainty_entropy": fused["uncertainty_entropy"],
            "uncertainty_level": unc_lvl,
            "anomaly_score": fused["anomaly_score"],
            "summary": summary,
            "observed_evidence": observed_evidence,
            "root_cause_candidates": candidates,
            "recommended_actions": actions,
            "llm_used": False,
            "llm_model_id": self.llm.info().model_id if self.llm else None,
            "llm_latency_ms": 0.0,
            "causal_disclaimer": (
                "Root-cause items are evidence-grounded hypotheses only; "
                "Mudestreda contains wear-state labels without causal ground-truth annotations."
            ),
        }
