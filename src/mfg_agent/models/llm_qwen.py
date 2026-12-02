"""Reasoning & Planning LLM wrapper: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mfg_agent.config import LLM_FM_ID, LLM_FM_LICENSE
from mfg_agent.models.base import FMInfo, FMModality


class QwenReasoningLLM:
    """Local pretrained Qwen2.5-1.5B-Instruct for Agent reasoning, evidence synthesis, and actions."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer: AutoTokenizer | None = None
        self.model: AutoModelForCausalLM | None = None

    def load(self) -> None:
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(LLM_FM_ID)
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            self.model = (
                AutoModelForCausalLM.from_pretrained(LLM_FM_ID, torch_dtype=dtype)
                .to(self.device)
                .eval()
            )

    def info(self) -> FMInfo:
        return FMInfo(
            name="Agent Reasoning LLM (Qwen2.5-1.5B-Instruct)",
            model_id=LLM_FM_ID,
            modality=FMModality.TEXT,
            license=LLM_FM_LICENSE,
            parameters_approx="1.54B (bf16, frozen)",
            supported_outputs=["structured_reasoning", "root_cause_candidates", "countermeasures"],
            device=self.device,
            loaded=self.model is not None,
            fine_tuned=False,
        )

    @torch.inference_mode()
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 380,
    ) -> tuple[dict[str, Any] | None, str, float]:
        """Generate structured JSON response from Qwen2.5-1.5B-Instruct."""
        self.load()
        assert self.tokenizer is not None and self.model is not None

        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)
        gen_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        raw_text = self.tokenizer.decode(
            gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed = _extract_json_object(raw_text)
        return parsed, raw_text, round(latency_ms, 2)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse the first JSON object from an LLM reply."""
    text = text.strip()
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else text
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # Fallback: find outermost { ... }
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None
