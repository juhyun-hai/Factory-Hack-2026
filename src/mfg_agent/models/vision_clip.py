"""Vision-Language Foundation Model 2: openai/clip-vit-base-patch32 (Zero-Shot Defect Matching)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from mfg_agent.models.base import FMInfo, FMModality, FMRequest, FMResult, FoundationModelTool

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

DATASET_PROMPTS: dict[str, dict[str, list[str]]] = {
    "mudestreda": {
        "Sharp": [
            "a microscope photo of a clean sharp new steel milling cutting edge without wear",
            "an intact polished metal milling blade with sharp geometry",
        ],
        "Used": [
            "a microscope photo of a moderately used milling tool edge with mild flank wear marks",
            "a partially worn metal cutting blade showing light abrasion",
        ],
        "Dulled": [
            "a microscope photo of a heavily worn dulled damaged milling cutting tool with severe abrasion and chipping",
            "a severely degraded burned rough metal cutting edge",
        ],
    },
    "mvtec_metal_nut": {
        "good": [
            "a photo of a clean intact undamaged metal hex nut",
            "a normal defect-free metallic industrial nut",
        ],
        "bent": [
            "a photo of a bent deformed warped metal nut with damaged edges",
            "a mechanically crushed distorted metallic nut",
        ],
        "color": [
            "a photo of a metal nut with paint stain discoloration or blue colored spot defect",
            "a discolored contaminated metallic nut surface",
        ],
        "flip": [
            "a photo of an upside down flipped metal nut showing the wrong back face",
            "an inverted industrial metal nut with flipped orientation",
        ],
        "scratch": [
            "a photo of a metal nut with deep surface scratch gouge marks on the metal",
            "a scratched abraded metallic nut surface",
        ],
    },
}


def _norm_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / math.log(len(p)))


class VisionCLIPTool(FoundationModelTool):
    """Frozen CLIP ViT-B/32 performing true zero-shot vision-language defect classification."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor: CLIPProcessor | None = None
        self.model: CLIPModel | None = None

    def load(self) -> None:
        if self.model is None:
            self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
            self.model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)

    def info(self) -> FMInfo:
        return FMInfo(
            name="Vision-Language FM (CLIP ViT-B/32)",
            model_id=CLIP_MODEL_ID,
            modality=FMModality.VISION,
            license="MIT",
            parameters_approx="151M (frozen, true zero-shot)",
            supported_outputs=[
                "embedding",
                "zero_shot_classification",
                "prompt_similarity",
                "anomaly_score",
                "uncertainty",
            ],
            device=self.device,
            loaded=self.model is not None,
            fine_tuned=False,
            auxiliary_probe_description="Pure Zero-Shot Vision-Language cosine similarity (NO training or linear probe required).",
        )

    @torch.inference_mode()
    def infer(self, request: FMRequest) -> FMResult:
        self.load()
        assert self.processor is not None and self.model is not None

        t0 = time.perf_counter()
        image_path = request.payload.get("tool_image_path")
        tool_image_url = request.payload.get("tool_image_url")
        dataset_id = request.metadata.get("dataset_id", "mudestreda")
        prompt_map = DATASET_PROMPTS.get(dataset_id, DATASET_PROMPTS["mudestreda"])

        img = Image.open(image_path).convert("RGB")
        classes = list(prompt_map.keys())
        all_prompts: list[str] = []
        class_slices: list[tuple[int, int]] = []
        for cname in classes:
            start = len(all_prompts)
            all_prompts.extend(prompt_map[cname])
            class_slices.append((start, len(all_prompts)))

        inputs = self.processor(
            text=all_prompts, images=img, return_tensors="pt", padding=True
        ).to(self.device)
        outputs = self.model(**inputs)

        # Cosine similarities (raw image-text dot products * logit_scale)
        logits = outputs.logits_per_image[0].detach().float().cpu().numpy()  # (num_prompts,)
        img_emb = outputs.image_embeds[0].detach().float().cpu().numpy()  # (512,)

        # Aggregate prompt logits per class via mean
        class_logits = np.array([logits[s:e].mean() for s, e in class_slices], dtype=np.float64)
        # Softmax with mild temperature so zero-shot probabilities are well-calibrated
        scaled = (class_logits - class_logits.max()) / 1.8
        probs = np.exp(scaled) / np.sum(np.exp(scaled))

        pred_idx = int(np.argmax(probs))
        pred_class = classes[pred_idx]
        conf = float(probs[pred_idx])
        entropy = _norm_entropy(probs)

        # Anomaly score = 1 - P(normal class)
        normal_key = "Sharp" if "Sharp" in classes else "good"
        normal_idx = classes.index(normal_key) if normal_key in classes else 0
        anomaly_score = float(np.clip(1.0 - probs[normal_idx], 0.0, 1.0))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        class_probs = {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))}
        prompt_scores = {
            classes[i]: round(float(class_logits[i]), 3) for i in range(len(classes))
        }

        return FMResult(
            model_name="Vision-Language FM (CLIP ViT-B/32)",
            model_id=CLIP_MODEL_ID,
            license="MIT",
            modality=FMModality.VISION,
            sample_id=request.sample_id,
            latency_ms=round(latency_ms, 2),
            device=self.device,
            fine_tuned=False,
            auxiliary_probe_info="Pure zero-shot image-text matching (0 training samples used).",
            raw_command={
                "tool": "vision_clip",
                "model_id": CLIP_MODEL_ID,
                "dataset_id": dataset_id,
                "zero_shot_classes": classes,
                "fine_tuned": False,
            },
            predicted_class=pred_class,
            class_probabilities=class_probs,
            confidence=round(conf, 4),
            uncertainty_entropy=round(entropy, 4),
            anomaly_score=round(anomaly_score, 4),
            embedding_dim=int(img_emb.shape[0]),
            embedding_norm=round(float(np.linalg.norm(img_emb)), 4),
            embedding_preview=[round(float(v), 4) for v in img_emb[:8]],
            feature_attribution={"zero_shot_prompt_logits": prompt_scores},
            visualization_data={
                "tool_image_url": tool_image_url,
                "class_probabilities": class_probs,
                "prompt_logits": prompt_scores,
            },
        )
