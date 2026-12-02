"""Text / Log Foundation Model: BAAI/bge-small-en-v1.5 (Process & Maintenance Log Embedding Retriever)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer

from mfg_agent.models.base import FMInfo, FMModality, FMRequest, FMResult, FoundationModelTool

BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"


def _norm_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / math.log(len(p)))


class LogBGETool(FoundationModelTool):
    """Frozen BGE-Small Text/Log FM indexing historical machine logs for k-NN incident retrieval & 2D PCA map."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer: AutoTokenizer | None = None
        self.model: AutoModel | None = None
        # Indexed corpora keyed by dataset_id
        self.corpora: dict[str, dict[str, Any]] = {}

    def load(self) -> None:
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_ID)
            self.model = AutoModel.from_pretrained(BGE_MODEL_ID).to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)

    def info(self) -> FMInfo:
        return FMInfo(
            name="Text / Log FM (BGE-Small-EN-v1.5)",
            model_id=BGE_MODEL_ID,
            modality=FMModality.TEXT,
            license="MIT",
            parameters_approx="33.4M (frozen, 384-d embeddings)",
            supported_outputs=[
                "embedding",
                "similar_incident_retrieval",
                "classification",
                "anomaly_score",
                "embedding_2d_map",
            ],
            device=self.device,
            loaded=self.model is not None,
            fine_tuned=False,
            auxiliary_probe_description="Zero-shot cosine k-NN retrieval over historical machine/process logs (no weight tuning).",
        )

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.load()
        assert self.tokenizer is not None and self.model is not None
        inp = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        out = self.model(**inp).last_hidden_state[:, 0]  # CLS
        emb = torch.nn.functional.normalize(out, p=2, dim=-1).detach().float().cpu().numpy()
        return emb

    def build_index(self, dataset_id: str, docs: list[dict[str, Any]]) -> None:
        """Index historical logs and fit 2D PCA projection for live visualization."""
        texts = [d["text"] for d in docs]
        embs = self.encode_texts(texts)  # (N, 384)
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(embs)
        self.corpora[dataset_id] = {
            "docs": docs,
            "embs": embs,
            "pca": pca,
            "coords": coords,
            "classes": sorted({d["label"] for d in docs}),
        }

    def infer(self, request: FMRequest) -> FMResult:
        t0 = time.perf_counter()
        log_text = request.payload.get("log_text")
        dataset_id = request.metadata.get("dataset_id", "ai4i2020")
        if not log_text:
            raise ValueError("LogBGETool requires payload['log_text']")

        q_emb = self.encode_texts([log_text])[0]  # (384,)
        corpus = self.corpora.get(dataset_id)

        top_matches: list[dict[str, Any]] = []
        class_probs: dict[str, float] = {}
        pred_class = "Normal"
        conf = 0.5
        entropy = 0.5
        anomaly_score = 0.5
        emb_map: dict[str, Any] = {}

        if corpus is not None:
            sims = corpus["embs"] @ q_emb  # cosine similarity
            top_idx = np.argsort(-sims)[:7]
            for idx in top_idx[:4]:
                doc = corpus["docs"][int(idx)]
                top_matches.append(
                    {
                        "id": doc["id"],
                        "label": doc["label"],
                        "similarity": round(float(sims[int(idx)]), 4),
                        "text": doc["text"],
                    }
                )

            # Softmax-weighted k-NN vote over top-7 neighbors
            classes = corpus["classes"]
            weights = np.exp((sims[top_idx] - sims[top_idx].max()) * 18.0)
            weights /= weights.sum() + 1e-12
            vote = {c: 0.0 for c in classes}
            for w, idx in zip(weights, top_idx):
                vote[corpus["docs"][int(idx)]["label"]] += float(w)

            probs_arr = np.array([vote[c] for c in classes], dtype=np.float64)
            pred_idx = int(np.argmax(probs_arr))
            pred_class = classes[pred_idx]
            conf = float(probs_arr[pred_idx])
            entropy = _norm_entropy(probs_arr)
            class_probs = {classes[i]: round(float(probs_arr[i]), 4) for i in range(len(classes))}

            normal_key = "Normal" if "Normal" in classes else ("Sharp" if "Sharp" in classes else classes[0])
            anomaly_score = float(np.clip(1.0 - vote.get(normal_key, 0.0), 0.0, 1.0))

            # 2D PCA map payload
            q_xy = corpus["pca"].transform(q_emb.reshape(1, -1))[0]
            emb_map = {
                "title": "BGE-Small 공정/정비 로그 2D 임베딩 공간 (PCA)",
                "points_by_class": {
                    c: {
                        "x": [round(float(corpus["coords"][i, 0]), 3) for i, d in enumerate(corpus["docs"]) if d["label"] == c],
                        "y": [round(float(corpus["coords"][i, 1]), 3) for i, d in enumerate(corpus["docs"]) if d["label"] == c],
                    }
                    for c in classes
                },
                "current_sample": {"x": round(float(q_xy[0]), 3), "y": round(float(q_xy[1]), 3), "label": request.sample_id},
            }

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FMResult(
            model_name="Text / Log FM (BGE-Small-EN-v1.5)",
            model_id=BGE_MODEL_ID,
            license="MIT",
            modality=FMModality.TEXT,
            sample_id=request.sample_id,
            latency_ms=round(latency_ms, 2),
            device=self.device,
            fine_tuned=False,
            auxiliary_probe_info="Zero-shot BGE-Small cosine k-NN incident log retrieval.",
            raw_command={
                "tool": "log_bge",
                "model_id": BGE_MODEL_ID,
                "dataset_id": dataset_id,
                "k_neighbors": 7,
                "fine_tuned": False,
            },
            predicted_class=pred_class,
            class_probabilities=class_probs,
            confidence=round(conf, 4),
            uncertainty_entropy=round(entropy, 4),
            anomaly_score=round(anomaly_score, 4),
            embedding_dim=int(q_emb.shape[0]),
            embedding_norm=round(float(np.linalg.norm(q_emb)), 4),
            embedding_preview=[round(float(v), 4) for v in q_emb[:8]],
            feature_attribution={"top_similar_logs": top_matches},
            visualization_data={
                "log_text": log_text,
                "class_probabilities": class_probs,
                "top_similar_logs": top_matches,
                "embedding_2d_map": emb_map,
            },
        )
