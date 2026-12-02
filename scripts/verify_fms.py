"""Verify pretrained Vision FM (DINOv2), TS FM (Granite TTM-r2), and LLM (Qwen2.5) on Mudestreda.

Extracts frozen FM embeddings strictly without fine-tuning the FMs, fits lightweight
auxiliary readout probes ONLY on Train tools (T1-T8) using Val tool (T9) for C selection
(Test tool T10 strictly held out), and runs live inference verification on unseen T10 samples.
"""

from __future__ import annotations

import json
import time

import numpy as np
from tqdm import tqdm

from mfg_agent.config import CACHE_DIR
from mfg_agent.data.mudestreda import MudestredaDataset
from mfg_agent.models.base import FMRequest
from mfg_agent.models.llm_qwen import QwenReasoningLLM
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool
from mfg_agent.models.vision_dinov2 import VisionDINOv2Tool


def main() -> None:
    ds = MudestredaDataset()
    vision_fm = VisionDINOv2Tool()
    ts_fm = TimeSeriesGraniteTTMTool()
    vision_fm.load()
    ts_fm.load()

    print("=== Loaded Pretrained Foundation Models (FROZEN, Fine-Tuning = False) ===")
    print("Vision:", vision_fm.info().model_dump())
    print("TS    :", ts_fm.info().model_dump())

    t0 = time.perf_counter()
    split_vision_embs: dict[str, np.ndarray] = {}
    split_ts_embs: dict[str, np.ndarray] = {}
    split_labels: dict[str, list[str]] = {}
    split_ids: dict[str, list[str]] = {}

    for split in ("train", "val", "test"):
        samples = ds.get_split(split)
        v_list, t_list, y_list, id_list = [], [], [], []
        for s in tqdm(samples, desc=f"Extracting frozen FM embeddings [{split}]"):
            payload = ds.load_sample_payload(s.sample_id)
            vf = vision_fm.extract_features_from_image(payload["tool_image_path"])
            tf = ts_fm.extract_features_from_sequence(payload["ts_sequence"])
            v_list.append(vf["embedding"])
            t_list.append(tf["embedding"])
            y_list.append(s.label)
            id_list.append(s.sample_id)
        split_vision_embs[split] = np.stack(v_list, axis=0)
        split_ts_embs[split] = np.stack(t_list, axis=0)
        split_labels[split] = y_list
        split_ids[split] = id_list

    np.savez_compressed(
        CACHE_DIR / "mudestreda_frozen_embeddings.npz",
        train_vision=split_vision_embs["train"],
        val_vision=split_vision_embs["val"],
        test_vision=split_vision_embs["test"],
        train_ts=split_ts_embs["train"],
        val_ts=split_ts_embs["val"],
        test_ts=split_ts_embs["test"],
        train_labels=np.array(split_labels["train"]),
        val_labels=np.array(split_labels["val"]),
        test_labels=np.array(split_labels["test"]),
        train_ids=np.array(split_ids["train"]),
        val_ids=np.array(split_ids["val"]),
        test_ids=np.array(split_ids["test"]),
    )
    print(f"Extracted all 512 frozen embeddings in {time.perf_counter() - t0:.1f}s")

    v_fit = vision_fm.fit_auxiliary_probe(
        split_vision_embs["train"],
        split_labels["train"],
        split_vision_embs["val"],
        split_labels["val"],
    )
    t_fit = ts_fm.fit_auxiliary_probe(
        split_ts_embs["train"],
        split_labels["train"],
        split_ts_embs["val"],
        split_labels["val"],
    )
    print("Vision auxiliary probe fit (Train T1-T8, Val T9):", v_fit)
    print("TS auxiliary probe fit     (Train T1-T8, Val T9):", t_fit)

    # Verify live FM inference on two contrasting unseen Test T10 samples (early sharp vs late dulled)
    test_samples = ds.get_split("test")
    sample_check_ids = [test_samples[0].sample_id, test_samples[-1].sample_id]
    print("\n=== Live Pretrained FM Inference on Unseen Tool T10 Samples ===")
    for sid in sample_check_ids:
        payload = ds.load_sample_payload(sid)
        vres = vision_fm.infer(
            FMRequest(
                sample_id=sid,
                payload={
                    "tool_image_path": str(payload["tool_image_path"]),
                    "tool_image_url": payload["tool_image_url"],
                },
            )
        )
        tres = ts_fm.infer(
            FMRequest(
                sample_id=sid,
                payload={"ts_sequence": payload["ts_sequence"]},
            )
        )
        print(
            f"\n[{sid}] Ground Truth = {payload['label']} (blade={payload['blade_image_label']})"
        )
        print(
            f"  Vision DINOv2 : pred={vres.predicted_class:6s} | conf={vres.confidence:.3f} | "
            f"H={vres.uncertainty_entropy:.3f} | anom={vres.anomaly_score:.3f} | {vres.latency_ms:.1f} ms"
        )
        print(
            f"  TS Granite TTM: pred={tres.predicted_class:6s} | conf={tres.confidence:.3f} | "
            f"H={tres.uncertainty_entropy:.3f} | anom={tres.anomaly_score:.3f} | "
            f"RMSE={tres.forecast_metrics['overall_rmse']:.4f} | {tres.latency_ms:.1f} ms"
        )

    # Quick Qwen2.5 structured JSON reasoning verification
    llm = QwenReasoningLLM()
    llm.load()
    parsed, raw, lat = llm.generate_json(
        "Return a valid JSON object with keys 'diagnosis' and 'uncertainty'.",
        "Vision FM predicts Dulled (0.91), Time-Series FM predicts Dulled (0.87), forecast RMSE elevated.",
        max_new_tokens=96,
    )
    print(f"\n[LLM Qwen2.5-1.5B-Instruct] {lat:.1f} ms | parsed={json.dumps(parsed)}")


if __name__ == "__main__":
    main()
