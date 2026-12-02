"""Build Train-only frozen FM reference caches & 2D PCA maps for MVTec metal_nut and AI4I 2020."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

from mfg_agent.data.datasets_registry import AI4IDataset, MVTecMetalNutDataset
from mfg_agent.models.ts_granite_ttm import TimeSeriesGraniteTTMTool
from mfg_agent.models.vision_dinov2 import VisionDINOv2Tool


def main() -> None:
    # 1. MVTec metal_nut: fit zero-defect one-class DINOv2 reference strictly on train/good (60 images)
    mvtec = MVTecMetalNutDataset()
    vfm = VisionDINOv2Tool()
    vfm.load()
    good_train = mvtec.get_split("train")
    good_embs = np.stack(
        [vfm.extract_features_from_image(s["tool_image_path"])["embedding"] for s in good_train],
        axis=0,
    )
    mv_info = vfm.fit_mvtec_oneclass(good_embs)
    print("MVTec one-class DINOv2 ref:", mv_info)

    # 2. AI4I 2020: fit 5-mode Granite TTM probe strictly on Train rows [128..6499]
    ai4i = AI4IDataset()
    tfm = TimeSeriesGraniteTTMTool()
    tfm.load()

    train_embs = []
    train_labels = []
    counts: dict[str, int] = {}
    for idx in range(128, 6500):
        row = ai4i.df.iloc[idx]
        mode = str(row["failure_mode"])
        limit = 35 if mode == "Normal" else 25
        if counts.get(mode, 0) >= limit:
            continue
        counts[mode] = counts.get(mode, 0) + 1
        win_df = ai4i.df.iloc[idx - 127 : idx + 1]
        raw_vals = win_df[ai4i.FEATURE_COLS].values.astype(np.float32)
        norm_vals = (raw_vals - ai4i.col_mean) / ai4i.col_std
        power = (raw_vals[:, 2] * raw_vals[:, 3]) / 60000.0
        power_norm = (power - power.mean()) / (power.std() + 1e-4)
        seq_128x6 = np.column_stack([norm_vals, power_norm]).astype(np.float32)
        seq_608x6 = np.stack(
            [zoom(seq_128x6[:, c], 608.0 / 128.0, order=1)[:608] for c in range(6)],
            axis=-1,
        ).astype(np.float32)
        feats = tfm.extract_features_from_sequence(seq_608x6)
        train_embs.append(feats["embedding_ext"])
        train_labels.append(mode)

    ai_info = tfm.fit_ai4i_probe(np.stack(train_embs, axis=0), train_labels)
    print("AI4I 5-mode Granite TTM probe:", ai_info, "| counts:", counts)


if __name__ == "__main__":
    main()
