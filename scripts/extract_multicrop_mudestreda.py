"""Extract aspect-ratio-preserving Multi-Crop DINOv2 (for 1550x500 tool panorama)
and frozen DINOv2 spectrogram texture embeddings across all 512 Mudestreda samples.
100% frozen pretrained facebook/dinov2-base weights (zero fine-tuning).
"""

from __future__ import annotations

import time
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from mfg_agent.config import CACHE_DIR, VISION_FM_ID
from mfg_agent.data.mudestreda import MudestredaDataset


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(VISION_FM_ID)
    model = AutoModel.from_pretrained(VISION_FM_ID).to(device).eval()

    ds = MudestredaDataset()
    z = np.load(CACHE_DIR / "mudestreda_frozen_embeddings.npz", allow_pickle=True)
    all_ids = [str(x) for x in np.concatenate([z["train_ids"], z["val_ids"], z["test_ids"]])]

    multicrop_embs = []
    spec_dino_embs = []

    for sid in tqdm(all_ids, desc="Extracting Multi-Crop Tool + Spec DINOv2 (frozen)"):
        s = ds.get_sample(sid)

        # 1. Aspect-preserving 3-crop + global batch for 1550x500 panorama!
        im = Image.open(s.tool_image_path).convert("RGB")
        w, h = im.size  # 1550, 500
        # 3 overlapping 500x500 crops spanning left, center, right of cutting edge + full global
        crop_l = im.crop((0, 0, h, h))
        crop_c = im.crop(((w - h) // 2, 0, (w + h) // 2, h))
        crop_r = im.crop((w - h, 0, w, h))
        batch_imgs = [im, crop_l, crop_c, crop_r]

        inp = proc(images=batch_imgs, return_tensors="pt").to(device)
        out = model(**inp).last_hidden_state  # (4, 257, 768)
        cls_all = out[:, 0].float().cpu().numpy()  # (4, 768)
        pm_all = out[:, 1:].mean(dim=1).float().cpu().numpy()  # (4, 768)
        # Global CLS + mean of 3 high-res crops CLS + mean of 3 crops patch_mean (2304-dim)
        mc_vec = np.concatenate([cls_all[0], cls_all[1:].mean(axis=0), pm_all[1:].mean(axis=0)], axis=0)
        multicrop_embs.append(mc_vec.astype(np.float32))

        # 2. Frozen DINOv2 2D time-frequency features for spec_x, spec_y, spec_z
        specs = [
            Image.open(s.spec_x_path).convert("RGB"),
            Image.open(s.spec_y_path).convert("RGB"),
            Image.open(s.spec_z_path).convert("RGB"),
        ]
        sinp = proc(images=specs, return_tensors="pt").to(device)
        sout = model(**sinp).last_hidden_state[:, 0].float().cpu().numpy()  # (3, 768)
        spec_dino_embs.append(sout.reshape(-1).astype(np.float32))  # 2304-dim

    np.savez_compressed(
        CACHE_DIR / "mudestreda_enhanced_frozen.npz",
        ids=np.array(all_ids),
        vision_multicrop=np.stack(multicrop_embs, axis=0),
        spec_dino=np.stack(spec_dino_embs, axis=0),
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s! Shapes: mc={multicrop_embs[0].shape}, spec={spec_dino_embs[0].shape}")


if __name__ == "__main__":
    main()
