"""Inspect and verify downloaded Mudestreda multimodal dataset."""

from __future__ import annotations

import json
from mfg_agent.data.mudestreda import MudestredaDataset


def main() -> None:
    ds = MudestredaDataset()
    print(json.dumps(ds.summary(), indent=2))
    sample_id = ds.get_split("test")[0].sample_id
    payload = ds.load_sample_payload(sample_id)
    seq = payload["ts_sequence"]
    print(
        f"\nVerified multimodal payload for {sample_id}: "
        f"img_size={payload['image_size']}, ts_shape={seq.shape}, "
        f"ts_min={seq.min():.4f}, ts_max={seq.max():.4f}"
    )


if __name__ == "__main__":
    main()
