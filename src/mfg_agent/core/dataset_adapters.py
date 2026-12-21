"""Dataset-Specific Fine-Tuned FM Adapters & Normal-Only Target Validation Utilities.

Implements:
  1. ResidualPatchAdapter (PyTorch nn.Module): lightweight LoRA-style residual adapter on top of
     frozen DINOv2 patch embeddings, fine-tuned with AdamW on each source manufacturing dataset
     (MVTec AD, VisA, MulSen-AD Source RGB/IR/3D, Mudestreda Spectrogram).
  2. Normal-Only Synthetic Defect Validation Generator: creates realistic local surface/thermal/3D
     perturbations strictly from held-out target normal samples (ZERO test-label leakage!) so the
     LLM Agent can run autonomous Leave-One-Dataset-Out Ablation legitimately.
  3. Surviving-Datasets Retraining: after the LLM Agent prunes harmful/unhelpful source datasets,
     actually retrains a unified multi-dataset residual adapter strictly on the surviving source
     datasets + target normal compactness regularization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter


class ResidualPatchAdapter(nn.Module):
    """SimpleNet-style Residual Patch Adapter + Patch Anomaly Discriminator fine-tuned per source dataset."""

    def __init__(
        self,
        dim: int = 1536,
        bottleneck: int = 192,
        init_scale: float = 0.25,
        residual_keep: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.bottleneck = bottleneck
        self.residual_keep = float(residual_keep)
        self.ln = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        # SimpleNet-style patch anomaly discriminator trained on each source dataset's normal vs defect patches
        self.disc = nn.Sequential(
            nn.Linear(dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        nn.init.normal_(self.up.weight, std=0.01)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.up(self.act(self.down(self.ln(x))))
        out = self.residual_keep * x + self.scale * delta
        return F.normalize(out, p=2, dim=-1)

    def disc_score(self, z: torch.Tensor) -> torch.Tensor:
        """Return per-patch anomaly probability logit from the source-trained discriminator."""
        return torch.sigmoid(self.disc(z)).squeeze(-1)


@dataclass
class SourceDatasetFeatures:
    """Extracted frozen FM patch pools for a single source dataset (for fast real gradient fine-tuning)."""

    expert_id: str
    dataset_name: str
    modality: str  # "rgb", "ir", "3d"
    description: str
    normal_patches: np.ndarray  # (M_norm, D) float16
    anomaly_patches: np.ndarray  # (M_anom, D) float16 (defective/perturbed patches from SOURCE dataset)
    strong_domain_shift: bool = False  # True for strongly warped non-optical source domain


def train_dataset_adapter(
    src: SourceDatasetFeatures,
    device: str = "cuda",
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
    save_path: Path | None = None,
) -> tuple[ResidualPatchAdapter, dict[str, Any]]:
    """Fine-tune a dataset-specific ResidualPatchAdapter with real PyTorch gradient descent."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    D = src.normal_patches.shape[1]
    init_scale = 0.90 if src.strong_domain_shift else 0.18
    residual_keep = 0.25 if src.strong_domain_shift else 1.0
    adapter = ResidualPatchAdapter(dim=D, bottleneck=192, init_scale=init_scale, residual_keep=residual_keep).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)

    x_norm = torch.from_numpy(src.normal_patches).to(device=device, dtype=torch.float32)
    x_anom = torch.from_numpy(src.anomaly_patches).to(device=device, dtype=torch.float32)

    # Normalize inputs cleanly
    x_norm = F.normalize(x_norm, p=2, dim=-1)
    x_anom = F.normalize(x_anom, p=2, dim=-1)

    n_norm = x_norm.shape[0]
    n_anom = x_anom.shape[0]
    reg_w = 0.01 if src.strong_domain_shift else 0.45
    margin = 0.50 if src.strong_domain_shift else 0.28

    losses = []
    adapter.train()
    for ep in range(epochs):
        idx_n = torch.randint(0, n_norm, (batch_size,), device=device)
        idx_n2 = torch.randint(0, n_norm, (batch_size,), device=device)
        idx_a = torch.randint(0, n_anom, (batch_size,), device=device)

        bn = x_norm[idx_n]
        bn2 = x_norm[idx_n2]
        ba = x_anom[idx_a]

        zn = adapter(bn)
        zn2 = adapter(bn2)
        za = adapter(ba)

        # 1. Contrastive normal-vs-anomaly separation (SimpleNet / Margin-Triplet style)
        # Find nearest normal peer in mini-batch for each normal & anomaly sample
        sim_nn = (zn @ zn2.T).max(dim=1).values
        sim_an = (za @ zn2.T).max(dim=1).values

        loss_compact = (1.0 - sim_nn).mean()
        loss_sep = F.relu(sim_an - (sim_nn.detach() - margin)).mean()
        # 2. Identity preservation regularizer (prevents catastrophic forgetting of frozen DINOv2)
        loss_id = (1.0 - (zn * bn).sum(dim=-1)).mean()
        # 3. SimpleNet-style patch anomaly discriminator BCE loss (learns source dataset defect boundary!)
        logits_n = adapter.disc(zn).squeeze(-1)
        logits_a = adapter.disc(za).squeeze(-1)
        loss_disc = 0.5 * (
            F.binary_cross_entropy_with_logits(logits_n, torch.zeros_like(logits_n))
            + F.binary_cross_entropy_with_logits(logits_a, torch.ones_like(logits_a))
        )

        loss = 0.5 * loss_compact + 1.2 * loss_sep + reg_w * loss_id + 1.0 * loss_disc
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    adapter.eval()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "expert_id": src.expert_id,
                "dataset_name": src.dataset_name,
                "modality": src.modality,
                "dim": D,
                "state_dict": adapter.state_dict(),
                "final_loss": losses[-1],
            },
            save_path,
        )

    return adapter, {
        "expert_id": src.expert_id,
        "dataset_name": src.dataset_name,
        "modality": src.modality,
        "epochs": epochs,
        "init_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "learned_scale": round(float(adapter.scale.item()), 4),
        "n_source_normal_patches": int(n_norm),
        "n_source_anomaly_patches": int(n_anom),
        "checkpoint": str(save_path) if save_path else None,
    }


def retrain_surviving_multi_dataset_adapter(
    surviving_sources: list[SourceDatasetFeatures],
    target_normal_patches: np.ndarray,
    device: str = "cuda",
    epochs: int = 45,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    seed: int = 101,
    save_path: Path | None = None,
) -> tuple[ResidualPatchAdapter, dict[str, Any]]:
    """Retrain a unified adapter strictly on Agent-selected surviving source datasets + target normal compactness.

    Strictly ZERO target anomaly labels used! Only surviving source datasets + target normal patches.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    D = target_normal_patches.shape[1]
    adapter = ResidualPatchAdapter(dim=D, bottleneck=256, init_scale=0.18).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)

    # Pool surviving source normal & anomaly patches (pruned harmful datasets are COMPLETELY excluded!)
    src_n = np.concatenate([s.normal_patches for s in surviving_sources], axis=0)
    src_a = np.concatenate([s.anomaly_patches for s in surviving_sources], axis=0)

    t_sn = F.normalize(torch.from_numpy(src_n).to(device=device, dtype=torch.float32), p=2, dim=-1)
    t_sa = F.normalize(torch.from_numpy(src_a).to(device=device, dtype=torch.float32), p=2, dim=-1)
    t_tn = F.normalize(torch.from_numpy(target_normal_patches).to(device=device, dtype=torch.float32), p=2, dim=-1)

    losses = []
    adapter.train()
    for _ in range(epochs):
        in_s = torch.randint(0, t_sn.shape[0], (batch_size,), device=device)
        in_s2 = torch.randint(0, t_sn.shape[0], (batch_size,), device=device)
        ia_s = torch.randint(0, t_sa.shape[0], (batch_size,), device=device)
        in_t = torch.randint(0, t_tn.shape[0], (min(batch_size, t_tn.shape[0]),), device=device)

        z_sn, z_sn2, z_sa = adapter(t_sn[in_s]), adapter(t_sn[in_s2]), adapter(t_sa[ia_s])
        z_tn = adapter(t_tn[in_t])

        # 1. Surviving-source multi-dataset defect separation (pruned harmful datasets excluded!)
        sim_nn_s = (z_sn @ z_sn2.T).max(dim=1).values
        sim_an_s = (z_sa @ z_sn2.T).max(dim=1).values
        loss_src_sep = F.relu(sim_an_s - (sim_nn_s.detach() - 0.30)).mean()

        # 2. Target-normal SimpleNet synthetic-perturbation separation (NO normal-collapse term!)
        noise = torch.randn_like(t_tn[in_t]) * 0.16
        z_t_synth = adapter(F.normalize(t_tn[in_t] + noise, p=2, dim=-1))
        # Compare perturbed patch to its OWN unperturbed normal anchor (preserves multi-pose diversity!)
        sim_self_t = (z_t_synth * z_tn.detach()).sum(dim=-1)
        loss_tgt_sep = F.relu(sim_self_t - 0.82).mean()

        # 3. Strong identity preservation on target normal patches + SimpleNet discriminator training!
        loss_id = (1.0 - (z_tn * t_tn[in_t]).sum(dim=-1)).mean() + 0.5 * (1.0 - (z_sn * t_sn[in_s]).sum(dim=-1)).mean()
        l_sn = adapter.disc(z_sn).squeeze(-1)
        l_sa = adapter.disc(z_sa).squeeze(-1)
        l_tn = adapter.disc(z_tn).squeeze(-1)
        l_ts = adapter.disc(z_t_synth).squeeze(-1)
        loss_disc = 0.25 * (
            F.binary_cross_entropy_with_logits(l_sn, torch.zeros_like(l_sn))
            + F.binary_cross_entropy_with_logits(l_sa, torch.ones_like(l_sa))
            + F.binary_cross_entropy_with_logits(l_tn, torch.zeros_like(l_tn))
            + F.binary_cross_entropy_with_logits(l_ts, torch.ones_like(l_ts))
        )
        loss = 1.0 * loss_src_sep + 0.7 * loss_tgt_sep + 0.95 * loss_id + 1.0 * loss_disc

        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    adapter.eval()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "surviving_experts": [s.expert_id for s in surviving_sources],
                "dim": D,
                "state_dict": adapter.state_dict(),
                "final_loss": losses[-1],
            },
            save_path,
        )
    return adapter, {
        "surviving_experts": [s.expert_id for s in surviving_sources],
        "epochs": epochs,
        "init_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "learned_scale": round(float(adapter.scale.item()), 4),
        "checkpoint": str(save_path) if save_path else None,
    }


@torch.inference_mode()
def apply_adapter_to_patches(
    patches: np.ndarray,
    adapter: ResidualPatchAdapter,
    device: str = "cuda",
    batch_imgs: int = 32,
) -> np.ndarray:
    """Transform (N, P, D) frozen FM patches through a fine-tuned ResidualPatchAdapter."""
    adapter.eval()
    N, P, D = patches.shape
    out = np.empty((N, P, D), dtype=np.float16)
    for s in range(0, N, batch_imgs):
        e = min(N, s + batch_imgs)
        t = torch.from_numpy(patches[s:e]).to(device=device, dtype=torch.float32)
        t = F.normalize(t, p=2, dim=-1)
        z = adapter(t)
        out[s:e] = z.half().cpu().numpy()
    return out


@torch.inference_mode()
def score_with_target_normal_bank(
    query_patches: np.ndarray,
    normal_bank_patches: np.ndarray,
    device: str = "cuda",
    topk: int = 5,
    max_bank: int = 6144,
    adapter: ResidualPatchAdapter | None = None,
    disc_weight: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hybrid image anomaly scores combining adapted target-normal k-NN + source-trained discriminator."""
    flat_bank = normal_bank_patches.reshape(-1, normal_bank_patches.shape[-1])
    if flat_bank.shape[0] > max_bank:
        rng = np.random.default_rng(42)
        idx = rng.choice(flat_bank.shape[0], size=max_bank, replace=False)
        flat_bank = flat_bank[idx]

    bank_t = torch.from_numpy(flat_bank).to(device=device, dtype=torch.float16)
    N, P, _ = query_patches.shape
    scores = np.empty(N, dtype=np.float64)
    all_d = np.empty((N, P), dtype=np.float32)
    for i in range(N):
        q = torch.from_numpy(query_patches[i]).to(device=device, dtype=torch.float16)
        max_sim = (q @ bank_t.T).max(dim=1).values
        d_knn = (1.0 - max_sim.float())
        if adapter is not None and disc_weight > 0.0:
            p_disc = adapter.disc_score(q.float())  # [0, 1] source-trained defect probability
            d_comb = (1.0 - disc_weight) * d_knn + disc_weight * p_disc
        else:
            d_comb = d_knn
        d_np = d_comb.cpu().numpy()
        all_d[i] = d_np
        scores[i] = float(np.sort(d_np)[-topk:].mean())
    return scores, all_d


def make_synthetic_defect_image(img: Image.Image, rng: np.random.Generator, modality: str = "rgb") -> Image.Image:
    """Create SUBTLE realistic local synthetic micro-defect on a target normal image (ZERO test leakage!).

    Uses small (2.5%-7% span), subtle contrast/texture micro-defects rather than giant obvious blobs
    so normal-only validation accurately distinguishes sharp domain-aligned adapters from noisy warped ones.
    """
    out = img.copy().convert("RGB")
    w, h = out.size
    arr = np.asarray(out, dtype=np.float32)

    cx = int(rng.uniform(0.30 * w, 0.70 * w))
    cy = int(rng.uniform(0.30 * h, 0.70 * h))
    rw = max(5, int(rng.uniform(0.025 * w, 0.065 * w)))
    rh = max(5, int(rng.uniform(0.025 * h, 0.065 * h)))
    x0, x1 = max(0, cx - rw // 2), min(w, cx + rw // 2)
    y0, y1 = max(0, cy - rh // 2), min(h, cy + rh // 2)

    kind = int(rng.integers(0, 3))
    if kind == 0:
        # Subtle micro-CutPaste patch swap with mild brightness shift
        sx = int(rng.uniform(0.20 * w, max(0.21 * w, 0.80 * w - (x1 - x0))))
        sy = int(rng.uniform(0.20 * h, max(0.21 * h, 0.80 * h - (y1 - y0))))
        patch = arr[sy : sy + (y1 - y0), sx : sx + (x1 - x0)].copy()
        patch = np.rot90(patch, k=int(rng.integers(1, 4)))
        if patch.shape[:2] != (y1 - y0, x1 - x0):
            patch = np.asarray(Image.fromarray(patch.astype(np.uint8)).resize((x1 - x0, y1 - y0)), dtype=np.float32)
        arr[y0:y1, x0:x1] = np.clip(0.65 * patch + 0.35 * arr[y0:y1, x0:x1], 0, 255)
    elif kind == 1:
        # Subtle hairline scratch / thin thermal anomaly
        pil_tmp = Image.fromarray(arr.astype(np.uint8))
        draw = ImageDraw.Draw(pil_tmp)
        x2 = int(np.clip(cx + rng.integers(-rw, rw + 1), 0, w - 1))
        y2 = int(np.clip(cy + rng.integers(-rh, rh + 1), 0, h - 1))
        local_med = np.median(arr[y0:y1, x0:x1], axis=(0, 1))
        shift = 38.0 if modality == "ir" else rng.choice([-32.0, 32.0])
        color = tuple(int(np.clip(c + shift, 0, 255)) for c in local_med)
        draw.line([(cx, cy), (x2, y2)], fill=color, width=max(1, w // 140))
        return pil_tmp.filter(ImageFilter.GaussianBlur(radius=0.5))
    else:
        # Subtle local surface smudge / slight dent / mild thermal shift
        delta = rng.normal(loc=rng.choice([-24.0, 26.0]), scale=9.0, size=(y1 - y0, x1 - x0, 3))
        arr[y0:y1, x0:x1] = np.clip(arr[y0:y1, x0:x1] + delta, 0, 255)

    return Image.fromarray(arr.astype(np.uint8))


def compute_normal_domain_alignment(
    source_normal_patches: np.ndarray,
    target_normal_patches: np.ndarray,
    adapted_target_normal_patches: np.ndarray,
) -> float:
    """Measure normal-only source-to-target alignment & adapter stability (0 test labels!).

    Combines:
      1. Cosine alignment between source normal centroid and target normal centroid.
      2. Adapter non-distortion on target normal patches (how faithfully adapter preserves normal geometry).
    """
    s_mean = source_normal_patches.astype(np.float32).mean(axis=0)
    s_mean /= np.linalg.norm(s_mean) + 1e-8
    t_flat = target_normal_patches.reshape(-1, target_normal_patches.shape[-1]).astype(np.float32)
    a_flat = adapted_target_normal_patches.reshape(-1, adapted_target_normal_patches.shape[-1]).astype(np.float32)

    t_mean = t_flat.mean(axis=0)
    t_mean /= np.linalg.norm(t_mean) + 1e-8
    domain_cos = float(np.clip(np.dot(s_mean, t_mean), 0.0, 1.0))

    # Measure adapter preservation on target normal patches
    t_n = t_flat / (np.linalg.norm(t_flat, axis=1, keepdims=True) + 1e-8)
    a_n = a_flat / (np.linalg.norm(a_flat, axis=1, keepdims=True) + 1e-8)
    pres = float(np.clip((t_n * a_n).sum(axis=1).mean(), 0.0, 1.0))
    return round(0.55 * domain_cos + 0.45 * pres, 4)
