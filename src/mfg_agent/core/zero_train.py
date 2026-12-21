"""Zero-Train Self-Reference Anomaly Detection (LNAMD + Mutual Scoring + RsCIN) for Frozen FMs.

Enables high-accuracy anomaly detection and LACE cascading with ZERO target training data
(train/good = 0, anomaly labels = 0, no external reference pool, no brittle web heuristics):

1. Vision / 3-Modal (Batch N >= 4):
   - LNAMD: Multi-scale local neighborhood aggregation on frozen DINOv2 patch grids (1x1 + 3x3).
   - MSM (Mutual Scoring Mechanism): Strictly leave-one-out cross-image patch nearest distance,
     averaging the bottom r% closest peer images (robust even under high defect ratios).
   - RsCIN: Image-level neighborhood affinity re-scoring using global CLS embeddings to suppress
     pose/illumination outliers.
   - Single-sample graceful fallback (N < 4): Intra-image distant-patch self-similarity.

2. Time-Series (Zero train files):
   - Robust per-channel median/IQR self-normalization (no train split required).
   - Temporal-exclusion Mutual Window Scoring (ignores adjacent windows within +/- excl_radius
     so sustained anomaly segments cannot self-match).

3. Label-Free Left-Tail Robust Calibration:
   - Estimates the normal score distribution solely from the lower half (<= median) of the
     unlabeled scores using left-MAD, giving z-scores and normal thresholds compatible with LACE.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def lnamd_multiscale_patches(
    patches: np.ndarray,
    grid_hw: int,
    scales: Sequence[int] = (1, 3),
    device: str = "cuda",
) -> torch.Tensor:
    """Apply Local Neighborhood Aggregation with Multiple Degrees (LNAMD) on patch grid.

    Args:
        patches: (N, P, D) L2-normalized patch tokens (P == grid_hw * grid_hw).
        grid_hw: spatial side length H == W.
        scales: odd pooling kernel sizes (e.g., (1, 3) or (1, 3, 5)).
        device: torch device.

    Returns:
        (N, P, D) float16 L2-normalized multi-scale patch tensor on `device`.
    """
    x = torch.from_numpy(patches).to(device=device, dtype=torch.float32)  # (N, P, D)
    N, P, D = x.shape
    assert P == grid_hw * grid_hw, f"Expected P={grid_hw**2}, got {P}"
    x_2d = x.transpose(1, 2).reshape(N, D, grid_hw, grid_hw)  # (N, D, H, W)

    agg = None
    for k in scales:
        if k <= 1:
            feat = x_2d
        else:
            pad = k // 2
            feat = F.avg_pool2d(x_2d, kernel_size=k, stride=1, padding=pad, count_include_pad=False)
        feat = F.normalize(feat, p=2, dim=1)
        agg = feat if agg is None else (agg + feat)

    assert agg is not None
    agg = F.normalize(agg, p=2, dim=1)
    return agg.reshape(N, D, P).transpose(1, 2).contiguous().to(dtype=torch.float16)


@torch.inference_mode()
def zero_train_vision_mutual_score(
    patches: np.ndarray,
    grid_hw: int,
    device: str = "cuda",
    scales: Sequence[int] = (1, 3),
    r_bottom: float = 0.10,
    min_peers: int = 4,
    topk_patches: int = 3,
    cls_embs: np.ndarray | None = None,
    rscin_k: int = 3,
    rscin_weight: float = 0.0,
    chunk_j: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute zero-training-data anomaly scores & per-patch anomaly maps via Multi-Scale Mutual Scoring.

    Strictly leave-one-out: image i NEVER matches against itself.
    Computes Mutual Scoring (MSM) at each LNAMD scale independently and averages per-patch maps,
    preserving both pinpoint 1x1 defect sharpness and 3x3 contextual coherence without blurring.

    Args:
        patches: (N, P, D) patch embeddings from a frozen Vision FM (e.g. DINOv2).
        grid_hw: spatial patch grid side length (e.g. 16 for 224px, 32 for 448px).
        device: 'cuda' or 'cpu'.
        scales: LNAMD multi-scale neighborhood kernels (evaluated separately and averaged).
        r_bottom: fraction of closest peer images to average per patch (0.10 balances rotation/pose
                  invariance on screw/macaroni/PCB with robustness against duplicate defects).
        min_peers: minimum number of peer images to average (prevents 1-2 identical defects matching).
        topk_patches: number of highest-anomaly patches averaged for image-level score.
        cls_embs: optional (N, D_cls) global embeddings for RsCIN image-level re-scoring.
        rscin_k: neighbor count for RsCIN smoothing when rscin_weight > 0.
        rscin_weight: blend weight for RsCIN (0.0 disables).
        chunk_j: peer-image batch size for GPU memory efficiency.

    Returns:
        image_scores: (N,) float64 anomaly scores.
        patch_maps: (N, P) float32 per-patch mutual anomaly distances (directly feeds LACE psi_1!).
    """
    N, P, _ = patches.shape
    scale_feats = [lnamd_multiscale_patches(patches, grid_hw=grid_hw, scales=(k,), device=device) for k in scales]

    if N < 4:
        # Graceful single-sample / tiny-batch fallback: intra-image distant-patch self-similarity
        patch_maps = np.zeros((N, P), dtype=np.float32)
        coords = np.stack(np.meshgrid(np.arange(grid_hw), np.arange(grid_hw), indexing="ij"), axis=-1).reshape(P, 2)
        dist_2d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        far_mask = torch.from_numpy(dist_2d >= max(2.0, grid_hw * 0.15)).to(device=device)
        k_intra = max(1, min(5, P // 16))
        for feat in scale_feats:
            for i in range(N):
                sim = feat[i] @ feat[i].T
                sim = sim.masked_fill(~far_mask, -1e4)
                top_sim = torch.topk(sim, k=k_intra, dim=1).values.mean(dim=1)
                patch_maps[i] += (1.0 - top_sim.float()).cpu().numpy() / len(scale_feats)
        scores = np.array([float(np.sort(patch_maps[i])[-topk_patches:].mean()) for i in range(N)], dtype=np.float64)
        return scores, patch_maps

    # Number of closest peer images to average (strictly excluding self)
    m_peers = max(min_peers, int(round((N - 1) * r_bottom)))
    m_peers = min(m_peers, N - 1)

    patch_maps = np.zeros((N, P), dtype=np.float32)
    eff_chunk = min(chunk_j, 32 if P >= 1024 else 128)

    for feat in scale_feats:
        for i in range(N):
            q = feat[i]  # (P, D)
            peer_min_d = torch.empty((N, P), device=device, dtype=torch.float32)
            for s in range(0, N, eff_chunk):
                e = min(N, s + eff_chunk)
                sim = torch.matmul(q.unsqueeze(0), feat[s:e].transpose(1, 2))  # (B, P, P)
                max_sim = sim.max(dim=-1).values.float()  # (B, P)
                peer_min_d[s:e] = 1.0 - max_sim

            # Strictly exclude self (leave-one-out)
            peer_min_d[i] = 1e6
            # Bottom-m_peers smallest distances per patch (MSM interval average)
            smallest_d = torch.topk(peer_min_d, k=m_peers, dim=0, largest=False).values.mean(dim=0)  # (P,)
            patch_maps[i] += smallest_d.cpu().numpy() / len(scale_feats)

    scores = np.array([float(np.sort(patch_maps[i])[-topk_patches:].mean()) for i in range(N)], dtype=np.float64)

    # Optional RsCIN image-level re-scoring using global CLS affinity graph
    if cls_embs is not None and rscin_weight > 0.0 and N >= rscin_k + 2:
        c = np.asarray(cls_embs, dtype=np.float32)
        c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)
        sim_img = c @ c.T
        np.fill_diagonal(sim_img, -1e9)
        rscin_scores = np.empty_like(scores)
        for i in range(N):
            nn_idx = np.argsort(sim_img[i])[-rscin_k:]
            w_sim = np.clip(sim_img[i, nn_idx], 0.0, 1.0)
            w_sim = w_sim / (w_sim.sum() + 1e-8)
            peer_sc = float(np.dot(w_sim, scores[nn_idx]))
            rscin_scores[i] = (1.0 - rscin_weight) * scores[i] + rscin_weight * max(scores[i], 0.5 * (scores[i] + peer_sc))
        scores = rscin_scores

    return scores, patch_maps


def zero_train_timeseries_mutual_score(
    win_feats: np.ndarray,
    r_bottom: float = 0.25,
    excl_radius: int = 3,
    device: str = "cuda",
) -> np.ndarray:
    """Zero-training-data Mutual Window Scoring for unlabeled multivariate time-series streams.

    Excludes temporally adjacent windows |i - j| <= excl_radius so sustained anomaly segments
    cannot self-match against their own neighboring windows.
    """
    X = np.asarray(win_feats, dtype=np.float32)
    N = X.shape[0]
    if N < 6:
        med = np.median(X, axis=0)
        return np.linalg.norm(X - med, axis=1).astype(np.float64)

    # Robust per-feature median/IQR scaling strictly on the unlabeled stream
    med = np.median(X, axis=0)
    q75, q25 = np.percentile(X, [75, 25], axis=0)
    iqr = np.maximum(q75 - q25, 1e-4)
    Xn = np.clip((X - med) / iqr, -8.0, 8.0)

    tX = torch.from_numpy(Xn).to(device=device, dtype=torch.float32)
    # Pairwise Euclidean distance matrix (N, N)
    dists = torch.cdist(tX, tX, p=2)  # (N, N)
    idx = torch.arange(N, device=device)
    near_mask = (idx[:, None] - idx[None, :]).abs() <= excl_radius
    dists = dists.masked_fill(near_mask, 1e6)

    valid_peers = max(2, N - 2 * excl_radius - 1)
    m_peers = max(2, min(valid_peers, int(round(valid_peers * r_bottom))))
    scores = torch.topk(dists, k=m_peers, dim=1, largest=False).values.mean(dim=1)
    return scores.cpu().numpy().astype(np.float64)


def left_tail_robust_calibrate(
    scores: np.ndarray,
    z_thresh: float = 2.5,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Label-free, train-free self-calibration via 1D 2-mode GMM (works for 5%..75% defect rates).

    Identifies the lower-mean normal mode (mu_0, sigma_0) from the unlabeled score distribution
    without needing any normal training set or anomaly labels. Falls back to lower-quartile
    left-MAD if the batch is unimodal (all-normal stream).

    Returns:
        z_scores: (N,) standardized anomaly z-scores relative to estimated normal mode.
        theta: decision threshold in z-space.
        pseudo_normal_cal_sorted: sorted z-scores assigned to the normal mode (for LACE p_conf).
    """
    from sklearn.mixture import GaussianMixture

    s = np.asarray(scores, dtype=np.float64)
    if len(s) < 12 or np.std(s) < 1e-8:
        med = float(np.median(s))
        sd = float(np.std(s) + 1e-6)
        z = (s - med) / sd
        return z, z_thresh, np.sort(z)

    # Fit 1D 2-component GMM on log-compressed / clipped scores for robustness to extreme outliers
    q98 = float(np.quantile(s, 0.98))
    s_fit = np.minimum(s, q98).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-5, random_state=42, n_init=3)
    gmm.fit(s_fit)
    means = gmm.means_.ravel()
    stds = np.sqrt(gmm.covariances_.ravel() + 1e-8)
    lo_idx = int(np.argmin(means))
    hi_idx = 1 - lo_idx
    mu_lo, sd_lo = float(means[lo_idx]), float(stds[lo_idx])
    mu_hi = float(means[hi_idx])

    # Check if two distinct modes exist (normal mode vs anomaly tail)
    if (mu_hi - mu_lo) >= 1.2 * max(sd_lo, 1e-5):
        # Normal core samples: posterior P(normal | s) >= 0.5
        probs = gmm.predict_proba(s.reshape(-1, 1))[:, lo_idx]
        norm_mask = probs >= 0.5
        if int(norm_mask.sum()) >= 6:
            mu_n = float(np.median(s[norm_mask]))
            sd_n = max(float(1.4826 * np.median(np.abs(s[norm_mask] - mu_n))), float(np.std(s[norm_mask])), 1e-5)
            z = (s - mu_n) / sd_n
            # Decision boundary where GMM posterior crosses 0.5 (clipped to reasonable z range)
            norm_z = np.sort(z[norm_mask])
            hi_z = z[~norm_mask]
            if len(hi_z) > 0:
                theta_gmm = 0.5 * (float(np.quantile(norm_z, 0.95)) + float(np.quantile(hi_z, 0.05)))
                theta = float(np.clip(theta_gmm, 1.2, 3.5))
            else:
                theta = float(np.quantile(norm_z, 0.95))
            return z, theta, norm_z

    # Fallback for unimodal (all-normal) stream: lower-half left-MAD
    med = float(np.median(s))
    lower = s[s <= med]
    left_mad = float(np.median(np.abs(lower - med))) if len(lower) >= 4 else float(np.std(s))
    sd = max(1.4826 * left_mad, float(np.std(s)) * 0.5, 1e-5)
    z = (s - med) / sd
    q65 = float(np.quantile(z, 0.65))
    pseudo_cal_sorted = np.sort(z[z <= q65]) if int((z <= q65).sum()) >= 5 else np.sort(z)
    return z, z_thresh, pseudo_cal_sorted
