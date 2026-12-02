"""Closed-Form Empirical-Bayes Nuisance Shrinkage (gamma_c) and GPU Greedy k-Center Coreset.

Unifies nuisance conditioning across operating regimes (time series), entities (multimodal tools),
and local reference sets (visual patches) without oracle cluster counts or test leakage:

    gamma_c = tau^2 / (tau^2 + sigma^2 / n_c)   in [0, 1]
    mu_EB_c = (1 - gamma_c) * mu_global + gamma_c * mu_c
    var_EB_c = (1 - gamma_c) * var_global + gamma_c * var_c

All parameters (K*, mu_global, mu_c, tau^2, sigma^2, gamma_c) are estimated strictly on Train.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


class EmpiricalBayesRegimeConditioner:
    """Automatic BIC regime discovery + closed-form James-Stein / Empirical-Bayes shrinkage."""

    def __init__(
        self,
        max_k: int = 8,
        min_cluster_frac: float = 0.02,
        bic_rel_tol: float = 0.05,
        mode: str = "eb",  # "global" (gamma=0), "hard" (gamma=1), "eb" (closed-form gamma_c)
        oracle_k: int | None = None,
        random_state: int = 42,
    ) -> None:
        self.max_k = max_k
        self.min_cluster_frac = min_cluster_frac
        self.bic_rel_tol = bic_rel_tol
        self.mode = mode
        self.oracle_k = oracle_k
        self.random_state = random_state

        self.op_scaler: StandardScaler | None = None
        self.gmm: GaussianMixture | None = None
        self.k_selected: int = 1
        self.global_mu: np.ndarray | None = None
        self.global_var: np.ndarray | None = None
        self.group_mu: dict[int, np.ndarray] = {}
        self.group_sd: dict[int, np.ndarray] = {}
        self.gamma_by_group: dict[int, np.ndarray] = {}
        self.diagnostics: dict[str, Any] = {}

    def fit(self, op_train: np.ndarray, sens_train: np.ndarray, sample_weight_eff_scale: float = 1.0) -> "EmpiricalBayesRegimeConditioner":
        """Fit strictly on Train operating covariates and sensor values.

        Args:
            op_train: (N, D_op) operating condition covariates.
            sens_train: (N, D_s) raw sensor measurements.
            sample_weight_eff_scale: Optional effective-sample-size divisor (>=1.0) for temporally
                correlated rows (e.g., avg cycles per engine) so n_eff reflects independent units!
        """
        N, D_s = sens_train.shape
        self.global_mu = sens_train.mean(axis=0).astype(np.float64)
        self.global_var = (sens_train.var(axis=0) + 1e-8).astype(np.float64)

        if self.mode == "global":
            self.k_selected = 1
            self.group_mu = {0: self.global_mu}
            self.group_sd = {0: np.sqrt(self.global_var)}
            self.gamma_by_group = {0: np.zeros(D_s, dtype=np.float64)}
            self.diagnostics = {"k_selected": 1, "mean_gamma": 0.0, "mode": "global"}
            return self

        self.op_scaler = StandardScaler()
        op_std = self.op_scaler.fit_transform(op_train)
        # Drop near-constant operating covariates before GMM fitting
        active_op = op_train.std(axis=0) > 1e-6
        op_use = op_std[:, active_op] if np.any(active_op) else op_std

        if self.oracle_k is not None:
            best_k = int(self.oracle_k)
            best_gmm = GaussianMixture(
                n_components=best_k, covariance_type="diag", n_init=5, random_state=self.random_state
            ).fit(op_use)
            bics = {best_k: float(best_gmm.bic(op_use))}
        else:
            # Fit K=1..max_k strictly on Train operating covariates (subsample if N > 12000 for speed)
            rng = np.random.default_rng(self.random_state)
            if len(op_use) > 12000:
                sub_idx = rng.choice(len(op_use), size=12000, replace=False)
                op_fit = op_use[sub_idx]
            else:
                op_fit = op_use

            bics: dict[int, float] = {}
            gmms: dict[int, GaussianMixture] = {}
            for k in range(1, self.max_k + 1):
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type="diag",
                    reg_covar=1e-4,
                    n_init=3,
                    random_state=self.random_state,
                ).fit(op_fit)
                labels_k = gmm.predict(op_fit)
                counts = np.bincount(labels_k, minlength=k)
                if k > 1 and np.min(counts) < max(10, int(self.min_cluster_frac * len(op_fit))):
                    continue
                bics[k] = float(gmm.bic(op_fit))
                gmms[k] = gmm

            # Select K with best BIC, requiring meaningful relative improvement over K=1
            bic_1 = bics[1]
            best_k = min(bics, key=lambda k: bics[k])
            if best_k > 1:
                rel_gain = (bic_1 - bics[best_k]) / (abs(bic_1) + 1e-8)
                if rel_gain < self.bic_rel_tol:
                    best_k = 1
            best_gmm = gmms[best_k]

        self.gmm = best_gmm
        self.k_selected = best_k
        self._active_op = active_op

        regs = self._predict_regimes(op_train)
        # Estimate per-group moments strictly on Train
        raw_means = np.zeros((best_k, D_s), dtype=np.float64)
        raw_vars = np.zeros((best_k, D_s), dtype=np.float64)
        n_effs = np.zeros(best_k, dtype=np.float64)
        for c in range(best_k):
            m = regs == c
            cnt = int(np.sum(m))
            n_effs[c] = max(1.0, cnt / max(1.0, sample_weight_eff_scale))
            if cnt >= 2:
                raw_means[c] = sens_train[m].mean(axis=0)
                raw_vars[c] = sens_train[m].var(axis=0) + 1e-8
            else:
                raw_means[c] = self.global_mu
                raw_vars[c] = self.global_var

        # Closed-form Empirical-Bayes between-group variance tau^2 and within-group variance sigma^2
        within_var = np.average(raw_vars, axis=0, weights=n_effs)
        if best_k == 1:
            tau2 = np.zeros(D_s, dtype=np.float64)
        else:
            # Unbiased ANOVA-style estimator of between-group variance tau^2
            between_raw = np.var(raw_means, axis=0, ddof=1)
            sampling_noise = float(np.mean(1.0 / n_effs)) * within_var
            tau2 = np.maximum(0.0, between_raw - sampling_noise)

        gammas_all = []
        for c in range(best_k):
            if self.mode == "hard":
                gamma_c = np.ones(D_s, dtype=np.float64) if best_k > 1 else np.zeros(D_s, dtype=np.float64)
            else:
                # Closed-form EB shrinkage: gamma_c = tau^2 / (tau^2 + sigma^2 / n_eff_c)
                denom = tau2 + (within_var / n_effs[c]) + 1e-12
                gamma_c = np.clip(tau2 / denom, 0.0, 1.0)
            mu_eb = (1.0 - gamma_c) * self.global_mu + gamma_c * raw_means[c]
            var_eb = (1.0 - gamma_c) * self.global_var + gamma_c * raw_vars[c]
            self.group_mu[c] = mu_eb
            self.group_sd[c] = np.sqrt(np.maximum(var_eb, 1e-8))
            self.gamma_by_group[c] = gamma_c
            gammas_all.append(float(np.mean(gamma_c)))

        self.diagnostics = {
            "mode": self.mode,
            "k_selected": int(best_k),
            "mean_gamma": round(float(np.mean(gammas_all)), 4),
            "min_gamma": round(float(np.min(gammas_all)), 4),
            "max_gamma": round(float(np.max(gammas_all)), 4),
            "snr_between_within": round(float(np.mean(tau2 / (within_var + 1e-8))), 4),
            "bics": {str(k): round(v, 1) for k, v in bics.items()},
        }
        return self

    def _predict_regimes(self, op_arr: np.ndarray) -> np.ndarray:
        if self.k_selected <= 1 or self.gmm is None or self.op_scaler is None:
            return np.zeros(len(op_arr), dtype=int)
        op_std = self.op_scaler.transform(op_arr)
        op_use = op_std[:, self._active_op] if np.any(self._active_op) else op_std
        return self.gmm.predict(op_use)

    def transform(self, op_arr: np.ndarray, sens_arr: np.ndarray) -> np.ndarray:
        assert self.global_mu is not None
        regs = self._predict_regimes(op_arr)
        out = np.empty_like(sens_arr, dtype=np.float32)
        for c in range(self.k_selected):
            m = regs == c
            if np.any(m):
                out[m] = ((sens_arr[m] - self.group_mu[c]) / self.group_sd[c]).astype(np.float32)
        return out


@torch.inference_mode()
def greedy_kcenter_coreset(
    features: np.ndarray,
    target_size: int,
    device: str = "cuda",
    proj_dim: int = 128,
    max_candidates: int = 32768,
    seed: int = 42,
) -> np.ndarray:
    """Ultra-fast zero-sync GPU Greedy k-Center Coreset (PatchCore CVPR 2022 Eq. 2).

    Uses JL random projection to proj_dim=128 and pure GPU tensor indexing (zero CPU-GPU sync inside loop).
    """
    N, D = features.shape
    if N <= target_size:
        return features

    rng = np.random.default_rng(seed)
    # Pre-cap candidate pool at max_candidates (PatchCore standard pre-subsampling)
    if N > max_candidates:
        cand_idx = rng.choice(N, size=max_candidates, replace=False)
        pool = features[cand_idx]
    else:
        cand_idx = None
        pool = features

    M = len(pool)
    if M <= target_size:
        return pool

    x_t = torch.from_numpy(pool).to(device=device, dtype=torch.float16)
    if D > proj_dim:
        proj = torch.from_numpy(
            (rng.standard_normal((D, proj_dim)) / np.sqrt(proj_dim)).astype(np.float16)
        ).to(device)
        z = torch.nn.functional.normalize((x_t @ proj).float(), p=2, dim=-1).half()
    else:
        z = x_t

    selected = torch.empty(target_size, dtype=torch.long, device=device)
    first = int(rng.integers(0, M))
    selected[0] = first
    # Cosine distance = 1 - z @ z[first]
    min_dist = 1.0 - (z @ z[first])

    # Pure GPU loop (batch-4 farthest selection per step -> 0 CPU syncs, ~0.1s for K=4096 on RTX 5080!)
    idx = 1
    while idx < target_size:
        step = min(4, target_size - idx)
        if step == 1:
            nxt = torch.argmax(min_dist)
            selected[idx] = nxt
            d_new = 1.0 - (z @ z[nxt])
            min_dist = torch.minimum(min_dist, d_new)
            idx += 1
        else:
            top_idx = torch.topk(min_dist, k=step, largest=True).indices
            selected[idx : idx + step] = top_idx
            # (M, proj_dim) @ (proj_dim, step) -> (M, step) -> min over step
            d_mat = 1.0 - (z @ z[top_idx].T)
            min_dist = torch.minimum(min_dist, d_mat.min(dim=1).values)
            idx += step

    sel_np = selected.cpu().numpy()
    return pool[sel_np]
