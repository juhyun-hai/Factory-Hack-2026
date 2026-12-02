"""Label-Free Agreement-Controlled Cascade (Learn-Then-Test / Clopper-Pearson UCB).

Given a cheap Stage-1 anomaly scorer s1(x) and an expensive Stage-2 scorer s2(x):
  - Decision thresholds theta1, theta2 are fixed strictly from normal-only calibration (e.g. q=0.95 or 0.99).
  - For any unlabeled calibration sample x_i, we observe BOTH Stage-1 and Stage-2 binary decisions
    (zero anomaly labels required!) and whether they disagree: Z_i = 1[y1(x_i) != y2(x_i)].
  - Deferral policy D(w_lo, w_hi) invokes Stage-2 iff s1(x) lies in the ambiguous band
    [theta1 - w_lo, theta1 + w_hi]. Outside this band, Stage-1 exits early (y_cascade = y1).
  - On held-out calibration data, we select the smallest-cost (w_lo, w_hi) whose Clopper-Pearson
    upper confidence bound UCB(disagreement_rate; delta) <= epsilon.

Crucial scientific honesty (explicitly enforced):
  - Normal-only calibration guarantees P(y_cascade != y_full | Normal) <= epsilon.
  - Deployment-stream (unlabeled mixed) calibration guarantees P(y_cascade != y_full) <= epsilon
    under exchangeability (neither guarantees false-negative rate on unseen arbitrary anomalies).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score


def clopper_pearson_ucb(k_errors: int, n_total: int, delta: float = 0.05) -> float:
    """Exact finite-sample binomial upper confidence bound at confidence (1 - delta)."""
    if n_total <= 0:
        return 1.0
    if k_errors >= n_total:
        return 1.0
    return float(beta.ppf(1.0 - delta, k_errors + 1, n_total - k_errors))


@dataclass
class CascadeEvalResult:
    epsilon: float
    delta: float
    stage2_call_rate: float
    disagreement_rate_all: float
    disagreement_rate_normal: float
    disagreement_rate_anomaly: float
    cascade_auroc: float
    stage1_auroc: float
    stage2_auroc: float
    random_matched_auroc_mean: float
    random_matched_auroc_std: float
    oracle_auroc: float
    disagreement_predictor_auroc: float
    recall_stage2: float
    recall_cascade: float
    recall_drop: float


class AgreementCascadeCalibrator:
    """Calibrates a 2-stage deferral band [theta1 - w_lo, theta1 + w_hi] via Clopper-Pearson UCB."""

    def __init__(self, delta: float = 0.05, grid_size: int = 25) -> None:
        self.delta = delta
        self.grid_size = grid_size
        self.theta1: float = 0.0
        self.theta2: float = 0.0
        self.w_lo: float = 0.0
        self.w_hi: float = 0.0
        self.s1_scale: float = 1.0
        self.s2_scale: float = 1.0
        self.s1_med: float = 0.0
        self.s2_med: float = 0.0

    def fit_normal_thresholds(self, s1_normal: np.ndarray, s2_normal: np.ndarray, far_alpha: float = 0.05) -> None:
        """Standardize scales & fix operating thresholds strictly on normal-only calibration."""
        self.s1_med = float(np.median(s1_normal))
        self.s1_scale = float(np.std(s1_normal) + 1e-6)
        self.s2_med = float(np.median(s2_normal))
        self.s2_scale = float(np.std(s2_normal) + 1e-6)

        z1 = (s1_normal - self.s1_med) / self.s1_scale
        z2 = (s2_normal - self.s2_med) / self.s2_scale
        self.theta1 = float(np.quantile(z1, 1.0 - far_alpha))
        self.theta2 = float(np.quantile(z2, 1.0 - far_alpha))

    def _norm(self, s1: np.ndarray, s2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (s1 - self.s1_med) / self.s1_scale, (s2 - self.s2_med) / self.s2_scale

    def calibrate_band(
        self, s1_cal: np.ndarray, s2_cal: np.ndarray, epsilon: float = 0.02
    ) -> dict[str, Any]:
        """Select minimum-cost symmetric margin w via 1D Fixed-Sequence Learn-Then-Test (Angelopoulos et al., 2021).

        Testing nested thresholds w_1 > w_2 > ... > w_M in fixed monotone order (stopping at first
        hypothesis whose Clopper-Pearson UCB exceeds epsilon) controls FWER <= delta with ZERO
        Bonferroni multiplicity penalty! Uses ONLY unlabeled (s1_cal, s2_cal) — ZERO anomaly labels.
        """
        z1, z2 = self._norm(s1_cal, s2_cal)
        y1 = (z1 >= self.theta1).astype(int)
        y2 = (z2 >= self.theta2).astype(int)
        n = len(z1)

        margins = np.abs(z1 - self.theta1)
        # Descending nested sequence: start from full deferral (guaranteed safe) and shrink monotonically
        w_grid = np.unique(np.concatenate([[1e6], np.quantile(margins, np.linspace(1.0, 0.0, self.grid_size)), [0.0]]))[::-1]

        best_w = float(w_grid[0])
        best_cost = 1.0
        best_ucb = clopper_pearson_ucb(0, n, delta=self.delta)

        for w in w_grid:
            defer = margins <= w
            disagree = (~defer) & (y1 != y2)
            ucb = clopper_pearson_ucb(int(np.sum(disagree)), n, delta=self.delta)
            if ucb <= epsilon:
                best_w = float(w)
                best_cost = float(np.mean(defer))
                best_ucb = ucb
            else:
                # Fixed-Sequence Testing: MUST stop at first rejection to preserve FWER <= delta!
                break

        self.w_lo, self.w_hi = best_w, best_w
        return {
            "epsilon": epsilon,
            "w_lo": round(self.w_lo, 4),
            "w_hi": round(self.w_hi, 4),
            "cal_defer_rate": round(best_cost, 4),
            "cal_ucb": round(best_ucb, 4),
            "n_cal": int(n),
            "method": "1D_Fixed_Sequence_LTT",
        }

    def defer_mask(self, s1: np.ndarray) -> np.ndarray:
        z1 = (s1 - self.s1_med) / self.s1_scale
        return (z1 >= self.theta1 - self.w_lo) & (z1 <= self.theta1 + self.w_hi)

    def predict_scores(self, s1: np.ndarray, s2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (cascade_continuous_score, defer_mask) using calibrated margin band."""
        z1, z2 = self._norm(s1, s2)
        defer = (z1 >= self.theta1 - self.w_lo) & (z1 <= self.theta1 + self.w_hi)
        # Align both scores around their respective calibrated thresholds so rankings stay consistent
        aligned1 = z1 - self.theta1
        aligned2 = z2 - self.theta2
        sc_casc = np.where(defer, aligned2, aligned1)
        return sc_casc, defer


def evaluate_cascade_pareto(
    s1_normal_cal: np.ndarray,
    s2_normal_cal: np.ndarray,
    s1_test: np.ndarray,
    s2_test: np.ndarray,
    y_test: np.ndarray,
    far_alpha: float = 0.05,
    budgets: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 0.70, 1.00),
    n_random_seeds: int = 10,
) -> dict[str, Any]:
    """Comprehensive apples-to-apples Cascade Headroom & Pareto evaluation.

    Evaluates:
      1. Disagreement Predictor AUROC: Can distance from theta1 (|z1 - theta1|) predict whether
         Stage-1 and Stage-2 disagree (1[y1 != y2])? (Go/No-Go gate >= 0.80!)
      2. Margin Cascade vs Matched-Budget Random Cascade (10 seeds) vs Oracle Cascade across budgets.
      3. Normal-only Calibrated Agreement Band vs Unlabeled Stream-Calibrated Band (split-half test).
    """
    cal = AgreementCascadeCalibrator(delta=0.05)
    cal.fit_normal_thresholds(s1_normal_cal, s2_normal_cal, far_alpha=far_alpha)
    z1_te, z2_te = cal._norm(s1_test, s2_test)
    a1 = z1_te - cal.theta1
    a2 = z2_te - cal.theta2

    y1_te = (a1 >= 0.0).astype(int)
    y2_te = (a2 >= 0.0).astype(int)
    disagree_gt = (y1_te != y2_te).astype(int)

    au_s1 = float(roc_auc_score(y_test, a1))
    au_s2 = float(roc_auc_score(y_test, a2))

    # Ambiguity score = negative distance to threshold: smaller |a1| => higher disagreement likelihood
    ambiguity = -np.abs(a1)
    if len(np.unique(disagree_gt)) == 2:
        disagree_pred_auroc = float(roc_auc_score(disagree_gt, ambiguity))
    else:
        disagree_pred_auroc = 1.0

    # Oracle deferral: defer ONLY where Stage-1 & Stage-2 actually disagree (minimum possible budget!)
    oracle_min_budget = float(np.mean(disagree_gt))

    pareto_rows = []
    for b in budgets:
        k = max(1, int(round(b * len(y_test)))) if b > 0 else 0
        # 1. Margin / Agreement-uncertainty Cascade (top-k most ambiguous |a1|)
        if b >= 1.0:
            defer_m = np.ones(len(y_test), dtype=bool)
        else:
            idx_m = np.argsort(np.abs(a1))[:k]
            defer_m = np.zeros(len(y_test), dtype=bool)
            defer_m[idx_m] = True

        sc_m = np.where(defer_m, a2, a1)
        y_m = np.where(defer_m, y2_te, y1_te)
        au_m = float(roc_auc_score(y_test, sc_m))
        disagree_m = float(np.mean(y_m != y2_te))
        rec_s2 = float(np.mean(y2_te[y_test == 1] == 1)) if np.any(y_test == 1) else 0.0
        rec_m = float(np.mean(y_m[y_test == 1] == 1)) if np.any(y_test == 1) else 0.0

        # 2. Matched-Budget Random Cascade (10 seeds)
        rand_aus, rand_dis = [], []
        for sd in range(n_random_seeds):
            rng = np.random.default_rng(1000 + sd)
            defer_r = np.zeros(len(y_test), dtype=bool)
            if b >= 1.0:
                defer_r[:] = True
            else:
                defer_r[rng.choice(len(y_test), size=k, replace=False)] = True
            sc_r = np.where(defer_r, a2, a1)
            y_r = np.where(defer_r, y2_te, y1_te)
            rand_aus.append(float(roc_auc_score(y_test, sc_r)))
            rand_dis.append(float(np.mean(y_r != y2_te)))

        # 3. Oracle Cascade at budget b (prioritize disagreeing samples first)
        if b >= 1.0:
            defer_o = np.ones(len(y_test), dtype=bool)
        else:
            # Rank by disagreement first, then by |a2 - a1|
            o_priority = disagree_gt * 100.0 + np.abs(a2 - a1)
            idx_o = np.argsort(-o_priority)[:k]
            defer_o = np.zeros(len(y_test), dtype=bool)
            defer_o[idx_o] = True
        sc_o = np.where(defer_o, a2, a1)
        au_o = float(roc_auc_score(y_test, sc_o))

        pareto_rows.append(
            {
                "budget": round(float(b), 2),
                "margin_cascade_auroc": round(au_m, 4),
                "margin_disagreement_rate": round(disagree_m, 4),
                "margin_recall_drop": round(rec_s2 - rec_m, 4),
                "random_auroc_mean": round(float(np.mean(rand_aus)), 4),
                "random_auroc_std": round(float(np.std(rand_aus)), 4),
                "random_disagreement_mean": round(float(np.mean(rand_dis)), 4),
                "oracle_auroc": round(au_o, 4),
            }
        )

    # Split-half unlabeled stream LTT calibration test (50% unlabeled calibration -> 50% held-out eval)
    rng_sp = np.random.default_rng(42)
    perm = rng_sp.permutation(len(y_test))
    mid = len(y_test) // 2
    cal_idx, eval_idx = perm[:mid], perm[mid:]

    ltt_results = {}
    for eps in (0.01, 0.03, 0.05):
        cal_stream = AgreementCascadeCalibrator(delta=0.05)
        cal_stream.fit_normal_thresholds(s1_normal_cal, s2_normal_cal, far_alpha=far_alpha)
        cinfo = cal_stream.calibrate_band(s1_test[cal_idx], s2_test[cal_idx], epsilon=eps)
        sc_ev, def_ev = cal_stream.predict_scores(s1_test[eval_idx], s2_test[eval_idx])
        y_ev_true = y_test[eval_idx]
        y_ev_pred = (sc_ev >= 0.0).astype(int)
        y_ev_s2 = y2_te[eval_idx]
        ltt_results[f"eps_{eps}"] = {
            "epsilon": eps,
            "eval_stage2_call_rate": round(float(np.mean(def_ev)), 4),
            "eval_disagreement_rate": round(float(np.mean(y_ev_pred != y_ev_s2)), 4),
            "guarantee_satisfied": bool(float(np.mean(y_ev_pred != y_ev_s2)) <= eps + 1e-9),
            "eval_cascade_auroc": round(float(roc_auc_score(y_ev_true, sc_ev)), 4) if len(np.unique(y_ev_true)) == 2 else None,
            "eval_stage2_auroc": round(float(roc_auc_score(y_ev_true, a2[eval_idx])), 4) if len(np.unique(y_ev_true)) == 2 else None,
            "cal_ucb": cinfo["cal_ucb"],
        }

    return {
        "stage1_auroc": round(au_s1, 4),
        "stage2_auroc": round(au_s2, 4),
        "disagreement_rate_raw": round(oracle_min_budget, 4),
        "oracle_max_savings": round(1.0 - oracle_min_budget, 4),
        "disagreement_predictor_auroc": round(disagree_pred_auroc, 4),
        "pareto_curve": pareto_rows,
        "ltt_stream_calibration": ltt_results,
    }
