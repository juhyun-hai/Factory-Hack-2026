"""Unified algorithmic core for Empirical-Bayes Nuisance Conditioning and Agreement-Controlled Cascades."""

from mfg_agent.core.agreement_cascade import (
    AgreementCascadeCalibrator,
    CascadeEvalResult,
    evaluate_cascade_pareto,
)
from mfg_agent.core.eb_conditioning import (
    EmpiricalBayesRegimeConditioner,
    greedy_kcenter_coreset,
)

__all__ = [
    "EmpiricalBayesRegimeConditioner",
    "greedy_kcenter_coreset",
    "AgreementCascadeCalibrator",
    "CascadeEvalResult",
    "evaluate_cascade_pareto",
]
