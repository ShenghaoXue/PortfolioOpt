"""Consistent portfolio outputs and risk attribution."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._validation import OptimizationError, Vector, weights
from .estimation import Moments


@dataclass(frozen=True)
class Allocation:
    """Weights, annual forecasts, volatility shares and model-specific evidence.

    Volatility shares can be negative for hedges. They are NaN if risk is zero.
    The diagnostics of non-volatility risk budgets report their own risk shares.
    """

    weights: pd.Series
    expected_return: float
    volatility: float
    risk_contributions: pd.Series
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def sharpe(self, risk_free_rate: float = 0.0) -> float:
        """Annual expected excess return divided by forecast volatility."""
        if self.volatility == 0:
            return np.nan
        return (self.expected_return - risk_free_rate) / self.volatility


def evaluate(moments: Moments, allocation: Vector) -> Allocation:
    """Summarize an existing fully invested portfolio using the given moments."""
    return _allocation(moments, weights(allocation, moments.assets, "allocation"))


def _allocation(moments: Moments, w: np.ndarray, **diagnostics: Any) -> Allocation:
    w = np.asarray(w, dtype=float)
    if w.shape != (len(moments.assets),) or not np.isfinite(w).all() or abs(w.sum() - 1) > 1e-7:
        raise OptimizationError("solver returned invalid or underfunded weights")
    marginal = moments.covariance.to_numpy() @ w
    variance = float(w @ marginal)
    shares = w * marginal / variance if variance > 0 else np.full_like(w, np.nan)
    return Allocation(
        weights=pd.Series(w, index=moments.assets, name="weight"),
        expected_return=float(moments.expected_returns.to_numpy() @ w),
        volatility=float(np.sqrt(max(variance, 0))),
        risk_contributions=pd.Series(shares, index=moments.assets, name="risk_share"),
        diagnostics=diagnostics,
    )


def equal_weight(moments: Moments) -> Allocation:
    """Fully invested 1/N benchmark."""
    n = len(moments.assets)
    return _allocation(moments, np.full(n, 1 / n))


def inverse_volatility(moments: Moments) -> Allocation:
    """Weight assets by inverse standalone volatility, ignoring correlations."""
    variances = moments.covariance.to_numpy().diagonal()
    if variances.min() <= 0:
        raise ValueError("inverse volatility needs positive asset variances")
    w = 1 / np.sqrt(variances)
    return _allocation(moments, w / w.sum())
