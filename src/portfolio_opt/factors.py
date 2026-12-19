"""PCA factor budgets with the long-only decision in asset space."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ._validation import OptimizationError, Vector, observations, scalar
from .estimation import Moments, estimate
from .result import Allocation, _allocation
from .risk import _budget


def pca_risk_parity(
    returns: pd.DataFrame,
    budgets: Vector | None = None,
    *,
    periods_per_year: int = 252,
    shrinkage: float = 0.05,
    max_weight: float = 1.0,
) -> Allocation:
    """Fit long-only asset weights to factor risk budgets by multistart least squares.

    Learn the complete orthogonal basis from standardized returns. Rotate
    unstandardized returns for factor risk estimation. Squared loadings map
    asset budgets to factors. The fit is nonconvex and can be approximate.
    max_weight caps each asset. Check max_budget_error for the realized gap.
    """
    data = observations(returns)
    n = data.shape[1]
    if not 1 / n <= scalar(max_weight, "max_weight") <= 1:
        raise ValueError("max_weight must be between 1 / asset count and 1")
    if len(data) <= n:
        raise ValueError("PCA needs more observations than assets")
    budget = _budget(data.columns, budgets)
    raw = data.to_numpy()
    std = raw.std(axis=0, ddof=1)
    if np.any(std <= 0):
        raise ValueError("PCA requires positive asset volatilities")
    _, singular, vt = np.linalg.svd((raw - raw.mean(axis=0)) / std, full_matrices=False)
    if singular[-1] <= singular[0] * np.finfo(float).eps * max(raw.shape):
        raise ValueError("PCA needs full-rank centered returns for a complete factor basis")
    loadings = vt.T.copy()
    anchors = np.argmax(np.abs(loadings), axis=0)
    loadings *= np.sign(loadings[anchors, np.arange(n)])
    names = pd.Index([f"PC{i + 1}" for i in range(n)])
    factors = pd.DataFrame(raw @ loadings, index=data.index, columns=names)
    factor_cov = estimate(
        factors, method="diagonal", shrinkage=shrinkage, periods_per_year=periods_per_year
    ).covariance.to_numpy()
    factor_budget = budget @ (loadings**2)
    asset_cov = loadings @ factor_cov @ loadings.T
    moments = Moments(
        data.mean() * periods_per_year,
        pd.DataFrame(asset_cov, index=data.columns, columns=data.columns),
        periods_per_year,
    )

    def shares(w: np.ndarray) -> np.ndarray:
        exposure = w @ loadings
        contributions = exposure * (factor_cov @ exposure)
        return contributions / contributions.sum()

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        exposure = w @ loadings
        marginal = factor_cov @ exposure
        variance = exposure @ marginal
        parts = exposure * marginal / variance
        residual = parts - factor_budget
        derivative = (
            np.diag(marginal) + exposure[:, None] * factor_cov - 2 * np.outer(parts, marginal)
        ) / variance
        return float(residual @ residual), 2 * loadings @ (derivative.T @ residual)

    # Equal weights can be stationary along an axis of a symmetric factor model.
    # Perturb in several distinct asset directions to avoid that stationary point.
    equal = np.full(n, 1 / n)
    starts = [equal]
    if max_weight > 1 / n:
        inv_vol = (1 / std) / (1 / std).sum()
        if inv_vol.max() <= max_weight:
            starts.append(inv_vol)
        tilt = min(0.8, (max_weight - 1 / n) / (1 - 1 / n))
        starts.extend(tilt * corner + (1 - tilt) * equal for corner in np.eye(n))
    best = None
    for start in starts:
        candidate = minimize(
            loss,
            start,
            jac=True,
            method="SLSQP",
            bounds=[(0, max_weight)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
            options={"maxiter": 1000, "ftol": 1e-13},
        )
        if candidate.success and (best is None or candidate.fun < best.fun):
            best = candidate
        if best is not None and best.fun < 1e-15:
            break
    if best is None:
        raise OptimizationError("PCA risk budget fit failed at every starting point")
    w = best.x / best.x.sum()
    if w.min() < -1e-8 or w.max() > max_weight + 1e-8:
        raise OptimizationError("PCA solution violates asset bounds")
    achieved = shares(w)
    return _allocation(
        moments,
        w,
        loadings=pd.DataFrame(loadings, index=data.columns, columns=names),
        factor_budgets=pd.Series(factor_budget, index=names),
        factor_risk_shares=pd.Series(achieved, index=names),
        max_budget_error=float(np.max(np.abs(achieved - factor_budget))),
    )
