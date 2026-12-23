"""Volatility and fourth-moment factor budgets, optimized in asset weights."""

from typing import Literal

import numpy as np
import pandas as pd

from ._fit import _fit_shares, _share_fit
from ._validation import OptimizationError, Vector, integer, labels, numeric, observations
from .constraints import Constraints, _Limits, _resolve_limits
from .estimation import _check_covariance, _covariance, _estimate, _moments
from .result import Allocation, _allocation
from .risk import _budget, _scenario_weights


def _pca_loadings(data: pd.DataFrame, n_components: int | None = None) -> pd.DataFrame:
    """Orient each standardized-return principal direction by its largest entry."""
    raw = data.to_numpy()
    k = raw.shape[1] if n_components is None else n_components
    std = raw.std(axis=0, ddof=1)
    if np.any(std <= 0) or np.any(np.ptp(raw, axis=0) == 0):
        raise ValueError("PCA requires positive asset volatilities")
    _, singular, vt = np.linalg.svd((raw - raw.mean(axis=0)) / std, full_matrices=False)
    if singular[k - 1] <= singular[0] * np.finfo(float).eps * max(raw.shape):
        raise ValueError("PCA component count exceeds the rank of centered returns")
    loadings = vt[:k].T.copy()
    anchors = np.argmax(np.abs(loadings), axis=0)
    loadings *= np.sign(loadings[anchors, np.arange(k)])
    return pd.DataFrame(
        loadings, index=data.columns, columns=[f"PC{i + 1}" for i in range(k)], copy=False
    )


def _check_pca(n: int, p: int, k: int | None = None) -> int:
    count = p if k is None else integer(k, "n_components")
    if count > p or count >= n:
        raise ValueError(
            f"PCA needs at least {count} assets and {count + 1} observations, got {p} and {n}"
        )
    return count


def pca_risk_parity(
    returns: pd.DataFrame,
    budgets: Vector | None = None,
    *,
    factor_budgets: Vector | None = None,
    periods_per_year: int = 252,
    shrinkage: float = 0.05,
    constraints: Constraints | None = None,
    measure: Literal["volatility", "downside"] = "volatility",
    fit: Literal["shares", "amounts"] = "shares",
) -> Allocation:
    """Match factor contributions using a full oriented basis of standardized returns.

    Map asset budgets through squared loadings or supply direct PC budgets.
    The amounts loss minimizes volatility times the Euclidean share error.
    """
    data = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    k = _check_pca(*data.shape)
    if budgets is not None and factor_budgets is not None:
        raise ValueError("specify either asset budgets or factor_budgets")
    if measure not in ("volatility", "downside") or fit not in ("shares", "amounts"):
        raise ValueError("invalid PCA risk measure or fit")
    if fit == "amounts" and measure != "volatility":
        raise ValueError("amounts requires PCA volatility")
    _check_covariance("diagonal", *data.shape, shrinkage, 63)
    limits = _resolve_limits(constraints, data.columns)
    if limits.reference is not None:
        raise ValueError("PCA does not support a tracking error limit")
    direct = factor_budgets is not None
    names = pd.Index([f"PC{i + 1}" for i in range(k)])
    budget = _budget(names, factor_budgets) if direct else _budget(data.columns, budgets)
    if not limits.invested:
        return _allocation(_estimate(data, annual), np.zeros(k), limits=limits)
    basis = _pca_loadings(data)
    factors = data.to_numpy() @ basis.to_numpy()
    if not direct:
        budget = budget @ (basis.to_numpy() ** 2)
    cov = None
    if measure == "volatility":
        cov = _covariance(factors, "diagonal", shrinkage, 63)[0] * annual
    return _pca_fit(
        data,
        basis,
        budget,
        annual,
        limits,
        fit,
        covariance=cov,
        scenarios=factors if cov is None else None,
    )


def _pca_fit(
    data: pd.DataFrame,
    basis: pd.DataFrame,
    budget: np.ndarray,
    annual: int,
    limits: _Limits,
    fit: str,
    *,
    covariance: np.ndarray | None = None,
    scenarios: np.ndarray | None = None,
    standalone: np.ndarray | None = None,
) -> Allocation:
    v = basis.to_numpy()
    raw = data.to_numpy()
    if covariance is not None:
        moments = _moments(data.columns, annual * raw.mean(axis=0), v @ covariance @ v.T, annual)
    else:
        moments = _estimate(data, annual)
    w, shares, denom = _share_fit(
        raw.std(axis=0, ddof=1),
        budget,
        limits,
        basis=v,
        covariance=covariance,
        scenarios=scenarios,
        standalone=standalone,
        amount_loss=fit == "amounts",
    )
    return _allocation(
        moments,
        w,
        limits=limits,
        loadings=basis,
        denominator=denom,
        fit=fit,
        factor_budgets=pd.Series(budget, index=basis.columns),
        factor_risk_shares=pd.Series(shares, index=basis.columns),
        max_budget_error=float(np.max(np.abs(shares - budget))),
    )


def _factor_loadings(
    data: pd.DataFrame,
    loadings: pd.DataFrame | None,
    factor_returns: pd.DataFrame | None,
    n_components: int | None,
) -> pd.DataFrame:
    """Resolve the factor model without silently dropping assets or dates."""
    if sum(x is not None for x in (loadings, factor_returns, n_components)) > 1:
        raise ValueError("specify only one of loadings, factor_returns or n_components")
    if loadings is not None:
        if not isinstance(loadings, pd.DataFrame):
            raise ValueError(
                "loadings must be a DataFrame with assets as rows and factors as columns"
            )
        labels(loadings.index, "loading assets")
        labels(loadings.columns, "factors")
        if set(loadings.index) != set(data.columns):
            raise ValueError("loading rows must match return assets")
        if loadings.shape[1] > data.shape[1]:
            raise ValueError("loadings must have full column rank")
        matrix = numeric(loadings.loc[data.columns], "loadings")
        return pd.DataFrame(matrix, index=data.columns, columns=loadings.columns)
    if factor_returns is None:
        return _pca_loadings(data, _check_pca(*data.shape, n_components))

    factors = observations(factor_returns)
    if not factors.index.equals(data.index):
        raise ValueError("factor_returns and asset returns must have identical observation dates")
    if factors.shape[1] >= len(data) or factors.shape[1] > data.shape[1]:
        raise ValueError("too many factors for the training dimensions")
    return _ols_loadings(data, factors)


def _ols_loadings(data: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    # Centering both panels fits a separate intercept for each asset.
    # Scale before the rank check so changes of factor units are harmless.
    x = factors.to_numpy()
    y = data.to_numpy()
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("centered factor_returns must have full column rank")
    centered = x - x.mean(axis=0)
    units = np.max(np.abs(centered), axis=0)
    beta, _, rank, _ = np.linalg.lstsq(centered / units, y - y.mean(axis=0), rcond=None)
    if rank < x.shape[1]:
        raise ValueError("centered factor_returns must have full column rank")
    return pd.DataFrame(beta.T / units, index=data.columns, columns=factors.columns)


def _fourth_terms(w: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Return squared portfolio scenarios, sum of fourth powers and grad R / R."""
    p = x @ w
    squared = p * p
    fourth = squared @ squared
    # The largest absolute centered return in x is one. A perfect hedge can
    # leave a few rounding errors in *each* observation after centering.
    tolerance = 32 * np.finfo(float).eps * np.abs(w).sum()
    if fourth <= len(x) * tolerance**4:
        return None
    return squared, float(fourth), x.T @ (squared * p) / fourth


def _kurtosis_loss(
    w: np.ndarray, x: np.ndarray, a: np.ndarray, inverse: np.ndarray, budget: np.ndarray
) -> tuple[float, np.ndarray]:
    """Squared errors against shares of total fourth-root risk and their gradient."""
    terms = _fourth_terms(w, x)
    if terms is None:
        return np.inf, np.zeros_like(w)
    squared, fourth, g = terms
    exposure = a.T @ w
    marginal = inverse @ g
    shares = exposure * marginal
    error = shares - budget

    # Differentiate the numerator with a Hessian-vector product and account
    # for the varying denominator. No N^4 co-kurtosis array is needed.
    direction = inverse.T @ (exposure * error)
    curvature = x.T @ (squared * (x @ direction)) * (3 / fourth)
    gradient = a @ (marginal * error) + curvature - 4 * (error @ shares) * g
    return float(error @ error), 2 * gradient


def _factor_portfolio(
    x: np.ndarray, a: np.ndarray, inverse: np.ndarray, budget: np.ndarray
) -> np.ndarray | None:
    """Try exact parity in the loading span, before imposing asset limits."""
    # Columns of (A+)ᵀ have unit exposure to their own factor and zero to
    # the others. Orient each like the equally weighted portfolio. With
    # A = I this is exactly the asset-level fourth-moment budget problem.
    basis = inverse.T * np.where(a.sum(axis=0) < 0, -1.0, 1.0)
    try:
        positions, _ = _scenario_weights(x @ basis, budget, "fourth_moment")
    except (ValueError, OptimizationError):
        # The factor portfolios may contain a hedge or a zero-risk direction.
        return None
    w = basis @ positions
    if abs(w.sum()) <= np.finfo(float).eps * np.abs(w).sum():
        return None
    return w / w.sum()


def kurtosis_factor_risk_parity(
    returns: pd.DataFrame,
    loadings: pd.DataFrame | None = None,
    budgets: Vector | None = None,
    *,
    factor_returns: pd.DataFrame | None = None,
    n_components: int | None = None,
    periods_per_year: int = 252,
    constraints: Constraints | None = None,
) -> Allocation:
    """Fit kurtosis-based factor risk parity (KFRP) in asset weights.

    Supply an asset-by-factor loading DataFrame, aligned factor_returns for
    OLS with intercepts, or n_components for PCA on standardized returns
    (default all components). Factor budgets default to equal shares of
    total fourth-root risk. Use factor names, e.g. PC1 and PC2 for PCA.

    The nonconvex fit can be approximate. Inspect max_budget_error and
    idiosyncratic_risk_share. Risk amounts in diagnostics are per observation.
    """
    data = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    limits = _resolve_limits(constraints, data.columns)
    if limits.reference is not None:
        raise ValueError("KFRP does not support a tracking error limit")
    if not limits.invested:
        return _allocation(_estimate(data, annual), np.zeros(len(data.columns)), limits=limits)
    model = _factor_loadings(data, loadings, factor_returns, n_components)
    names = model.columns
    budget = _budget(names, budgets)
    return _kfrp(data, model, budget, annual, limits)


def _kfrp(
    data: pd.DataFrame, model: pd.DataFrame, budget: np.ndarray, annual: int, limits: _Limits
) -> Allocation:
    moments = _estimate(data, annual)
    names = model.columns
    matrix = model.to_numpy()

    # A change of factor units cancels between exposures and marginals.
    # Scale columns before the rank check and inversion to exploit this.
    units = np.max(np.abs(matrix), axis=0)
    if np.any(units == 0):
        raise ValueError("loadings must have full column rank")
    a = matrix / units
    if np.linalg.matrix_rank(a) != len(names):
        raise ValueError("loadings must have full column rank")
    inverse = np.linalg.pinv(a, rcond=max(a.shape) * np.finfo(float).eps)

    raw = data.to_numpy()
    if np.any(np.ptp(raw, axis=0) == 0):
        raise ValueError("KFRP requires positive asset volatilities")
    centered = raw - raw.mean(axis=0)
    scale = np.max(np.abs(centered))
    x = centered / scale

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        return _kurtosis_loss(w, x, a, inverse, budget)

    exact = _factor_portfolio(x, a, inverse, budget)
    w = _fit_shares(loss, x.std(axis=0, ddof=1), limits, exact=exact, corners=True)
    terms = _fourth_terms(w, x)
    if terms is None:
        raise OptimizationError("zero portfolio risk makes factor shares undefined")
    _, fourth, g = terms
    risk = float(scale * (fourth / len(x)) ** 0.25)
    shares = (a.T @ w) * (inverse @ g)
    residual = float(1 - shares.sum())
    return _allocation(
        moments,
        w,
        risk_measure="fourth_moment",
        denominator=risk,
        limits=limits,
        total_risk=risk,
        risk_shares=pd.Series(w * g, index=data.columns),
        loadings=model,
        factor_exposures=pd.Series(matrix.T @ w, index=names),
        factor_budgets=pd.Series(budget, index=names),
        factor_risk_contributions=pd.Series(shares * risk, index=names),
        factor_risk_shares=pd.Series(shares, index=names),
        idiosyncratic_risk=residual * risk,
        idiosyncratic_risk_share=residual,
        max_budget_error=float(np.max(np.abs(shares - budget))),
    )
