"""Volatility and fourth-moment factor budgets, optimized in asset weights."""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ._validation import OptimizationError, Vector, integer, labels, numeric, observations, scalar
from .estimation import Moments, estimate
from .result import Allocation, _allocation
from .risk import _budget, _scenario_weights


def _pca_loadings(data: pd.DataFrame, n_components: int | None = None) -> pd.DataFrame:
    """Orient each standardized-return principal direction by its largest entry."""
    raw = data.to_numpy()
    n = raw.shape[1]
    k = n if n_components is None else integer(n_components, "n_components")
    if k > n or k >= len(raw):
        raise ValueError("PCA needs at least as many assets and more observations than components")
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


def _fit_factor_budgets(
    loss: Callable[[np.ndarray], tuple[float, np.ndarray]],
    std: np.ndarray,
    max_weight: float,
    *,
    max_short: float = 0.0,
    exact: np.ndarray | None = None,
    include_corners: bool = False,
) -> np.ndarray:
    """Fit a differentiable factor-share objective from multiple feasible starts."""
    n = len(std)
    short = scalar(max_short, "max_short", minimum=0)
    cap = scalar(max_weight, "max_weight")
    if not 1 / n <= cap <= 1 + short:
        raise ValueError("max_weight must be between 1 / asset count and 1 + max_short")
    equal = np.full(n, 1 / n)
    if n == 1 or cap == 1 / n:
        if not np.isfinite(loss(equal)[0]):
            raise OptimizationError("zero portfolio risk makes factor shares undefined")
        return equal
    if (
        exact is not None
        and exact.max() <= cap
        and -np.minimum(exact, 0).sum() <= short
        and loss(exact)[0] < 1e-15
    ):
        return exact

    # Equal weights can be stationary along an axis of a symmetric factor model.
    starts = [equal]
    inv_vol = (1 / std) / (1 / std).sum()
    if inv_vol.max() <= cap:
        starts.append(inv_vol)
    corners = np.eye(n)
    tilt = min(0.8, (cap - 1 / n) / (1 - 1 / n))
    starts.extend(tilt * corner + (1 - tilt) * equal for corner in corners)
    # Fourth-moment shares can change rapidly near a single-asset position.
    if include_corners and cap >= 1:
        starts.extend(corners)

    # Split w = long - short only when borrowing is allowed. This keeps the
    # aggregate short limit linear even when a position changes sign.
    objective = loss
    bounds = [(0, cap)] * n
    net = np.ones(n)
    rules = []
    if short:

        def signed_loss(z: np.ndarray) -> tuple[float, np.ndarray]:
            value, gradient = loss(z[:n] - z[n:])
            return value, np.concatenate((gradient, -gradient))

        objective = signed_loss
        starts = [np.concatenate((w, np.zeros(n))) for w in starts]
        bounds += [(0, short)] * n
        net = np.concatenate((net, -net))
        side = np.concatenate((np.zeros(n), np.ones(n)))
        rules.append({"type": "ineq", "fun": lambda z: short - side @ z, "jac": lambda z: -side})
    rules.append(
        {"type": "eq", "fun": lambda z: z[:n].sum() - z[n:].sum() - 1, "jac": lambda z: net}
    )
    best = None
    for start in starts:
        # Older SciPy releases warn when they clip a trial step a few ulps
        # outside a bound. Check the final allocation independently below.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Values in x were outside bounds during a minimize step, clipping to bounds",
                category=RuntimeWarning,
                module=r"scipy\.optimize\._slsqp_py",
            )
            candidate = minimize(
                objective,
                start,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=rules,
                options={"maxiter": 1000, "ftol": 1e-13},
            )
        if not candidate.success or not np.isfinite(candidate.fun):
            continue
        if best is None or candidate.fun < best.fun:
            best = candidate
        if best.fun < 1e-15:
            break
    if best is None:
        raise OptimizationError("factor risk budget fit failed at every starting point")
    w = best.x[:n] - best.x[n:] if short else best.x
    if (
        not np.isfinite(w).all()
        or abs(w.sum() - 1) > 1e-8
        or w.max() > cap + 1e-8
        or -np.minimum(w, 0).sum() > short + 1e-8
    ):
        raise OptimizationError("factor solution violates asset bounds or full investment")
    return w / w.sum()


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
    budget = _budget(data.columns, budgets)
    raw = data.to_numpy()
    basis = _pca_loadings(data)
    loadings = basis.to_numpy()
    names = basis.columns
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

    w = _fit_factor_budgets(loss, raw.std(axis=0, ddof=1), max_weight)
    achieved = shares(w)
    return _allocation(
        moments,
        w,
        loadings=basis,
        factor_budgets=pd.Series(factor_budget, index=names),
        factor_risk_shares=pd.Series(achieved, index=names),
        max_budget_error=float(np.max(np.abs(achieved - factor_budget))),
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
        matrix = numeric(loadings.loc[data.columns], "loadings")
        return pd.DataFrame(matrix, index=data.columns, columns=loadings.columns)
    if factor_returns is None:
        return _pca_loadings(data, n_components)

    factors = observations(factor_returns)
    if not factors.index.equals(data.index):
        raise ValueError("factor_returns and asset returns must have identical observation dates")
    # Centering both panels fits a separate intercept for each asset.
    # Scale before the rank check so changes of factor units are harmless.
    x = factors.to_numpy()
    y = data.to_numpy()
    if x.shape[1] >= len(x) or np.any(np.ptp(x, axis=0) == 0):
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
    max_weight: float = 1.0,
    max_short: float = 0.0,
) -> Allocation:
    """Fit kurtosis-based factor risk parity (KFRP) in asset weights.

    Supply an asset-by-factor loading DataFrame, aligned factor_returns for
    OLS with intercepts, or n_components for PCA on standardized returns
    (default all components). Factor budgets default to equal shares of
    total fourth-root risk. Use factor names, e.g. PC1 and PC2 for PCA.

    The portfolio is fully invested. max_weight caps each long position and
    max_short caps aggregate short exposure (0.30 permits a 130/30 book).
    The nonconvex fit can be approximate. Inspect max_budget_error and
    idiosyncratic_risk_share. Risk amounts in diagnostics are per observation.
    """
    data = observations(returns)
    moments = estimate(data, method="sample", periods_per_year=periods_per_year)
    model = _factor_loadings(data, loadings, factor_returns, n_components)
    names = model.columns
    budget = _budget(names, budgets)
    matrix = model.to_numpy()

    # A change of factor units cancels between exposures and marginals.
    # Scale columns before the rank check and inversion to exploit this.
    units = np.max(np.abs(matrix), axis=0)
    if len(names) > len(data.columns) or np.any(units == 0):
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
    w = _fit_factor_budgets(
        loss,
        x.std(axis=0, ddof=1),
        max_weight,
        max_short=max_short,
        exact=exact,
        include_corners=True,
    )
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
