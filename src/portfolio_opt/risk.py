"""Asset risk budgets, downside and fourth-moment risk, and HRP."""

from collections.abc import Callable
from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from ._fit import _share_fit
from ._validation import OptimizationError, Vector, align, integer, observations, risk_root
from .constraints import Constraints, _Limits, _resolve_limits, _rules, _solve
from .estimation import Moments, _estimate
from .result import Allocation, _allocation

# Value, gradient and Hessian of a homogeneous loss at an unnormalized allocation.
Loss = Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray]]


def _budget(assets: pd.Index, budgets: Vector | None) -> np.ndarray:
    if budgets is None:
        return np.full(len(assets), 1.0 / len(assets))
    b = align(budgets, assets, "budgets")
    if b.min() < 0 or not np.isclose(b.sum(), 1, atol=1e-9, rtol=0):
        raise ValueError("budgets must be nonnegative and sum to one")
    return b / b.sum()


def _balance(loss: Loss, budget: np.ndarray, degree: int) -> np.ndarray:
    """Damped Newton on loss(x) - b @ log(x), with positive budgets only."""
    x = budget ** (1 / degree)
    for _ in range(100):
        value, gradient, hessian = loss(x)
        # The unconstrained first order condition is x_i * grad_i = b_i.
        if np.max(np.abs(x * gradient - budget)) < 1e-10:
            return x
        g = gradient - budget / x
        h = hessian + np.diag(budget / x**2)
        try:
            direction = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError as exc:
            raise OptimizationError("risk budget has a singular Newton system") from exc
        step = 1.0
        if np.any(direction < 0):
            mask = direction < 0
            step = min(step, float(0.99 * np.min(-x[mask] / direction[mask])))
        objective = value - budget @ np.log(x)
        for _ in range(60):
            candidate = x + step * direction
            trial = loss(candidate)[0] - budget @ np.log(candidate)
            if trial <= objective + 1e-4 * step * (g @ direction) + 1e-14:
                x = candidate
                break
            step *= 0.5
        else:
            break
        if np.max(x) > 1e10 or not np.isfinite(x).all():
            break
    raise OptimizationError("risk budgets did not converge. Check for a riskless combination.")


def _report(
    moments: Moments,
    w: np.ndarray,
    b: np.ndarray,
    shares: np.ndarray,
    measure: str,
    *,
    denominator: float,
    limits: _Limits,
    exact: bool = True,
) -> Allocation:
    error = float(np.max(np.abs(shares - b)))
    if not np.isfinite(error) or (exact and error > 1e-7):
        raise OptimizationError(f"{measure} budget residual {error:g}")
    return _allocation(
        moments,
        w,
        risk_measure=measure,
        denominator=denominator,
        limits=limits,
        budgets=pd.Series(b, index=moments.assets),
        risk_shares=pd.Series(shares, index=moments.assets),
        max_budget_error=error,
    )


def risk_parity(
    moments: Moments,
    budgets: Vector | None = None,
    *,
    constraints: Constraints | None = None,
    fit: Literal["log", "shares"] = "log",
) -> Allocation:
    """Solve equal or custom volatility budgets. Zero budgets exclude assets.

    The default solver matches budgets exactly. Additional constraints are
    imposed on normalized weights in a convex log-budget problem. Binding
    constraints can change achieved contributions, reported in diagnostics.
    """
    if fit not in ("log", "shares"):
        raise ValueError("fit must be log or shares")
    limits = _resolve_limits(constraints, moments.assets)
    return _volatility_rp(moments, _budget(moments.assets, budgets), limits, fit)


def _volatility_rp(moments: Moments, b: np.ndarray, limits: _Limits, fit: str) -> Allocation:
    if limits.invested == 0:
        return _allocation(moments, np.zeros_like(b), limits=limits)
    active = b > 0
    cov = moments.covariance.to_numpy()
    if fit == "shares":
        w, shares, denominator = _share_fit(np.sqrt(cov.diagonal()), b, limits, covariance=cov)
        return _report(
            moments, w, b, shares, "volatility", limits=limits, denominator=denominator, exact=False
        )
    vol = np.sqrt(cov.diagonal()[active])
    if np.any(vol <= 0):
        raise ValueError("positive budgets require positive asset variances")
    corr = cov[np.ix_(active, active)] / np.outer(vol, vol)

    def loss(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        marginal = corr @ x
        return float(x @ marginal / 2), marginal, corr

    # If the unconstrained minimizer obeys the mandate, it also minimizes
    # the constrained log-budget problem and preserves exact risk shares.
    try:
        w = np.zeros_like(b)
        w[active] = _balance(loss, b[active], 2) / vol
        w *= limits.invested / w.sum()
        limits.check(w, moments)
    except OptimizationError:
        if not limits.constrained:
            raise
        x = cp.Variable(len(b), nonneg=True)
        scale = cp.Variable(nonneg=True)
        rules = _rules(x, moments, limits, scale)
        if not active.all():
            rules.append(x[~active] == 0)
        risk = cp.sum_squares(risk_root(cov) @ x) / 2
        objective = cp.Minimize(risk - b[active] @ cp.log(x[active]))
        w = _solve(objective, rules, x, limits, moments)
    marginal = cov @ w
    variance = w @ marginal
    if variance <= 0:
        raise OptimizationError("zero portfolio variance makes risk shares undefined")
    return _report(
        moments,
        w,
        b,
        w * marginal / variance,
        "volatility",
        limits=limits,
        denominator=float(variance),
        exact=not limits.constrained,
    )


def scenario_risk_parity(
    returns: pd.DataFrame,
    budgets: Vector | None = None,
    *,
    measure: Literal["downside", "fourth_moment"] = "downside",
    periods_per_year: int = 252,
    fit: Literal["log", "shares"] = "log",
    constraints: Constraints | None = None,
) -> Allocation:
    """Budget downside deviation around zero or the fourth central moment's fourth root.

    The fourth-root measure is homogeneous in weights. Ordinary standardized
    kurtosis is scale invariant and cannot be budgeted in the same way.
    """
    data = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    if fit not in ("log", "shares") or (fit == "shares" and measure != "downside"):
        raise ValueError("scenario share-error fit requires downside")
    limits = _resolve_limits(constraints, data.columns)
    if fit == "log" and limits.constrained and limits.invested:
        raise ValueError("log scenario parity does not support optional limits")
    return _scenario_rp(data, _budget(data.columns, budgets), measure, annual, fit, limits)


def _scenario_rp(
    data: pd.DataFrame, b: np.ndarray, measure: str, annual: int, fit: str, limits: _Limits
) -> Allocation:
    moments = _estimate(data, annual)
    x = data.to_numpy()
    if limits.invested == 0:
        return _allocation(moments, np.zeros_like(b), limits=limits)
    if fit == "shares":
        w, shares, denom = _share_fit(x.std(axis=0, ddof=1), b, limits, scenarios=x)
    else:
        w, shares = _scenario_weights(x, b, measure)
        w *= limits.invested
        r = x @ w
        denom = float(
            np.mean(np.minimum(r, 0) ** 2)
            if measure == "downside"
            else np.mean((r - r.mean()) ** 4)
        )
    return _report(
        moments, w, b, shares, measure, denominator=denom, limits=limits, exact=fit == "log"
    )


def _scenario_weights(
    returns: np.ndarray, b: np.ndarray, measure: Literal["downside", "fourth_moment"]
) -> tuple[np.ndarray, np.ndarray]:
    """Solve scenario budgets in asset or factor coordinates."""
    active = b > 0
    x = returns[:, active]
    if measure == "downside":
        degree = 2
        scale = np.sqrt(np.mean(np.minimum(x, 0) ** 2, axis=0))
    elif measure == "fourth_moment":
        degree = 4
        x = x - x.mean(axis=0)
        scale = np.mean(x**4, axis=0) ** 0.25
    else:
        raise ValueError(f"unknown scenario risk measure {measure!r}")
    if np.any(scale <= 0):
        raise ValueError(f"positive budgets require positive standalone {measure} risk")
    scenarios = x / scale
    n = len(scenarios)

    def loss(z: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        portfolio = scenarios @ z
        if degree == 2:
            tail = np.minimum(portfolio, 0)
            curvature = (portfolio < 0).astype(float)
        else:
            tail = portfolio
            curvature = 3 * tail**2
        value = np.mean(tail**degree) / degree
        gradient = scenarios.T @ (tail ** (degree - 1)) / n
        hessian = (scenarios.T * curvature) @ scenarios / n
        return float(value), gradient, hessian

    z = _balance(loss, b[active], degree)
    w = np.zeros_like(b)
    w[active] = z / scale
    w /= w.sum()
    shares = np.zeros_like(b)
    shares[active] = z * loss(z)[1]
    return w, shares / shares.sum()


def hierarchical_risk_parity(moments: Moments) -> Allocation:
    """Single-linkage clustering of correlation-distance profiles and recursive bisection."""
    return _hrp(moments, _Limits())


def _hrp(moments: Moments, limits: _Limits) -> Allocation:
    cov = moments.covariance.to_numpy()
    n = len(cov)
    vol = np.sqrt(cov.diagonal())
    if np.any(vol <= 0):
        raise ValueError("HRP requires positive variances")
    if n == 1:
        return _allocation(
            moments,
            np.array([limits.invested]),
            limits=limits,
            order=list(moments.assets),
            linkage=np.empty((0, 4)),
        )
    corr = np.clip(cov / np.outer(vol, vol), -1, 1)
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    condensed = pdist(dist.T)
    tree = linkage(condensed, method="single")
    order = leaves_list(tree)

    def cluster_variance(indices: np.ndarray) -> float:
        block = cov[np.ix_(indices, indices)]
        proxy = 1 / block.diagonal()
        proxy /= proxy.sum()
        return max(float(proxy @ block @ proxy), 0)

    w = np.ones(n)
    nodes = [order]
    while nodes:
        node = nodes.pop()
        if len(node) == 1:
            continue
        mid = len(node) // 2
        left, right = node[:mid], node[mid:]
        lv, rv = cluster_variance(left), cluster_variance(right)
        share = rv / (lv + rv) if lv + rv > 0 else 0.5
        w[left] *= share
        w[right] *= 1 - share
        nodes.extend((left, right))
    return _allocation(
        moments, w * limits.invested, limits=limits, order=list(moments.assets[order]), linkage=tree
    )
