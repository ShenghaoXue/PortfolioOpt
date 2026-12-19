"""Convex portfolio objectives with shared investment limits."""

from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd

from ._validation import (
    OptimizationError,
    Vector,
    covariance_array,
    integer,
    observations,
    positive,
    risk_root,
    scalar,
    weights,
)
from .constraints import Constraints, _rules, _solve
from .estimation import Moments, estimate
from .result import Allocation, _allocation

Objective = Literal["min_variance", "max_sharpe", "utility", "max_return"]


def _ratio(
    moments: Moments,
    numerator: np.ndarray,
    limits: Constraints | None,
    target_return: float | None = None,
    target_volatility: float | None = None,
) -> Allocation:
    # Fix the numerator at one in scaled coordinates. This requires the
    # feasible set to contain some portfolio with strictly positive numerator.
    scale = cp.Variable(nonneg=True)
    x = cp.Variable(len(moments.assets))
    rules = _rules(x, moments, limits, scale)
    if not numerator.any() or (
        numerator.max() <= 0
        and (limits is None or (np.isscalar(limits.lower) and limits.lower >= 0))
    ):
        raise OptimizationError("ratio requires a feasible portfolio with positive numerator")
    rules.append((numerator / np.max(np.abs(numerator))) @ x == 1)
    root = risk_root(moments.covariance.to_numpy())
    if target_return is not None:
        rules.append(
            moments.expected_returns.to_numpy() @ x
            >= scalar(target_return, "target_return") * scale
        )
    if target_volatility is not None:
        rules.append(
            cp.norm(root @ x) <= scalar(target_volatility, "target_volatility", minimum=0) * scale
        )
    # Boundary solvers can return a tiny positive variance for a riskless
    # optimum. Test feasibility in the covariance null space before dividing.
    eigenvalues = np.sum(root**2, axis=1)
    active_modes = eigenvalues > np.finfo(float).eps * len(root) * eigenvalues.max()
    if not active_modes.any():
        raise OptimizationError("ratio is undefined for zero risk")
    if not active_modes.all():
        row_space = root[active_modes] / np.sqrt(eigenvalues[active_modes, None])
        check = cp.Problem(cp.Minimize(scale), [*rules, row_space @ x == 0])
        try:
            check.solve(solver=cp.CLARABEL)
        except cp.error.SolverError as exc:
            raise OptimizationError("could not rule out a riskless portfolio") from exc
        if check.status != cp.INFEASIBLE:
            raise OptimizationError("zero risk with positive numerator is possible or unresolved")
    risk_scale = np.sqrt(eigenvalues.max())
    w = _solve(cp.Minimize(cp.sum_squares((root / risk_scale) @ x)), rules, x)
    result = _allocation(moments, w)
    if result.volatility <= 0 or numerator @ w <= 0:
        raise OptimizationError("ratio is undefined for zero risk or nonpositive numerator")
    result.diagnostics["ratio"] = float(numerator @ w / result.volatility)
    return result


def mean_variance(
    moments: Moments,
    objective: Objective = "min_variance",
    *,
    constraints: Constraints | None = None,
    target_return: float | None = None,
    target_volatility: float | None = None,
    risk_aversion: float = 3.0,
    risk_free_rate: float = 0.0,
    l2: float = 0.0,
    mean_uncertainty: pd.DataFrame | None = None,
    uncertainty_radius: float = 1.0,
) -> Allocation:
    """Solve a fully invested Markowitz problem on annual decimal forecasts.

    target_return is a floor, target_volatility a ceiling. Utility maximizes
    expected return minus half risk_aversion times variance. For utility or
    max_return, mean_uncertainty is the covariance of the annual mean estimate.
    The worst-case return over the specified ellipsoid replaces nominal return.
    l2 penalizes the sum of squared weights. Max Sharpe uses a separate
    homogeneous program and needs positive attainable excess return.
    """
    penalty = scalar(l2, "l2", minimum=0)
    if objective == "max_sharpe":
        if penalty or mean_uncertainty is not None:
            raise ValueError("max_sharpe does not accept l2 or mean_uncertainty")
        excess = moments.expected_returns.to_numpy() - scalar(risk_free_rate, "risk_free_rate")
        return _ratio(moments, excess, constraints, target_return, target_volatility)
    if objective not in ("min_variance", "max_return", "utility"):
        raise ValueError(f"unknown mean-variance objective {objective!r}")
    x = cp.Variable(len(moments.assets))
    rules = _rules(x, moments, constraints)
    root = risk_root(moments.covariance.to_numpy())
    variance = cp.sum_squares(root @ x)
    forecast = moments.expected_returns.to_numpy() @ x
    if mean_uncertainty is not None:
        if objective == "min_variance" and target_return is None:
            raise ValueError("mean_uncertainty needs a return objective or target_return")
        radius = scalar(uncertainty_radius, "uncertainty_radius", minimum=0)
        error_root = risk_root(
            covariance_array(mean_uncertainty, moments.assets, "mean_uncertainty")
        )
        forecast -= radius * cp.norm(error_root @ x)
    if target_return is not None:
        rules.append(forecast >= scalar(target_return, "target_return"))
    if target_volatility is not None:
        rules.append(cp.norm(root @ x) <= scalar(target_volatility, "target_volatility", minimum=0))
    if objective == "min_variance":
        loss = variance
    elif objective == "utility":
        loss = 0.5 * positive(risk_aversion, "risk_aversion") * variance - forecast
    else:
        loss = -forecast
    if penalty:
        loss += penalty * cp.sum_squares(x)
    if objective == "min_variance":
        # Normalize tiny quadratic coefficients so the absolute solver gap
        # does not dominate the entire objective on low-volatility universes.
        unit = max(float(moments.covariance.to_numpy().diagonal().max()), penalty)
        if unit > 0:
            loss = loss / unit
    w = _solve(cp.Minimize(loss), rules, x)
    diagnostics = {}
    if mean_uncertainty is not None:
        diagnostics["worst_case_return"] = float(
            moments.expected_returns.to_numpy() @ w - radius * np.linalg.norm(error_root @ w)
        )
    return _allocation(moments, w, **diagnostics)


def efficient_frontier(
    moments: Moments, *, points: int = 20, constraints: Constraints | None = None
) -> list[Allocation]:
    """Trace the efficient branch from minimum variance to maximum feasible return."""
    n = integer(points, "points", 2)
    low = mean_variance(moments, constraints=constraints)
    high = mean_variance(moments, "max_return", constraints=constraints)
    if high.expected_return - low.expected_return <= 1e-9:
        return [low]
    targets = np.linspace(low.expected_return, high.expected_return, n)
    return [low] + [
        mean_variance(moments, constraints=constraints, target_return=float(t) - 1e-10)
        for t in targets[1:]
    ]


def maximum_diversification(
    moments: Moments, *, constraints: Constraints | None = None
) -> Allocation:
    """Maximize the ratio of weighted individual volatilities to portfolio volatility."""
    return _ratio(moments, np.sqrt(moments.covariance.to_numpy().diagonal()), constraints)


def minimum_tracking_error(
    moments: Moments, benchmark: Vector, *, constraints: Constraints | None = None
) -> Allocation:
    """Find the feasible portfolio closest to a target in annual active risk."""
    reference = weights(benchmark, moments.assets, "benchmark")
    x = cp.Variable(len(reference))
    root = risk_root(moments.covariance.to_numpy())
    obj = cp.Minimize(cp.sum_squares(root @ (x - reference)))
    w = _solve(obj, _rules(x, moments, constraints), x)
    return _allocation(moments, w, tracking_error=float(np.linalg.norm(root @ (w - reference))))


def minimum_cvar(
    returns: pd.DataFrame,
    *,
    confidence: float = 0.95,
    periods_per_year: int = 252,
    constraints: Constraints | None = None,
    target_return: float | None = None,
) -> Allocation:
    """Minimize empirical one-period expected shortfall with an optional annual return floor."""
    if not 0 < scalar(confidence, "confidence") < 1:
        raise ValueError("confidence must lie in (0, 1)")
    scenarios = observations(returns)
    moments = estimate(scenarios, periods_per_year=periods_per_year, method="sample")
    x = cp.Variable(len(moments.assets))
    threshold = cp.Variable()
    losses = -(scenarios.to_numpy() @ x)
    risk = threshold + cp.sum(cp.pos(losses - threshold)) / (len(scenarios) * (1 - confidence))
    rules = _rules(x, moments, constraints)
    if target_return is not None:
        rules.append(
            moments.expected_returns.to_numpy() @ x >= scalar(target_return, "target_return")
        )
    w = _solve(cp.Minimize(risk), rules, x)
    # Evaluate the empirical tail, counting only the necessary mass at ties.
    losses = -(scenarios.to_numpy() @ w)
    quantile = float(np.quantile(losses, confidence, method="inverted_cdf"))
    es = quantile + np.maximum(losses - quantile, 0).mean() / (1 - confidence)
    return _allocation(moments, w, var=quantile, cvar=float(es), confidence=confidence)


def scenario_utility(
    returns: pd.DataFrame,
    *,
    risk_aversion: float = 3.0,
    periods_per_year: int = 252,
    constraints: Constraints | None = None,
) -> Allocation:
    """Maximize finite-scenario exponential utility for unit starting wealth.

    This sample-average objective is defined on the supplied scenarios only.
    Unbounded heavy-tailed models need not have a finite population exponential moment.
    """
    a = positive(risk_aversion, "risk_aversion")
    scenarios = observations(returns)
    moments = estimate(scenarios, periods_per_year=periods_per_year, method="sample")
    x = cp.Variable(len(moments.assets))
    objective = cp.Minimize(cp.log_sum_exp(-a * (scenarios.to_numpy() @ x)) / a)
    w = _solve(objective, _rules(x, moments, constraints), x)
    return _allocation(moments, w)
