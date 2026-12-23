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
from .constraints import TOL, Constraints, _Limits, _resolve_limits, _rules, _solve
from .estimation import Moments, _estimate
from .result import Allocation, _allocation

Objective = Literal["min_variance", "max_sharpe", "utility", "max_return"]


def _ratio(
    moments: Moments,
    numerator: np.ndarray,
    limits: _Limits,
    target_return: float | None = None,
    target_volatility: float | None = None,
) -> Allocation:
    # Fix the numerator at one in scaled coordinates. This requires the
    # feasible set to contain some portfolio with strictly positive numerator.
    scale = cp.Variable(nonneg=True)
    x = cp.Variable(len(moments.assets))
    rules = _rules(x, moments, limits, scale)
    if not limits.invested or numerator.max() <= 0:
        raise OptimizationError("ratio requires a feasible portfolio with positive numerator")
    rules.append((numerator / np.max(np.abs(numerator))) @ x == 1)
    root = risk_root(moments.covariance.to_numpy())
    if target_return is not None:
        rules.append(
            moments.expected_returns.to_numpy() @ x >= (target_return - limits.cash_return) * scale
        )
    if target_volatility is not None:
        rules.append(cp.norm(root @ x) <= target_volatility * scale)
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
    w = _solve(cp.Minimize(cp.sum_squares((root / risk_scale) @ x)), rules, x, limits, moments)
    result = _allocation(moments, w, limits=limits)
    _check_targets(result, result.expected_return, target_return, target_volatility)
    if result.volatility <= 0 or numerator @ w <= 0:
        raise OptimizationError("ratio is undefined for zero risk or nonpositive numerator")
    result.diagnostics["ratio"] = float(numerator @ w / result.volatility)
    return result


def _check_targets(
    result: Allocation,
    forecast: float,
    floor: float | None,
    cap: float | None,
) -> None:
    if floor is not None and forecast < floor - TOL:
        raise OptimizationError("return floor missed after normalization")
    if cap is not None and result.volatility > cap + TOL:
        raise OptimizationError("volatility ceiling missed after normalization")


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
    limits = _resolve_limits(constraints, moments.assets)
    if objective not in ("min_variance", "max_return", "utility", "max_sharpe"):
        raise ValueError(f"unknown mean-variance objective {objective!r}")
    scalar(l2, "l2", minimum=0)
    if objective == "max_sharpe":
        if l2 or mean_uncertainty is not None:
            raise ValueError("max_sharpe does not accept l2 or mean_uncertainty")
        scalar(risk_free_rate, "risk_free_rate")
    if objective == "utility":
        positive(risk_aversion, "risk_aversion")
    if target_return is not None:
        scalar(target_return, "target_return")
    if target_volatility is not None:
        scalar(target_volatility, "target_volatility", minimum=0)
    if mean_uncertainty is not None:
        if objective == "min_variance" and target_return is None:
            raise ValueError("mean_uncertainty needs a return objective or target_return")
        scalar(uncertainty_radius, "uncertainty_radius", minimum=0)
        mean_uncertainty = covariance_array(mean_uncertainty, moments.assets, "mean_uncertainty")
    return _mean_variance(
        moments,
        objective,
        limits,
        target_return=target_return,
        target_volatility=target_volatility,
        risk_aversion=risk_aversion,
        risk_free_rate=risk_free_rate,
        l2=l2,
        mean_uncertainty=mean_uncertainty,
        uncertainty_radius=uncertainty_radius,
    )


def _mean_variance(
    moments: Moments,
    objective: Objective,
    limits: _Limits,
    *,
    target_return: float | None = None,
    target_volatility: float | None = None,
    risk_aversion: float = 3.0,
    risk_free_rate: float = 0.0,
    l2: float = 0.0,
    mean_uncertainty: np.ndarray | None = None,
    uncertainty_radius: float = 1.0,
) -> Allocation:
    if not limits.invested:
        result = _allocation(moments, np.zeros(len(moments.assets)), limits=limits)
        _check_targets(result, result.expected_return, target_return, target_volatility)
        return result
    if objective == "max_sharpe":
        excess = moments.expected_returns.to_numpy() - risk_free_rate
        excess += (limits.cash_return - (1 - limits.invested) * risk_free_rate) / limits.invested
        return _ratio(moments, excess, limits, target_return, target_volatility)
    x = cp.Variable(len(moments.assets))
    rules = _rules(x, moments, limits)
    if objective != "max_return" or target_volatility is not None:
        root = risk_root(moments.covariance.to_numpy())
        variance = cp.sum_squares(root @ x)
    forecast = moments.expected_returns.to_numpy() @ x + limits.cash_return
    if mean_uncertainty is not None:
        error_root = risk_root(mean_uncertainty)
        forecast -= uncertainty_radius * cp.norm(error_root @ x)
    if target_return is not None:
        rules.append(forecast >= target_return)
    if target_volatility is not None:
        rules.append(cp.norm(root @ x) <= target_volatility)
    if objective == "min_variance":
        loss = variance
    elif objective == "utility":
        loss = 0.5 * risk_aversion * variance - forecast
    else:
        loss = -forecast
    if l2:
        loss += l2 * cp.sum_squares(x)
    if objective == "min_variance":
        # Normalize tiny quadratic coefficients so the absolute solver gap
        # does not dominate the entire objective on low-volatility universes.
        unit = max(float(moments.covariance.to_numpy().diagonal().max()), l2)
        if unit > 0:
            loss = loss / unit
    w = _solve(cp.Minimize(loss), rules, x, limits, moments)
    diagnostics = {}
    if mean_uncertainty is not None:
        diagnostics["worst_case_return"] = float(
            moments.expected_returns.to_numpy() @ w
            + limits.cash_return
            - uncertainty_radius * np.linalg.norm(error_root @ w)
        )
    result = _allocation(moments, w, limits=limits, **diagnostics)
    _check_targets(
        result,
        diagnostics.get("worst_case_return", result.expected_return),
        target_return,
        target_volatility,
    )
    return result


def efficient_frontier(
    moments: Moments, *, points: int = 20, constraints: Constraints | None = None
) -> list[Allocation]:
    """Trace the efficient branch from minimum variance to maximum feasible return."""
    n = integer(points, "points", 2)
    return _frontier(moments, n, _resolve_limits(constraints, moments.assets))


def _frontier(moments: Moments, n: int, limits: _Limits) -> list[Allocation]:
    low = _mean_variance(moments, "min_variance", limits)
    high = _mean_variance(moments, "max_return", limits)
    if high.expected_return - low.expected_return <= 1e-9:
        return [low]
    targets = np.linspace(low.expected_return, high.expected_return, n)
    return [low] + [
        _mean_variance(moments, "min_variance", limits, target_return=float(t) - 1e-10)
        for t in targets[1:]
    ]


def maximum_diversification(
    moments: Moments, *, constraints: Constraints | None = None
) -> Allocation:
    """Maximize the ratio of weighted individual volatilities to portfolio volatility."""
    limits = _resolve_limits(constraints, moments.assets)
    if not limits.invested:
        return _allocation(moments, np.zeros(len(moments.assets)), limits=limits)
    return _ratio(moments, np.sqrt(moments.covariance.to_numpy().diagonal()), limits)


def minimum_tracking_error(
    moments: Moments, benchmark: Vector, *, constraints: Constraints | None = None
) -> Allocation:
    """Find the feasible portfolio closest to a target in annual active risk."""
    reference = weights(benchmark, moments.assets, "benchmark")
    return _tracking_error(moments, reference, _resolve_limits(constraints, moments.assets))


def _tracking_error(moments: Moments, reference: np.ndarray, limits: _Limits) -> Allocation:
    x = cp.Variable(len(reference))
    root = risk_root(moments.covariance.to_numpy())
    obj = cp.Minimize(cp.sum_squares(root @ (x - reference)))
    w = _solve(obj, _rules(x, moments, limits), x, limits, moments)
    return _allocation(
        moments, w, limits=limits, tracking_error=float(np.linalg.norm(root @ (w - reference)))
    )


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
    if target_return is not None:
        scalar(target_return, "target_return")
    scenarios = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    return _minimum_cvar(
        scenarios,
        confidence,
        annual,
        _resolve_limits(constraints, scenarios.columns),
        target_return,
    )


def _minimum_cvar(
    scenarios: pd.DataFrame,
    confidence: float,
    annual: int,
    limits: _Limits,
    target_return: float | None,
) -> Allocation:
    moments = _estimate(scenarios, annual)
    x = cp.Variable(len(moments.assets))
    threshold = cp.Variable()
    losses = -(scenarios.to_numpy() @ x)
    risk = threshold + cp.sum(cp.pos(losses - threshold)) / (len(scenarios) * (1 - confidence))
    rules = _rules(x, moments, limits)
    if target_return is not None:
        rules.append(moments.expected_returns.to_numpy() @ x + limits.cash_return >= target_return)
    w = _solve(cp.Minimize(risk), rules, x, limits, moments)
    # Evaluate the empirical tail, counting only the necessary mass at ties.
    losses = -(scenarios.to_numpy() @ w)
    quantile = float(np.quantile(losses, confidence, method="inverted_cdf"))
    es = quantile + np.maximum(losses - quantile, 0).mean() / (1 - confidence)
    result = _allocation(
        moments, w, limits=limits, var=quantile, cvar=float(es), confidence=confidence
    )
    _check_targets(result, result.expected_return, target_return, None)
    return result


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
    annual = integer(periods_per_year, "periods_per_year")
    return _scenario_utility(scenarios, a, annual, _resolve_limits(constraints, scenarios.columns))


def _scenario_utility(
    scenarios: pd.DataFrame,
    a: float,
    annual: int,
    limits: _Limits,
) -> Allocation:
    moments = _estimate(scenarios, annual)
    x = cp.Variable(len(moments.assets))
    objective = cp.Minimize(cp.log_sum_exp(-a * (scenarios.to_numpy() @ x)) / a)
    w = _solve(objective, _rules(x, moments, limits), x, limits, moments)
    return _allocation(moments, w, limits=limits)
