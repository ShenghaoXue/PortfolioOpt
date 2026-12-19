"""Investment limits and checked conic solves shared by the convex strategies."""

import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from ._validation import (
    Bound,
    OptimizationError,
    Vector,
    align,
    risk_root,
    scalar,
    weights,
)
from .estimation import Moments


@dataclass(frozen=True)
class Exposure:
    """Linear factor or group limits. Omitted coefficients are zero."""

    coefficients: Vector
    lower: float | None = None
    upper: float | None = None

    @classmethod
    def group(
        cls, assets: list[str], *, lower: float | None = None, upper: float | None = None
    ) -> "Exposure":
        if len(set(assets)) != len(assets):
            raise ValueError("duplicate assets in group")
        return cls(dict.fromkeys(assets, 1.0), lower, upper)


@dataclass(frozen=True)
class Constraints:
    """Fully invested by construction, with long-only defaults.

    Bounds accept scalars or asset overrides. Gross exposure and turnover are
    L1 norms. A complete switch between two assets has turnover 2. Tracking
    error is an annualized standard deviation, e.g. 0.03 means 3%.
    """

    lower: Bound = 0.0
    upper: Bound = 1.0
    exposures: tuple[Exposure, ...] = ()
    max_gross: float | None = None
    previous: Vector | None = None
    max_turnover: float | None = None
    benchmark: Vector | None = None
    max_tracking_error: float | None = None


def _bounds(value: Bound, labels: pd.Index, name: str, fallback: float) -> np.ndarray:
    if np.isscalar(value):
        return np.full(len(labels), scalar(value, name))
    return align(value, labels, name, fill=fallback)


def _rules(
    x: cp.Variable,
    moments: Moments,
    constraints: Constraints | None,
    scale: float | cp.Expression = 1.0,
) -> list[cp.Constraint]:
    """Form the perspective of all constraints for fractional objectives."""
    limits = constraints or Constraints()
    assets = moments.assets
    lo = _bounds(limits.lower, assets, "lower", 0.0)
    hi = _bounds(limits.upper, assets, "upper", 1.0)
    if np.any(lo > hi) or lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12:
        raise ValueError("infeasible weight bounds for full investment")
    rules = [cp.sum(x) == scale, x >= lo * scale, x <= hi * scale]
    for exposure in limits.exposures:
        a = align(exposure.coefficients, assets, "exposure", fill=0)
        if not np.any(a) or (exposure.lower is None and exposure.upper is None):
            raise ValueError("exposure needs nonzero coefficients and at least one limit")
        if exposure.lower is not None:
            rules.append(a @ x >= scalar(exposure.lower, "lower exposure") * scale)
        if exposure.upper is not None:
            rules.append(a @ x <= scalar(exposure.upper, "upper exposure") * scale)
    if limits.max_gross is not None:
        cap = scalar(limits.max_gross, "max_gross", minimum=1)
        rules.append(cp.norm1(x) <= cap * scale)
    if (limits.previous is None) != (limits.max_turnover is None):
        raise ValueError("previous and max_turnover are required together")
    if limits.previous is not None:
        base = weights(limits.previous, assets, "previous")
        cap = scalar(limits.max_turnover, "max_turnover", minimum=0)
        rules.append(cp.norm1(x - base * scale) <= cap * scale)
    if (limits.benchmark is None) != (limits.max_tracking_error is None):
        raise ValueError("benchmark and max_tracking_error are required together")
    if limits.benchmark is not None:
        benchmark = weights(limits.benchmark, assets, "benchmark")
        cap = scalar(limits.max_tracking_error, "max_tracking_error", minimum=0)
        root = risk_root(moments.covariance.to_numpy())
        rules.append(cp.norm(root @ (x - benchmark * scale), 2) <= cap * scale)
    return rules


def _solve(
    objective: cp.Minimize | cp.Maximize,
    rules: list[cp.Constraint],
    x: cp.Variable,
) -> np.ndarray:
    """Reject inaccurate, infeasible or unbounded solutions even if x has a value."""
    problem = cp.Problem(objective, rules)
    # A cone may stop improving close to machine precision. Retry at the
    # solver's normal tolerances without changing any portfolio constraint.
    for tolerance in (1e-10, 1e-8):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Solution may be inaccurate", category=UserWarning
                )
                problem.solve(
                    solver=cp.CLARABEL,
                    tol_gap_abs=tolerance,
                    tol_gap_rel=tolerance,
                    tol_feas=tolerance,
                    max_iter=500,
                    warm_start=False,
                )
        except cp.error.SolverError as exc:
            if tolerance == 1e-8:
                raise OptimizationError(
                    "Clarabel failed. Check constraints and input scaling."
                ) from exc
            continue
        if problem.status != cp.OPTIMAL_INACCURATE:
            break
    if problem.status != cp.OPTIMAL or x.value is None:
        raise OptimizationError(f"optimization status {problem.status}. Check limits and targets.")
    solution = np.array(x.value, dtype=float)
    if not np.isfinite(solution).all() or solution.sum() <= 1e-12:
        raise OptimizationError("solver returned a nonfinite or nonpositive scale")
    residual = max(float(np.max(rule.violation())) for rule in rules)
    if not np.isfinite(residual) or residual > 1e-7 * min(1.0, solution.sum()):
        raise OptimizationError(f"constraint violation after solve ({residual:.3g})")
    w = solution / solution.sum()
    w[np.abs(w) < 1e-10] = 0.0
    return w / w.sum()
