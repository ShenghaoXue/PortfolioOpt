"""Long-only mandates on total portfolio weights and checked conic solves."""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import cvxpy as cp
import numpy as np
import pandas as pd

from ._validation import OptimizationError, Vector, align, risk_root, scalar, weights
from .estimation import Moments

TOL = 1e-7
CASH = "Cash"


@dataclass(frozen=True)
class Constraints:
    """Class limits, one-way turnover and annual tracking error.

    Standalone callers supply asset_classes and any strategic cash here.
    Experiments supply them from the market mapping and FixedCash instead.
    In an experiment previous holdings always come from the ledger.
    """

    class_bounds: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    max_turnover: float | None = None
    max_tracking_error: float | None = None
    benchmark: Vector | None = None
    asset_classes: Mapping[str, str] | None = None
    cash_weight: float = 0.0
    cash_rate: float = 0.0
    previous: Vector | None = None

    def check(self, allocation: Vector) -> None:
        """Check labeled noncash target weights against a standalone mandate."""
        series = pd.Series(allocation)
        limits = _prepare_limits(self, series.index)
        limits.check(align(series, series.index, "allocation"))


@dataclass(frozen=True)
class _Limits:
    invested: float = 1.0
    cash_return: float = 0.0
    groups: tuple[tuple[str, np.ndarray, float, float], ...] = ()
    max_turnover: float | None = None
    previous: np.ndarray | None = None
    exits: float = 0.0
    max_tracking_error: float | None = None
    reference: np.ndarray | None = None

    @property
    def constrained(self) -> bool:
        return bool(self.groups) or self.previous is not None or self.reference is not None

    def at_decision(self, current: np.ndarray, indices: np.ndarray, funding: bool) -> "_Limits":
        if self.max_turnover is None or funding:
            return self
        old = current[indices]
        return replace(self, previous=old, exits=max(0.0, float(current.sum() - old.sum())))

    def turnover(self, w: np.ndarray) -> float:
        return (np.abs(w - self.previous).sum() + self.exits) / 2

    def check(self, w: np.ndarray, moments: Moments | None = None) -> None:
        """Check final total weights independently of the optimizer's status."""
        if not np.isfinite(w).all() or np.any(w < -TOL) or abs(w.sum() - self.invested) > TOL:
            raise OptimizationError(
                "invalid long-only target or investment total", check="investment total"
            )
        for name, idx, lo, hi in self.groups:
            value = w[idx].sum()
            if not lo - TOL <= value <= hi + TOL:
                raise OptimizationError(
                    f"{name} weight {value:g} outside [{lo}, {hi}]", check="class_bounds"
                )
        if self.previous is not None and self.turnover(w) > self.max_turnover + TOL:
            raise OptimizationError("one-way turnover limit exceeded", check="max_turnover")
        if self.reference is not None:
            if moments is None:
                raise ValueError("tracking error requires covariance")
            active = w - self.reference
            te = np.sqrt(max(0, active @ moments.covariance.to_numpy() @ active))
            if te > self.max_tracking_error + TOL:
                raise OptimizationError("tracking error limit exceeded", check="max_tracking_error")


def _class_bounds(
    bounds: Mapping[str, Mapping[str, float]], declared: set[str], cash: float
) -> dict[str, tuple[float, float]]:
    if not isinstance(bounds, Mapping):
        raise ValueError("class_bounds must map asset classes to limits")
    parsed = {}
    for name, sides in bounds.items():
        if name not in declared and name != CASH:
            raise ValueError(f"undeclared asset class {name!r}")
        if not isinstance(sides, Mapping) or not sides or set(sides) - {"lower", "upper"}:
            raise ValueError(f"{name} needs a lower and/or upper class bound")
        lo = scalar(sides.get("lower", 0), f"{name} lower")
        hi = scalar(sides.get("upper", 1), f"{name} upper")
        if not 0 <= lo <= hi <= 1:
            raise ValueError(f"{name} requires 0 <= lower <= upper <= 1")
        if name == CASH:
            if not lo <= cash <= hi:
                raise ValueError(f"Cash weight {cash:g} outside [{lo}, {hi}]")
        else:
            parsed[name] = lo, hi
    return parsed


def _previous(limits: Constraints, assets: pd.Index) -> np.ndarray | None:
    """Align a standalone previous portfolio once, separate from a live ledger."""
    if (limits.previous is None) != (limits.max_turnover is None):
        raise ValueError("previous and max_turnover are required together")
    if limits.previous is None:
        return None
    old = align(limits.previous, assets, "previous", fill=0)
    if np.any(old < 0) or old.sum() > 1 + TOL:
        raise ValueError("previous must be long-only and sum to at most one")
    return old


def _prepare_limits(
    limits: Constraints,
    assets: pd.Index,
    *,
    classes: Mapping[str, str] | None = None,
    cash: float | None = None,
    rate: float | None = None,
    experiment: bool = False,
) -> _Limits:
    cash = scalar(limits.cash_weight if cash is None else cash, "cash weight")
    rate = scalar(limits.cash_rate if rate is None else rate, "cash rate")
    if not 0 <= cash <= 1 or rate <= -1:
        raise ValueError("cash weight must be in [0, 1] and cash rate must exceed -1")
    classes = limits.asset_classes if classes is None else classes
    if classes is not None and not experiment:
        _check_classes(classes, assets)
    declared = set(classes.values()) if classes else set()
    bounds = _class_bounds(limits.class_bounds, declared, cash)
    groups = []
    if bounds:
        labels = np.asarray([classes[a] for a in assets], dtype=object)
        floor, ceiling = 0.0, 0.0
        for name in sorted(set(labels) | bounds.keys()):
            lo, hi = bounds.get(name, (0.0, 1.0))
            if name in bounds:
                idx = np.flatnonzero(labels == name)
                if not len(idx):
                    if lo > 0:
                        raise ValueError(f"empty class {name!r} has weight 0 below floor {lo}")
                    continue
                groups.append((name, idx, lo, hi))
            floor += lo
            ceiling += hi
        if floor > 1 - cash + 1e-12 or ceiling < 1 - cash - 1e-12:
            raise ValueError(
                f"class totals [{floor:g}, {ceiling:g}] exclude risky weight {1 - cash:g}"
            )
    old = None if experiment else _previous(limits, assets)
    if limits.max_turnover is not None:
        scalar(limits.max_turnover, "max_turnover", minimum=0)
    ref = None
    if (limits.benchmark is None) != (limits.max_tracking_error is None):
        raise ValueError("benchmark and max_tracking_error are required together")
    if limits.max_tracking_error is not None:
        scalar(limits.max_tracking_error, "max_tracking_error", minimum=0)
        ref = weights(limits.benchmark, assets, "benchmark")
    return _Limits(
        1 - cash,
        cash * rate,
        tuple(groups),
        limits.max_turnover,
        old,
        0.0,
        limits.max_tracking_error,
        ref,
    )


def _check_classes(classes: Mapping[str, str], assets: pd.Index) -> None:
    if not isinstance(classes, Mapping):
        raise ValueError("asset_classes must map each asset to one static class")
    missing = [
        a
        for a in assets
        if not isinstance(classes.get(a), str) or not classes[a].strip() or classes[a] == CASH
    ]
    extra = set(classes) - set(assets)
    if missing or extra:
        raise ValueError(
            f"need one noncash class label per asset, missing/invalid {missing}, extra {sorted(extra)}"
        )


def _resolve_limits(constraints: Constraints | _Limits | None, assets: pd.Index) -> _Limits:
    if isinstance(constraints, _Limits):
        return constraints
    return _Limits() if constraints is None else _prepare_limits(constraints, assets)


def _rules(
    x: cp.Variable,
    moments: Moments,
    limits: _Limits,
    scale: float | cp.Expression = 1.0,
) -> list[cp.Constraint]:
    """Perspective of all constraints, including positions forced out of the universe."""
    rules = [cp.sum(x) == limits.invested * scale, x >= 0]
    for _, idx, lo, hi in limits.groups:
        total = cp.sum(x[idx])
        rules += [total >= lo * scale, total <= hi * scale]
    if limits.previous is not None:
        rules.append(
            cp.norm1(x - limits.previous * scale)
            <= (2 * limits.max_turnover - limits.exits) * scale
        )
    if limits.reference is not None:
        root = risk_root(moments.covariance.to_numpy())
        rules.append(
            cp.norm(root @ (x - limits.reference * scale)) <= limits.max_tracking_error * scale
        )
    return rules


def _solve(
    objective: cp.Minimize | cp.Maximize,
    rules: list[cp.Constraint],
    x: cp.Variable,
    limits: _Limits,
    moments: Moments,
) -> np.ndarray:
    problem = cp.Problem(objective, rules)
    for tolerance in (1e-12, 1e-10, 1e-8):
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
                    "Clarabel failed to converge", check="convergence", solver_status="solver_error"
                ) from exc
            continue
        if problem.status != cp.OPTIMAL_INACCURATE:
            break
    if problem.status != cp.OPTIMAL or x.value is None:
        raise OptimizationError(
            f"optimization status {problem.status}. Check limits and targets.",
            check="optimal solution",
            solver_status=problem.status,
        )
    solution = np.array(x.value, dtype=float)
    residual = max(float(np.max(rule.violation())) for rule in rules)
    if not np.isfinite(solution).all() or not np.isfinite(residual) or residual > TOL:
        raise OptimizationError(
            f"constraint violation after solve ({residual:.3g})",
            check="constraint residual",
            solver_status=problem.status,
        )
    if limits.invested == 0:
        w = np.zeros_like(solution)
    else:
        if solution.sum() <= 0:
            raise OptimizationError("solver returned a nonpositive scale")
        w = np.maximum(solution, 0)
        w *= limits.invested / w.sum()
    limits.check(w, moments)
    return w
