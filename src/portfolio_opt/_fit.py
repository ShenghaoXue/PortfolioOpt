"""Long-only least-squares fits for asset and factor risk contributions."""

import warnings
from collections.abc import Callable, Iterator

import numpy as np
from scipy.optimize import minimize

from ._validation import OptimizationError
from .constraints import _Limits

Loss = Callable[[np.ndarray], tuple[float, np.ndarray]]


def _starts(std: np.ndarray, limits: _Limits, corners: bool) -> Iterator[np.ndarray]:
    """Yield deterministic starts without building a dense matrix of corners."""
    q = limits.invested
    equal = np.full(len(std), q / len(std))
    yield equal
    if limits.previous is not None:
        yield limits.previous
    if std.min() > 0:
        inverse = 1 / std
        yield inverse * (q / inverse.sum())
    for i in range(len(std)):
        tilt = equal * 0.2
        tilt[i] += 0.8 * q
        yield tilt
        if corners:
            edge = np.zeros(len(std))
            edge[i] = q
            yield edge


def _fit_shares(
    loss: Loss,
    std: np.ndarray,
    limits: _Limits,
    *,
    exact: np.ndarray | None = None,
    corners: bool = False,
) -> np.ndarray:
    """Multistart SLSQP with an independent check on every normalized candidate."""
    n = len(std)
    q = limits.invested
    if limits.reference is not None:
        raise ValueError("share-error fits do not support a tracking error limit")
    if exact is not None:
        w = q * exact
        if np.all(w >= 0) and loss(w)[0] < 1e-15:
            try:
                limits.check(w)
                return w
            except OptimizationError:
                pass
    if n == 1:
        w = np.array([q])
        limits.check(w)
        if not np.isfinite(loss(w)[0]):
            raise OptimizationError("zero portfolio risk makes shares undefined")
        return w
    ones = np.ones(n)
    rules = [dict(type="eq", fun=lambda w: w.sum() - q, jac=lambda w: ones)]
    for _, idx, lo, hi in limits.groups:
        row = np.zeros(n)
        row[idx] = 1
        rules.append(
            dict(type="ineq", fun=lambda w, a=row, b=lo: a @ w - b, jac=lambda w, a=row: a)
        )
        rules.append(
            dict(type="ineq", fun=lambda w, a=row, b=hi: b - a @ w, jac=lambda w, a=row: -a)
        )
    if limits.previous is not None:
        rules.append(
            dict(
                type="ineq",
                fun=lambda w: limits.max_turnover - limits.turnover(w),
                jac=lambda w: -0.5 * np.sign(w - limits.previous),
            )
        )
    best = None
    best_value = np.inf
    failure = "no finite objective"
    undefined = False
    for start in _starts(std, limits, corners):
        if not np.isfinite(loss(start)[0]):
            try:
                limits.check(start)
                undefined = True
            except OptimizationError:
                pass
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Values in x were outside bounds during a minimize step",
                category=RuntimeWarning,
                module=r"scipy\.optimize\._slsqp_py",
            )
            candidate = minimize(
                loss,
                start,
                jac=True,
                method="SLSQP",
                bounds=[(0.0, q)] * n,
                constraints=rules,
                options={"maxiter": 1000, "ftol": 1e-13},
            )
        if not candidate.success or not np.isfinite(candidate.fun):
            failure = f"SLSQP {candidate.status} ({candidate.message})"
            continue
        w = np.asarray(candidate.x)
        try:
            limits.check(w)
            w = w.clip(min=0)
            w *= q / w.sum()
            limits.check(w)
        except OptimizationError as exc:
            failure = str(exc)
            continue
        value = loss(w)[0]
        if value < best_value:
            best_value, best = value, w
        if best_value < 1e-15:
            break
    if best is None:
        if undefined:
            failure += ". At least one feasible point had zero portfolio risk"
        raise OptimizationError(
            f"risk budget fit failed at every start. {failure}",
            check="risk budget fit",
            solver_status=failure,
        )
    return best


def _shares(
    w: np.ndarray,
    basis: np.ndarray | None,
    covariance: np.ndarray | None,
    scenarios: np.ndarray | None,
    standalone: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    exposure = w if basis is None else w @ basis
    if standalone is not None:
        parts = np.abs(exposure) * standalone
    elif covariance is not None:
        parts = exposure * (covariance @ exposure)
    else:
        tail = np.minimum(scenarios @ exposure, 0)
        parts = exposure * (scenarios.T @ tail / len(scenarios))
    denominator = float(parts.sum())
    if denominator <= 0 or not np.isfinite(denominator):
        raise OptimizationError("nonpositive risk denominator makes shares undefined")
    return parts / denominator, denominator


def _share_fit(
    std: np.ndarray,
    budget: np.ndarray,
    limits: _Limits,
    *,
    basis: np.ndarray | None = None,
    covariance: np.ndarray | None = None,
    scenarios: np.ndarray | None = None,
    standalone: np.ndarray | None = None,
    amount_loss: bool = False,
    exact: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit squared share error or the square of volatility times its L2 norm."""
    unit = 1.0
    if amount_loss:
        unit = max(float(covariance.diagonal().max()), np.finfo(float).tiny)

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        exposure = w if basis is None else w @ basis
        if standalone is not None:
            marginal = np.sign(exposure) * standalone
        elif covariance is not None:
            marginal = covariance @ exposure
        else:
            tail = np.minimum(scenarios @ exposure, 0)
            marginal = scenarios.T @ tail / len(tail)
        denominator = float(exposure @ marginal)
        if denominator <= 0:
            return np.inf, np.zeros_like(w)
        shares = exposure * marginal / denominator
        err = shares - budget
        value = err @ err
        # d(loss)/d(parts) includes the derivative of the normalizing sum.
        delta = 2 * (err - err @ shares) / denominator
        grad = marginal * delta
        if covariance is not None:
            grad += covariance @ (exposure * delta)
            if amount_loss:
                grad = (denominator * grad + 2 * marginal * value) / unit
                value *= denominator / unit
        elif standalone is None:
            grad += scenarios.T @ ((tail < 0) * (scenarios @ (exposure * delta))) / len(tail)
        return float(value), grad if basis is None else basis @ grad

    w = _fit_shares(loss, std, limits, exact=exact, corners=standalone is not None)
    parts, denominator = _shares(w, basis, covariance, scenarios, standalone)
    return w, parts, denominator
