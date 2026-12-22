"""Fixed, ranked and bounded risk budgets and standalone inverse-risk rules."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ._validation import Vector, integer, labels, numeric, observations, scalar
from .constraints import Constraints, _check_classes, _Limits, _resolve_limits
from .estimation import _estimate
from .factors import _check_pca, _pca_fit, _pca_loadings
from .result import Allocation, _allocation, _sample_allocation

RankMethod = Literal[
    "volatility_rank",
    "upside_volatility_rank",
    "momentum_rank",
    "sharpe_rank",
    "calmar_rank",
    "VaR_rank",
]
InverseMethod = Literal["inverse_volatility", "inverse_downside_volatility", "CVaR", "MDDN"]
CLASS_PROFILES = {
    "15_80_05": {"Mainland Equities": 0.15, "Bonds": 0.80, "Hong Kong Equities": 0.05},
    "07_90_03": {"Mainland Equities": 0.07, "Bonds": 0.90, "Hong Kong Equities": 0.03},
}
NOTEBOOK_METHODS = (
    *get_args(RankMethod),
    *(f"RP_{risk}_{profile}" for risk in ("STD", "DSTD") for profile in ("equal", *CLASS_PROFILES)),
    "ARP_STD",
    *get_args(InverseMethod),
    "equal_weight",
)


@dataclass(frozen=True)
class EqualBudget:
    """Divide risk equally."""


@dataclass(frozen=True)
class FixedBudget:
    weights: Vector


@dataclass(frozen=True)
class FactorBudget:
    weights: Vector


@dataclass(frozen=True)
class ClassBudget:
    weights: Vector | str


@dataclass(frozen=True)
class RankBudget:
    method: RankMethod


@dataclass(frozen=True)
class ActiveBudget:
    """ARP_STD preset with independent overrides, including zero."""

    lower: float | None = None
    upper: float | None = None
    preset: Literal["ARP_STD"] = "ARP_STD"


Budget = EqualBudget | FixedBudget | FactorBudget | ClassBudget | RankBudget | ActiveBudget


def active_bounds(
    count: int, lower: float | None = None, upper: float | None = None
) -> tuple[float, float]:
    """Effective lower and upper risk shares for the current universe."""
    n = integer(count, "count")
    lo = min(0.05, 1 / n) if lower is None else scalar(lower, "lower")
    hi = max(0.8, 1 / n) if upper is None else scalar(upper, "upper")
    if not 0 <= lo <= hi <= 1 or n * lo > 1 + 1e-14 or n * hi < 1 - 1e-14:
        raise ValueError(
            f"infeasible risk budget bounds for N={n}, lower={lo}, upper={hi} (require N*lower <= 1 <= N*upper)"
        )
    return lo, hi


def _project(scores: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Euclidean projection, b_i = clip(raw_i - lambda, lo, hi)."""
    n = len(scores)
    equal = np.full(n, 1 / n)
    positive = scores.clip(min=0)
    if lo == 1 / n or hi == 1 / n or positive.max() == 0:
        return equal
    positive /= positive.max()
    raw = positive / positive.sum()
    if raw.min() >= lo and raw.max() <= hi:
        return raw
    left, right = raw.min() - hi, raw.max() - lo
    for _ in range(64):
        mid = (left + right) / 2
        if np.clip(raw - mid, lo, hi).sum() > 1:
            left = mid
        else:
            right = mid
    return np.clip(raw - (left + right) / 2, lo, hi)


def active_budget(
    scores: Vector,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> pd.Series:
    """Project positive Sharpe scores onto the bounded unit simplex."""
    values = pd.Series(scores)
    labels(values.index)
    return pd.Series(
        _project(numeric(values, "scores"), *active_bounds(len(values), lower, upper)),
        index=values.index,
        name="budget",
    )


def _class_budget(
    targets: Vector | str, classes: Mapping[str, str], assets: pd.Index
) -> np.ndarray:
    if isinstance(targets, str):
        if targets not in CLASS_PROFILES:
            raise ValueError(f"unknown class profile {targets!r}")
        targets = CLASS_PROFILES[targets]
    shares = pd.Series(targets)
    labels(shares.index, "classes")
    values = numeric(shares, "class budgets")
    if values.min() < 0 or abs(values.sum() - 1) > 1e-9:
        raise ValueError("class budgets must be nonnegative and sum to one")
    result = np.zeros(len(assets))
    active = np.array([classes[a] for a in assets])
    for name, value in shares.items():
        mask = active == name
        if value > 0 and not mask.any():
            raise ValueError(f"empty class {name!r} requires risk budget {value:g}")
        if value > 0:
            result[mask] = value / mask.sum()
    return result


def class_budget(asset_classes: Mapping[str, str], targets: Vector | str) -> pd.Series:
    """Divide named risk targets equally among the members of each disjoint class."""
    assets = pd.Index(asset_classes)
    labels(assets)
    _check_classes(asset_classes, assets)
    return pd.Series(_class_budget(targets, asset_classes, assets), index=assets, name="budget")


def _drawdown(x: np.ndarray) -> np.ndarray:
    # The notebook signal starts its running peak at the first compounded observation.
    wealth = (1 + x).cumprod(axis=0)
    peak = np.maximum.accumulate(wealth, axis=0)
    ratios = np.divide(wealth, peak, out=np.zeros_like(wealth), where=peak != 0)
    return np.abs((ratios - 1).min(axis=0))


def _scores(x: np.ndarray, method: RankMethod, annual: int) -> np.ndarray:
    if method == "volatility_rank":
        return x.std(axis=0, ddof=1)
    if method == "upside_volatility_rank":
        return np.array(
            [
                positive.std(ddof=1) if len(positive) > 1 else 0.0
                for col in x.T
                for positive in [col[col > 0]]
            ]
        )
    if method == "VaR_rank":
        return -np.quantile(x, 0.05, axis=0)
    growth = np.prod(1 + x, axis=0)
    if method == "momentum_rank":
        return growth - 1
    risk = np.sqrt(annual) * x.std(axis=0, ddof=1) if method == "sharpe_rank" else _drawdown(x)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        scores = (growth ** (annual / len(x)) - 1) / risk
    return np.where(np.isfinite(scores), scores, 0.0)


def _rank(x: np.ndarray, method: RankMethod, annual: int) -> np.ndarray:
    ranks = rankdata(_scores(x, method, annual), method="average")
    return ranks / ranks.sum()


def rank_budget(
    returns: pd.DataFrame, method: RankMethod, *, periods_per_year: int = 252
) -> pd.Series:
    """Ascending average ranks, including for volatility and VaR."""
    data = observations(returns)
    if method not in get_args(RankMethod):
        raise ValueError(f"unknown rank method {method!r}")
    annual = integer(periods_per_year, "periods_per_year")
    return pd.Series(_rank(data.to_numpy(), method, annual), index=data.columns, name="budget")


def _standalone(x: np.ndarray, method: InverseMethod) -> np.ndarray:
    if method == "inverse_volatility":
        risk = x.std(axis=0, ddof=1)
    elif method == "inverse_downside_volatility":
        risk = np.sqrt(np.mean(np.minimum(x, 0) ** 2, axis=0))
    elif method == "CVaR":
        tail = x <= np.quantile(x, 0.05, axis=0)
        risk = np.abs(np.sum(x, where=tail, axis=0) / tail.sum(axis=0))
    else:
        risk = _drawdown(x)
    return np.maximum(1e-12, risk)


def _inverse(
    data: pd.DataFrame,
    signal: np.ndarray,
    method: InverseMethod,
    annual: int,
    limits: _Limits,
    basis: pd.DataFrame | None,
) -> Allocation:
    risk = _standalone(signal, method)
    target = np.full(len(risk), 1 / len(risk))
    if basis is not None:
        return _pca_fit(data, basis, target, annual, limits, "shares", standalone=risk)
    inv = 1 / risk
    w = limits.invested * inv / inv.sum()
    parts = w * risk
    shares = parts / parts.sum()
    return _sample_allocation(
        data,
        w,
        annual,
        limits=limits,
        risk_measure=method,
        budgets=pd.Series(target, index=data.columns),
        risk_shares=pd.Series(shares, index=data.columns),
        denominator=float(parts.sum()),
        max_budget_error=float(abs(shares - target).max()),
    )


def inverse_risk(
    returns: pd.DataFrame,
    method: InverseMethod,
    *,
    pca: bool = False,
    periods_per_year: int = 252,
    constraints: Constraints | None = None,
) -> Allocation:
    """Reciprocal standalone risk, or equal absolute risk exposures in PCA coordinates."""
    if method not in get_args(InverseMethod):
        raise ValueError(f"unknown inverse-risk method {method!r}")
    data = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    limits = _resolve_limits(constraints, data.columns)
    if not limits.invested:
        return _allocation(_estimate(data, annual), np.zeros(data.shape[1]), limits=limits)
    if limits.reference is not None or (limits.constrained and not pca):
        raise ValueError("unsupported limit on inverse-risk rule")
    basis = _pca_loadings(data, _check_pca(*data.shape)) if pca else None
    signal = data.to_numpy()
    if pca:
        signal = signal @ basis.to_numpy()
    return _inverse(data, signal, method, annual, limits, basis)
