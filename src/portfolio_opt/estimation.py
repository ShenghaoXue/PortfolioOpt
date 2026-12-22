"""Return cleaning, annualized arithmetic forecasts and covariance estimators."""

from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import pandas as pd
from sklearn.covariance import OAS, LedoitWolf

from ._shrinkage import InverseMethod, LinearMethod, inverse_shrinkage, linear_shrinkage
from ._validation import (
    Vector,
    covariance_array,
    integer,
    labels,
    numeric,
    observations,
    positive,
    scalar,
    weights,
)

CovarianceMethod = Literal[
    "sample", "diagonal", "ledoit_wolf", "oas", "ewma", LinearMethod, InverseMethod
]
_LINEAR = get_args(LinearMethod)
_INVERSE = get_args(InverseMethod)
_METHODS = get_args(CovarianceMethod)


@dataclass(frozen=True)
class Moments:
    """Annual expected simple returns and annual covariance in decimal units.

    Fitted moments record the covariance method and, for linear shrinkage,
    the weight on the target. External forecasts may omit both fields.
    """

    expected_returns: pd.Series
    covariance: pd.DataFrame
    periods_per_year: int = 252
    covariance_method: CovarianceMethod | None = field(default=None, kw_only=True)
    shrinkage_intensity: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        integer(self.periods_per_year, "periods_per_year")
        if self.covariance_method is not None and self.covariance_method not in _METHODS:
            raise ValueError(f"unknown covariance method {self.covariance_method!r}")
        if self.shrinkage_intensity is not None:
            if self.covariance_method in ("sample", "ewma", *_INVERSE):
                raise ValueError(f"{self.covariance_method} has no scalar shrinkage intensity")
            if not 0 <= scalar(self.shrinkage_intensity, "shrinkage_intensity") <= 1:
                raise ValueError("shrinkage_intensity must lie in [0, 1]")
        if not isinstance(self.expected_returns, pd.Series):
            raise ValueError("expected_returns must be a pandas Series")
        assets = self.expected_returns.index
        labels(assets)
        mean = numeric(self.expected_returns, "expected_returns")
        cov = covariance_array(self.covariance, assets)
        object.__setattr__(self, "expected_returns", pd.Series(mean, index=assets, name="mean"))
        object.__setattr__(self, "covariance", pd.DataFrame(cov, index=assets, columns=assets))

    @property
    def assets(self) -> pd.Index:
        return self.expected_returns.index


def _moments(
    names: pd.Index,
    mean: np.ndarray,
    cov: np.ndarray,
    annual: int,
    method: CovarianceMethod | None = None,
    intensity: float | None = None,
) -> Moments:
    """Build an internal forecast from already aligned arrays in annual units.

    The fitted covariance is PSD by construction. Avoid copying and
    eigendecomposing it again as if it were an external forecast.
    """
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise ValueError("nonfinite fitted moments")
    result = object.__new__(Moments)
    object.__setattr__(result, "expected_returns", pd.Series(mean, index=names, name="mean"))
    object.__setattr__(result, "covariance", pd.DataFrame(cov, index=names, columns=names))
    object.__setattr__(result, "periods_per_year", annual)
    object.__setattr__(result, "covariance_method", method)
    object.__setattr__(result, "shrinkage_intensity", intensity)
    return result


def returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple returns on observation dates, relative to each prior observed close."""
    if not isinstance(prices, pd.DataFrame) or len(prices) < 2:
        raise ValueError("prices require at least two rows")
    labels(prices.columns)
    if (
        prices.index.hasnans
        or not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
    ):
        raise ValueError("price index must be unique and increasing")
    values = numeric(prices.fillna(1), "prices")
    if (values <= 0).any():
        raise ValueError("prices must be positive")
    return _price_returns(prices).iloc[1:]


def _price_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices / prices.ffill().shift() - 1


MeanMethod = Literal["arithmetic", "ewma", "james_stein"]


def _decay(n: int, half_life: float) -> np.ndarray:
    mass = np.exp2(-np.arange(n - 1, -1, -1) / half_life)
    return mass / mass.sum()


def _mean(x: np.ndarray, method: MeanMethod, half_life: float) -> np.ndarray:
    if method == "ewma":
        return _decay(len(x), half_life) @ x
    m = x.mean(axis=0)
    if method == "james_stein" and len(m) > 3 and np.ptp(m) > 0:
        grand = m.mean()
        d = m - grand
        v = x.var(axis=0, ddof=1).mean() / len(x)
        m = grand + max(0.0, 1 - (len(m) - 3) * v / (d @ d)) * d
    return m


def estimate_mean(
    returns: pd.DataFrame,
    *,
    method: MeanMethod = "arithmetic",
    periods_per_year: int = 252,
    half_life: float = 63.0,
) -> pd.Series:
    """Annualize the completed one-period arithmetic, EWMA or James-Stein estimate."""
    data = observations(returns, min_rows=2 if method == "james_stein" else 1)
    annual = integer(periods_per_year, "periods_per_year")
    _check_mean(method, half_life)
    return pd.Series(
        annual * _mean(data.to_numpy(), method, half_life), index=data.columns, name="mean"
    )


def james_stein(returns: pd.DataFrame, *, periods_per_year: int = 252) -> pd.Series:
    """Positive-part grand-mean shrinkage assuming a common sampling variance."""
    return estimate_mean(returns, method="james_stein", periods_per_year=periods_per_year)


def equilibrium_returns(
    covariance: pd.DataFrame,
    market_weights: Vector,
    *,
    risk_aversion: float = 2.5,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """Annual total returns implied by annual covariance and a reference portfolio."""
    assets = covariance.columns
    labels(assets)
    cov = covariance_array(covariance, assets)
    w = weights(market_weights, assets, "market_weights")
    pi = scalar(risk_free_rate, "risk_free_rate") + positive(risk_aversion, "risk_aversion") * (
        cov @ w
    )
    return pd.Series(pi, index=assets, name="mean")


def _check_mean(method: str, half_life: float) -> None:
    if method not in get_args(MeanMethod):
        raise ValueError(f"unknown mean method {method!r}")
    if method == "ewma":
        positive(half_life, "half_life")


def _check_covariance(method: str, n: int, p: int, shrinkage: float, half_life: float) -> None:
    if method not in _METHODS:
        raise ValueError(f"unknown covariance method {method!r}")
    if method == "diagonal" and not 0 <= scalar(shrinkage, "shrinkage") <= 1:
        raise ValueError("shrinkage must lie in [0, 1]")
    if method == "ewma":
        mass = _decay(n, positive(half_life, "half_life"))
        if 1 - mass @ mass < 1e-12:
            raise ValueError("half_life is too short for covariance estimation")
    if method == "lw_unknown_mean" and n < 4:
        raise ValueError("lw_unknown_mean requires at least 4 observations")
    if method in ("lis", "gis") and p >= n:
        raise ValueError(f"{method} requires more observations than assets. Use qis for wide data")


def _covariance(
    x: np.ndarray,
    method: CovarianceMethod,
    shrinkage: float,
    half_life: float,
) -> tuple[np.ndarray, float | None]:
    intensity = None
    if method in ("sample", "diagonal"):
        cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        if method == "diagonal":
            intensity = shrinkage
            cov = (1 - intensity) * cov + intensity * np.diag(cov.diagonal())
    elif method in ("ledoit_wolf", "oas"):
        estimator = LedoitWolf if method == "ledoit_wolf" else OAS
        fitted = estimator(store_precision=False).fit(x)
        cov = fitted.covariance_
        # At the zero boundary sklearn can report a negative roundoff residual.
        intensity = float(np.clip(fitted.shrinkage_, 0, 1))
    elif method in _LINEAR or method in _INVERSE:
        centered = x - x.mean(axis=0)
        # A repeated decimal can differ slightly from its floating-point mean.
        centered[:, np.ptp(x, axis=0) == 0] = 0
        if method in _LINEAR:
            cov, intensity = linear_shrinkage(centered, method)
        else:
            cov = inverse_shrinkage(centered, method)
    elif method == "ewma":
        mass = _decay(len(x), half_life)
        deviations = x - mass @ x
        cov = (deviations.T * mass) @ deviations / (1 - mass @ mass)
    else:
        raise ValueError(f"unknown covariance method {method!r}")
    return cov, intensity


def _estimate(
    data: pd.DataFrame,
    annual: int,
    method: CovarianceMethod = "sample",
    shrinkage: float = 0.05,
    half_life: float = 63.0,
    mean_method: MeanMethod = "arithmetic",
) -> Moments:
    x = data.to_numpy()
    cov, intensity = _covariance(x, method, shrinkage, half_life)
    mean = _mean(x, mean_method, half_life)
    return _moments(data.columns, mean * annual, cov * annual, annual, method, intensity)


def estimate(
    returns: pd.DataFrame,
    *,
    periods_per_year: int = 252,
    method: CovarianceMethod = "ledoit_wolf",
    shrinkage: float = 0.05,
    half_life: float = 63.0,
    mean_method: MeanMethod | None = None,
) -> Moments:
    """Annual arithmetic mean and covariance with independently selectable methods.

    Omitting mean_method retains the original EWMA pairing for method="ewma"
    and the unweighted arithmetic mean for other covariance estimators.
    """
    data = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    if mean_method is None:
        mean_method = "ewma" if method == "ewma" else "arithmetic"
    _check_mean(mean_method, half_life)
    _check_covariance(method, *data.shape, shrinkage, half_life)
    return _estimate(data, annual, method, shrinkage, half_life, mean_method)


def _check_weighted_pca(n: int, p: int, k: int, theta: float) -> None:
    integer(k, "n_components")
    if not 0 <= scalar(theta, "theta") <= 1:
        raise ValueError("theta must lie in [0, 1]")
    bound = min(p, 1 if theta == 0 else n - int(theta == 1))
    if k > bound:
        raise ValueError(f"weighted PCA needs at most {bound} components for these dimensions")


def _weighted_pca(data: pd.DataFrame, k: int, theta: float, annual: int) -> Moments:
    x = data.to_numpy()
    m = x.mean(axis=0)
    centered = x - m
    # SVD of this stacked matrix diagonalizes theta*C + (1-theta)*m*m'.
    stack = np.vstack((np.sqrt(theta / len(x)) * centered, np.sqrt(1 - theta) * m))
    _, singular, vt = np.linalg.svd(stack, full_matrices=False)
    tol = singular[0] * max(stack.shape) * np.finfo(float).eps
    rank = np.count_nonzero(singular > tol)
    if rank < k:
        raise ValueError(f"weighted PCA numerical rank {rank} below requested {k}")
    if k < len(singular) and singular[k - 1] - singular[k] <= tol:
        raise ValueError("weighted PCA component boundary splits a tied eigenspace")
    v = vt[:k].T
    f = centered @ v
    resid = centered - f @ v.T
    cov = v @ (f.T @ f / len(f)) @ v.T
    cov.flat[:: len(m) + 1] += np.mean(resid**2, axis=0)
    return _moments(data.columns, annual * (v @ (v.T @ m)), annual * cov, annual)


def weighted_pca_moments(
    returns: pd.DataFrame,
    *,
    n_components: int,
    theta: float,
    periods_per_year: int = 252,
) -> Moments:
    """Joint projected mean and retained plus diagonal residual covariance (divisor T)."""
    data = observations(returns)
    _check_weighted_pca(*data.shape, n_components, theta)
    annual = integer(periods_per_year, "periods_per_year")
    return _weighted_pca(data, n_components, theta, annual)
