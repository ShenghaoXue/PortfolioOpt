"""Return cleaning, annualized arithmetic forecasts and covariance estimators."""

from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import pandas as pd
from sklearn.covariance import OAS, LedoitWolf

from ._shrinkage import InverseMethod, LinearMethod, inverse_shrinkage, linear_shrinkage
from ._validation import covariance_array, integer, labels, numeric, observations, positive, scalar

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


def returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple returns from aligned, positive adjusted prices without filling gaps."""
    frame = observations(prices)
    if (frame <= 0).any().any():
        raise ValueError("prices must be positive")
    return frame.pct_change(fill_method=None).iloc[1:]


def estimate(
    returns: pd.DataFrame,
    *,
    periods_per_year: int = 252,
    method: CovarianceMethod = "ledoit_wolf",
    shrinkage: float = 0.05,
    half_life: float = 63.0,
) -> Moments:
    """Fit moments from decimal observations. EWMA weights both mean and covariance.

    ledoit_wolf (default) and oas use scikit-learn's maximum-likelihood
    normalization. Experimental oas_extended also uses T. Sample, diagonal,
    the lw_* methods and inverse shrinkage use T - 1 after centering.
    Only diagonal uses the supplied shrinkage weight. The lw_* methods
    estimate their own target weights.
    For nonlinear shrinkage, qis supports more assets than observations.
    lis and gis require more observations than assets.
    """
    frame = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    x = frame.to_numpy()
    mean = x.mean(axis=0)
    intensity = None
    if method in ("sample", "diagonal"):
        cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        if method == "diagonal":
            intensity = scalar(shrinkage, "shrinkage")
            if not 0 <= intensity <= 1:
                raise ValueError("shrinkage must lie in [0, 1]")
            cov = (1 - intensity) * cov + intensity * np.diag(cov.diagonal())
    elif method in ("ledoit_wolf", "oas"):
        estimator = LedoitWolf if method == "ledoit_wolf" else OAS
        fitted = estimator(store_precision=False).fit(x)
        cov = fitted.covariance_
        # At the zero boundary sklearn can report a negative roundoff residual.
        intensity = float(np.clip(fitted.shrinkage_, 0, 1))
    elif method in _LINEAR or method in _INVERSE:
        centered = x - mean
        # A repeated decimal can differ slightly from its floating-point mean.
        centered[:, np.ptp(x, axis=0) == 0] = 0
        if method in _LINEAR:
            cov, intensity = linear_shrinkage(centered, method)
        else:
            cov = inverse_shrinkage(centered, method)
    elif method == "ewma":
        decay = positive(half_life, "half_life")
        weights = np.exp2(-np.arange(len(frame) - 1, -1, -1) / decay)
        weights /= weights.sum()
        correction = 1 - weights @ weights
        if correction < 1e-12:
            raise ValueError("half_life is too short for covariance estimation")
        mean = weights @ x
        deviations = x - mean
        cov = (deviations.T * weights) @ deviations / correction
    else:
        raise ValueError(f"unknown covariance method {method!r}")
    names = frame.columns
    return Moments(
        pd.Series(mean * annual, index=names),
        pd.DataFrame(cov * annual, index=names, columns=names),
        annual,
        covariance_method=method,
        shrinkage_intensity=intensity,
    )
