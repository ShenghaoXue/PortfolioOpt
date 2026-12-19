"""Return cleaning, annualized arithmetic forecasts and covariance estimators."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.covariance import OAS, LedoitWolf

from ._validation import covariance_array, integer, labels, numeric, observations, positive, scalar

CovarianceMethod = Literal["sample", "diagonal", "ledoit_wolf", "oas", "ewma"]


@dataclass(frozen=True)
class Moments:
    """Annual expected simple returns and annual covariance in decimal units."""

    expected_returns: pd.Series
    covariance: pd.DataFrame
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        integer(self.periods_per_year, "periods_per_year")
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

    Sample and diagonal use Bessel's correction. Ledoit-Wolf and OAS use the
    maximum-likelihood convention of scikit-learn. Diagonal shrinkage keeps
    each variance intact and multiplies every off-diagonal by 1 - shrinkage.
    """
    frame = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    x = frame.to_numpy()
    mean = x.mean(axis=0)
    if method in ("sample", "diagonal"):
        cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        if method == "diagonal":
            if not 0 <= scalar(shrinkage, "shrinkage") <= 1:
                raise ValueError("shrinkage must lie in [0, 1]")
            cov = (1 - shrinkage) * cov + shrinkage * np.diag(cov.diagonal())
    elif method in ("ledoit_wolf", "oas"):
        estimator = LedoitWolf if method == "ledoit_wolf" else OAS
        cov = estimator(store_precision=False).fit(x).covariance_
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
    )
