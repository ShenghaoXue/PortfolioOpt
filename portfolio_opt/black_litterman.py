"""Black-Litterman conditioning on annual absolute or spread views."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import Vector, align, covariance_array, labels, positive, scalar, weights
from .constraints import Constraints
from .estimation import Moments, _moments
from .optimization import mean_variance
from .result import Allocation


@dataclass(frozen=True)
class View:
    """One linear view on annual total returns, with optional confidence in [0, 1]."""

    coefficients: Vector
    expected_return: float
    confidence: float | None = None

    @classmethod
    def absolute(cls, asset: str, value: float, confidence: float | None = None) -> "View":
        return cls({asset: 1.0}, value, confidence)

    @classmethod
    def relative(
        cls, long: str, short: str, spread: float, confidence: float | None = None
    ) -> "View":
        if long == short:
            raise ValueError("a relative view requires two different assets")
        return cls({long: 1.0, short: -1.0}, spread, confidence)


@dataclass(frozen=True)
class BlackLittermanResult:
    """Posterior forecasts with and without additional uncertainty about means."""

    prior: pd.Series
    posterior: Moments
    predictive: Moments
    mean_covariance: pd.DataFrame
    pick_matrix: pd.DataFrame
    view_returns: pd.Series
    omega: pd.DataFrame
    risk_aversion: float

    def allocate(
        self, *, constraints: Constraints | None = None, predictive: bool = False
    ) -> Allocation:
        """Maximize utility with the same risk aversion used for reverse optimization."""
        return mean_variance(
            self.predictive if predictive else self.posterior,
            "utility",
            constraints=constraints,
            risk_aversion=self.risk_aversion,
        )


def black_litterman(
    moments: Moments,
    market_weights: Vector | None = None,
    views: Mapping[str, View] | None = None,
    *,
    prior: Vector | None = None,
    risk_aversion: float = 2.5,
    risk_free_rate: float = 0.0,
    tau: float = 0.05,
    omega: pd.DataFrame | None = None,
) -> BlackLittermanResult:
    """Condition a market-implied or explicit prior on named linear views.

    Supply exactly one of market_weights or prior. Prior, views and the
    risk-free rate are annual decimals. Confidence defaults to 50%. Zero
    confidence removes a view. Full confidence enforces an exact observation.
    Alternatively supply a labeled view-error covariance, omitting confidences.
    Only the covariance of the input moments is used.
    """
    inputs = _prepare_views(
        moments.assets, market_weights, views, prior, risk_aversion, risk_free_rate, tau, omega
    )
    return _condition(moments.covariance.to_numpy(), moments.periods_per_year, **inputs)


def _prepare_views(
    assets: pd.Index,
    market_weights: Vector | None,
    views: Mapping[str, View] | None,
    prior: Vector | None,
    risk_aversion: float,
    risk_free_rate: float,
    tau: float,
    omega: pd.DataFrame | None,
) -> dict:
    if (market_weights is None) == (prior is None):
        raise ValueError("supply exactly one of market_weights or prior")
    delta = positive(risk_aversion, "risk_aversion")
    rf = scalar(risk_free_rate, "risk_free_rate")
    tau = positive(tau, "tau")
    market = None if market_weights is None else weights(market_weights, assets, "market_weights")
    pi = None if prior is None else align(prior, assets, "prior")
    named_views = views or {}
    if named_views:
        labels(pd.Index(named_views), "views")
    names, rows, q, noise = [], [], [], []
    for name, view in named_views.items():
        row = align(view.coefficients, assets, f"view {name}", fill=0)
        if not np.any(row):
            raise ValueError(f"view {name!r} has no exposure")
        forecast = scalar(view.expected_return, "view return")
        if omega is None:
            c = 0.5 if view.confidence is None else scalar(view.confidence, "confidence")
            if not 0 <= c <= 1:
                raise ValueError("confidence must lie in [0, 1]")
            if c == 0:
                continue
            noise.append((1 - c) / c)
        elif view.confidence is not None:
            raise ValueError("specify confidence or omega, not both")
        rows.append(row)
        names.append(name)
        q.append(forecast)

    p = np.asarray(rows, dtype=float).reshape((-1, len(assets)))
    index = pd.Index(names)
    if omega is not None and not names:
        raise ValueError("omega requires views")
    errors = None if omega is None else covariance_array(omega, index, "omega")
    return dict(
        assets=assets,
        index=index,
        market=market,
        pi=pi,
        delta=delta,
        rf=rf,
        tau=tau,
        p=p,
        q=np.asarray(q),
        errors=errors,
        noise=np.asarray(noise),
    )


def _condition(
    cov: np.ndarray,
    annual: int,
    *,
    assets: pd.Index,
    index: pd.Index,
    market: np.ndarray | None,
    pi: np.ndarray | None,
    delta: float,
    rf: float,
    tau: float,
    p: np.ndarray,
    q: np.ndarray,
    errors: np.ndarray | None,
    noise: np.ndarray,
) -> BlackLittermanResult:
    prior_cov = tau * cov
    if market is not None:
        pi = rf + delta * (cov @ market)
    if errors is None:
        errors = np.diag(np.maximum((p @ prior_cov * p).sum(axis=1), 0) * noise)
    if len(index):
        cross = prior_cov @ p.T
        system = p @ cross + errors
        surprise = np.asarray(q) - p @ pi
        # Working in view space also supports a singular asset covariance.
        # A redundant exact view is fine if its innovation is consistent.
        rhs = np.column_stack((cross.T, surprise))
        solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
        if not np.allclose(system @ solution[:, -1], surprise, atol=1e-10, rtol=1e-8):
            raise ValueError("inconsistent or numerically singular Black-Litterman views")
        gain = solution[:, :-1].T
        mean = pi + gain @ surprise
        # Joseph form reduces cancellation at near-certain views.
        residual = np.eye(len(assets)) - gain @ p
        conditional = residual @ prior_cov @ residual.T + gain @ errors @ gain.T
    else:
        mean, conditional = pi.copy(), prior_cov
    uncertainty = pd.DataFrame((conditional + conditional.T) / 2, index=assets, columns=assets)
    return BlackLittermanResult(
        prior=pd.Series(pi, index=assets, name="prior"),
        posterior=_moments(assets, mean, cov, annual),
        predictive=_moments(assets, mean, cov + uncertainty.to_numpy(), annual),
        mean_covariance=uncertainty,
        pick_matrix=pd.DataFrame(p, index=index, columns=assets),
        view_returns=pd.Series(q, index=index, name="view", dtype=float),
        omega=pd.DataFrame(errors, index=index, columns=index),
        risk_aversion=delta,
    )
