"""Resolve dependencies and align mathematical inputs before any estimation."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import date as calendar_date
from typing import Any, get_args

import numpy as np
import pandas as pd

from . import components as c
from ._validation import (
    align,
    covariance_array,
    integer,
    labels,
    numeric,
    observations,
    positive,
    scalar,
    weights,
)
from .bayesian import _prepare_sampler
from .black_litterman import _prepare_views
from .budgets import (
    ActiveBudget,
    ClassBudget,
    EqualBudget,
    FactorBudget,
    FixedBudget,
    InverseMethod,
    RankBudget,
    RankMethod,
    _class_budget,
    active_bounds,
)
from .constraints import Constraints, _Limits, _prepare_limits
from .estimation import _check_covariance, _check_mean, _check_weighted_pca
from .factors import _check_pca
from .market import Window
from .risk import _budget


@dataclass(frozen=True)
class Resolved:
    pipeline: c.Pipeline
    required: frozenset[str]
    unused: tuple[str, ...]
    historical: bool
    factor_covariance: bool = False


def _resolve(p: c.Pipeline) -> Resolved:
    """Reject incompatible graphs, including optional limits, independently of market data."""
    if type(p) is not c.Pipeline or type(p.constraints) is not Constraints:
        raise ValueError("expected built-in pipeline and constraints")
    for group in ("mean", "covariance", "forecast", "allocation", "scenarios", "cash"):
        component = getattr(p, group)
        if component is not None or group in ("cash", "allocation"):
            c.identifier(group, component)
    a = p.allocation
    limits = p.constraints
    if (
        limits.asset_classes is not None
        or limits.cash_weight != 0
        or limits.cash_rate != 0
        or limits.previous is not None
    ):
        raise ValueError(
            "experiments supply class labels, cash and actual previous holdings separately"
        )
    if (limits.benchmark is None) != (limits.max_tracking_error is None):
        raise ValueError("benchmark and max_tracking_error are required together")
    if (
        not 0 <= scalar(p.cash.weight, "cash weight") <= 1
        or scalar(p.cash.annual_rate, "cash rate") <= -1
    ):
        raise ValueError("cash weight must be in [0,1] and annual rate must exceed -1")
    integer(p.min_assets, "min_assets")
    for key in ("signal_lookback", "covariance_lookback"):
        if getattr(p, key) is not None:
            integer(getattr(p, key), key, 2)
    info = c.allocation_info(p)
    budget = getattr(a, "budget", None)
    if "budget" in info.inputs:
        c.identifier("budget", budget)
    if p.max_budget_error is not None:
        scalar(p.max_budget_error, "max_budget_error", minimum=0)
        if budget is None and not isinstance(a, c.InverseRisk):
            raise ValueError("max_budget_error requires a risk budget")
    if isinstance(budget, ActiveBudget) and budget.preset != "ARP_STD":
        raise ValueError("unknown active budget preset")
    if isinstance(budget, RankBudget) and budget.method not in get_args(RankMethod):
        raise ValueError("unknown rank budget")
    if isinstance(a, c.RiskParity):
        if a.measure not in ("volatility", "downside", "fourth_moment") or a.fit not in (
            "log",
            "shares",
        ):
            raise ValueError("invalid risk parity measure or fit")
        if a.measure == "fourth_moment" and a.fit != "log":
            raise ValueError("asset fourth-moment parity requires the log solver")
        if isinstance(budget, FactorBudget):
            raise ValueError("asset parity cannot use direct factor budgets")
    if isinstance(a, c.PCARiskParity):
        if a.measure not in ("volatility", "downside") or a.fit not in ("shares", "amounts"):
            raise ValueError("invalid PCA measure or fit")
        if a.fit == "amounts" and a.measure != "volatility":
            raise ValueError("amounts fit requires PCA volatility")
    if isinstance(a, c.KurtosisFactorRiskParity):
        if sum(v is not None for v in (a.loadings, a.n_components, a.factor_returns)) > 1:
            raise ValueError("choose only one KFRP loading source")
        if not isinstance(budget, (EqualBudget, FactorBudget)):
            raise ValueError("KFRP requires equal or direct factor budgets")
    if isinstance(a, c.InverseRisk) and a.method not in get_args(InverseMethod):
        raise ValueError("invalid inverse-risk method")
    if isinstance(a, (c.InverseRisk, c.EqualWeight)) and type(a.pca) is not bool:
        raise ValueError("pca must be a boolean")
    if isinstance(a, c.MinimumCVaR) and not 0 < scalar(a.confidence, "confidence") < 1:
        raise ValueError("confidence must lie in (0, 1)")
    if isinstance(a, c.EfficientFrontier):
        if integer(a.point, "point", 0) >= integer(a.points, "points", 2):
            raise ValueError("frontier point must be less than points")
    for key in (
        "target_return",
        "target_volatility",
        "risk_free_rate",
        "risk_aversion",
        "l2",
        "uncertainty_radius",
    ):
        value = getattr(a, key, None)
        if value is not None:
            scalar(
                value,
                key,
                minimum=0 if key in ("target_volatility", "l2", "uncertainty_radius") else None,
            )
    if hasattr(a, "risk_aversion"):
        positive(a.risk_aversion, "risk_aversion")
    uncertainty = getattr(a, "mean_uncertainty", None)
    if uncertainty is not None and isinstance(a, c.MinimumVariance) and a.target_return is None:
        raise ValueError("robust minimum variance needs a return floor")
    if p.cash.weight < 1:
        requested = {
            k for k in ("max_turnover", "max_tracking_error") if getattr(limits, k) is not None
        }
        if set(limits.class_bounds) - {"Cash"}:
            requested.add("class_bounds")
        if requested - set(info.limits):
            raise ValueError(f"{p.name} does not support {sorted(requested - set(info.limits))}")
    if p.cash.weight == 1:
        if limits.max_tracking_error is not None:
            raise ValueError("cash-only mandates cannot use risky tracking error")
        return Resolved(
            p,
            frozenset(),
            tuple(
                k
                for k in ("mean", "covariance", "forecast", "scenarios")
                if getattr(p, k) is not None
            ),
            False,
        )

    required = set(info.inputs)
    used = set()
    if "scenarios" in required:
        if p.scenarios is None:
            raise ValueError(f"{p.name} requires an explicit scenarios component")
        used.add("scenarios")
        if isinstance(p.scenarios, c.Predictive):
            if not isinstance(p.forecast, c.Bayesian):
                raise ValueError("predictive scenarios require a Bayesian forecast")
            used.add("forecast")
    if isinstance(uncertainty, str):
        if uncertainty != "posterior" or not isinstance(p.forecast, (c.Bayesian, c.BlackLitterman)):
            raise ValueError(
                "posterior mean uncertainty requires Bayesian or Black-Litterman output"
            )
        used.add("forecast")
    if "mean" in required:
        if p.mean is not None:
            used.add("mean")
            if isinstance(p.mean, c.Equilibrium):
                required.add("covariance")
        elif p.forecast is not None:
            used.add("forecast")
        else:
            raise ValueError(f"{p.name} requires an explicit mean estimator")
    if "covariance" in required:
        if p.covariance is not None:
            used.add("covariance")
        elif p.forecast is not None:
            used.add("forecast")
        else:
            raise ValueError(f"{p.name} requires an explicit covariance estimator")
    if isinstance(p.forecast, c.BlackLitterman) and (
        "forecast" in used or "covariance" in required
    ):
        if p.covariance is None:
            raise ValueError("Black-Litterman requires a base covariance")
        if isinstance(p.mean, c.Equilibrium) and "mean" in used:
            raise ValueError("choose Black-Litterman market weights or an explicit prior")
        used.update(("forecast", "covariance"))
    if "forecast" in used and isinstance(p.forecast, (c.Bayesian, c.BlackLitterman)):
        if p.forecast.covariance_output not in ("predictive", "conditional", "mean_uncertainty"):
            raise ValueError("unknown posterior covariance output")
    unused = tuple(
        k
        for k in ("mean", "covariance", "forecast", "scenarios")
        if getattr(p, k) is not None and k not in used
    )
    active = replace(p, **dict.fromkeys(unused))
    historical = (
        "returns" in required
        or isinstance(budget, (RankBudget, ActiveBudget))
        or isinstance(active.scenarios, c.Historical)
        or isinstance(active.forecast, (c.Bayesian, c.WeightedPCA))
        or isinstance(active.mean, (c.ArithmeticMean, c.JamesStein, c.ExponentialMean))
        or (
            active.covariance is not None
            and not isinstance(active.covariance, c.SuppliedCovariance)
        )
    )
    factor_covariance = (
        isinstance(a, c.PCARiskParity) or (isinstance(a, c.EqualWeight) and a.pca)
    ) and (
        active.covariance is not None
        and not isinstance(active.covariance, c.SuppliedCovariance)
        and not isinstance(active.forecast, c.BlackLitterman)
    )
    return Resolved(active, frozenset(required), unused, historical, factor_covariance)


def _asof(value, date: pd.Timestamp, *, optional_views: bool = False):
    if isinstance(value, c.Dated):
        if not isinstance(value.values, Mapping):
            raise ValueError("as-of snapshots must be a date-keyed mapping")
        snapshots = [(pd.Timestamp(t), v) for t, v in value.values.items()]
        if any(pd.isna(t) for t, _ in snapshots):
            raise ValueError("missing snapshot date")
        if len({t for t, _ in snapshots}) != len(snapshots):
            raise ValueError("duplicate as-of dates")
        prior = [(t, v) for t, v in snapshots if t <= date]
        if not prior and optional_views:
            return {}
        if not prior:
            raise ValueError(f"no snapshot available at {date.date()}")
        return max(prior, key=lambda item: item[0])[1]
    return value


def _matrix(value, date, assets: pd.Index | None = None, *, square=False):
    x = _asof(value, date)
    if isinstance(x, Mapping):
        x = pd.DataFrame.from_dict(x, orient="index")
    if not isinstance(x, pd.DataFrame):
        raise ValueError("a labeled numeric matrix is required")
    if assets is not None:
        if not assets.isin(x.index).all() or (square and not assets.isin(x.columns).all()):
            raise ValueError(f"matrix missing required labels for {list(assets)}")
        x = x.loc[assets, assets] if square else x.loc[assets]
    return x


def _scenarios_at(frame: pd.DataFrame, date: pd.Timestamp, assets: pd.Index) -> pd.DataFrame:
    """Respect dated scenarios both in memory and after CSV or JSON decoding."""
    labels(frame.columns)
    if not assets.isin(frame.columns).all():
        raise ValueError("scenarios do not cover eligible assets")
    index = frame.index
    dated = isinstance(index, pd.DatetimeIndex) or str(index.name).lower() == "date"
    if not dated and len(index):
        dated = isinstance(index[0], calendar_date) or bool(
            re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]|$)", str(index[0]))
        )
    if dated:
        dates = pd.to_datetime(index).tz_localize(None)
        if dates.hasnans:
            raise ValueError("scenario dates must be present")
        frame = frame.set_axis(dates).loc[dates <= date]
    return observations(frame.loc[:, assets])


def _vector(value, date, assets, name, *, simplex=False):
    v = _asof(value, date)
    if isinstance(v, pd.DataFrame):
        if v.shape[1] == 1 and assets.isin(v.index).all():
            v = v.iloc[:, 0]
        else:
            idx = pd.to_datetime(v.index)
            if not idx.is_unique:
                raise ValueError(f"duplicate dates in {name}")
            available = v.set_axis(idx).sort_index().loc[:date]
            if available.empty:
                raise ValueError(f"no {name} available at {date.date()}")
            v = available.iloc[-1]
    vector = pd.Series(v)
    if not vector.index.is_unique or not assets.isin(vector.index).all():
        raise ValueError(f"missing or duplicate {name} for {list(assets)}")
    vector = vector.loc[assets]
    if simplex:
        return weights(vector, assets, name)
    return align(vector, assets, name)


@dataclass(frozen=True)
class Decision:
    window: Window
    assets: pd.Index
    limits: _Limits
    inputs: dict[str, Any] = field(default_factory=dict)
    budget: np.ndarray | None = None
    bounds: tuple[float, float] | None = None


def _date_dependent(value) -> bool:
    """Which input preparations depend on more than window dimensions and labels?"""
    if isinstance(value, c.SuppliedCovariance):
        return isinstance(value.values, c.Dated)
    if isinstance(value, (c.Dated, pd.DataFrame)):
        # Includes factor return windows and dated scenario or forecast rows.
        return True
    if is_dataclass(value):
        return any(_date_dependent(getattr(value, f.name)) for f in fields(value))
    return False


def _covariance_params(estimator) -> tuple[str, float, float]:
    return (
        c.identifier("covariance", estimator),
        getattr(estimator, "shrinkage", 0.05),
        getattr(estimator, "half_life", 63.0),
    )


def _prepare_decision(
    resolved: Resolved,
    window: Window,
    dates: pd.DatetimeIndex,
    universe: pd.Index,
    classes: Mapping[str, str] | None,
) -> Decision:
    """Align one decision before trading. No decomposition, posterior or solver runs here."""
    p = resolved.pipeline
    a = p.allocation
    date = dates[window.cutoff]
    assets = universe.take(window.indices)
    n, count = window.length, len(assets)
    if p.cash.weight < 1 and count < p.min_assets:
        raise ValueError(f"requires {p.min_assets} eligible assets, observed {count}")
    constraints = p.constraints
    if constraints.benchmark is not None:
        reference = _vector(constraints.benchmark, date, assets, "tracking reference", simplex=True)
        constraints = replace(constraints, benchmark=pd.Series(reference, index=assets))
    limits = _prepare_limits(
        constraints,
        assets,
        classes=classes,
        cash=p.cash.weight,
        rate=p.cash.annual_rate,
        experiment=True,
    )
    if not limits.invested:
        if getattr(a, "target_return", None) is not None and p.cash.annual_rate < a.target_return:
            raise ValueError("cash return falls below target_return")
        return Decision(window, assets, limits)
    if resolved.historical and n < 2:
        raise ValueError(f"requires 2 training returns, observed {n}")
    if any(k is not None and k > n for k in (p.signal_lookback, p.covariance_lookback)):
        raise ValueError(f"lookback exceeds the available {n} training returns")
    inputs = {}
    pca = isinstance(a, c.PCARiskParity) or getattr(a, "pca", False)
    if pca:
        _check_pca(n, count)
    factor_names = pd.Index([f"PC{i + 1}" for i in range(count)]) if pca else None
    if isinstance(a, c.KurtosisFactorRiskParity):
        if a.loadings is not None:
            loadings = _matrix(a.loadings, date, assets)
            labels(loadings.index, "loading assets")
            labels(loadings.columns, "factors")
            numeric(loadings, "loadings")
            if loadings.shape[1] > count:
                raise ValueError(
                    f"{loadings.shape[1]} loading columns exceed {count} eligible assets"
                )
            inputs["loadings"] = loadings
            factor_names = loadings.columns
        elif a.factor_returns is not None:
            factors = _matrix(a.factor_returns, date)
            factors = factors.set_axis(pd.to_datetime(factors.index))
            history = dates[window.start : window.stop]
            if not history.isin(factors.index).all():
                raise ValueError("factor returns do not cover the training dates")
            factors = observations(factors.loc[history])
            if factors.shape[1] >= n or factors.shape[1] > count:
                raise ValueError("too many factors for the training dimensions")
            inputs["factor_returns"] = factors
            factor_names = factors.columns
        else:
            k = _check_pca(n, count, a.n_components)
            factor_names = pd.Index([f"PC{i + 1}" for i in range(k)])
    budget = bounds = None
    b = getattr(a, "budget", None)
    if isinstance(b, EqualBudget):
        k = count if factor_names is None else len(factor_names)
        budget = np.full(k, 1 / k)
    elif isinstance(b, FixedBudget):
        budget = _budget(assets, _asof(b.weights, date))
    elif isinstance(b, FactorBudget):
        budget = _budget(factor_names, _asof(b.weights, date))
    elif isinstance(b, ClassBudget):
        if classes is None:
            raise ValueError("class risk budgets require asset_classes")
        budget = _class_budget(b.weights, classes, assets)
    elif isinstance(b, ActiveBudget):
        bounds = active_bounds(count, b.lower, b.upper)
    if isinstance(p.covariance, c.SuppliedCovariance):
        inputs["covariance"] = covariance_array(
            _matrix(p.covariance.values, date, assets, square=True), assets
        )
    elif p.covariance is not None:
        method, intensity, half = _covariance_params(p.covariance)
        _check_covariance(method, p.covariance_lookback or n, count, intensity, half)
        inputs["cov_params"] = (method, intensity, half)
    if isinstance(p.mean, c.SuppliedMean):
        inputs["mean"] = _vector(p.mean.values, date, assets, "expected returns")
    elif isinstance(p.mean, c.Equilibrium):
        inputs["market_weights"] = _vector(
            p.mean.market_weights, date, assets, "market weights", simplex=True
        )
        positive(p.mean.risk_aversion, "risk_aversion")
        scalar(p.mean.risk_free_rate, "risk_free_rate")
    elif p.mean is not None:
        mean_params = (c.identifier("mean", p.mean), getattr(p.mean, "half_life", 63.0))
        _check_mean(*mean_params)
        inputs["mean_params"] = mean_params
    f = p.forecast
    if isinstance(f, c.WeightedPCA):
        _check_weighted_pca(n, count, f.n_components, f.theta)
    elif isinstance(f, c.Bayesian):
        settings = vars(f).copy()
        settings.pop("covariance_output")
        if f.seed is None:
            raise ValueError("experiment Bayesian draws require a reproducible seed")
        if f.prior_covariance is not None:
            settings["prior_covariance"] = _matrix(f.prior_covariance, date, assets, square=True)
        inputs["sampler"] = _prepare_sampler(assets, **settings)
    elif isinstance(f, c.BlackLitterman):
        market = prior = None
        if f.market_weights is not None:
            market = pd.Series(
                _vector(f.market_weights, date, assets, "market weights"), index=assets
            )
        if f.prior is not None:
            prior = pd.Series(_vector(f.prior, date, assets, "prior"), index=assets)
        views = _asof(f.views, date, optional_views=True)
        if not isinstance(views, Mapping) or any(type(v) is not c.View for v in views.values()):
            raise ValueError("views must map names to View objects")
        waiting = isinstance(f.views, c.Dated) and not views
        omega = None if f.omega is None or waiting else _matrix(f.omega, date)
        inputs["views"] = _prepare_views(
            assets, market, views, prior, f.risk_aversion, f.risk_free_rate, f.tau, omega
        )
    if isinstance(p.scenarios, c.SuppliedScenarios):
        frame = _matrix(p.scenarios.values, date)
        inputs["scenarios"] = _scenarios_at(frame, date, assets)
    if isinstance(a, c.MinimumTrackingError):
        inputs["tracking"] = (
            np.full(count, 1 / count)
            if a.target is None
            else _vector(a.target, date, assets, "tracking target", simplex=True)
        )
    uncertainty = getattr(a, "mean_uncertainty", None)
    if uncertainty is not None and not isinstance(uncertainty, str):
        matrix = _matrix(uncertainty, date, assets, square=True)
        inputs["uncertainty"] = covariance_array(matrix, assets, "mean_uncertainty")
    return Decision(window, assets, limits, inputs, budget, bounds)
