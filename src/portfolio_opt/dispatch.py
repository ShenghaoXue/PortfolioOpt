"""Numerical execution on complete windows and already aligned inputs."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import bayesian
from . import components as c
from ._fit import _shares
from ._validation import integer, observations
from .black_litterman import _condition
from .budgets import (
    ActiveBudget,
    ClassBudget,
    FixedBudget,
    RankBudget,
    _inverse,
    _project,
    _rank,
    _scores,
)
from .constraints import Constraints, _check_classes, _Limits, _previous
from .estimation import _covariance, _estimate, _mean, _moments, _weighted_pca
from .factors import _kfrp, _ols_loadings, _pca_fit, _pca_loadings
from .market import Window
from .optimization import (
    _frontier,
    _mean_variance,
    _minimum_cvar,
    _ratio,
    _scenario_utility,
    _tracking_error,
)
from .pipeline import Decision, Resolved, _prepare_decision, _resolve
from .result import Allocation, _allocation
from .risk import _hrp, _scenario_rp, _volatility_rp


@dataclass
class FitContext:
    """Current stage for runtime failure attribution and fixed-sample reuse."""

    component: str = "allocation"
    sample_key: tuple | None = None
    fitted: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    def begin(self, decision: Decision) -> None:
        w = decision.window
        key = (w.start, w.stop, w.indices.tobytes())
        if key != self.sample_key:
            self.fitted.clear()
            self.sample_key = key
        self.diagnostics = {}


def _forecasts(
    plan: Resolved,
    d: Decision,
    data: pd.DataFrame,
    basis: pd.DataFrame | None,
    annual: int,
    ctx: FitContext,
):
    p, inputs = plan.pipeline, d.inputs
    mean, cov = inputs.get("mean"), inputs.get("covariance")
    uncertainty = inputs.get("uncertainty")
    scenarios = inputs.get("scenarios")
    cache = ctx.fitted
    if "cov_params" in inputs:
        ctx.component = inputs["cov_params"][0]
        if "cov" not in cache:
            x = data.to_numpy()
            if p.covariance_lookback:
                x = x[-p.covariance_lookback :]
            if plan.factor_covariance:
                x = x @ basis.to_numpy()
            matrix, intensity = _covariance(x, *inputs["cov_params"])
            cache["cov"] = matrix * annual, intensity
        cov, intensity = cache["cov"]
        if intensity is not None:
            ctx.diagnostics["shrinkage_intensity"] = intensity
    f = p.forecast
    joint_mean = joint_cov = None
    if isinstance(f, c.WeightedPCA):
        ctx.component = "weighted_pca"
        if "weighted" not in cache:
            cache["weighted"] = _weighted_pca(data, f.n_components, f.theta, annual)
        joint = cache["weighted"]
        joint_mean, joint_cov = joint.expected_returns.to_numpy(), joint.covariance.to_numpy()
    elif isinstance(f, c.Bayesian):
        ctx.component = "bayesian"
        if "posterior" not in cache or isinstance(f.prior_covariance, c.Dated):
            cache["posterior"] = bayesian._fit_posterior(data, annual, **inputs["sampler"])
        post = cache["posterior"]
        ctx.diagnostics["seed"] = f.seed
        ctx.diagnostics["model"] = f.model
        ctx.diagnostics["convergence"] = post.diagnostics
        joint_mean = post.posterior_mean.to_numpy()
        joint_cov = {
            "predictive": post.predictive_covariance,
            "conditional": post.conditional_covariance,
            "mean_uncertainty": post.mean_covariance,
        }[f.covariance_output].to_numpy()
        if isinstance(p.scenarios, c.Predictive):
            scenarios = post.predictive_returns
        if isinstance(getattr(p.allocation, "mean_uncertainty", None), str):
            uncertainty = post.mean_covariance.to_numpy() * annual
    elif isinstance(f, c.BlackLitterman):
        ctx.component = "black_litterman"
        bl = _condition(cov, annual, **inputs["views"])
        joint_mean = bl.posterior.expected_returns.to_numpy()
        cov = {
            "predictive": bl.predictive.covariance,
            "conditional": bl.posterior.covariance,
            "mean_uncertainty": bl.mean_covariance,
        }[f.covariance_output].to_numpy()
        if isinstance(getattr(p.allocation, "mean_uncertainty", None), str):
            uncertainty = bl.mean_covariance.to_numpy()
    if cov is None:
        cov = joint_cov
    if "mean_params" in inputs:
        ctx.component = inputs["mean_params"][0]
        if "mean" not in cache:
            cache["mean"] = _mean(data.to_numpy(), *inputs["mean_params"]) * annual
        mean = cache["mean"]
    if "market_weights" in inputs:
        ctx.component = "equilibrium"
        mean = p.mean.risk_free_rate + p.mean.risk_aversion * (cov @ inputs["market_weights"])
    if mean is None:
        mean = joint_mean
    if isinstance(p.scenarios, c.Historical):
        scenarios = data.iloc[-p.covariance_lookback :] if p.covariance_lookback else data
    return mean, cov, scenarios, uncertainty


def _direct(assets: pd.Index, w: np.ndarray, limits: _Limits) -> Allocation:
    """A deterministic rule needs no invented return or covariance estimate."""
    limits.check(w)
    return Allocation(
        pd.Series(w, index=assets, name="weight"),
        limits.cash_return if limits.invested == 0 else np.nan,
        0.0 if limits.invested == 0 else np.nan,
        pd.Series(np.nan, index=assets, name="risk_share"),
    )


def _allocate(
    plan: Resolved,
    d: Decision,
    data: pd.DataFrame,
    limits: _Limits,
    annual: int,
    ctx: FitContext,
) -> Allocation:
    p, assets = plan.pipeline, d.assets
    a = p.allocation
    ctx.begin(d)
    ctx.component = c.identifier("allocation", a)
    if not limits.invested:
        return _direct(assets, np.zeros(len(assets)), limits)
    if isinstance(a, c.EqualWeight) and not a.pca:
        return _direct(assets, np.full(len(assets), limits.invested / len(assets)), limits)
    basis = None
    if isinstance(a, c.PCARiskParity) or getattr(a, "pca", False):
        ctx.component = "pca"
        if "basis" not in ctx.fitted:
            ctx.fitted["basis"] = _pca_loadings(data)
        basis = ctx.fitted["basis"]
    mean, cov, scenarios, uncertainty = _forecasts(plan, d, data, basis, annual, ctx)
    budget = d.budget
    rule = getattr(a, "budget", None)
    if isinstance(rule, (RankBudget, ActiveBudget)) or isinstance(a, c.InverseRisk):
        ctx.component = "signal"
        signal = data.to_numpy()
        if p.signal_lookback:
            signal = signal[-p.signal_lookback :]
        if basis is not None:
            signal = signal @ basis.to_numpy()
        if isinstance(rule, RankBudget):
            budget = _rank(signal, rule.method, annual)
        if isinstance(rule, ActiveBudget):
            budget = _project(_scores(signal, "sharpe_rank", annual), *d.bounds)
    elif basis is not None and isinstance(rule, (ClassBudget, FixedBudget)):
        budget = budget @ (basis.to_numpy() ** 2)
    ctx.component = c.identifier("allocation", a)
    if isinstance(a, c.InverseRisk):
        return _inverse(data, signal, a.method, annual, limits, basis)
    if basis is not None:
        v = basis.to_numpy()
        if cov is not None and not plan.factor_covariance:
            cov = v.T @ cov @ v
        if isinstance(a, c.EqualWeight):
            w = np.full(len(assets), limits.invested / len(assets))
            shares, denominator = _shares(w, v, cov, None, None)
            return _allocation(
                _estimate(data, annual),
                w,
                limits=limits,
                loadings=basis,
                factor_risk_shares=pd.Series(shares, index=basis.columns),
                denominator=denominator,
            )
        factors = scenarios.to_numpy() @ v if scenarios is not None else None
        return _pca_fit(
            data, basis, budget, annual, limits, a.fit, covariance=cov, scenarios=factors
        )
    if isinstance(a, c.KurtosisFactorRiskParity):
        if "loadings" in d.inputs:
            model = d.inputs["loadings"]
        elif "factor_returns" in d.inputs:
            model = _ols_loadings(data, d.inputs["factor_returns"])
        else:
            model = _pca_loadings(data, a.n_components)
        return _kfrp(data, model, budget, annual, limits)
    if isinstance(a, c.RiskParity) and a.measure != "volatility":
        return _scenario_rp(scenarios, budget, a.measure, annual, a.fit, limits)
    if isinstance(a, c.MinimumCVaR):
        return _minimum_cvar(scenarios, a.confidence, annual, limits, a.target_return)
    if isinstance(a, c.ScenarioUtility):
        return _scenario_utility(scenarios, a.risk_aversion, annual, limits)
    # Unused coordinates are zero for the linear/variance-only programs.
    # No implicit estimator is run for a missing, unused moment.
    moments = _moments(
        assets,
        np.zeros(len(assets)) if mean is None else mean,
        np.zeros((len(assets), len(assets))) if cov is None else cov,
        annual,
    )
    if isinstance(a, c.RiskParity):
        return _volatility_rp(moments, budget, limits, a.fit)
    if isinstance(a, c.HierarchicalRiskParity):
        return _hrp(moments, limits)
    if isinstance(a, c.MaximumDiversification):
        return _ratio(moments, np.sqrt(cov.diagonal()), limits)
    if isinstance(a, c.MinimumTrackingError):
        return _tracking_error(moments, d.inputs["tracking"], limits)
    if isinstance(a, c.EfficientFrontier):
        frontier = _frontier(moments, a.points, limits)
        return frontier[0] if len(frontier) == 1 else frontier[a.point]
    objective = {
        c.MinimumVariance: "min_variance",
        c.MaximumReturn: "max_return",
        c.MaximumSharpe: "max_sharpe",
        c.QuadraticUtility: "utility",
    }[type(a)]
    options = dict(vars(a))
    if "mean_uncertainty" in options:
        options["mean_uncertainty"] = uncertainty
    return _mean_variance(moments, objective, limits, **options)


def notebook_allocation(
    returns: pd.DataFrame,
    method: str,
    *,
    pca: bool = False,
    periods_per_year: int = 252,
    asset_classes=None,
    constraints: Constraints | None = None,
    lower: float | None = None,
    upper: float | None = None,
    signal_lookback: int | None = None,
    covariance_lookback: int | None = None,
) -> Allocation:
    """Run a named notebook rule on one historical window without simulation."""
    data = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    limits = constraints or Constraints()
    if asset_classes is not None and limits.asset_classes is not None:
        raise ValueError("supply asset_classes once")
    classes = limits.asset_classes if asset_classes is None else asset_classes
    if classes is not None:
        _check_classes(classes, data.columns)
    config = replace(limits, asset_classes=None, cash_weight=0.0, cash_rate=0.0, previous=None)
    pipeline = c.notebook_pipeline(
        method,
        pca=pca,
        lower=lower,
        upper=upper,
        signal_lookback=signal_lookback,
        covariance_lookback=covariance_lookback,
        constraints=config,
        cash=c.FixedCash(limits.cash_weight, limits.cash_rate),
    )
    plan = _resolve(pipeline)
    window = Window(len(data) - 1, len(data), 0, len(data), np.arange(len(data.columns)))
    d = _prepare_decision(plan, window, data.index, data.columns, classes)
    mandate = replace(d.limits, previous=_previous(limits, data.columns))
    result = _allocate(plan, d, data, mandate, annual, FitContext())
    if d.bounds is not None:
        result.diagnostics.update(
            budget_lower=d.bounds[0], budget_upper=d.bounds[1], count=len(d.assets)
        )
    return result
