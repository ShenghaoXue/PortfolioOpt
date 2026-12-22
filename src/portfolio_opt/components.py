"""Closed experiment vocabulary. Components are data, never callbacks."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, get_args

import pandas as pd

from ._shrinkage import InverseMethod as NonlinearMethod
from ._shrinkage import LinearMethod
from ._validation import Vector
from .bayesian import Model
from .black_litterman import View
from .budgets import (
    NOTEBOOK_METHODS,
    ActiveBudget,
    Budget,
    ClassBudget,
    EqualBudget,
    FactorBudget,
    FixedBudget,
    InverseMethod,
    RankBudget,
    RankMethod,
)
from .constraints import Constraints


@dataclass(frozen=True)
class Dated:
    """Labeled snapshots keyed by availability date, selected as of the decision."""

    values: Mapping[str, Any]


@dataclass(frozen=True)
class Rolling:
    observations: int


@dataclass(frozen=True)
class Fixed:
    """A fixed sample of returns with inclusive start and end dates."""

    start: str
    end: str


@dataclass(frozen=True)
class FixedCash:
    weight: float = 0.0
    annual_rate: float = 0.0


@dataclass(frozen=True)
class ArithmeticMean:
    """Unweighted arithmetic return."""


@dataclass(frozen=True)
class ExponentialMean:
    half_life: float = 63.0


@dataclass(frozen=True)
class JamesStein:
    """Positive-part shrinkage toward the grand mean."""


@dataclass(frozen=True)
class Equilibrium:
    market_weights: Vector | Dated
    risk_aversion: float = 2.5
    risk_free_rate: float = 0.0


@dataclass(frozen=True)
class SuppliedMean:
    values: Vector | Dated


@dataclass(frozen=True)
class SuppliedCovariance:
    values: pd.DataFrame | Dated


@dataclass(frozen=True)
class SampleCovariance:
    """Unbiased sample covariance."""


@dataclass(frozen=True)
class Diagonal:
    shrinkage: float = 0.05


@dataclass(frozen=True)
class LedoitWolf:
    """Linear shrinkage toward a scaled identity."""


@dataclass(frozen=True)
class OAS:
    """Oracle approximating shrinkage."""


@dataclass(frozen=True)
class EWMA:
    half_life: float = 63.0


@dataclass(frozen=True)
class Shrinkage:
    method: LinearMethod | NonlinearMethod


@dataclass(frozen=True)
class WeightedPCA:
    n_components: int
    theta: float


@dataclass(frozen=True)
class Bayesian:
    model: Model = "hierarchical"
    draws: int = 1000
    warmup: int = 500
    chains: int = 4
    seed: int = 0
    prior_mean: float = 0.0
    mean_strength: float | None = None
    prior_covariance: pd.DataFrame | Dated | None = None
    covariance_strength: float = 3.0
    student_df: float = 6.0
    covariance_output: Literal["predictive", "conditional", "mean_uncertainty"] = "predictive"


@dataclass(frozen=True)
class BlackLitterman:
    market_weights: Vector | Dated | None = None
    views: Mapping[str, View] | Dated = field(default_factory=dict)
    prior: Vector | Dated | None = None
    risk_aversion: float = 2.5
    risk_free_rate: float = 0.0
    tau: float = 0.05
    omega: pd.DataFrame | Dated | None = None
    covariance_output: Literal["predictive", "conditional", "mean_uncertainty"] = "conditional"


@dataclass(frozen=True)
class Historical:
    """Use the training window's one-period returns as scenarios."""


@dataclass(frozen=True)
class Predictive:
    """Use simulated one-period observations from a Bayesian forecast."""


@dataclass(frozen=True)
class SuppliedScenarios:
    values: pd.DataFrame | Dated


@dataclass(frozen=True)
class RiskParity:
    budget: Budget
    measure: Literal["volatility", "downside", "fourth_moment"] = "volatility"
    fit: Literal["log", "shares"] = "log"


@dataclass(frozen=True)
class PCARiskParity:
    budget: Budget
    measure: Literal["volatility", "downside"] = "volatility"
    fit: Literal["shares", "amounts"] = "shares"


@dataclass(frozen=True)
class KurtosisFactorRiskParity:
    budget: Budget
    loadings: pd.DataFrame | Dated | None = None
    n_components: int | None = None
    factor_returns: pd.DataFrame | None = None


@dataclass(frozen=True)
class HierarchicalRiskParity:
    """Original single-linkage HRP with distance profiles."""


@dataclass(frozen=True)
class EqualWeight:
    pca: bool = False


@dataclass(frozen=True)
class InverseRisk:
    method: InverseMethod
    pca: bool = False


@dataclass(frozen=True)
class MinimumVariance:
    target_return: float | None = None
    target_volatility: float | None = None
    l2: float = 0.0
    mean_uncertainty: pd.DataFrame | Dated | Literal["posterior"] | None = None
    uncertainty_radius: float = 1.0


@dataclass(frozen=True)
class MaximumReturn:
    target_return: float | None = None
    target_volatility: float | None = None
    l2: float = 0.0
    mean_uncertainty: pd.DataFrame | Dated | Literal["posterior"] | None = None
    uncertainty_radius: float = 1.0


@dataclass(frozen=True)
class QuadraticUtility:
    risk_aversion: float = 3.0
    target_return: float | None = None
    target_volatility: float | None = None
    l2: float = 0.0
    mean_uncertainty: pd.DataFrame | Dated | Literal["posterior"] | None = None
    uncertainty_radius: float = 1.0


@dataclass(frozen=True)
class MaximumSharpe:
    risk_free_rate: float = 0.0
    target_return: float | None = None
    target_volatility: float | None = None


@dataclass(frozen=True)
class EfficientFrontier:
    point: int
    points: int = 20


@dataclass(frozen=True)
class MaximumDiversification:
    """Maximize weighted volatility divided by portfolio volatility."""


@dataclass(frozen=True)
class MinimumTrackingError:
    """Track equal weights unless explicit target weights are supplied."""

    target: Vector | Dated | None = None


@dataclass(frozen=True)
class MinimumCVaR:
    confidence: float = 0.95
    target_return: float | None = None


@dataclass(frozen=True)
class ScenarioUtility:
    risk_aversion: float = 3.0


@dataclass(frozen=True)
class Pipeline:
    name: str
    allocation: (
        RiskParity
        | PCARiskParity
        | KurtosisFactorRiskParity
        | HierarchicalRiskParity
        | EqualWeight
        | InverseRisk
        | MinimumVariance
        | MaximumReturn
        | QuadraticUtility
        | MaximumSharpe
        | EfficientFrontier
        | MaximumDiversification
        | MinimumTrackingError
        | MinimumCVaR
        | ScenarioUtility
    )
    mean: ArithmeticMean | ExponentialMean | JamesStein | Equilibrium | SuppliedMean | None = None
    covariance: (
        SampleCovariance
        | Diagonal
        | LedoitWolf
        | OAS
        | EWMA
        | Shrinkage
        | SuppliedCovariance
        | None
    ) = None
    forecast: WeightedPCA | Bayesian | BlackLitterman | None = None
    scenarios: Historical | Predictive | SuppliedScenarios | None = None
    cash: FixedCash = field(default_factory=FixedCash)
    constraints: Constraints = field(default_factory=Constraints)
    min_assets: int = 1
    signal_lookback: int | None = None
    covariance_lookback: int | None = None
    max_budget_error: float | None = None


@dataclass(frozen=True)
class ComponentInfo:
    cls: type
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    limits: tuple[str, ...] = ()


_CLASS = ("class_bounds", "max_turnover")
_ALL = (*_CLASS, "max_tracking_error")
_RETURN = ("returns",)
_COV = ("covariance",)
_BOTH = ("mean", "covariance")
_ALLOCATION = ("allocation",)
_TABLE = {
    "training": {"rolling": Rolling, "fixed": Fixed},
    "cash": {"fixed": FixedCash},
    "mean": {
        "arithmetic": ArithmeticMean,
        "ewma": ExponentialMean,
        "james_stein": JamesStein,
        "equilibrium": Equilibrium,
        "supplied": SuppliedMean,
    },
    "covariance": {
        "sample": SampleCovariance,
        "diagonal": Diagonal,
        "ledoit_wolf": LedoitWolf,
        "oas": OAS,
        "ewma": EWMA,
        "supplied": SuppliedCovariance,
        **dict.fromkeys((*get_args(LinearMethod), *get_args(NonlinearMethod)), Shrinkage),
    },
    "forecast": {
        "weighted_pca": WeightedPCA,
        "bayesian": Bayesian,
        "black_litterman": BlackLitterman,
    },
    "scenarios": {
        "historical": Historical,
        "predictive": Predictive,
        "supplied": SuppliedScenarios,
    },
    "budget": {
        "equal": EqualBudget,
        "fixed": FixedBudget,
        "class": ClassBudget,
        "factor": FactorBudget,
        "rank": RankBudget,
        "active": ActiveBudget,
    },
}
_ALLOCATORS = {
    "risk_parity": ComponentInfo(RiskParity, ("covariance", "budget"), _ALLOCATION, _ALL),
    "pca_risk_parity": ComponentInfo(
        PCARiskParity, ("returns", "covariance", "budget"), _ALLOCATION, _CLASS
    ),
    "kurtosis_factor_risk_parity": ComponentInfo(
        KurtosisFactorRiskParity, ("returns", "budget"), _ALLOCATION, _CLASS
    ),
    "hierarchical_risk_parity": ComponentInfo(HierarchicalRiskParity, _COV, _ALLOCATION),
    "equal_weight": ComponentInfo(EqualWeight, ("assets",), _ALLOCATION),
    "inverse_risk": ComponentInfo(InverseRisk, _RETURN, _ALLOCATION),
    "minimum_variance": ComponentInfo(MinimumVariance, _COV, _ALLOCATION, _ALL),
    "maximum_return": ComponentInfo(MaximumReturn, ("mean",), _ALLOCATION, _ALL),
    "utility": ComponentInfo(QuadraticUtility, _BOTH, _ALLOCATION, _ALL),
    "maximum_sharpe": ComponentInfo(MaximumSharpe, _BOTH, _ALLOCATION, _ALL),
    "efficient_frontier": ComponentInfo(EfficientFrontier, _BOTH, _ALLOCATION, _ALL),
    "maximum_diversification": ComponentInfo(MaximumDiversification, _COV, _ALLOCATION, _ALL),
    "minimum_tracking_error": ComponentInfo(MinimumTrackingError, _COV, _ALLOCATION, _ALL),
    "minimum_cvar": ComponentInfo(MinimumCVaR, ("scenarios",), _ALLOCATION, _CLASS),
    "scenario_utility": ComponentInfo(ScenarioUtility, ("scenarios",), _ALLOCATION, _CLASS),
}


def _info(group: str, cls: type) -> ComponentInfo:
    inputs = {
        Equilibrium: ("covariance", "market_weights"),
        BlackLitterman: ("covariance", "prior_or_market_weights"),
        ClassBudget: ("asset_classes",),
        Predictive: ("bayesian",),
        SuppliedMean: ("values",),
        SuppliedCovariance: ("values",),
        SuppliedScenarios: ("values",),
        FixedBudget: ("weights",),
        FactorBudget: ("weights",),
        EqualBudget: ("assets",),
    }.get(cls, () if group in ("cash", "training") else _RETURN)
    outputs = {"forecast": _BOTH, "training": _RETURN}.get(group, (group,))
    if cls is Bayesian:
        outputs = (
            *_BOTH,
            "conditional_covariance",
            "mean_uncertainty",
            "predictive_covariance",
            "scenarios",
        )
    elif cls is BlackLitterman:
        outputs = (*_BOTH, "mean_uncertainty", "predictive_covariance")
    return ComponentInfo(cls, inputs, outputs)


REGISTRY = MappingProxyType(
    {
        **{
            group: MappingProxyType({name: _info(group, cls) for name, cls in entries.items()})
            for group, entries in _TABLE.items()
        },
        "allocation": MappingProxyType(_ALLOCATORS),
    }
)


def identifier(group: str, component: Any) -> str:
    for name, info in REGISTRY[group].items():
        if type(component) is info.cls and (info.cls is not Shrinkage or component.method == name):
            return name
    raise ValueError(f"unknown {group} component {type(component).__name__}")


def allocation_info(pipeline: Pipeline) -> ComponentInfo:
    """Resolve the exact dependencies and limits of a parameterized allocator."""
    a = pipeline.allocation
    spec = REGISTRY["allocation"][identifier("allocation", a)]
    required = list(spec.inputs)
    limits = spec.limits
    if isinstance(a, (RiskParity, PCARiskParity)):
        if a.measure != "volatility":
            required[required.index("covariance")] = "scenarios"
            limits = () if a.fit == "log" else _CLASS
        elif a.fit == "shares":
            limits = _CLASS
    if isinstance(a, (EqualWeight, InverseRisk)) and a.pca:
        if isinstance(a, EqualWeight):
            required.extend(("returns", "covariance"))
        else:
            limits = _CLASS
    if isinstance(a, MinimumVariance) and a.target_return is not None:
        required.append("mean")
    if isinstance(a, MaximumReturn) and (
        a.target_volatility is not None or pipeline.constraints.max_tracking_error is not None
    ):
        required.append("covariance")
    return replace(spec, inputs=tuple(required), limits=limits)


def notebook_pipeline(
    method: str,
    *,
    pca: bool = False,
    name: str | None = None,
    lower: float | None = None,
    upper: float | None = None,
    signal_lookback: int | None = None,
    covariance_lookback: int | None = None,
    constraints: Constraints | None = None,
    cash: FixedCash | None = None,
    max_budget_error: float | None = None,
) -> Pipeline:
    """Expand one of the 18 presets into ordinary components with explicit estimators."""
    if method not in NOTEBOOK_METHODS:
        raise ValueError(f"unknown notebook method {method!r}")
    if (lower is not None or upper is not None) and method != "ARP_STD":
        raise ValueError("active bounds require ARP_STD")
    covariance = None
    scenarios = None
    if method == "equal_weight":
        allocation = EqualWeight(pca=pca)
        if pca:
            covariance = Diagonal()
    elif method in get_args(InverseMethod):
        allocation = InverseRisk(method, pca=pca)
    else:
        if method in get_args(RankMethod):
            budget = RankBudget(method)
        elif method == "ARP_STD":
            budget = ActiveBudget(lower, upper)
        else:
            profile = method.split("_", 2)[-1]
            budget = EqualBudget() if profile == "equal" else ClassBudget(profile)
        downside = method.startswith("RP_DSTD_")
        if downside:
            scenarios = Historical()
        else:
            covariance = Diagonal()
        cls = PCARiskParity if pca else RiskParity
        allocation = cls(budget, measure="downside" if downside else "volatility", fit="shares")
    return Pipeline(
        name or (method + ("_pca" if pca else "")),
        allocation,
        covariance=covariance,
        scenarios=scenarios,
        cash=cash or FixedCash(),
        constraints=constraints or Constraints(),
        signal_lookback=signal_lookback,
        covariance_lookback=covariance_lookback,
        max_budget_error=max_budget_error,
    )
