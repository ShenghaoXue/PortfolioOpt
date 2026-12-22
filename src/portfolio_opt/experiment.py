"""Public experiment plan and one-time, shared preparation of all decisions."""

import hashlib
import json
import re
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ._validation import Vector, align, integer, scalar
from .budgets import ClassBudget
from .components import EqualWeight, Fixed, Pipeline, Rolling
from .configuration import from_config, plan_config
from .constraints import _check_classes
from .market import Market, _calendar, _market, _prepare_exits, _source_token, _windows
from .pipeline import Decision, Resolved, _date_dependent, _prepare_decision, _resolve

BASELINE = "benchmark/equal_weight"


def _name(value: str) -> None:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[\w-][\w. -]*", value)
        or value.endswith((".", " "))
    ):
        raise ValueError(f"invalid experiment or pipeline name {value!r}")


@dataclass(frozen=True)
class PreparedPipeline:
    plan: Resolved
    decisions: tuple[Decision, ...]
    initial_values: np.ndarray
    initial_quantities: np.ndarray
    initial_cash: float
    skipped: str | None = None


@dataclass(frozen=True)
class PreparedExperiment:
    market: Market
    pipelines: dict[str, PreparedPipeline]
    warnings: list[dict]
    skipped_components: list[dict]
    config: dict

    @property
    def skipped(self) -> dict[str, str]:
        return {k: v.skipped for k, v in self.pipelines.items() if v.skipped is not None}


class _Issues:
    """Consolidate repeated input problems before warning any consumer."""

    def __init__(self):
        self.groups = {}

    def add(self, issue, name, detail, date=None, assets=()):
        group = self.groups.setdefault(
            issue, dict(pipelines=set(), dates=set(), assets=set(), details={})
        )
        group["pipelines"].add(name)
        if date is not None:
            group["dates"].add(str(date.date()))
        group["assets"].update(assets)
        group["details"].setdefault(detail, None)

    def emit(self) -> list[dict]:
        result = []
        for issue, parts in self.groups.items():
            row = {"issue": issue, **{k: sorted(v) for k, v in parts.items()}}
            text = f"{issue} for {', '.join(row['pipelines'])}. " + " | ".join(row["details"])
            if row["dates"]:
                text += f" Dates {', '.join(row['dates'][:6])}"
                if len(row["dates"]) > 6:
                    text += f" and {len(row['dates']) - 6} more"
            if row["assets"]:
                text += f" Assets {', '.join(row['assets'][:10])}"
                if len(row["assets"]) > 10:
                    text += f" and {len(row['assets']) - 10} more"
            warnings.warn(text, UserWarning, stacklevel=4)
            result.append(row)
        return result


def _category(text: str) -> str:
    for word, name in [
        ("eligible assets", "eligible asset count"),
        ("risk budget bounds", "risk budget bounds"),
        ("empty class", "empty asset class"),
        ("class totals", "infeasible class totals"),
        ("class label", "asset class labels"),
        ("asset_classes", "asset class labels"),
        ("Cash weight", "cash bounds"),
        ("PCA", "PCA dimensions"),
        ("training", "training sample"),
        ("snapshot", "as-of coverage"),
        ("holdings", "initial holdings"),
    ]:
        if word in text:
            return name
    return "required mathematical input"


def _initial(study, market: Market) -> tuple[np.ndarray, float]:
    holdings = study.initial_holdings
    initial = (
        np.zeros(len(market.assets))
        if holdings is None
        else align(holdings, market.assets, "initial holdings", fill=0)
    )
    cash = study.initial_cash
    if cash is None:
        cash = 1.0 if holdings is None else 0.0
    cash = scalar(cash, "initial_cash", minimum=0)
    if (initial < 0).any() or (initial.sum() == 0 and cash == 0):
        raise ValueError("initial holdings and cash must be nonnegative with positive total value")
    return initial, cash


def _opening_values(market: Market, initial: np.ndarray, cutoff: int) -> np.ndarray:
    if market.kind == "returns" or not initial.any():
        return initial
    positions = np.flatnonzero(initial)
    levels = market.data.iloc[: cutoff + 1, positions].ffill().iloc[-1]
    if levels.isna().any():
        raise ValueError(
            f"initial holdings have no valuation for {list(levels[levels.isna()].index)}"
        )
    values = initial.copy()
    values[positions] *= levels.to_numpy()
    return values


def _prepare(study, source, kind: str) -> PreparedExperiment:
    _name(study.name)
    if not study.pipelines:
        raise ValueError("an experiment requires at least one pipeline")
    integer(study.periods_per_year, "periods_per_year")
    if study.sharpe_rate is not None:
        scalar(study.sharpe_rate, "sharpe_rate")
    for label in ("buy_bps", "sell_bps"):
        rate = scalar(getattr(study, label), label, minimum=0)
        if label == "sell_bps" and rate >= 10000:
            raise ValueError("sell_bps must be less than 10000")
    names = set()
    plans = {}
    for p in study.pipelines:
        plan = _resolve(p)
        _name(p.name)
        if p.name.casefold() in names:
            raise ValueError(f"duplicate pipeline name {p.name!r}")
        names.add(p.name.casefold())
        plans[p.name] = plan
    plans[BASELINE] = _resolve(Pipeline("equal_weight", EqualWeight()))
    market = _market(source, kind)
    dates, assets = market.dates, market.assets
    executions = _calendar(dates, study.rebalance, study.rebalance_timing, study.execution_lag)
    initial, cash = _initial(study, market)
    _prepare_exits(market, executions, initial)
    issues = _Issues()
    class_error = None
    if study.asset_classes is not None:
        try:
            _check_classes(study.asset_classes, assets)
        except ValueError as exc:
            class_error = str(exc)
    missing = ~market.observed
    if missing.any():
        missing_assets = assets[missing.any(axis=0)].tolist()
        affected = dates[missing.any(axis=1)]
        detail = f"{int(missing.sum())} missing of {missing.size} observations. Using the gap and exit rules"
        for name in plans:
            issues.add(
                "missing market observations",
                name,
                detail,
                assets=missing_assets,
            )
        issues.groups["missing market observations"]["dates"].update(
            str(d.date()) for d in affected
        )
    schedules = {}
    prepared = {}
    unused = []
    opening = {}
    for name, plan in plans.items():
        p = plan.pipeline
        for key in plan.unused:
            reason = "cash-only target" if p.cash.weight == 1 else "output not consumed"
            unused.append({"pipeline": name, "component": key, "reason": reason})
            issues.add(f"unused {key}", name, reason)
        uses_classes = bool(set(p.constraints.class_bounds) - {"Cash"}) or (
            p.cash.weight < 1 and isinstance(getattr(p.allocation, "budget", None), ClassBudget)
        )
        if class_error and uses_classes:
            issues.add("asset class labels", name, class_error)
        failure = class_error if uses_classes else None
        # Complete rolling windows are shared with the benchmark. A strategy
        # backed entirely by supplied forecasts can admit new names after a fixed sample.
        cash_only = p.cash.weight == 1
        history = not cash_only and (
            isinstance(study.training, Rolling)
            or plan.historical
            or isinstance(p.allocation, EqualWeight)
        )
        training = study.training
        if isinstance(training, Rolling):
            length = max(training.observations, p.signal_lookback or 0, p.covariance_lookback or 0)
            training = Rolling(length)
        key = training, history, cash_only
        if key not in schedules:
            schedules[key] = _windows(
                market,
                executions,
                study.execution_lag,
                training,
                require_history=history,
                cash_only=cash_only,
            )
        windows = schedules[key]
        decisions = []
        values = initial
        if not windows:
            failure = "no scheduled execution after training and execution lag"
            issues.add("training sample", name, failure)
        elif failure is None:
            if windows[0].cutoff not in opening:
                try:
                    opening[windows[0].cutoff] = _opening_values(market, initial, windows[0].cutoff)
                except ValueError as exc:
                    failure = str(exc)
                    issues.add("initial holdings", name, failure, dates[windows[0].cutoff])
            values = opening.get(windows[0].cutoff, initial)
            static = not _date_dependent(p)
            for window in windows:
                # Every cutoff has its own schedule. Identical universes can
                # share aligned static budgets, limits and supplied matrices.
                if (
                    static
                    and decisions
                    and decisions[-1].window.length == window.length
                    and np.array_equal(decisions[-1].window.indices, window.indices)
                ):
                    decisions.append(replace(decisions[-1], window=window))
                    continue
                try:
                    decisions.append(
                        _prepare_decision(
                            plan,
                            window,
                            dates,
                            assets,
                            study.asset_classes if uses_classes else None,
                        )
                    )
                except (ValueError, KeyError, TypeError) as exc:
                    detail = str(exc)
                    failure = failure or f"{dates[window.execution].date()} {detail}"
                    excluded = assets.difference(assets.take(window.indices)).tolist()
                    issues.add(_category(detail), name, detail, dates[window.execution], excluded)
        prepared[name] = PreparedPipeline(plan, tuple(decisions), values, initial, cash, failure)
    if class_error and "asset class labels" not in issues.groups:
        issues.add("asset class labels", "market metadata", class_error)
    return PreparedExperiment(
        market, prepared, issues.emit(), unused, plan_config(study, market.fingerprint)
    )


@dataclass
class Experiment:
    """An experiment is mutable. Revalidate automatically after plan or data changes."""

    name: str
    pipelines: Sequence[Pipeline]
    prices: pd.DataFrame | str | Path | None = None
    returns: pd.DataFrame | str | Path | None = None
    asset_classes: Mapping[str, str] | None = None
    training: Rolling | Fixed = field(default_factory=lambda: Rolling(252))
    rebalance: str = "monthly"
    rebalance_timing: str = "next_period_start"
    execution_lag: int = 1
    periods_per_year: int = 252
    buy_bps: float = 0.0
    sell_bps: float = 0.0
    initial_holdings: Vector | None = None
    initial_cash: float | None = None
    sharpe_rate: float | None = None
    output_dir: str | Path = "outputs"
    _cache: PreparedExperiment | None = field(default=None, init=False, repr=False)
    _signature: str | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_config(cls, config, **overrides) -> "Experiment":
        return from_config(config, **overrides)

    def validate(self) -> PreparedExperiment:
        if (self.prices is None) == (self.returns is None):
            raise ValueError("supply exactly one of prices or returns")
        kind = "prices" if self.prices is not None else "returns"
        source = getattr(self, kind)
        token = _source_token(source)
        serialized = json.dumps(plan_config(self, cache_key=True), sort_keys=True, allow_nan=False)
        signature = hashlib.sha256((serialized + token).encode()).hexdigest()
        if self._cache is None or self._signature != signature:
            prepared = _prepare(self, source, kind)
            self._cache, self._signature = prepared, signature
        return self._cache

    def to_config(self) -> dict:
        """Return the resolved, replayable plan including component defaults."""
        return deepcopy(self.validate().config)

    def run(self, *, save: bool = True):
        from .reporting import run_experiment

        return run_experiment(self, self.validate(), save=save)
