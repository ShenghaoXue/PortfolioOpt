"""One chronological close-to-close ledger for pipelines, targets and the benchmark."""

import warnings
from dataclasses import dataclass
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd

from ._validation import OptimizationError, Vector, integer, observations
from .components import EqualWeight, Pipeline, Rolling
from .configuration import pipeline_config
from .constraints import TOL, _Limits
from .dispatch import FitContext, _allocate
from .experiment import (
    Experiment,
    PreparedPipeline,
    _initial,
    _opening_values,
)
from .market import Market, Window, _market, _prepare_exits, _shortened
from .pipeline import Decision, _resolve
from .result import StrategyResult, _Recorder

BacktestResult = StrategyResult


@dataclass(frozen=True)
class _Target:
    cutoff: int
    weights: np.ndarray
    cash_weight: float
    planned: float


@dataclass
class _Account:
    values: np.ndarray
    quantity: np.ndarray
    cash: float
    gross: float
    peak: float
    strategic: bool = False

    @property
    def wealth(self):
        return fsum(self.values) + self.cash


def _settle(
    values: np.ndarray,
    wealth: float,
    target: np.ndarray,
    buy: float,
    sell: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve W_post + fees(W_post * target - marked) = W_pre.

    The left side is continuous piecewise linear and strictly increasing.
    Recompute its active buy/sell sets until they agree with the root.
    """
    after = wealth
    low, high = 0.0, wealth
    for _ in range(80):
        delta = after * target - values
        costs = np.where(delta > 0, buy * delta, -sell * delta)
        error = after + costs.sum() - wealth
        if abs(error) <= wealth * 2e-15:
            break
        if error > 0:
            high = after
        else:
            low = after
        slope = 1.0 + np.where(delta > 0, buy * target, -sell * target).sum()
        candidate = after - error / slope
        after = candidate if low < candidate < high else (low + high) / 2
    else:
        raise OptimizationError("fee-adjusted settlement did not converge")
    # Equal weights can differ by a few ulps after a mark. A mandatory exit
    # (target exactly zero) must still sell its entire position.
    dust = np.abs(delta) <= 8 * np.finfo(float).eps * np.maximum(values, after * target)
    delta[dust] = 0
    costs[dust] = 0
    return delta, costs, float(after)


def _execution(
    market: Market,
    t: int,
    account: _Account,
    target: _Target,
    buy_rate: float,
    sell_rate: float,
    records: _Recorder,
) -> tuple[float, float, float, float]:
    wealth = account.wealth
    delta, costs, after = _settle(account.values, wealth, target.weights, buy_rate, sell_rate)
    sell = np.flatnonzero(delta < 0)
    buy = np.flatnonzero(delta > 0)
    idx = np.concatenate((sell, buy))
    sales = float(-delta[sell].sum())
    purchases = float(delta[buy].sum())
    fees = float(costs.sum())
    actual = (sales + purchases) / (2 * wealth)
    date, decision_date = market.dates[t], market.dates[target.cutoff]
    if idx.size:
        sources = np.full(len(market.assets), t, dtype=int)
        if t in market.exits:
            exits = market.exits[t]
            sources[exits.assets] = exits.sources
        # A negative source denotes the initial marked value supplied for
        # a return series with no observations anywhere in the panel.
        source = np.where(sources[idx] < 0, target.cutoff, sources[idx])
        reason = np.where(source == t, "observed", np.where(source > t, "suspension", "delisting"))
        obs = market.data.to_numpy()[source, idx]
        if market.kind == "prices":
            prices = obs
        else:
            # A new returns-based position starts with a unit price of one.
            prices = np.divide(
                account.values[idx],
                account.quantity[idx],
                out=np.ones(len(idx)),
                where=account.quantity[idx] > 0,
            )
        quantity = delta[idx] / prices
        trade = dict(
            date=date,
            decision_date=decision_date,
            asset=market.assets.take(idx),
            side=np.where(delta[idx] > 0, "buy", "sell"),
            quantity=np.abs(quantity),
            gross=np.abs(delta[idx]),
        )
        records.add("orders", **trade)
        records.add(
            "fills",
            **trade,
            source_date=market.dates.take(source),
            reason=reason,
            observation=obs,
            price=prices,
            fee=costs[idx],
            cash_flow=-delta[idx] - costs[idx],
        )
        account.quantity[idx] += quantity
    account.quantity[target.weights == 0] = 0
    account.cash += sales - purchases - fees
    intended_cash = target.cash_weight * after
    if account.cash < -wealth * 1e-10 or abs(account.cash - intended_cash) > wealth * 1e-10:
        raise OptimizationError("cash reconciliation failed after settlement")
    account.cash = intended_cash
    account.values = target.weights * after
    account.strategic = True
    records.add(
        "turnover",
        date=date,
        decision_date=decision_date,
        pre_trade_wealth=wealth,
        planned=target.planned,
        actual=actual,
        purchases=purchases,
        sales=sales,
        fees=fees,
    )
    return sales, purchases, fees, actual


def _record_fit(records, market, d, result, ctx):
    diag = result.diagnostics
    date = market.dates[d.window.cutoff]
    execution = market.dates[d.window.execution]
    gap = diag.get("max_budget_error")
    residual = diag.get("idiosyncratic_risk_share")
    denominator = diag.get("denominator")
    if denominator is None and np.isfinite(result.volatility):
        denominator = result.volatility**2
    if "factor_risk_shares" in diag:
        shares = diag["factor_risk_shares"]
        targets = diag.get("factor_budgets")
        coordinate = "factor"
    else:
        shares = diag.get("risk_shares", result.risk_contributions)
        targets = diag.get("budgets")
        coordinate = "asset"
    if len(shares) and not shares.isna().all():
        records.add(
            "risk_contributions",
            date=date,
            execution_date=execution,
            coordinate=coordinate,
            label=shares.index,
            target=targets.to_numpy() if targets is not None else np.nan,
            realized=shares.to_numpy(),
            denominator=denominator,
            max_budget_error=gap,
            residual=residual,
        )
    miss = gap is not None and gap > TOL
    records.add(
        "diagnostics",
        date=date,
        execution_date=execution,
        component=ctx.component,
        status="approximate" if miss else "success",
        eligible_count=len(d.assets),
        budget_lower=d.bounds[0] if d.bounds else None,
        budget_upper=d.bounds[1] if d.bounds else None,
        max_budget_error=gap,
        denominator=denominator,
        residual=residual,
        shrinkage_intensity=ctx.diagnostics.get("shrinkage_intensity"),
        seed=ctx.diagnostics.get("seed"),
        check="risk budget" if miss else "",
        message=f"maximum absolute risk share error {gap:.10g}" if miss else "",
    )
    if "convergence" in ctx.diagnostics:
        table = ctx.diagnostics["convergence"]
        records.add(
            "diagnostics",
            date=date,
            execution_date=execution,
            component="bayesian",
            status="diagnostic",
            parameter=table.index,
            seed=ctx.diagnostics["seed"],
            **{key: table[key].to_numpy() for key in table},
        )


def _decide(
    market: Market,
    prepared: PreparedPipeline,
    d: Decision,
    account: _Account,
    annual: int,
    records: _Recorder,
    ctx: FitContext,
    explicit: np.ndarray | None,
) -> _Target:
    w = d.window
    current = account.values / account.wealth
    weights = np.zeros_like(current)
    if explicit is not None:
        weights[:] = explicit
        cash_weight = max(0.0, 1.0 - float(weights.sum()))
        if cash_weight < 8 * np.finfo(float).eps:
            cash_weight = 0.0
    else:
        cash_weight = prepared.plan.pipeline.cash.weight
        limits = d.limits.at_decision(
            current, w.indices, d is prepared.decisions[0] and not account.strategic
        )
        if prepared.plan.historical:
            sample = market.returns.iloc[w.start : w.stop, w.indices]
        else:
            sample = None
        result = _allocate(prepared.plan, d, sample, limits, annual, ctx)
        _record_fit(records, market, d, result, ctx)
        error = result.diagnostics.get("max_budget_error")
        cap = prepared.plan.pipeline.max_budget_error
        if error is not None and cap is not None and error > cap:
            raise OptimizationError(
                f"maximum budget error {error:.12g} exceeds requested {cap:g}",
                check="max_budget_error",
                solver_status="approximate",
            )
        weights[w.indices] = result.weights.to_numpy()
    planned = float(np.abs(weights - current).sum() / 2)
    eligible = np.zeros(len(weights), dtype=bool)
    eligible[w.indices] = True
    idx = np.flatnonzero(eligible | (current > 0))
    if not idx.size:
        # Preserve a cash-only decision even when there are no eligible names.
        idx = np.arange(len(weights))
    records.add(
        "target_weights",
        date=market.dates[w.cutoff],
        execution_date=market.dates[w.execution],
        asset=market.assets.take(idx),
        weight=weights[idx],
        cash_weight=cash_weight,
        eligible=eligible[idx],
    )
    return _Target(w.cutoff, weights, cash_weight, planned)


def _record_close(
    market,
    t,
    account,
    records,
    initial,
    before,
    marked,
    opening_cash,
    interest,
    sales,
    purchases,
    fees,
    turnover,
):
    date = market.dates[t]
    net = account.wealth
    account.gross *= marked / before
    account.peak = max(account.peak, net)
    records.add(
        "returns",
        date=date,
        gross_return=marked / before - 1,
        net_return=net / before - 1,
        gross_wealth=account.gross,
        net_wealth=net,
        gross_nav=account.gross / initial,
        net_nav=net / initial,
        drawdown=net / account.peak - 1,
        fees=fees,
        turnover=turnover,
        trade_executed=bool(sales or purchases),
    )
    records.add(
        "cash",
        date=date,
        opening_cash=opening_cash,
        interest=interest,
        sales=sales,
        purchases=purchases,
        fees=fees,
        closing_cash=account.cash,
        weight=account.cash / net if net else np.nan,
    )
    idx = np.flatnonzero(account.values > 0)
    if len(idx):
        value = account.values[idx]
        quantity = account.quantity[idx]
        records.add(
            "holdings",
            date=date,
            asset=market.assets.take(idx),
            quantity=quantity,
            price=value / quantity,
            value=value,
            weight=value / net,
        )


def _simulate(
    market: Market,
    prepared: PreparedPipeline,
    study: Experiment,
    path: Path | None = None,
    explicit: dict[int, np.ndarray] | None = None,
) -> StrategyResult:
    """Mark and fill at a close first, then make decisions for subsequent closes."""
    records = _Recorder(path)
    p = prepared.plan.pipeline
    config = pipeline_config(p)
    annual = study.periods_per_year
    rate = p.cash.annual_rate if study.sharpe_rate is None else study.sharpe_rate
    if prepared.skipped is not None:
        records.add("diagnostics", component="input", status="skipped", message=prepared.skipped)
        return StrategyResult(
            p.name,
            "skipped",
            records.finish(),
            config,
            {"reason": prepared.skipped},
            periods_per_year=annual,
            sharpe_rate=rate,
        )
    cash_rate = np.expm1(np.log1p(p.cash.annual_rate) / annual)
    buy, sell = study.buy_bps / 10000, study.sell_bps / 10000
    initial = fsum(prepared.initial_values) + prepared.initial_cash
    account = _Account(
        prepared.initial_values.copy(),
        prepared.initial_quantities.copy(),
        prepared.initial_cash,
        initial,
        initial,
        bool(prepared.initial_values.any()),
    )
    schedule = {d.window.cutoff: d for d in prepared.decisions}
    start = prepared.decisions[0].window.cutoff
    pending = {}
    ctx = FitContext()
    failure = last_execution = None
    status = "success"
    for t in range(start, len(market.dates)):
        ctx.component = "execution"
        try:
            if t > start:
                before = account.wealth
                opening_cash = account.cash
                interest = opening_cash * cash_rate if account.strategic else 0.0
                account.cash += interest
                account.values *= 1 + market.valuation_returns[t]
                if t in pending and t in market.exits:
                    marks = market.exits[t]
                    account.values[marks.assets] *= 1 + marks.moves
                account.quantity[account.values == 0] = 0.0
                marked = account.wealth
                if not np.isfinite(marked) or marked < 0:
                    raise OptimizationError("nonfinite or negative portfolio value")
                sales = purchases = fees = turnover = 0.0
                if t in pending and marked > 0:
                    sales, purchases, fees, turnover = _execution(
                        market, t, account, pending.pop(t), buy, sell, records
                    )
                    last_execution = t
                if account.strategic or marked == 0:
                    _record_close(
                        market,
                        t,
                        account,
                        records,
                        initial,
                        before,
                        marked,
                        opening_cash,
                        interest,
                        sales,
                        purchases,
                        fees,
                        turnover,
                    )
                if account.wealth == 0:
                    status = "ruin"
                    failure = dict(
                        date=str(market.dates[t].date()),
                        component="execution",
                        strategy=p.name,
                        check="wealth",
                        status=status,
                        message="complete loss",
                    )
                    records.add(
                        "diagnostics",
                        date=market.dates[t],
                        status=status,
                        component="execution",
                        check="wealth",
                        message="complete loss",
                    )
                    break
            if t in schedule:
                d = schedule[t]
                pending[d.window.execution] = _decide(
                    market,
                    prepared,
                    d,
                    account,
                    annual,
                    records,
                    ctx,
                    None if explicit is None else explicit[t],
                )
        except (
            ArithmeticError,
            MemoryError,
            RuntimeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as exc:
            status = "failed"
            message = str(exc) or type(exc).__name__
            date = market.dates[t]
            warning = f"{p.name} failed at {ctx.component} on {date.date()}. {message}"
            failure = dict(
                strategy=p.name,
                component=ctx.component,
                date=str(date.date()),
                status=status,
                solver_status=getattr(exc, "solver_status", None),
                check=getattr(exc, "check", type(exc).__name__),
                message=message,
                warning=warning,
            )
            records.add(
                "diagnostics",
                date=date,
                component=ctx.component,
                status=status,
                solver_status=failure["solver_status"],
                check=failure["check"],
                message=message,
            )
            warnings.warn(warning, RuntimeWarning, stacklevel=2)
            break
    shortened = (
        last_execution is not None
        and explicit is None
        and status == "success"
        and _shortened(market.dates, last_execution, study.rebalance, study.rebalance_timing)
    )
    return StrategyResult(
        p.name, status, records.finish(), config, failure, bool(shortened), annual, rate
    )


def backtest(
    returns: pd.DataFrame | None = None,
    targets: pd.DataFrame | None = None,
    *,
    prices: pd.DataFrame | None = None,
    execution_lag: int = 1,
    buy_bps: float = 0.0,
    sell_bps: float = 0.0,
    initial_holdings: Vector | None = None,
    initial_cash: float | None = None,
    annual_rate: float = 0.0,
    periods_per_year: int = 252,
) -> BacktestResult:
    """Apply labeled decision-date noncash targets. Any remainder is strategic cash.

    Opening holdings at the first cutoff are fractional shares for prices or
    marked amounts for returns. With no holdings, initial_cash defaults to one.
    """
    from ._validation import scalar
    from .components import FixedCash

    if (returns is None) == (prices is None):
        raise ValueError("supply exactly one of prices or returns")
    lag = integer(execution_lag, "execution_lag")
    integer(periods_per_year, "periods_per_year")
    scalar(buy_bps, "buy_bps", minimum=0)
    if scalar(sell_bps, "sell_bps", minimum=0) >= 10000:
        raise ValueError("sell_bps must be less than 10000")
    market = _market(returns, "returns") if prices is None else _market(prices, "prices")
    signals = observations(targets, min_rows=1)
    if set(signals.columns) != set(market.assets):
        raise ValueError("target columns must match assets")
    signals = signals.loc[:, market.assets]
    values = signals.to_numpy()
    if (values < 0).any() or (values.sum(axis=1) > 1 + 1e-12).any():
        raise ValueError("targets must be nonnegative and sum to at most one")
    cutoffs = market.dates.get_indexer(signals.index)
    executions = cutoffs + lag
    if (cutoffs < 0).any() or executions[-1] >= len(market.dates):
        raise ValueError("each decision and execution must be in the market calendar")
    if ((values > 0) & ~market.observed[executions]).any():
        raise ValueError("cannot open or retain an unobserved position")
    pipe = Pipeline("targets", EqualWeight(), cash=FixedCash(0.0, annual_rate))
    study = Experiment(
        "targets",
        [pipe],
        prices=prices,
        returns=returns,
        initial_holdings=initial_holdings,
        initial_cash=initial_cash,
        periods_per_year=periods_per_year,
        buy_bps=buy_bps,
        sell_bps=sell_bps,
    )
    initial, cash = _initial(study, market)
    _prepare_exits(market, executions, initial)
    opening = _opening_values(market, initial, cutoffs[0])
    decisions = tuple(
        Decision(
            Window(i, i + lag, 0, i + 1, np.flatnonzero(market.observed[i + lag])),
            market.assets,
            _Limits(),
        )
        for i in cutoffs
    )
    prepared = PreparedPipeline(_resolve(pipe), decisions, opening, initial, cash)
    return _simulate(market, prepared, study, explicit=dict(zip(cutoffs, values, strict=True)))


def walk_forward(
    returns: pd.DataFrame,
    pipeline: Pipeline,
    *,
    lookback: int = 252,
    **settings,
) -> StrategyResult:
    """Run one built-in rolling pipeline in memory using the experiment engine."""
    study = Experiment(
        "walk_forward", [pipeline], returns=returns, training=Rolling(lookback), **settings
    )
    return study.run(save=False).strategies[pipeline.name]
