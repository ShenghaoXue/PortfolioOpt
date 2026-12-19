"""Rolling estimation and close-to-close accounting with explicit execution timing."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ._validation import Vector, integer, observations, scalar, weights
from .result import Allocation

Frequency = int | Literal["monthly", "quarterly", "yearly"]
Strategy = Callable[[pd.DataFrame], Allocation | Vector]


@dataclass(frozen=True)
class BacktestResult:
    """Signals, close-of-day trades, start-of-period holdings and realized performance."""

    daily: pd.DataFrame
    held_weights: pd.DataFrame
    targets: pd.DataFrame
    trades: pd.DataFrame

    def metrics(self, *, periods_per_year: int = 252, risk_free_rate: float = 0.0) -> pd.Series:
        """Performance over invested observations, including the first purchase."""
        annual = integer(periods_per_year, "periods_per_year")
        rf = scalar(risk_free_rate, "risk_free_rate")
        r = self.daily["net_return"]
        years = len(r) / annual
        wealth = self.daily["net_nav"].iloc[-1]
        vol = float(r.std(ddof=1) * np.sqrt(annual))
        return pd.Series(
            {
                "observations": len(r),
                "total_return": wealth - 1,
                "cagr": wealth ** (1 / years) - 1,
                "annual_volatility": vol,
                "sharpe": (annual * r.mean() - rf) / vol if vol > 0 else np.nan,
                "max_drawdown": self.daily["drawdown"].min(),
                "annual_turnover": self.daily["turnover"].sum() / years,
                "sum_cost_rates": self.daily["transaction_cost"].sum(),
            }
        )


def _calendar(index: pd.Index, frequency: Frequency, start: int) -> np.ndarray:
    if not isinstance(frequency, str):
        return np.arange(start, len(index), integer(frequency, "rebalance"))
    codes = {"monthly": "M", "quarterly": "Q", "yearly": "Y"}
    if frequency not in codes:
        raise ValueError(f"unknown rebalance frequency {frequency!r}")
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("calendar rebalancing requires a DatetimeIndex")
    periods = index.tz_localize(None).to_period(codes[frequency])
    ends = np.flatnonzero(~periods.duplicated(keep="last"))
    return ends[ends >= start]


def walk_forward(
    returns: pd.DataFrame,
    strategy: Strategy,
    *,
    lookback: int = 252,
    rebalance: Frequency = "monthly",
    execution_lag: int = 1,
    transaction_cost_bps: float = 2.5,
) -> BacktestResult:
    """Fit on trailing windows through t. Trade at t + lag and earn from t + lag + 1.

    The strategy sees only its history and returns an Allocation, labeled Series
    or mapping of fully invested weights. An integer rebalance interval counts
    observations from the end of the first full window.
    """
    frame = observations(returns)
    window = integer(lookback, "lookback", 2)
    lag = integer(execution_lag, "execution_lag", 0)
    dates = _calendar(frame.index, rebalance, window - 1)
    dates = dates[dates + lag + 1 < len(frame)]
    if len(dates) == 0:
        raise ValueError("no eligible decision after lookback and execution lag")
    values = []
    for t in dates:
        try:
            output = strategy(frame.iloc[t + 1 - window : t + 1].copy())
            allocation = output.weights if isinstance(output, Allocation) else output
            values.append(weights(allocation, frame.columns, "strategy weights"))
        except Exception as exc:
            exc.add_note(f"Decision date {frame.index[t]}")
            raise
    targets = pd.DataFrame(values, index=frame.index[dates], columns=frame.columns)
    return backtest(frame, targets, execution_lag=lag, transaction_cost_bps=transaction_cost_bps)


def backtest(
    returns: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    execution_lag: int = 1,
    transaction_cost_bps: float = 2.5,
) -> BacktestResult:
    """Apply decision-date targets to returns, starting from cash at first execution.

    A row of daily records the return and the fee at the start of that return
    interval. Trades are indexed by the preceding close. Turnover is the sum of
    absolute changes across instruments. The funding cash leg is implicit and free.
    """
    data = observations(returns)
    signals = observations(targets, min_rows=1)
    lag = integer(execution_lag, "execution_lag", 0)
    fee = scalar(transaction_cost_bps, "transaction_cost_bps", minimum=0) / 10_000
    if (data < -1).any().any():
        raise ValueError("realized simple asset returns cannot fall below -100%")
    if set(signals.columns) != set(data.columns):
        raise ValueError("target columns must match return columns")
    signals = signals.loc[:, data.columns]
    if not np.allclose(signals.sum(axis=1), 1, atol=1e-7, rtol=0):
        raise ValueError("target weights must sum to one")
    positions = data.index.get_indexer(signals.index)
    if (positions < 0).any():
        raise ValueError("every decision date must exist in the return index")
    execution = positions + lag
    if execution[-1] + 1 >= len(data):
        raise ValueError("a target has no return period after its execution date")
    start = execution[0] + 1
    dates = data.index[start:]
    trade_lookup = {position + 1: k for k, position in enumerate(execution)}
    r = data.to_numpy()
    desired = signals.to_numpy()
    active = np.zeros(len(data.columns))
    trades = np.zeros_like(desired)
    held = np.empty_like(r[start:])
    turnover = np.zeros(len(dates))
    gross = np.zeros(len(dates))
    for i, t in enumerate(range(start, len(data))):
        if t in trade_lookup:
            k = trade_lookup[t]
            trades[k] = desired[k] - active
            turnover[i] = np.abs(trades[k]).sum()
            active = desired[k]
        held[i] = active
        gross[i] = active @ r[t]
        if gross[i] <= -1 or turnover[i] * fee >= 1:
            raise ValueError(f"nonpositive portfolio wealth at {dates[i]}")
        active = active * (1 + r[t]) / (1 + gross[i])
    cost = fee * turnover
    net = (1 + gross) * (1 - cost) - 1
    nav = np.cumprod(1 + net)
    if not np.isfinite(nav).all() or np.any(nav <= 0):
        raise ValueError("nonfinite or nonpositive wealth path")
    peak = np.maximum.accumulate(np.maximum(nav, 1.0))
    daily = pd.DataFrame(
        {
            "gross_return": gross,
            "net_return": net,
            "net_nav": nav,
            "drawdown": nav / peak - 1,
            "turnover": turnover,
            "transaction_cost": cost,
            "trade_executed": dates.isin(data.index[execution + 1]),
        },
        index=dates,
    )
    return BacktestResult(
        daily=daily,
        held_weights=pd.DataFrame(held, index=dates, columns=data.columns),
        targets=signals,
        trades=pd.DataFrame(trades, index=data.index[execution], columns=data.columns),
    )
