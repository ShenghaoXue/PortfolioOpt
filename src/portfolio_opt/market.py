"""Prepare trading dates, observable return windows and separate exit marks."""

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ._validation import CSV_OPTIONS, integer, labels
from .estimation import _price_returns


def _read_panel(source: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source
    with Path(source).expanduser().open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    labels(pd.Index(header[1:]))
    return pd.read_csv(Path(source).expanduser(), index_col=0, parse_dates=[0], **CSV_OPTIONS)


def _digest(data: pd.DataFrame) -> str:
    """Hash labels, dates and values in column order, independent of CSV formatting."""
    h = hashlib.sha256()
    if isinstance(data.index, pd.DatetimeIndex):
        h.update(data.index.tz_localize(None).to_numpy(dtype="datetime64[ns]").tobytes())
    else:
        h.update(pd.util.hash_pandas_object(data.index, index=False).values.tobytes())
    h.update(pd.util.hash_pandas_object(data.columns, index=False).values.tobytes())
    values = data.to_numpy(dtype="<f8", na_value=np.nan)
    if values.flags.f_contiguous:
        h.update(values.T)
    else:
        h.update(np.ascontiguousarray(values.T))
    return h.hexdigest()


def _source_token(source: pd.DataFrame | str | Path) -> str:
    if isinstance(source, pd.DataFrame):
        # Include dtypes so a nonnumeric replacement cannot reuse a validated panel.
        return _digest(source) + repr(tuple(map(str, source.dtypes)))
    with Path(source).expanduser().open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class ExitMarks:
    """Sources and moves for absent names that could be held at this close."""

    assets: np.ndarray
    sources: np.ndarray
    moves: np.ndarray


@dataclass(frozen=True)
class Market:
    kind: str
    data: pd.DataFrame
    observed: np.ndarray
    returns: pd.DataFrame
    observed_returns: np.ndarray
    valuation_returns: np.ndarray
    fingerprint: str
    exits: dict[int, ExitMarks] = field(default_factory=dict)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.data.index

    @property
    def assets(self) -> pd.Index:
        return self.data.columns


def _market(source: pd.DataFrame | str | Path, kind: str) -> Market:
    frame = _read_panel(source)
    labels(frame.columns)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(
            "market data needs a DatetimeIndex or a CSV with dates in the first column"
        )
    dates = frame.index.tz_localize(None)
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing or len(dates) < 2:
        raise ValueError("expected at least two unique, increasing trading dates")
    if not dates.normalize().equals(dates):
        raise ValueError("market data must have one date per session, without time of day")
    if any(
        (
            not pd.api.types.is_numeric_dtype(t)
            or pd.api.types.is_bool_dtype(t)
            or pd.api.types.is_complex_dtype(t)
        )
        for t in frame.dtypes
    ):
        raise ValueError("market observations must be numeric")
    values = frame.to_numpy(dtype=float, na_value=np.nan, copy=True)
    observed = ~np.isnan(values)
    if np.isinf(values).any():
        raise ValueError("infinite market observation")
    if kind == "prices" and (values <= 0).any():
        raise ValueError("adjusted closing prices must be positive")
    if kind == "returns" and (values < -1).any():
        raise ValueError("realized simple returns cannot fall below -100%")
    data = pd.DataFrame(values, index=dates, columns=frame.columns)
    returns = _price_returns(data) if kind == "prices" else data
    if kind == "prices" and np.isinf(returns.to_numpy()).any():
        raise ValueError("prices produce nonfinite returns")
    valid = observed if kind == "returns" else ~np.isnan(returns.to_numpy())
    marks = np.where(valid, returns.to_numpy(), 0.0)
    return Market(kind, data, observed, returns, valid, marks, _digest(data))


def _prepare_exits(market: Market, executions: np.ndarray, initial: np.ndarray) -> None:
    """One forward and one reverse pass. Never mutate historical observations."""
    if market.observed.all():
        return
    positions = set(executions)
    previous = np.full(len(market.assets), -1, dtype=int)
    # A user-supplied opening value needs no preceding return or starting price.
    has_opening_mark = (initial > 0) & (market.kind == "returns")
    absent = {}
    for i, observed in enumerate(market.observed):
        previous[observed] = i
        if i in positions:
            idx = np.flatnonzero(~observed & ((previous >= 0) | has_opening_mark))
            if idx.size:
                absent[i] = (idx, previous[idx])
    following = np.full_like(previous, -1)
    for i in reversed(range(len(market.dates))):
        following[market.observed[i]] = i
        if i in absent:
            idx, last = absent[i]
            later = following[idx]
            sources = np.where(later >= 0, later, last)
            moves = np.zeros(len(idx))
            take = later >= 0
            moves[take] = market.valuation_returns[later[take], idx[take]]
            market.exits[i] = ExitMarks(idx, sources, moves)


def _periods(dates: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    if frequency == "daily":
        return np.arange(len(dates))
    if frequency == "monthly":
        return dates.to_period("M").asi8
    if frequency in ("weekly", "biweekly"):
        weeks = (dates - pd.Timestamp("1970-01-05")).days.to_numpy() // 7
        return weeks if frequency == "weekly" else weeks // 2
    raise ValueError("rebalance must be daily, weekly, biweekly or monthly")


def _calendar(dates: pd.DatetimeIndex, frequency: str, timing: str, lag: int) -> np.ndarray:
    """Choose actual execution closes first, then count back in observed sessions."""
    integer(lag, "execution_lag")
    if timing not in ("period_end", "next_period_start"):
        raise ValueError("rebalance_timing must be period_end or next_period_start")
    periods = _periods(dates, frequency)
    changes = np.flatnonzero(np.diff(periods)) + 1
    if timing == "next_period_start":
        executions = changes
    else:
        executions = changes - 1
        # Never manufacture a period end at a truncated data boundary.
        next_business_day = dates[-1] + pd.offsets.BDay()
        if (
            frequency == "daily"
            or _periods(pd.DatetimeIndex([next_business_day]), frequency)[0] != periods[-1]
        ):
            executions = np.append(executions, len(dates) - 1)
    return executions[executions >= lag]


def _shortened(dates: pd.DatetimeIndex, execution: int, frequency: str, timing: str) -> bool:
    if frequency == "daily":
        return execution == len(dates) - 1
    periods = _periods(
        pd.DatetimeIndex([dates[execution], dates[-1], dates[-1] + pd.offsets.BDay()]), frequency
    )
    if timing == "period_end":
        return periods[1] == periods[0] or periods[2] == periods[1]
    return periods[1] == periods[0]


@dataclass(frozen=True)
class Window:
    cutoff: int
    execution: int
    start: int
    stop: int
    indices: np.ndarray

    @property
    def length(self) -> int:
        return self.stop - self.start


def _windows(
    market: Market,
    executions: np.ndarray,
    lag: int,
    training,
    *,
    require_history: bool = True,
    cash_only: bool = False,
) -> tuple[Window, ...]:
    from .components import Fixed, Rolling

    if type(training) is Rolling:
        size = integer(training.observations, "training observations")
        first = int(market.kind == "prices") + size - 1
    elif type(training) is Fixed:
        if pd.Timestamp(training.start) > pd.Timestamp(training.end):
            raise ValueError("fixed training start must precede or equal its end")
        start = max(
            int(market.kind == "prices"), market.dates.searchsorted(pd.Timestamp(training.start))
        )
        stop = market.dates.searchsorted(pd.Timestamp(training.end), side="right")
        if start >= stop and not cash_only:
            return ()
        first = stop
    else:
        raise ValueError("expected rolling or fixed training")
    # At a cutoff an asset is usable iff its most recent missing return
    # precedes the window. The price that establishes a level has no return.
    result = []
    last_missing = np.full(len(market.assets), -1, dtype=int)
    if not require_history:
        first_seen = np.where(
            market.observed.any(axis=0), market.observed.argmax(axis=0), len(market.dates)
        )
    # Keep the common opening when possible. A cash mandate can also run
    # on panels that have no scheduled close after the requested warm-up.
    if cash_only and len(executions) and executions[-1] - lag < first:
        first = 0
    cursor = 0
    for execution in executions:
        cutoff = int(execution) - lag
        if cutoff < first:
            continue
        if type(training) is Rolling:
            start, stop = max(0, cutoff + 1 - size), cutoff + 1
        if require_history:
            while cursor < stop:
                last_missing[~market.observed_returns[cursor]] = cursor
                cursor += 1
            available = last_missing < start
        else:
            # No fitted estimate, e.g. explicit as-of forecasts or strategic cash.
            available = first_seen <= cutoff
        eligible = np.flatnonzero(available & market.observed[execution])
        result.append(Window(cutoff, int(execution), int(start), int(stop), eligible))
    return tuple(result)
