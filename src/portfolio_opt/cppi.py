"""Optional constant proportion portfolio insurance (CPPI) return sleeve."""

import numpy as np
import pandas as pd

from ._validation import observations, scalar
from .backtest import Frequency, _calendar


def cppi_sleeve(
    risky: pd.Series,
    safe: pd.Series,
    *,
    protection: float = 0.9,
    multiplier: float = 3.0,
    cap: float = 1.0,
    discount_rate: float = 0.0,
    rebalance: Frequency = "monthly",
) -> pd.DataFrame:
    """Mix an existing risky return stream and a safe asset with an annual floor.

    The protected amount resets each January to a fraction of opening wealth.
    A constant continuously compounded annual rate discounts it from Dec 31.
    The initial risky share applies immediately. A decision on t is implemented
    at the next close and used one observation later. As in the reference
    sleeves, the risky share is held constant between resets (no internal fees).
    Discrete rebalancing can breach the floor.
    """
    if (
        not isinstance(risky, pd.Series)
        or not isinstance(safe, pd.Series)
        or not isinstance(risky.index, pd.DatetimeIndex)
        or not risky.index.equals(safe.index)
    ):
        raise ValueError("risky and safe require the same DatetimeIndex")
    frame = observations(pd.DataFrame({"risky": risky, "safe": safe}), min_rows=1)
    if (frame < -1).any().any():
        raise ValueError("simple returns cannot fall below -100%")
    if not 0 <= scalar(protection, "protection") <= 1 or not 0 <= scalar(cap, "cap") <= 1:
        raise ValueError("protection and cap must lie in [0, 1]")
    scalar(multiplier, "multiplier", minimum=0)
    scalar(discount_rate, "discount_rate")
    dates = frame.index
    decisions = set(_calendar(dates, rebalance, 0))

    def floor(amount: float, date: pd.Timestamp) -> float:
        left = (pd.Timestamp(date.year, 12, 31) - date.tz_localize(None).normalize()).days
        return float(amount * np.exp(-discount_rate * left / 365.25))

    def exposure(nav: float, threshold: float) -> float:
        return float(np.clip(multiplier * (nav - threshold) / nav, 0, cap))

    nav = 1.0
    protected = protection
    share = exposure(nav, floor(protected, dates[0]))
    active = np.empty(len(dates))
    targets = np.full(len(dates), np.nan)
    floors = np.empty(len(dates))
    returns = np.empty(len(dates))
    for i, (r, s) in enumerate(frame.to_numpy()):
        if i and dates[i].year != dates[i - 1].year:
            protected = protection * nav
        floors[i] = floor(protected, dates[i])
        active[i] = share
        returns[i] = share * r + (1 - share) * s
        nav *= 1 + returns[i]
        if nav <= 0 or not np.isfinite(nav):
            raise ValueError(f"nonpositive or nonfinite wealth at {dates[i]}")
        if i and np.isfinite(targets[i - 1]):
            share = targets[i - 1]
        if i in decisions and i + 1 < len(dates):
            next_date = dates[i + 1]
            amount = protection * nav if next_date.year != dates[i].year else protected
            targets[i] = exposure(nav, floor(amount, next_date))
    return pd.DataFrame(
        {
            "return": returns,
            "nav": np.cumprod(1 + returns),
            "floor": floors,
            "risky_weight": active,
            "target_weight": targets,
        },
        index=dates,
    )
