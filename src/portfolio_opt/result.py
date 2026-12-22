"""Consistent portfolio outputs and risk attribution."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._validation import CSV_OPTIONS, OptimizationError, Vector, weights
from .constraints import _Limits
from .estimation import Moments


@dataclass(frozen=True)
class Allocation:
    """Weights, annual forecasts, volatility shares and model-specific evidence.

    Volatility shares can be negative for hedges. They are NaN if risk is zero.
    The diagnostics of non-volatility risk budgets report their own risk shares.
    """

    weights: pd.Series
    expected_return: float
    volatility: float
    risk_contributions: pd.Series
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def cash_weight(self) -> float:
        return max(0.0, 1.0 - float(self.weights.sum()))

    def sharpe(self, risk_free_rate: float = 0.0) -> float:
        """Annual expected excess return divided by forecast volatility."""
        if self.volatility == 0:
            return np.nan
        return (self.expected_return - risk_free_rate) / self.volatility


def evaluate(moments: Moments, allocation: Vector) -> Allocation:
    """Summarize an existing fully invested portfolio using the given moments."""
    return _allocation(moments, weights(allocation, moments.assets, "allocation"))


def _allocation(
    moments: Moments, w: np.ndarray, *, limits: _Limits | None = None, **diagnostics: Any
) -> Allocation:
    w = np.asarray(w, dtype=float)
    if w.shape != (len(moments.assets),) or np.any(w < 0):
        raise OptimizationError("solver returned invalid or underfunded weights")
    limits = limits or _Limits()
    limits.check(w, moments)
    marginal = moments.covariance.to_numpy() @ w
    expected = float(moments.expected_returns.to_numpy() @ w + limits.cash_return)
    return _attribution(moments.assets, w, expected, marginal, diagnostics)


def _sample_allocation(
    data: pd.DataFrame, w: np.ndarray, annual: int, limits: _Limits, **diagnostics: Any
) -> Allocation:
    """Sample risk attribution without materializing a dense asset covariance."""
    limits.check(w)
    x = data.to_numpy()
    portfolio = x @ w
    mean = portfolio.mean()
    marginal = (x - x.mean(axis=0)).T @ (portfolio - mean) * (annual / (len(x) - 1))
    expected = float(mean * annual + limits.cash_return)
    return _attribution(data.columns, w, expected, marginal, diagnostics)


def _attribution(assets, w, expected, marginal, diagnostics):
    variance = float(w @ marginal)
    shares = w * marginal / variance if variance > 0 else np.full_like(w, np.nan)
    return Allocation(
        weights=pd.Series(w, index=assets, name="weight"),
        expected_return=expected,
        volatility=float(np.sqrt(max(variance, 0))),
        risk_contributions=pd.Series(shares, index=assets, name="risk_share"),
        diagnostics=diagnostics,
    )


def equal_weight(moments: Moments) -> Allocation:
    """Fully invested 1/N benchmark."""
    n = len(moments.assets)
    return _allocation(moments, np.full(n, 1 / n))


def inverse_volatility(moments: Moments) -> Allocation:
    """Weight assets by inverse standalone volatility, ignoring correlations."""
    variances = moments.covariance.to_numpy().diagonal()
    if variances.min() <= 0:
        raise ValueError("inverse volatility needs positive asset variances")
    w = 1 / np.sqrt(variances)
    return _allocation(moments, w / w.sum())


# Stable schemas include empty and partially completed runs.
TABLES = {
    "target_weights": ("date", "execution_date", "asset", "weight", "cash_weight", "eligible"),
    "holdings": ("date", "asset", "quantity", "price", "value", "weight"),
    "orders": ("date", "decision_date", "asset", "side", "quantity", "gross"),
    "fills": (
        "date",
        "decision_date",
        "source_date",
        "reason",
        "asset",
        "side",
        "quantity",
        "price",
        "observation",
        "gross",
        "fee",
        "cash_flow",
    ),
    "returns": (
        "date",
        "gross_return",
        "net_return",
        "gross_wealth",
        "net_wealth",
        "gross_nav",
        "net_nav",
        "drawdown",
        "fees",
        "turnover",
        "trade_executed",
    ),
    "cash": (
        "date",
        "opening_cash",
        "interest",
        "sales",
        "purchases",
        "fees",
        "closing_cash",
        "weight",
    ),
    "turnover": (
        "date",
        "decision_date",
        "pre_trade_wealth",
        "planned",
        "actual",
        "purchases",
        "sales",
        "fees",
    ),
    "risk_contributions": (
        "date",
        "execution_date",
        "coordinate",
        "label",
        "target",
        "realized",
        "denominator",
        "max_budget_error",
        "residual",
    ),
    "diagnostics": (
        "date",
        "execution_date",
        "component",
        "status",
        "solver_status",
        "check",
        "message",
        "eligible_count",
        "budget_lower",
        "budget_upper",
        "max_budget_error",
        "denominator",
        "residual",
        "shrinkage_intensity",
        "seed",
        "parameter",
        "rhat",
        "ess_bulk",
        "ess_tail",
    ),
}


def _read_table(path: Path, *, summary: bool = False):
    columns = () if summary else TABLES.get(path.stem, ())
    dates = [k for k in columns if k == "date" or k.endswith("_date")]
    keys = (
        "asset",
        "label",
        "parameter",
        "component",
        "strategy",
        "status",
        "solver_status",
        "message",
        "reason",
        "side",
        "check",
        "coordinate",
    )
    return pd.read_csv(
        path,
        parse_dates=dates,
        **CSV_OPTIONS,
        dtype=dict.fromkeys(keys, str),
        keep_default_na=False,
        na_values=[""],
    )


class _Tables(Mapping):
    def __init__(self, path: Path | None = None, frames: dict | None = None):
        self.path = path
        self.frames = {} if frames is None else frames

    def __iter__(self):
        return iter(TABLES)

    def __len__(self):
        return len(TABLES)

    def __getitem__(self, key):
        if key not in TABLES:
            raise KeyError(key)
        if key in self.frames:
            return self.frames[key]
        frame = _read_table(self.path / f"{key}.csv")
        if key in ("returns", "turnover"):
            self.frames[key] = frame
        return frame


class _Recorder:
    """Stream long holdings and fill tables in batches, retaining only small summaries."""

    def __init__(self, path: Path | None):
        self.path = path
        self.blocks = {name: [] for name in TABLES}
        self.count = dict.fromkeys(TABLES, 0)
        if path is not None:
            path.mkdir(parents=True)

    def add(self, table: str, **record) -> None:
        size = next((len(v) for v in record.values() if isinstance(v, (np.ndarray, pd.Index))), 1)
        if size == 0:
            return
        self.blocks[table].append((size, record))
        self.count[table] += size
        if self.path is not None and self.count[table] >= 65536:
            self._flush(table)

    def _frame(self, table):
        rows = self.blocks[table]
        if not rows or all(
            n == 1 and not any(isinstance(x, (np.ndarray, pd.Index)) for x in r.values())
            for n, r in rows
        ):
            return pd.DataFrame([r for _, r in rows], columns=TABLES[table])
        columns = {}
        for name in TABLES[table]:
            blocks = []
            for n, record in rows:
                value = record.get(name, np.nan)
                if isinstance(value, (np.ndarray, pd.Index)):
                    blocks.append(np.asarray(value))
                elif isinstance(value, str):
                    # Keep missing text fields null when mixed with vector records.
                    blocks.append(np.full(n, value, dtype=object))
                else:
                    blocks.append(np.repeat(value, n))
            columns[name] = np.concatenate(blocks)
        return pd.DataFrame(columns)

    def _flush(self, table):
        filename = self.path / f"{table}.csv"
        if self.blocks[table] or not filename.exists():
            self._frame(table).to_csv(filename, index=False, mode="a", header=not filename.exists())
        self.blocks[table].clear()
        self.count[table] = 0

    def finish(self):
        if self.path is None:
            return _Tables(frames={k: self._frame(k) for k in TABLES})
        for name in TABLES:
            self._flush(name)
        return _Tables(self.path)


@dataclass
class StrategyResult:
    """Individual or benchmark records, read lazily from CSV for saved experiments."""

    name: str
    status: str
    tables: Mapping[str, pd.DataFrame]
    config: dict
    failure: dict | None = None
    shortened: bool = False
    periods_per_year: int = 252
    sharpe_rate: float = 0.0

    def __getattr__(self, name: str) -> pd.DataFrame:
        if name in TABLES:
            return self.tables[name]
        raise AttributeError(name)

    @property
    def daily(self) -> pd.DataFrame:
        return self.tables["returns"].set_index("date")

    @property
    def targets(self) -> pd.DataFrame:
        return (
            self.tables["target_weights"]
            .pivot(index="date", columns="asset", values="weight")
            .fillna(0.0)
        )

    @property
    def trades(self) -> pd.DataFrame:
        fills = self.tables["fills"]
        signed = fills.gross.where(fills.side == "buy", -fills.gross)
        return (
            fills.assign(signed=signed)
            .pivot(index="date", columns="asset", values="signed")
            .fillna(0.0)
        )

    def metrics(
        self, *, periods_per_year: int | None = None, risk_free_rate: float | None = None
    ) -> pd.Series:
        """Compute six measures over this strategy's full history, with optional overrides."""
        from .reporting import performance

        annual = self.periods_per_year if periods_per_year is None else periods_per_year
        rf = self.sharpe_rate if risk_free_rate is None else risk_free_rate
        return performance(self.daily, annual, rf)[0]


@dataclass
class ExperimentResult:
    config: dict
    manifest: dict
    strategies: dict[str, StrategyResult]
    benchmark: StrategyResult
    summary: dict[str, pd.DataFrame]
    path: Path | None = None

    @property
    def performance(self) -> pd.DataFrame:
        return self.summary["performance"]

    @property
    def benchmarks(self) -> dict[str, StrategyResult]:
        return {"equal_weight": self.benchmark}

    def replay(self, name: str, **bindings):
        """Recover the plan under a new name. An in-memory market must be rebound."""
        from .configuration import from_config

        if name == self.config["name"]:
            raise ValueError("choose a different experiment name")
        return from_config(self.config, name=name, **bindings)
