"""Comparable net performance, durable ledgers and read-only reloads."""

import json
import warnings
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from platform import python_version

import numpy as np
import pandas as pd

from ._validation import integer, scalar
from .backtest import _simulate
from .configuration import pipeline_config
from .experiment import BASELINE, Experiment, PreparedExperiment, _name
from .result import ExperimentResult, StrategyResult, _read_table, _Recorder, _Tables

METRICS = (
    "total_return",
    "annualized_return",
    "annualized_volatility",
    "turnover",
    "sharpe",
    "calmar",
)


def _paths(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nav = np.cumprod(1 + r)
    peaks = np.maximum.accumulate(np.maximum(1.0, nav))
    return nav, nav / peaks - 1


def performance(
    daily: pd.DataFrame, periods_per_year: int = 252, risk_free_rate: float = 0.0
) -> tuple[pd.Series, dict]:
    """Rebase from one, including opening wealth in drawdown. Return six metrics and reasons."""
    annual = integer(periods_per_year, "periods_per_year")
    rf = scalar(risk_free_rate, "risk_free_rate")
    r = daily.net_return.to_numpy(dtype=float)
    t = len(r)
    if not t:
        return pd.Series(np.nan, index=METRICS), dict.fromkeys(METRICS, "no observations")
    nav, dd = _paths(r)
    reasons = {}
    with np.errstate(over="ignore"):
        growth = nav[-1] ** (annual / t) - 1
    vol = np.std(r, ddof=1) * np.sqrt(annual) if t > 1 else np.nan
    if not np.isfinite(growth):
        growth = np.nan
        reasons["annualized_return"] = "compound growth exceeds numeric range"
    if t < 2:
        reasons["annualized_volatility"] = "fewer than two observations"
    sharpe = calmar = np.nan
    if vol > 0 and np.ptp(r) > 0:
        sharpe = (annual * r.mean() - rf) / vol
    else:
        reasons["sharpe"] = reasons.get("annualized_volatility", "zero volatility")
    drawdown = abs(dd.min())
    if drawdown > 0 and np.isfinite(growth):
        calmar = growth / drawdown
    else:
        reasons["calmar"] = reasons.get("annualized_return", "zero maximum drawdown")
    return pd.Series(
        [nav[-1] - 1, growth, vol, daily.turnover.sum() * annual / t, sharpe, calmar], index=METRICS
    ), reasons


def _date(value):
    return str(value.date())


def _period(index: pd.Index) -> dict:
    if not len(index):
        return {"start": None, "end": None, "observations": 0}
    return {"start": _date(index[0]), "end": _date(index[-1]), "observations": len(index)}


def _common(series: dict) -> pd.Index:
    dates = None
    for frame in series.values():
        dates = frame.index if dates is None else dates.intersection(frame.index, sort=False)
    return pd.DatetimeIndex([]) if dates is None else dates


def _rate(config, strategy: StrategyResult) -> float:
    override = config["sharpe_rate"]
    return strategy.config["cash"]["annual_rate"] if override is None else override


def _summary(results: dict[str, StrategyResult], config: dict):
    daily = {key: r.daily for key, r in results.items() if r.status == "success"}
    index = _common(daily) if BASELINE in daily and len(daily) > 1 else pd.DatetimeIndex([])
    scores, undefined, paths, risks, trades = {}, {}, {}, {}, {}
    if len(index):
        for name, frame in daily.items():
            aligned = frame.loc[index]
            annual = config["periods_per_year"]
            strategy = results[name]
            scores[name], undefined[name] = performance(aligned, annual, _rate(config, strategy))
            paths[name] = _paths(aligned.net_return.to_numpy())
            diag = strategy.diagnostics
            selected = diag[
                diag.execution_date.isin(index) & diag.status.isin(["success", "approximate"])
            ]
            risks[name] = dict(
                decisions=len(selected),
                max_budget_error=selected.max_budget_error.max(),
                approximate_fits=int((selected.status == "approximate").sum()),
                min_residual=selected.residual.min(),
                max_residual=selected.residual.max(),
            )
            t = strategy.turnover
            t = t[t.date.isin(index)]
            trades[name] = dict(
                planned=t.planned.sum(),
                actual=t.actual.sum(),
                purchases=t.purchases.sum(),
                sales=t.sales.sum(),
                fees=t.fees.sum(),
            )

    def table(rows, columns):
        return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("strategy")

    summary = {
        "performance": table(scores, METRICS),
        "risk": table(
            risks,
            ["decisions", "max_budget_error", "approximate_fits", "min_residual", "max_residual"],
        ),
        "turnover": table(trades, ["planned", "actual", "purchases", "sales", "fees"]),
    }
    return summary, index, paths, undefined


def _write(path: Path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def _versions():
    versions = {"python": python_version()}
    for name in (
        "portfolio-opt",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "cvxpy",
        "clarabel",
        "arviz-stats",
        "PyYAML",
        "matplotlib",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _evidence(r: StrategyResult, config: dict) -> dict:
    diagnostics = r.diagnostics
    out = dict(
        status=r.status,
        period=_period(r.daily.index),
        failure=r.failure,
        shortened_final_period=r.shortened,
        sharpe_rate=_rate(config, r),
        approximate_fits=int((diagnostics.status == "approximate").sum()),
    )
    for key, fn in (
        ("max_budget_error", "max"),
        ("rhat", "max"),
        ("ess_bulk", "min"),
        ("ess_tail", "min"),
    ):
        values = pd.to_numeric(diagnostics[key], errors="coerce").dropna()
        if len(values):
            value = float(getattr(values, fn)())
            out[key if key == "max_budget_error" else f"{fn}_{key}"] = (
                value if np.isfinite(value) else None
            )
    return out


def run_experiment(
    study: Experiment, prepared: PreparedExperiment, *, save: bool
) -> ExperimentResult:
    """Execute one pipeline at a time. Reserve a fresh directory before the first fit."""
    start = datetime.now(UTC).isoformat()
    root = Path(study.output_dir).expanduser() / study.name if save else None
    config = deepcopy(prepared.config)
    if save:
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(
                f"{root} already exists. Choose a different experiment name."
            ) from exc
        _write(root / "config.json", config)
    market = prepared.market
    results = {}
    originals = {p["name"]: p for p in config["pipelines"]}
    for name, ready in prepared.pipelines.items():
        directory = "benchmarks/equal_weight" if name == BASELINE else f"strategies/{name}"
        path = root / directory if save else None
        try:
            result = _simulate(market, ready, study, path)
        except MemoryError as exc:
            # Preserve already flushed records and the settings of unaffected models.
            failure = dict(
                strategy=name,
                component="ledger",
                status="failed",
                check="MemoryError",
                message=str(exc) or "MemoryError",
            )
            warnings.warn(
                f"{name} failed while recording the ledger. {failure['message']}",
                RuntimeWarning,
                stacklevel=2,
            )
            recorder = _Recorder(None)
            if path is not None:
                path.mkdir(parents=True, exist_ok=True)
                recorder.path = path
            result = StrategyResult(
                name,
                "failed",
                recorder.finish(),
                pipeline_config(ready.plan.pipeline),
                failure,
                periods_per_year=study.periods_per_year,
                sharpe_rate=ready.plan.pipeline.cash.annual_rate
                if study.sharpe_rate is None
                else study.sharpe_rate,
            )
        result.config = originals.get(name, result.config)
        results[name] = result
        if save:
            _write(path / "config.json", result.config)
    summary, index, paths, reasons = _summary(results, config)
    panel_end = _date(market.dates[-1])
    disclosure = (
        f"Panel ends {panel_end}. Suspension exits use the next observation at the scheduled close. "
        "This look-ahead can change wealth and buying power before reopening. Gaps through the "
        "panel end use the last mark as a delisting. Extending the panel can change that classification."
    )
    manifest = {
        "name": study.name,
        "config": config,
        "started_at": start,
        "versions": _versions(),
        "input": {"type": market.kind, "fingerprint": market.fingerprint, **_period(market.dates)},
        "exit_assumption": disclosure,
        "evaluation": _period(index),
        "comparison": "common dates" if len(index) else "No shared evaluation interval.",
        "undefined_metrics": reasons,
        "warnings": deepcopy(prepared.warnings),
        "skipped_components": deepcopy(prepared.skipped_components),
        "skipped_pipelines": prepared.skipped,
        "seeds": {
            name: p["forecast"]["seed"]
            for name, p in originals.items()
            if "seed" in (p["forecast"] or {})
        },
        "strategies": {key: _evidence(r, config) for key, r in results.items()},
        "runtime_failures": [r.failure for r in results.values() if r.status in ("failed", "ruin")],
    }
    if save:
        directory = root / "summary"
        directory.mkdir()
        for key, table in summary.items():
            table.to_csv(directory / f"{key}.csv", index=True)
        manifest["plots"] = "no shared evaluation interval"
        if len(index):
            try:
                from ._plots import render
            except ImportError as exc:
                manifest["plots"] = f"Install portfolio-opt[reporting] to render plots. {exc}"
            else:
                render(directory, index, paths, results, config, disclosure)
                manifest["plots"] = ["nav.png", "drawdown.png", "allocation.png"]
    manifest["completed_at"] = datetime.now(UTC).isoformat()
    if save:
        _write(root / "manifest.json", manifest)
    benchmark = results.pop(BASELINE)
    return ExperimentResult(config, manifest, results, benchmark, summary, root)


def load_experiment(path: str | Path) -> ExperimentResult:
    """Open saved reports and lazy CSV tables. Never open a source panel or fit a model."""
    root = Path(path).expanduser()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    summary = {
        k: _read_table(root / "summary" / f"{k}.csv", summary=True).set_index("strategy")
        for k in ("performance", "risk", "turnover")
    }
    runs = {}
    for name, record in manifest["strategies"].items():
        if name != BASELINE:
            _name(name)
        directory = root / ("benchmarks/equal_weight" if name == BASELINE else f"strategies/{name}")
        settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        runs[name] = StrategyResult(
            settings["name"],
            record["status"],
            _Tables(directory),
            settings,
            record["failure"],
            record["shortened_final_period"],
            config["periods_per_year"],
            record["sharpe_rate"],
        )
    benchmark = runs.pop(BASELINE)
    return ExperimentResult(config, manifest, runs, benchmark, summary, root)


@dataclass(frozen=True)
class Comparison:
    performance: pd.DataFrame
    evaluation: dict
    differences: pd.DataFrame
    fingerprints: dict
    exit_assumptions: dict
    undefined_metrics: dict
    message: str


def _flatten(config: dict, prefix: str = ""):
    for name, value in config.items():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(value, dict):
            yield from _flatten(value, key)
        elif name == "pipelines":
            for p in value:
                yield from _flatten(p, f"{key}.{p['name']}")
        else:
            yield key, value


def compare_experiments(*experiments: str | Path | ExperimentResult) -> Comparison:
    """Recompute returns and drawdowns on the exact intersection, retaining live holdings."""
    if len(experiments) < 2:
        raise ValueError("provide at least two experiments")
    runs = [
        item if isinstance(item, ExperimentResult) else load_experiment(item)
        for item in experiments
    ]
    daily, configs, fingerprints, assumptions, exits = {}, {}, {}, {}, {}
    comparable = True
    for i, run in enumerate(runs):
        name = run.config["name"]
        if name in assumptions:
            name = f"{name} ({i + 1})"
        fingerprints[name] = run.manifest["input"]["fingerprint"]
        exits[name] = run.manifest["exit_assumption"]
        assumptions[name] = dict(
            _flatten({k: v for k, v in run.config.items() if k not in ("name", "output_dir")})
        )
        active = {k: r for k, r in run.strategies.items() if r.status == "success"}
        comparable &= bool(active) and run.benchmark.status == "success"
        for strategy, result in {**active, BASELINE: run.benchmark}.items():
            daily[name, strategy] = result.daily
            configs[name, strategy] = run.config["periods_per_year"], _rate(run.config, result)
    keys = sorted(set().union(*assumptions.values()))
    differences = {}
    for key in keys:
        row = {name: values.get(key, "<absent>") for name, values in assumptions.items()}
        if len({json.dumps(v, sort_keys=True) for v in row.values()}) > 1:
            differences[key] = row
    diff = pd.DataFrame.from_dict(differences, orient="index", columns=list(assumptions))
    index = _common(daily) if comparable else pd.DatetimeIndex([])
    scores, undefined = {}, {}
    if len(index):
        for key, frame in daily.items():
            scores[key], undefined[key] = performance(frame.loc[index], *configs[key])
    table = pd.DataFrame.from_dict(scores, orient="index", columns=METRICS)
    table.index = pd.MultiIndex.from_tuples(list(scores), names=["experiment", "strategy"])
    message = (
        f"{_date(index[0])} through {_date(index[-1])} ({len(index)} sessions)"
        if len(index)
        else "No shared evaluation interval."
    )
    return Comparison(table, _period(index), diff, fingerprints, exits, undefined, message)
