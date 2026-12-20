"""Compare covariance estimators on simulated panels and, optionally, US industries."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio_opt as po
from examples.industry_data import ROOT, fingerprint, industry_returns

METHODS = (
    "sample",
    "diagonal",
    "ledoit_wolf",
    "oas",
    "oas_extended",
    "lw_unknown_mean",
    "lw_diagonal",
    "lw_constant_correlation",
    "lw_constant_covariance",
    "lw_single_factor",
    "qis",
    "lis",
    "gis",
)


def _losses(panels: np.ndarray, truth: np.ndarray) -> pd.DataFrame:
    """Measure relative squared Frobenius error on the same draws for each fit."""
    trials, rows, p = panels.shape
    columns = [f"Asset{i}" for i in range(p)]
    methods = [m for m in METHODS if rows > p or m not in ("lis", "gis")]
    norm_squared = np.sum(truth**2)
    losses = np.empty((trials, len(methods)))
    for trial, panel in enumerate(panels):
        frame = pd.DataFrame(panel, columns=columns)
        for j, method in enumerate(methods):
            fit = po.estimate(frame, periods_per_year=1, method=method)
            losses[trial, j] = np.sum((fit.covariance.to_numpy() - truth) ** 2) / norm_squared
    errors = pd.DataFrame(losses, columns=methods)
    paired = errors.sub(errors["ledoit_wolf"], axis=0)
    return pd.DataFrame(
        {
            "relative_mse": errors.mean(),
            "difference_vs_lw": paired.mean(),
            "paired_mcse": paired.sem(),
        }
    )


def simulate(*, trials: int = 200, seed: int = 6241) -> pd.DataFrame:
    """Compare two window sizes, a change of basis and heavier tails."""
    if trials < 2:
        raise ValueError("at least two trials are needed for paired standard errors")
    rng = np.random.default_rng(seed)
    p = 48
    market = np.linspace(0.002, 0.008, p)
    sectors = 0.006 * np.eye(4)[np.arange(p) % 4]
    specific = np.linspace(0.006, 0.014, p)
    truth = np.outer(market, market) + sectors @ sectors.T + np.diag(specific**2)
    root = np.linalg.cholesky(truth)
    summaries = {}
    for rows in (120, 36):
        panels = rng.standard_normal((trials, rows, p)) @ root.T
        summaries["Gaussian", rows] = _losses(panels, truth)
        if rows == 36:
            # Rotate observations and population together to preserve the spectrum.
            rotation = np.linalg.qr(rng.normal(size=(p, p)))[0]
            summaries["Rotated Gaussian", rows] = _losses(
                panels @ rotation, rotation.T @ truth @ rotation
            )
            # One random scale per row gives a multivariate t with 10 degrees
            # of freedom and the original population covariance.
            scaled = panels * np.sqrt(8 / rng.chisquare(10, size=(trials, rows, 1)))
            summaries["Student-t", rows] = _losses(scaled, truth)
    return pd.concat(summaries, names=["distribution", "observations", "method"])


def _industry_run(data: pd.DataFrame, method: po.CovarianceMethod) -> dict[str, float]:
    forecasts = []

    def allocate(history):
        forecast = po.estimate(history, periods_per_year=12, method=method)
        forecasts.append(forecast)
        return po.mean_variance(forecast)

    run = po.walk_forward(
        data, allocate, lookback=60, rebalance=3, execution_lag=1, transaction_cost_bps=2.5
    )
    # Score only the months actually earned after each trade. The same
    # trailing arithmetic mean is used for every method in the comparison.
    scores = []
    intervals = run.daily.groupby(run.daily["trade_executed"].cumsum())
    for forecast, (_, interval) in zip(forecasts, intervals, strict=True):
        residuals = data.loc[interval.index] - forecast.expected_returns / 12
        root = np.linalg.cholesky(forecast.covariance.to_numpy() / 12)
        whitened = np.linalg.solve(root, residuals.to_numpy().T)
        scores.extend(np.log(root.diagonal()).sum() + 0.5 * np.sum(whitened**2, axis=0))
    metrics = run.metrics(periods_per_year=12)
    intensities = [f.shrinkage_intensity for f in forecasts if f.shrinkage_intensity is not None]
    return {
        "months": len(scores),
        "decisions": len(forecasts),
        "mean_intensity": np.mean(intensities) if intensities else np.nan,
        "log_loss": np.mean(scores),
        "annual_volatility": metrics.annual_volatility,
        "annual_turnover": metrics.annual_turnover,
        "mean_largest_weight": run.targets.max(axis=1).mean(),
    }


def historical(data: pd.DataFrame) -> pd.DataFrame:
    """Compare monthly covariance forecasts and long-only minimum variance portfolios."""
    summary = pd.DataFrame.from_dict(
        {method: _industry_run(data, method) for method in METHODS}, orient="index"
    )
    summary.index.name = "method"
    summary["log_loss_vs_sample"] = summary["log_loss"] - summary.loc["sample", "log_loss"]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industry", action="store_true", help="Also run the industry backtest")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    simulated = simulate()
    simulated.to_csv(args.output / "shrinkage_simulation.csv")
    print(simulated.round(5).to_string(), flush=True)
    if args.industry:
        data = industry_returns()
        print(f"Input fingerprint {fingerprint(data)}", flush=True)
        observed = historical(data)
        observed.to_csv(args.output / "shrinkage_industry.csv")
        print(observed.round(5).to_string())
