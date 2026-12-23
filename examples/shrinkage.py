"""Compare covariance estimators on simulated panels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio_opt as po

ROOT = Path(__file__).resolve().parents[1]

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    simulated = simulate()
    simulated.to_csv(args.output / "shrinkage_simulation.csv")
    print(simulated.round(5).to_string(), flush=True)
