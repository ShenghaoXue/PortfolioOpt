"""Compare two fully specified strategies on a small synthetic adjusted-price panel."""

import argparse
from pathlib import Path

import pandas as pd

import portfolio_opt as po

PRICES = Path(__file__).with_name("prices.csv")


def example_prices() -> pd.DataFrame:
    return pd.read_csv(PRICES, index_col="date", parse_dates=True)


def example_returns() -> pd.DataFrame:
    return po.returns_from_prices(example_prices())


def study(name: str = "offline", output_dir: Path | str = "outputs") -> po.Experiment:
    mandate = po.Constraints(class_bounds={"Equity": {"lower": 0.20, "upper": 0.60}})
    parity = po.Pipeline(
        "risk_budget",
        po.RiskParity(po.EqualBudget()),
        covariance=po.LedoitWolf(),
        constraints=mandate,
        cash=po.FixedCash(0.1, 0.02),
    )
    minimum = po.Pipeline(
        "minimum_variance", po.MinimumVariance(), covariance=po.Diagonal(0.05), constraints=mandate
    )
    return po.Experiment(
        name=name,
        prices=PRICES,
        pipelines=[parity, minimum],
        asset_classes={"A": "Equity", "B": "Equity", "C": "Bonds"},
        training=po.Rolling(252),
        rebalance="monthly",
        rebalance_timing="next_period_start",
        buy_bps=3,
        sell_bps=5,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="offline")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    experiment = study(args.name, args.output_dir)
    experiment.validate()
    result = experiment.run()
    saved = po.load_experiment(result.path)
    print(saved.performance.to_string())
    print(saved.manifest["exit_assumption"])
    print("Saved to", saved.path)
