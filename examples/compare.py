"""Walk-forward comparison on monthly US industry returns. Run via python -m examples.compare."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio_opt as po
from examples.industry_data import ROOT, fingerprint, industry_returns

ANNUAL = 12
WINDOW = 60
AVERSION = 4.0
DRAWS = 1500
WARMUP = 500
CHAINS = 4


def moments(history):
    return po.estimate(history, periods_per_year=ANNUAL, method="ledoit_wolf")


def black_litterman(history):
    # A reproducible hypothetical relative view, using only observed returns.
    trailing = (1 + history.tail(12)).prod() - 1
    market_proxy = pd.Series(1 / history.shape[1], index=history.columns)
    view = po.View.relative(trailing.idxmax(), trailing.idxmin(), 0.03, confidence=0.50)
    result = po.black_litterman(
        moments(history), market_proxy, {"momentum": view}, risk_aversion=AVERSION
    )
    return result.allocate()


def bayesian(history, *, model, records):
    date = history.index[-1]
    posterior = po.sample_posterior(
        history,
        model=model,
        periods_per_year=ANNUAL,
        seed=int(date.strftime("%Y%m")),
        draws=DRAWS,
        warmup=WARMUP,
        chains=CHAINS,
    )
    diagnostics = posterior.diagnostics
    if not np.isfinite(diagnostics.to_numpy()).all():
        raise ValueError(f"invalid {model} diagnostics at {date}")
    records.append(
        {
            "model": model,
            "date": date,
            "max_rhat": diagnostics["rhat"].max(),
            "min_bulk_ess": diagnostics["ess_bulk"].min(),
            "min_tail_ess": diagnostics["ess_tail"].min(),
        }
    )
    return po.mean_variance(posterior.predictive, "utility", risk_aversion=AVERSION)


def robust_utility(history):
    fitted = moments(history)
    # Covariance of the annual arithmetic mean under independent observations.
    uncertainty = fitted.covariance * (ANNUAL / len(history))
    return po.mean_variance(
        fitted,
        "utility",
        risk_aversion=AVERSION,
        mean_uncertainty=uncertainty,
        uncertainty_radius=1.0,
    )


def strategies(records):
    return {
        "Equal weight": lambda h: po.equal_weight(moments(h)),
        "Inverse volatility": lambda h: po.inverse_volatility(moments(h)),
        "Minimum variance": lambda h: po.mean_variance(moments(h)),
        "Mean-variance utility": lambda h: po.mean_variance(
            moments(h), "utility", risk_aversion=AVERSION
        ),
        "Robust utility": robust_utility,
        "Max diversification": lambda h: po.maximum_diversification(moments(h)),
        "Minimum CVaR": lambda h: po.minimum_cvar(h, periods_per_year=ANNUAL),
        "Risk parity": lambda h: po.risk_parity(moments(h)),
        "Downside parity": lambda h: po.scenario_risk_parity(h, periods_per_year=ANNUAL),
        "Fourth-moment parity": lambda h: po.scenario_risk_parity(
            h, measure="fourth_moment", periods_per_year=ANNUAL
        ),
        "PCA risk budgets": lambda h: po.pca_risk_parity(h, periods_per_year=ANNUAL),
        "PCA with 25% cap": lambda h: po.pca_risk_parity(
            h, periods_per_year=ANNUAL, max_weight=0.25
        ),
        "KFRP (3 PCs)": lambda h: po.kurtosis_factor_risk_parity(
            h, n_components=3, periods_per_year=ANNUAL
        ),
        "KFRP with 25% cap": lambda h: po.kurtosis_factor_risk_parity(
            h, n_components=3, periods_per_year=ANNUAL, max_weight=0.25
        ),
        "HRP": lambda h: po.hierarchical_risk_parity(moments(h)),
        "Black-Litterman": black_litterman,
        "Bayesian Gaussian": partial(bayesian, model="hierarchical", records=records),
        "Bayesian Student-t": partial(bayesian, model="student_t", records=records),
    }


def run(data: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Save portfolio-level summaries. Keep the original data out of the report."""
    output.mkdir(exist_ok=True, parents=True)
    summaries, records, gaps = {}, [], []
    print(f"Input fingerprint {fingerprint(data)}", flush=True)

    def track_budget(history, *, strategy, name):
        result = strategy(history)
        if "max_budget_error" in result.diagnostics:
            gaps.append(
                {
                    "strategy": name,
                    "date": history.index[-1],
                    "max_budget_error": result.diagnostics["max_budget_error"],
                    "idiosyncratic_risk_share": result.diagnostics.get("idiosyncratic_risk_share"),
                }
            )
        return result

    for name, strategy in strategies(records).items():
        result = po.walk_forward(
            data,
            partial(track_budget, strategy=strategy, name=name),
            lookback=WINDOW,
            rebalance=3,
            execution_lag=1,
            transaction_cost_bps=2.5,
        )
        if not result.daily.index.to_period("M").equals(
            pd.period_range("2005-01", "2025-12", freq="M")
        ):
            raise ValueError("wrong out-of-sample dates")
        if len(result.targets) != 84 or result.targets.min().min() < -1e-7:
            raise ValueError(f"unexpected rebalance count or negative weights for {name}")
        np.testing.assert_allclose(result.held_weights.sum(axis=1), 1, atol=1e-8, rtol=0)
        np.testing.assert_allclose(result.targets.sum(axis=1), 1, atol=1e-8, rtol=0)
        metrics = result.metrics(periods_per_year=ANNUAL, risk_free_rate=0)
        metrics["mean_largest_weight"] = result.targets.max(axis=1).mean()
        summaries[name] = metrics
        print(
            f"{name:23s}  CAGR {metrics.cagr:7.2%}   vol {metrics.annual_volatility:7.2%}   "
            f"drawdown {metrics.max_drawdown:7.2%}",
            flush=True,
        )
    summary = pd.DataFrame(summaries).T
    summary.index.name = "strategy"
    summary.to_csv(output / "summary.csv", float_format="%.10f")
    stats = pd.DataFrame(records)
    stats.to_csv(output / "diagnostics.csv", index=False)
    budgets = pd.DataFrame(gaps)
    budgets.to_csv(output / "budget_errors.csv", index=False)
    print(budgets.groupby("strategy")["max_budget_error"].agg(["mean", "max"]))
    print(
        stats.groupby("model").agg(
            {"max_rhat": "max", "min_bulk_ess": "min", "min_tail_ess": "min"}
        )
    )
    print(f"Saved results in {output}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Re-download the source archive")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(industry_returns(refresh=args.refresh), args.output)
