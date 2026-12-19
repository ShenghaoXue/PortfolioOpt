"""A network-free example of the five main strategy families."""

import numpy as np
import pandas as pd

import portfolio_opt as po


def example_returns() -> pd.DataFrame:
    """Generate a reproducible example with equity, rate and commodity shocks."""
    rng = np.random.default_rng(42)
    loadings = np.array(
        [
            [0.16, 0.02, 0.00],
            [0.13, 0.03, 0.04],
            [-0.02, 0.06, 0.00],
            [0.01, -0.02, 0.15],
        ]
    )
    annual_mean = np.array([0.08, 0.07, 0.035, 0.04])
    common = rng.normal(size=(756, 3)) @ loadings.T
    independent = rng.normal(size=(756, 4)) * [0.08, 0.09, 0.02, 0.07]
    return pd.DataFrame(
        annual_mean / 252 + (common + independent) / np.sqrt(252),
        columns=["US", "International", "Bonds", "Gold"],
        index=pd.bdate_range("2020-01-02", periods=756),
    )


def main() -> None:
    returns = example_returns()
    fitted = po.estimate(returns, method="ledoit_wolf")
    limits = po.Constraints(
        upper=0.60,
        exposures=(po.Exposure.group(["US", "International"], lower=0.20, upper=0.70),),
    )

    # Use hypothetical benchmark weights and two annual return views.
    benchmark = {"US": 0.40, "International": 0.20, "Bonds": 0.30, "Gold": 0.10}
    views = {
        "equity_spread": po.View.relative("International", "US", 0.015, confidence=0.5),
        "bond_return": po.View.absolute("Bonds", 0.035, confidence=0.7),
    }
    bl = po.black_litterman(fitted, benchmark, views, risk_free_rate=0.02)
    gaussian = po.sample_posterior(returns, model="hierarchical", seed=48)
    student = po.sample_posterior(returns, model="student_t", seed=48)

    portfolios = {
        "Minimum variance": po.mean_variance(fitted, constraints=limits),
        "Risk parity": po.risk_parity(fitted),
        "HRP": po.hierarchical_risk_parity(fitted),
        "Black-Litterman": bl.allocate(constraints=limits),
        "Bayesian Gaussian": po.mean_variance(gaussian.predictive, "utility", constraints=limits),
        "Bayesian Student-t": po.mean_variance(student.predictive, "utility", constraints=limits),
        "Predictive CVaR": po.minimum_cvar(student.predictive_returns, constraints=limits),
    }
    weights = pd.DataFrame({name: p.weights for name, p in portfolios.items()}).T
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)
    print("Portfolio weights on simulated data")
    print(weights.to_string(float_format="{:.2%}".format))
    for posterior in (gaussian, student):
        stats = posterior.diagnostics
        print(
            f"{posterior.model}   max R-hat {stats.rhat.max():.4f}   "
            f"min bulk ESS {stats.ess_bulk.min():.0f}   min tail ESS {stats.ess_tail.min():.0f}"
        )

    test = po.walk_forward(
        returns, lambda h: po.risk_parity(po.estimate(h)), lookback=252, rebalance="monthly"
    )
    print(f"\nRisk parity backtest with {len(test.targets)} decisions")
    print(test.metrics().round(4).to_string())


if __name__ == "__main__":
    main()
