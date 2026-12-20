# PortfolioOpt

Build and compare portfolios from a pandas return panel. Choose a risk model, estimate expected returns or express investor views, then solve for labeled weights. The same allocation objects work in a rolling backtest.

[Methods and assumptions](docs/methods.md) · [Covariance shrinkage](docs/shrinkage.md) · [Historical comparison](docs/benchmark.md) · [Offline example](examples/quickstart.py)

## Install and try it

Use Python 3.11 or newer. From the repository root, create an environment and run the self-contained example.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,examples]"
python -m examples.quickstart
python -m pytest -q
```

For a library-only installation, use `python -m pip install .`. The demo generates simulated returns locally. The optional industry comparisons use a [cached download](examples/industry_data.py).

## Construct a portfolio

The examples below run in order from the repository root. Replace `example_returns()` with your own DataFrame. Use dates in ascending order, unique asset names, and simple decimal returns such as `0.01` for 1%. Resolve missing prices and align trading calendars before fitting.

```python
import pandas as pd
import portfolio_opt as po
from examples.quickstart import example_returns

returns = example_returns()
moments = po.estimate(returns, periods_per_year=252, method="ledoit_wolf")
limits = po.Constraints(
    upper=0.60,
    exposures=(po.Exposure.group(["US", "International"], lower=0.20, upper=0.70),),
)
gmv = po.mean_variance(moments, constraints=limits)
rp = po.risk_parity(moments)
hrp = po.hierarchical_risk_parity(moments)
print(pd.DataFrame({"Minimum variance": gmv.weights, "RP": rp.weights, "HRP": hrp.weights}))
print(rp.risk_contributions)
```

Every `Allocation` includes `weights`, annual `expected_return` and `volatility`, fractional volatility contributions, and method-specific `diagnostics`. Inputs align by asset name. Forecasts use arithmetic annualization. Use `periods_per_year=12` for monthly returns. To supply forecasts directly, construct `po.Moments(annual_mean, annual_covariance, periods_per_year=12)` from a Series and a square DataFrame.

## Choose a method

| Purpose | Entry point |
| --- | --- |
| Convert aligned adjusted prices | `returns_from_prices(prices)` |
| Estimate risk | `estimate(returns, method=...)` with `sample`, `ewma`, or [linear and nonlinear shrinkage](docs/shrinkage.md) including `ledoit_wolf`, `oas` and `qis` |
| Mean-variance optimization (MVO) | `mean_variance(moments, objective)` with `min_variance`, `max_sharpe`, `utility` or `max_return` |
| Trace the efficient frontier | `efficient_frontier(moments, points=20)` |
| Control mean estimation risk | `mean_variance(moments, "utility", mean_uncertainty=...)` |
| Risk parity (RP) and custom budgets | `risk_parity(moments, budgets=...)` |
| Hierarchical risk parity (HRP) | `hierarchical_risk_parity(moments, linkage_method="single")` |
| Downside and kurtosis-based asset parity (KRP) | `scenario_risk_parity(returns, measure="downside")` or `measure="fourth_moment"` |
| PCA volatility budgets | `pca_risk_parity(returns)` |
| Kurtosis-based factor risk parity (KFRP) | `kurtosis_factor_risk_parity(returns, n_components=3)` or supply `loadings` or `factor_returns` |
| Black–Litterman (BL) | `black_litterman(moments, market_weights, views)` |
| Hierarchical Gaussian and Student-t MCMC, plus a conjugate baseline | `sample_posterior(returns, model=...)` |
| Tail risk and scenario decisions | `minimum_cvar(returns)` and `scenario_utility(returns)` |
| Benchmarks and implementation | `equal_weight`, `inverse_volatility`, `maximum_diversification`, `minimum_tracking_error`, `evaluate` |
| Historical evaluation and portfolio insurance | `walk_forward`, `backtest`, `cppi_sleeve` |

## Choose a covariance estimator

`po.estimate(returns)` uses **Ledoit–Wolf**. It estimates how far to pull the covariance toward a common variance and zero correlations. Use `lw_constant_correlation` to keep individual variances and shrink correlations toward their average. Quadratic inverse shrinkage (`qis`) adjusts each eigenvalue separately and works even when assets outnumber observations.

```python
for method in ("ledoit_wolf", "lw_constant_correlation", "qis"):
    fitted = po.estimate(returns, method=method)
    portfolio = po.mean_variance(fitted)
    print(method, fitted.shrinkage_intensity, portfolio.volatility)
```

The intensity is the weight on the linear target. QIS has no single weight and reports `None`. See the [estimator guide and comparisons](docs/shrinkage.md) for target choices, normalization and rank requirements. Run `python -m examples.shrinkage` for an offline simulation or add `--industry` for the ten-industry backtest.

## Budget fourth-moment risk across factors

KRP assigns risk budgets to assets. [KFRP](docs/methods.md#kurtosis-based-factor-risk-parity) assigns them to factors and returns tradable asset weights. Choose one factor model per call.

```python
from examples.quickstart import example_loadings

# Fit the first three principal components on this return window.
pca = po.kurtosis_factor_risk_parity(returns, n_components=3, max_weight=0.40)

# Supply known asset-by-factor exposures and target shares by factor name.
kfrp = po.kurtosis_factor_risk_parity(
    returns, loadings=example_loadings(),
    budgets={"Equity": 0.40, "Rates": 0.35, "Commodities": 0.25},
)
print(kfrp.weights)
for result in (pca, kfrp):
    d = result.diagnostics
    print(pd.DataFrame({"Target": d["factor_budgets"], "Actual": d["factor_risk_shares"]}))
    print("Residual share", d["idiosyncratic_risk_share"], "Largest gap", d["max_budget_error"])
```

With observed factor returns, use `factor_returns=factors` to estimate loadings by regression. In a rolling strategy, pass `factor_returns=factors.loc[history.index]` with each history window. Budgets default to equal shares of total fourth-moment risk. The signed residual completes the attribution. Exact parity can be infeasible under the asset limits.

## Express views and account for estimation uncertainty

Use annual **total returns** for absolute views. Relative views are annual differences. Here the benchmark, risk-free rate, spread and confidences are illustrative.

```python
benchmark = {"US": 0.40, "International": 0.20, "Bonds": 0.30, "Gold": 0.10}
views = {
    "spread": po.View.relative("International", "US", 0.015, confidence=0.5),
    "income": po.View.absolute("Bonds", 0.035, confidence=0.7),
}
bl = po.black_litterman(moments, benchmark, views, risk_free_rate=0.02)
print(bl.prior, bl.posterior.expected_returns, bl.allocate(constraints=limits).weights)

posterior = po.sample_posterior(returns, model="student_t", seed=42)
print(posterior.diagnostics)
print(posterior.mean_intervals())
bayes = po.mean_variance(posterior.predictive, "utility", risk_aversion=4, constraints=limits)
tail = po.minimum_cvar(posterior.predictive_returns, confidence=0.95, constraints=limits)
print(bayes.weights, tail.weights)
```

Inspect chain diagnostics before interpreting estimates. `model="hierarchical"` uses Gaussian innovations, `"student_t"` gives outliers their own latent precisions, and `"niw"` samples an analytically tractable normal–inverse-Wishart posterior. See [Bayesian assumptions](docs/methods.md#bayesian-models) for units, priors, and memory use.

## Apply limits and backtest

Portfolios are fully invested and long-only by default. The convex optimizers accept named weight bounds, exposure limits, gross leverage, turnover and benchmark tracking error. Return floors and volatility ceilings are annual. RP with binding limits and PCA budgets can deviate from the requested shares. Inspect `diagnostics["max_budget_error"]`. To apply limits to a target such as HRP, use `minimum_tracking_error(moments, hrp.weights, constraints=limits)` and inspect the resulting active risk.

```python
budget = {"US": 0.25, "International": 0.25, "Bonds": 0.40, "Gold": 0.10}

def allocate(history):
    forecasts = po.estimate(history, method="diagonal", shrinkage=0.05)
    return po.risk_parity(forecasts, budgets=budget)

run = po.walk_forward(
    returns, allocate, lookback=252, rebalance="monthly",
    execution_lag=1, transaction_cost_bps=2.5,
)
print(run.metrics())
print(run.targets.tail())
```

The default lag places each trade at the next observation's close. New weights start earning returns in the following period. Holdings drift between rebalances. Fees apply to the full absolute change in instrument weights, including initial purchases. See [execution conventions](docs/methods.md#execution-and-metrics).

## Reproduce the historical comparison

```bash
python -m examples.compare
python -m examples.chart
```

The comparison evaluates 18 configurations using the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The archive stays in `.cache/`. The scripts write aggregate metrics, diagnostics, risk-budget errors and a chart to `results/`. Both directories are ignored by Git. Follow the provider's usage terms and keep the underlying data private.

[![Historical results for 18 portfolios, ordered by realized volatility](docs/comparison.png)](docs/benchmark.md)

The [study notes](docs/benchmark.md) explain the estimation windows, illustrative views, concentration, and limits of interpreting this historical sample.
