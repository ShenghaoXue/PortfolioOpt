# PortfolioOpt

Build long-only portfolios from adjusted closes or historical simple returns. Compare named strategies with equal weighting, inspect the fills behind a result and replay the plan under a new name.

[Experiment guide](docs/workflow.md) · [Methods and numerical checks](docs/methods.md) · [Covariance estimators](docs/shrinkage.md)

## Install and try it

Python 3.11 or newer is required. The reporting extra adds plots. The examples extra includes plotting and the optional ETF download.

```sh
python -m pip install "portfolio-opt[reporting] @ git+https://github.com/ShenghaoXue/PortfolioOpt.git"
```

From a repository checkout, the following example uses a synthetic price CSV and needs no network access after installation. Choose a fresh name for each run.

```sh
python -m pip install -e ".[dev,examples]"
python -m examples.quickstart
portfolio-opt validate examples/monthly.json
portfolio-opt run examples/monthly.json
portfolio-opt show outputs/monthly_risk
portfolio-opt run outputs/monthly_risk --name monthly_risk_v2 --buy-bps 5 --sell-bps 8
portfolio-opt compare outputs/monthly_risk outputs/monthly_risk_v2
```

## Python

The two equity holdings together must account for 20% to 60% of total target wealth. The remaining risky weight goes to bonds. Cash is fixed at 10% and earns an annual effective rate of 2%.

```python
import portfolio_opt as po

strategy = po.Pipeline(
    name="risk_budget",
    covariance=po.LedoitWolf(),
    allocation=po.RiskParity(budget=po.EqualBudget()),
    cash=po.FixedCash(weight=0.10, annual_rate=0.02),
    constraints=po.Constraints(
        class_bounds={"Equity": {"lower": 0.20, "upper": 0.60}},
    ),
)
study = po.Experiment(
    name="monthly_python",
    prices="examples/prices.csv",
    asset_classes={"A": "Equity", "B": "Equity", "C": "Bonds"},
    pipelines=[strategy],
    training=po.Rolling(252),
    rebalance="monthly",
    rebalance_timing="next_period_start",
)
ready = study.validate()
print(ready.skipped)
result = study.run()
print(result.performance)
print(result.strategies["risk_budget"].fills.head())

saved = po.load_experiment("outputs/monthly_python")
variant = saved.replay("monthly_python_v2")
variant.buy_bps = 5
comparison = po.compare_experiments(saved, variant.run())
print(comparison.performance)
```

Supply exactly one of `prices` or `returns`, as a date-indexed DataFrame or a wide CSV with a date column first. Use decimals for returns. A 252-return window needs 253 complete closes or 252 supplied returns. The first supplied return counts. For an in-memory experiment, pass `prices=closes` or `returns=panel` again to `saved.replay`. Loading saved tables needs no market file.

## Read a result

The report shows total return, annualized return, annualized volatility, annualized one-way turnover, Sharpe and Calmar over the common dates of successful strategies and the benchmark. The manifest gives the dates, input fingerprint, rates, solver diagnostics, warnings and reasons for undefined ratios. Failed or skipped strategies remain available for inspection. The comparison never ranks them.

- `result.strategies[name]` and `result.benchmark` expose the same nine ledgers. Use `.daily` for performance indexed by session, `.targets` for weights by information cutoff, or `.tables["fills"]` for individual trades.
- `outputs/<name>/summary/` contains performance, risk and turnover CSVs and, with the reporting extra, wealth, drawdown and target allocation plots.
- The experiment directory is private working data. Keep it local. Reports use CSV, JSON and PNG. The raw market panel is never copied into the report.

**Timing and look-ahead.** The outgoing portfolio earns the execution session's return. Trades settle at that close after a minimum one-session lag. A missing holding exits at its next observed value, or at its last mark if no observation follows. The future observation used for a suspension can affect wealth and purchases before reopening. Extending the panel may turn a delisting into a suspension. Each report discloses its panel end.

## Other ways to use the package

- Run `python -m examples.etf_prices` to download a [version-pinned Yahoo Finance snapshot](https://github.com/manisahni/marketdata/tree/2fb2b903b2f3f4414a8f98a0a2a6088293d21dfb). The example checks its SHA-256 digest, selects daily adjusted closes for SPY, EFA and IEF from 2021 through 2025, saves `inputs/etfs.csv` and runs a monthly experiment. Use `--reuse --name etfs_again` to reuse your local file. See the [upstream data-use notice](https://pypi.org/project/yfinance/).
- Use `po.notebook_pipeline("ARP_STD", pca=True, lower=0, upper=0.06)` to construct a named risk-budget rule. The [18 paired presets](docs/methods.md#paired-allocation-rules) include explicit asset and PCA paths.
- To compute a single allocation, use `po.risk_parity(po.estimate(returns, method="ledoit_wolf"))`. Standalone functions validate their own labeled inputs and return forecasts or allocations without writing files.
- Run `python -m pytest -q` and `ruff check .` for the offline verification suite. The [archived industry study](docs/benchmark.md) records earlier accounting conventions.
