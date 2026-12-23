# Experiment guide

[Quick start](../README.md) · [Equations and tests](methods.md) · [Runnable JSON](../examples/monthly.json)

## One plan

Build a `Pipeline` for each named strategy, then put the pipelines in one `Experiment`. All pipelines share the market calendar, starting portfolio and fee schedule. A separate equal-weight benchmark uses actual eligible assets, no strategic cash and no optional limits. It uses the same closing marks and fees.

Use `po.from_config(path)` or `po.Experiment.from_config(path)` for JSON, safe YAML or TOML. Nested `type` keys refer to `po.REGISTRY[group]`. Fields match the Python constructors. For example, these fragments describe the same estimator and allocation in a pipeline.

```yaml
covariance:
  type: ledoit_wolf
allocation:
  type: risk_parity
  budget:
    type: equal
```

```toml
covariance = { type = "ledoit_wolf" }
allocation = { type = "risk_parity", budget = { type = "equal" } }
```

The complete [JSON file](../examples/monthly.json) and these flags specify the same study.

```sh
portfolio-opt run --name monthly_risk --prices examples/prices.csv --strategy risk_budget \
  --asset-classes '{"A":"Equity","B":"Equity","C":"Bonds"}' \
  --covariance ledoit_wolf --allocation risk_parity --budget equal \
  --lookback 252 --rebalance monthly --rebalance-timing next_period_start \
  --cash 0.10 --cash-rate 0.02 --class-lower Equity=0.20 --class-upper Equity=0.60
```

Use `portfolio-opt validate` with the same arguments for preparation only. File inputs resolve relative to the configuration file. A market flag resolves relative to the terminal's working directory and replaces the configured type and path together. Supplying both fields within one source is invalid. A component flag accepts an identifier or a JSON object. On a multi-pipeline file, use `--strategy NAME` to select which pipeline to override.

```sh
portfolio-opt validate examples/monthly.json --returns returns.csv --cash 0
portfolio-opt run --name active --prices examples/prices.csv --strategy active \
  --preset ARP_STD --pca --budget-lower 0 --budget-upper 0.60 --lookback 120
portfolio-opt run --name robust --prices examples/prices.csv --strategy robust \
  --forecast '{"type":"bayesian","model":"niw","draws":500,"seed":14}' \
  --allocation '{"type":"utility","risk_aversion":4,"mean_uncertainty":"posterior"}'
```

## Selecting components

An estimator must be explicit whenever a strategy needs one. `po.REGISTRY` exposes each component class, inputs, outputs and supported limits. `allocation_info` in [components.py](../src/portfolio_opt/components.py) resolves the measure-specific cases. Unknown identifiers, user functions, dependency mismatches and unsupported limits fail before execution. A configured component with no consumer is skipped with one warning and a manifest entry.

| Pipeline field | Python constructors | Configuration identifiers |
|---|---|---|
| `mean` | `ArithmeticMean()`, `ExponentialMean(half_life=63)`, `JamesStein()`, `Equilibrium(market_weights)`, `SuppliedMean(values)` | `arithmetic`, `ewma`, `james_stein`, `equilibrium`, `supplied` |
| `covariance` | `SampleCovariance()`, `Diagonal(shrinkage=.05)`, `LedoitWolf()`, `OAS()`, `EWMA(half_life=63)`, `SuppliedCovariance(values)` | `sample`, `diagonal`, `ledoit_wolf`, `oas`, `ewma`, `supplied` |
| `covariance` | `Shrinkage(method)` | Use the [structured or nonlinear method](shrinkage.md) itself, e.g. `{"type":"qis"}` |
| `forecast` | `WeightedPCA(n_components, theta)`, `Bayesian(model="niw", seed=7)`, `BlackLitterman(market_weights=..., views=...)` | `weighted_pca`, `bayesian`, `black_litterman` |
| `scenarios` | `Historical()`, `Predictive()`, `SuppliedScenarios(values)` | `historical`, `predictive`, `supplied` |
| `budget` inside an allocator | `EqualBudget()`, `FixedBudget(weights)`, `ClassBudget(weights)`, `FactorBudget(weights)`, `RankBudget(method)`, `ActiveBudget(lower=0)` | `equal`, `fixed`, `class`, `factor`, `rank`, `active` |
| `cash` | `FixedCash(weight=0, annual_rate=0)` | `fixed` |

A joint forecast can supply both moments. Set a separate mean or covariance to consume only the other output of weighted PCA or a Bayesian forecast. Black–Litterman takes its base covariance from `covariance` and either `prior` or `market_weights`. Select `covariance_output="conditional"`, `"predictive"` or `"mean_uncertainty"` on a posterior. For Bayesian scenario objectives, combine `forecast=po.Bayesian(...)` and `scenarios=po.Predictive()`. Seeds are reproducible, and every retained draw is used.

| Allocation and identifier | Inputs | Optional hard limits |
|---|---|---|
| `EqualWeight()`, `equal_weight` | Eligible names. The paired PCA variant adds factor attribution. | None |
| `InverseRisk(method)`, `inverse_risk` | Standalone risks from returns | Class and turnover for the PCA fit only |
| `RiskParity(budget)`, `risk_parity` | Volatility uses covariance. Downside and fourth moment use scenarios. | Log volatility supports class, turnover and tracking error. Share-error fits support class and turnover. Log scenario parity has no optional limits. |
| `PCARiskParity(budget)`, `pca_risk_parity` | Returns and a volatility covariance or downside scenarios | Class and turnover |
| `KurtosisFactorRiskParity(budget)`, `kurtosis_factor_risk_parity` | Returns and PCA, loadings or factor returns | Class and turnover |
| `HierarchicalRiskParity()`, `hierarchical_risk_parity` | Covariance | None |
| `MinimumVariance()`, `minimum_variance` | Covariance, plus mean for a return floor | Class, turnover and tracking error |
| `MaximumReturn()`, `maximum_return` | Mean, plus covariance for a volatility or tracking limit | Class, turnover and tracking error |
| `QuadraticUtility()`, `utility`, `MaximumSharpe()`, `maximum_sharpe` | Mean and covariance | Class, turnover and tracking error |
| `EfficientFrontier(point=2, points=10)`, `efficient_frontier` | Mean and covariance. The point is zero-based. | Class, turnover and tracking error |
| `MaximumDiversification()`, `maximum_diversification` | Covariance | Class, turnover and tracking error |
| `MinimumTrackingError(target=None)`, `minimum_tracking_error` | Covariance. The target defaults to equal weights. | Class, turnover and tracking error |
| `MinimumCVaR()`, `minimum_cvar`, `ScenarioUtility()`, `scenario_utility` | Historical, supplied or predictive one-period scenarios | Class and turnover |

Use `Pipeline(max_budget_error=...)` to stop when the largest absolute share error exceeds a threshold. Otherwise approximate solutions have a diagnostic. A failure preserves completed history. Numerical failure and economic ruin have separate statuses.

## Market inputs and dates

Price and return columns are unique string asset names. Use unique ascending trading dates. Pass adjusted closing prices including distributions, or simple close-to-close returns dated by their ending sessions. For a reopening, supply the cumulative move since the previous observation. A zero is a real observation. A missing observation prevents an incoming allocation.

`Rolling(252)` counts 252 return rows ending at the cutoff. A price series needs an earlier observed close to establish the first return. A complete training window and presence on the execution date qualify an asset. A missing mark between trades has zero valuation change until reopening. It remains missing in the training panel. The eligible set can change at each decision.

- `Fixed("2022-01-03", "2023-12-29")` selects inclusive return dates. Its end must precede the first cutoff. Repeated fits on identical samples can reuse the same estimates. Views can change later. With a fixed sample, a newly listed name needs usable supplied forecasts to enter.
- `signal_lookback` and `covariance_lookback` on a pipeline select trailing signal and covariance or historical risk windows. With rolling training the longest requested window determines warm-up. Centered full PCA requires more observations than eligible assets.
- `daily`, `weekly`, `biweekly` and `monthly` schedules use actual sessions. Weekly periods start Monday. Two-week periods are anchored to Monday 1970-01-05. `period_end` trades at the last observed session of the period. `next_period_start` trades at the first session of the next. The terminal panel date only counts as a period end when the next weekday falls in a new period.
- `execution_lag` counts back from the close in supplied sessions. One is the minimum and the default. An execution on Monday with Friday's cutoff leaves Monday's return with the old holdings. New holdings earn from Tuesday.
- `validate()` prepares the schedule, data, eligibility, input dimensions, bounds and class membership for every decision. `run()` reuses this preparation until the plan or bound data changes. Unavailable required inputs or impossible dates skip the affected pipelines before fitting. `ready.warnings` and `ready.skipped` describe the issues. The manifest preserves them.

## Supplied forecasts, views and exposures

Vectors are mappings or labeled Series. Matrices are labeled DataFrames, with asset rows for loadings, date rows for returns and matching row and column names for covariances. Use annual decimal means and covariances, one-period scenarios and one-period Bayesian priors. A JSON matrix can be a mapping of row names to column mappings or a split object with `index`, `columns` and `data`. `{"csv":"file.csv"}` reads a matrix using the first column as its index.

Use `{"as_of":{"2025-02-03":...}}` for dated snapshots. Each cutoff selects the latest available snapshot. For scenarios supplied as a CSV, put ISO dates such as `2025-02-03` in the first column and name it `date`. The fit excludes observations after the cutoff. Scenarios with ordinary row identifiers are treated as available for the whole study.

```python
import portfolio_opt as po

views = po.Dated(
    {
        "2025-02-03": {"spread": po.View.relative("A", "B", 0.025, 0.75)},
        "2025-03-03": {"basket": po.View({"A": 0.5, "B": 0.5, "C": -1}, 0.01, 0.5)},
    }
)
updated = po.Pipeline(
    "views",
    po.QuadraticUtility(risk_aversion=4),
    covariance=po.LedoitWolf(),
    forecast=po.BlackLitterman(
        market_weights={"A": 0.25, "B": 0.25, "C": 0.50},
        views=views,
        covariance_output="predictive",
    ),
)
```

The first view applies from its availability date. A later snapshot replaces the whole set. Use `omega` instead of confidences for an explicit view-error covariance. `po.View.absolute("A", 0.06, 1.0)` is an exact absolute view.

## Holdings, limits and fees

Let $c$ be the fixed cash share. All asset targets are nonnegative and sum to $1-c$. A bound on Equity applies to $\sum_{i\in Equity} w_i$ including cash in the denominator. Each named class has one or both of `lower` and `upper`, with defaults 0 and 1. Use exactly one static class per asset and the reserved class `Cash` for the cash mandate. A positive floor on a class without members cannot be met. A strategy at 100% cash skips risky estimation subject to its mandates.

```python
limits = po.Constraints(
    asset_classes={"A": "Equity", "B": "Equity", "C": "Bonds"},
    cash_weight=0.10,
    class_bounds={"Equity": {"lower": 0.20, "upper": 0.60}},
)
limits.check({"A": 0.50, "B": 0.10, "C": 0.30})
```

This form is for standalone calls. In an experiment pass `asset_classes` to `Experiment`, use `FixedCash` on the pipeline, and omit `previous`. The ledger supplies actual holdings for `max_turnover`. With annual covariance, `max_tracking_error` uses reference weights in `benchmark`. These weights define a mathematical target only. Equal weighting is the sole performance benchmark.

1. The opening portfolio is marked at the first decision cutoff. `initial_holdings` is a vector of fractional shares for prices or marked amounts for returns. `initial_cash` defaults to one for pure cash funding and zero when holdings are supplied. Only strategic cash accrues interest. The effective rate per session is $(1+r)^{1/A}-1$.
2. At each close mark the outgoing holdings. A gap between rebalances has zero change until the full reopening move. For a missing asset at an execution, sell it completely using its next observed price or cumulative return. With no subsequent value, use its last mark. The fill records both the scheduled date and the observation date.
3. Given pre-trade wealth $W$, marked holdings $v_i$ and desired weights $w_i$, solve the scalar equation
   $$W'=W-f_b\sum_i(w_iW'-v_i)_+-f_s\sum_i(v_i-w_iW')_+.$$
   Here $f_b$ and $f_s$ are `buy_bps` and `sell_bps` divided by 10,000. Both default to zero. Sales fund buys immediately, including their fees. The first purchases pay fees. The funding cash leg has no trade charge.
4. Planned turnover is half the absolute change from the decision-date portfolio, including every departing asset. Executed turnover is $(\mathrm{purchases}+\mathrm{sales})/(2W)$. Full initial investment with zero fees is 50%, and a complete rotation between two assets is 100%. Only initial funding is exempt from a turnover limit. Market drift and fees can make executed turnover differ from planned turnover.
5. Quantities stay fixed between trades. Returns-based holdings use synthetic units, starting at a unit value of one when a position opens. An all-asset loss books the complete portfolio loss if no cash remains. The strategy stops with `ruin`. The final close has no extra liquidation.

**Look-ahead in suspension exits.** The next observation can affect proceeds and buying power before reopening. The position has already closed, so reopening cannot generate a second gain, loss or sale on it. Only the exit mark uses future value. The estimator first sees that observation on its actual date. Extending the panel can turn an apparent delisting into a suspension. Check the panel end and assumption in `manifest.json` and the report before interpreting a comparison.

## Results and replay

`study.run()` creates `outputs/<name>/`. Set `output_dir` to change the parent, or use `run(save=False)` for an in-memory run. An existing directory is never replaced. `config.json` stores resolved settings, numeric inputs or references, and the declared market type. An in-memory market has a fingerprint for rebinding. `manifest.json` records the source fingerprint, periods, rates, seeds, software versions, timestamps, input warnings, skipped components and pipelines, solver diagnostics and failures.

Each strategy directory in `strategies/` and the internal `benchmarks/equal_weight/` has its own configuration and these CSVs. Access them via `result.strategies[name].tables[key]` or `result.benchmark.tables[key]`.

| Key | Record |
|---|---|
| `target_weights` | Information cutoff, execution date, membership, risky and cash targets |
| `holdings` | Nonzero closing quantities, marks, values and drifted total weights |
| `orders`, `fills` | Same-close sales then purchases. Each fill adds its source, reason, price, observation, fee and signed cash flow. |
| `returns` | Gross and net daily returns, wealth, NAV, drawdown, fees and turnover |
| `cash` | Opening balance, interest, purchases, sales, charges and closing balance |
| `turnover` | Planned versus executed one-way turnover and currency totals by execution |
| `risk_contributions` | Target and realized asset or factor shares, denominator, largest error and signed residual where defined |
| `diagnostics` | Decision status, check, active-count bounds, shrinkage, budget gaps and posterior convergence records |

`summary/performance.csv` contains exactly six measures. For $T$ aligned net returns $r_t$, annualization $A$ (default 252), annual reference $r_f$ and $W_t=\prod_{i\le t}(1+r_i)$, start with $W_0=1$ and define $d_t=W_t/\max_{0\le i\le t}W_i-1$.

| Column | Formula |
|---|---|
| `total_return` | $W_T-1$ |
| `annualized_return` | $g=W_T^{A/T}-1$ |
| `annualized_volatility` | $s=\sqrt{A}\operatorname{sd}_{T-1}(r)$ |
| `turnover` | $(A/T)\sum_t \mathrm{turnover}_t$ |
| `sharpe` | $(A\bar r-r_f)/s$ |
| `calmar` | $g/\lvert\min_t d_t\rvert$ |

The first funding fee belongs to the execution date. A pipeline's cash rate is its default Sharpe reference. `sharpe_rate` overrides the reference for the comparison. Undefined ratios are NaN with reasons. `risk.csv` and `turnover.csv` summarize risk gaps and trading totals separately. The reporting extra creates `nav.png`, `drawdown.png` and `allocation.png`. Each shows the dates and exit assumptions.

`po.load_experiment(directory)` opens saved artifacts without running a model or opening the market source. `saved.replay("new_name", returns=panel)` binds a fresh plan. An individual strategy's `.metrics()` uses its full recorded history and the experiment's annualization and Sharpe reference.

`po.compare_experiments(first, second)` accepts paths or loaded results, shows differing assumptions and input fingerprints and recomputes metrics from the saved net returns on the common sessions. Pre-existing holdings remain in place. Inspect `.exit_assumptions` for each panel end and `.undefined_metrics` for missing ratios. When the benchmark fails or there is no intersection, the comparison states that there is no shared evaluation interval.
