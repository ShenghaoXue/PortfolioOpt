# Archived ten-industry walk-forward comparison

**Historical snapshot from version 0.1.** This study used monthly returns, full traded-value turnover, pairwise HRP distances and some individual position caps. The [current workflow](workflow.md) uses one-way turnover, class bounds and a different execution ledger. Use the archived figures only with the original conventions.

From January 2005 through December 2025, **minimum variance** had the lowest annualized volatility (11.80%) and smallest peak-to-trough loss (33.69%) among the 18 configurations. **Risk parity** and **HRP** both reduced volatility relative to equal weighting and had slightly lower compound returns. **Kurtosis-based factor risk parity (KFRP)** with three principal components had the highest compound return (15.53%) and averaged 82.8% in one industry.

These figures describe one historical simulation. They do not establish future performance or a preferred investment strategy.

![Net growth, annualized volatility, drawdown and concentration by strategy](comparison.png)

## Results after modeled trading costs

The table uses 252 monthly portfolio returns and 84 decisions per configuration. Sharpe uses annualized arithmetic mean return and a zero risk-free rate. Turnover is annual gross traded value divided by portfolio value, including the initial purchase. Top weight averages each rebalance's largest target weight. Drawdown uses monthly closes and includes starting wealth.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Turnover | Top weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal weight | 10.81% | 15.06% | 0.76 | -47.79% | 0.23× | 10.0% |
| Inverse volatility | 10.48% | 14.22% | 0.78 | -46.15% | 0.23× | 13.1% |
| Minimum variance | 9.30% | 11.80% | 0.82 | -33.69% | 0.61× | 36.6% |
| Mean-variance utility | 12.32% | 17.37% | 0.76 | -47.60% | 1.54× | 73.2% |
| Robust utility | 11.02% | 15.22% | 0.77 | -43.28% | 1.58× | 58.9% |
| Max diversification | 10.41% | 13.24% | 0.82 | -35.88% | 0.61× | 32.8% |
| Minimum CVaR | 9.34% | 12.92% | 0.76 | -37.54% | 1.00× | 58.8% |
| Risk parity | 10.51% | 13.94% | 0.79 | -44.67% | 0.24× | 15.2% |
| Downside parity | 10.66% | 13.88% | 0.80 | -44.01% | 0.28× | 15.8% |
| Fourth-moment parity | 10.53% | 13.87% | 0.79 | -44.02% | 0.26× | 15.5% |
| PCA risk budgets | 14.05% | 27.05% | 0.62 | -44.78% | 1.30× | 89.1% |
| PCA with 25% cap | 11.75% | 19.40% | 0.67 | -51.36% | 0.75× | 25.0% |
| KFRP (3 PCs) | 15.53% | 25.21% | 0.70 | -46.04% | 1.28× | 82.8% |
| KFRP with 25% cap | 12.17% | 18.94% | 0.70 | -48.11% | 0.90× | 25.0% |
| HRP | 10.16% | 13.44% | 0.79 | -42.83% | 0.67× | 20.1% |
| Black-Litterman | 11.05% | 14.29% | 0.81 | -41.59% | 1.52× | 25.5% |
| Bayesian Gaussian | 12.48% | 16.73% | 0.79 | -45.80% | 1.52× | 74.5% |
| Bayesian Student-t | 12.55% | 16.45% | 0.81 | -44.28% | 1.28× | 72.7% |

### Concentration and factor risk

The unconstrained PCA fit averaged **89.1% in its largest position**. Its high return came with high realized volatility and a Sharpe of 0.62. This is an example of why factor budgets need a feasibility check.

For each decision, we measured the largest absolute difference between achieved and requested risk shares. Standard, downside and fourth-moment asset budgets each stayed within 0.000001 percentage points. PCA's average largest factor gap was **28.3 percentage points**. We added the capped variant after seeing this concentration, so treat it as a sensitivity check. Its average largest factor gap rose to **60.5 percentage points**. The 25% cap reduced volatility but produced a deeper drawdown. The PCA objective is nonconvex and these residuals describe the computed solutions.

[KFRP](methods.md#kurtosis-based-factor-risk-parity) targeted one third of total fourth-moment risk per retained factor. The average largest gap was **17.9 percentage points**. With the 25% position cap, the gap rose to **36.7 percentage points** and realized volatility fell from 25.21% to 18.94%. Both variants had a Sharpe of 0.70 at the precision shown.

The average signed idiosyncratic share fell from 20.3% to 6.2% with the cap. A smaller residual can coexist with a larger budget gap when the modeled risk concentrates in one factor. The two KFRP rows use three factors and the PCA volatility rows use ten, so their gaps reflect different targets and risk measures. The per-decision values are in `results/budget_errors.csv`.

### Bayesian diagnostics

Each model used four chains, 500 warm-up iterations and 1,500 retained draws per chain at every rebalance. Seeds are the six-digit decision year and month. The table takes the worst diagnostic across all 84 fits for each model, including means, volatilities, correlations and global hyperparameters.

| Model | Maximum R-hat | Minimum bulk ESS | Minimum tail ESS |
| --- | ---: | ---: | ---: |
| Hierarchical Gaussian | 1.0026 | 2,751 | 3,763 |
| Hierarchical Student-t | 1.0088 | 1,101 | 2,383 |

These diagnostics describe mixing for the monitored parameters. They do not test the forecasting assumptions. The market sample includes strongly correlated US equity industries, so the relative performance can change materially with a different investment universe.

## Reproduce the study

The original scripts and environment instructions are available in the [0.1 repository snapshot](https://github.com/ShenghaoXue/PortfolioOpt/tree/04fcefe/examples). The current distribution uses the daily price examples instead.

**Data.** The [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) provides the [10 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_ind_port.html). Only the monthly value-weighted section is used. The loader converts percentage points to decimals and rejects missing monthly observations or missing-value codes. The local slice contains 313 observations from December 1999 through December 2025. The provider allows research summaries and charts and prohibits redistribution of the underlying data. No raw data are included in the repository.

**Timing.** The first training window ends November 2004. The first execution is at the December close, earning the January 2005 return. Each decision uses 60 trailing months, then the window moves ahead three months. Fees are 2.5 basis points times the sum of absolute instrument weight changes from drifted holdings. Every strategy is long-only and fully invested. There is no final liquidation charge.

**Model settings.** [The comparison script](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/compare.py) uses Ledoit–Wolf covariance for the moment-based strategies. Mean-variance, robust, Black–Litterman and both Bayesian utility optimizations use risk aversion 4. Robust utility uses a unit uncertainty radius. Historical CVaR uses a 95% confidence level. HRP uses single linkage and pairwise correlation distance. Asset and factor risk budgets are equal. PCA volatility budgeting shrinks factor covariance 5% toward its diagonal. KFRP refits the first three standardized-return principal directions in each trailing window and computes fourth moments on centered industry returns.

**Views and priors.** An equal-weight reference serves as the BL market proxy. A hypothetical relative view assigns the trailing 12-month leader a three-percentage-point annual edge over the laggard at 50% confidence. This is an illustration, with no external analyst forecasts. Both Bayesian cases use the empirical priors in the [methods guide](methods.md#bayesian-models) and optimize one-period predictive moments after annualization. The Student-t case fixes six degrees of freedom.

**Reproducibility.** This run used Python 3.13.1, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, CVXPY 1.9.4, Clarabel 0.11.1, and arviz-stats 1.3.3. Source history can be revised and numerical solvers can differ across versions. The normalized return panel's SHA-256 fingerprint was `a17b3d711fe60033aadb0605943476940953075be45ccbfde5fffd7d247ccf49`. The [loader](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/industry_data.py) prints a comparable fingerprint when the study runs.
