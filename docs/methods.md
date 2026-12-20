# Methods and conventions

[Quick start](../README.md) · [Walk-forward results](benchmark.md) · [Python source](../src/portfolio_opt/)

## Inputs and estimates

The data contract is one observation per row, one asset per column. Use a unique increasing index and unique string asset names. All returns are arithmetic decimals. Align instruments and decide how to handle missing history before fitting. `returns_from_prices` requires positive, complete prices and computes simple returns without filling gaps. Use total-return or adjusted prices when distributions matter.

`estimate` returns `Moments`. For $A$ observations per year, it multiplies the one-period arithmetic mean and covariance by $A$. Forecast volatility is the square root of annual variance. This convention assumes no serial covariance and does not forecast compounded wealth. `Moments` also accepts external annual estimates. Covariance labels are aligned to the mean, materially indefinite or asymmetric matrices are rejected, and tiny negative eigenvalues from numerical noise are clipped.

| Estimator | Computation |
| --- | --- |
| `sample` | Sample mean and covariance with denominator $n-1$ |
| `diagonal` | $(1-s)C + s\,\mathrm{diag}(C)$ with $s=0.05$ by default. Here $\mathrm{diag}(C)$ keeps only diagonal entries. |
| `ledoit_wolf`, `oas` | Scikit-learn shrinkage toward a scaled identity, with maximum-likelihood covariance normalization |
| `lw_unknown_mean` | Scaled identity with a finite-sample correction for estimating the mean |
| `oas_extended` | Experimental OAS extension using fourth moments, with maximum-likelihood normalization |
| `lw_diagonal`, `lw_constant_correlation`, `lw_single_factor` | Estimate a target weight while preserving each sample variance |
| `lw_constant_covariance` | Shrink variances toward their average and covariances toward a separate average |
| `qis`, `lis`, `gis` | Quadratic, linear and geometric inverse shrinkage of the sample spectrum. Only `qis` supports more assets than centered degrees of freedom. |
| `ewma` | Normalized weights proportional to $2^{-\mathrm{age}/h}$. Both moments use these weights. The covariance correction divides by $1-\sum_i a_i^2$ for normalized weights $a$. |

A fitted `Moments` object records `covariance_method` and `shrinkage_intensity`. The latter is the scalar target weight for linear shrinkage and `None` otherwise. Only `diagonal` uses the explicit `shrinkage=` argument. The `lw_*` and inverse shrinkage methods use $n-1$ for $n$ rows. See the [shrinkage guide](shrinkage.md) for assumptions, formulas, reference checks and a matched comparison.

Even with annual forecasts, `returns`, scenario losses, and Bayesian prior inputs are **per observation**. Macroeconomic views, mean-variance targets, the risk-free rate, and tracking-error limits are **annual**.

## Convex allocations

Weights sum to one. `Constraints` uses zero and one as default lower and upper bounds. A partial bound mapping overrides individual assets. A full vector is required for previous holdings and benchmarks. An `Exposure` can represent a group sum or an arbitrary signed linear combination. Negative lower bounds enable short positions in the mean-variance, tracking, and scenario optimizers.

- `max_gross` bounds $\sum_i |w_i|$.
- `max_turnover` bounds $\sum_i |w_i-w_i^{old}|$. Pass the relevant drifted holdings in `previous`.
- `max_tracking_error` bounds $\sqrt{(w-b)^\top\Sigma(w-b)}$ relative to `benchmark`.
- `target_return` is a floor. `target_volatility` is a ceiling. They need not bind.

`mean_variance` implements the [Markowitz problem](https://docs.mosek.com/portfolio-cookbook/markowitz.html). Write $v=w^\top\Sigma w$, $r=\mu^\top w$ and let $\gamma>0$ denote risk aversion.

| Objective | Criterion |
| --- | --- |
| `min_variance` | Minimize $v$ |
| `max_return` | Maximize $r$, optionally within a volatility budget |
| `utility` | Maximize $r-\gamma v/2$ |
| `max_sharpe` | Maximize $(r-r_f)/\sqrt{v}$ over portfolios with positive excess return |

The first three accept an optional penalty `l2` times the sum of squared weights. For an [ellipsoidal mean uncertainty set](https://docs.mosek.com/portfolio-cookbook/robustopt.html), pass the covariance $U$ **of the annual mean estimate** as `mean_uncertainty`. The return objective or floor then uses $r-\rho\sqrt{w^\top U w}$, with radius $\rho$. Under independent observations and an unweighted sample mean, $U=A\Sigma/n$ for annual $\Sigma$. Returned `expected_return` remains nominal. `diagnostics["worst_case_return"]` records the adjusted value.

For maximum Sharpe, the solver sets $x=tw$, imposes $(\mu-r_f\mathbf{1})^\top x=1$, and minimizes $x^\top\Sigma x$. All limits apply in scaled coordinates. For numerical stability the implementation also rescales the numerator by its largest absolute coefficient and the risk by its largest eigenvalue. These positive constants leave the normalized optimizer unchanged. `maximum_diversification` uses individual volatilities as the numerator coefficients. Both ratios require a positive attainable numerator and nonzero risk. For singular covariance matrices the solver checks whether a feasible portfolio can achieve a positive numerator at zero risk and raises an error if so. `efficient_frontier` traces minimum variance under rising return floors. A constant achievable mean produces a single point. `minimum_tracking_error` minimizes annual active variance against a target, which is useful when implementing an unconstrained allocation subject to mandates.

The convex programs use CVXPY and Clarabel. A solver may retry at its standard tolerance if a tighter solve stalls. Infeasible problems, inaccurate final status and excessive constraint residuals raise `OptimizationError`. Input errors raise `ValueError`. A failed solver never substitutes a benchmark portfolio.

### Scenario objectives

`minimum_cvar` minimizes [Rockafellar–Uryasev expected shortfall](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) over equally weighted scenarios. For loss $\ell_i=-r_i^\top w$ and confidence $\alpha$, minimize

$$
q+\frac{1}{n(1-\alpha)}\sum_i \max(\ell_i-q,0).
$$

The reported VaR and CVaR are losses over **one period**. Fractional tail mass and ties at the cutoff are included. The optional return floor uses an annualized sample mean. With 60 monthly returns and 95% confidence, the empirical tail contains only three observations.

`scenario_utility` minimizes the log of the sample average of $\exp(-\gamma w^\top r_i)$, up to constants and positive scaling. This is a finite-sample exponential utility decision. A distribution with heavy tails may have no finite population exponential moment. For posterior samples use `posterior.predictive_returns` as the scenario panel and pass the correct `periods_per_year`.

## Risk budgets and clustering

Every allocation includes fractional volatility contributions $w_i(\Sigma w)_i/(w^\top\Sigma w)$. Hedges can have negative contributions. At zero variance these shares are undefined and reported as NaN. A risk budget is a requested **share of risk**, distinct from an asset weight.

### Asset risk parity

For positive budgets $b$ summing to one, `risk_parity` uses damped Newton steps on

$$
\frac12 x^\top\Sigma x - \sum_i b_i\log x_i,\qquad x_i>0.
$$

Normalizing $x$ by its sum preserves fractional contributions. Zero budgets exclude their assets. The unconstrained solver preconditions by standalone volatility and checks achieved shares. An exact solution may fail to exist for a riskless positive combination. With `constraints` the log-budget program imposes limits on $x/\sum x$ and remains long-only. Binding constraints can prevent exact parity. Inspect `diagnostics["risk_shares"]` and `diagnostics["max_budget_error"]`. See the [risk budgeting formulation](https://docs.mosek.com/portfolio-cookbook/risk_parity.html).

`scenario_risk_parity` uses the same log term with a different homogeneous loss. Downside deviation uses $E[\min(r^\top x,0)^2]/2$. The fourth-moment variant uses $E[((r-\bar r)^\top x)^4]/4$. Their normalized Euler contributions correspond to downside deviation and the fourth root of the central fourth moment. Standardized kurtosis is scale invariant. It is unsuitable for this degree-one attribution. Expect tail measures to be sensitive to the observation window.

### PCA budgets

`pca_risk_parity` follows the factor mapping in the CPPI research notebooks. It estimates an orthogonal basis $V$ from standardized data, orients each component by its largest loading, and rotates raw returns into that basis. Squared loadings map asset budgets to factor budgets via $b^\top(V\circ V)$. The factor risk model shrinks the rotated covariance toward its diagonal. The optimizer still trades the original assets, with factor exposures $V^\top w$.

Multistart SLSQP minimizes squared factor-share errors under long-only limits. The problem is nonconvex. A high common-factor loading can make equal factor budgets unattainable. A position cap can reduce concentration while increasing the residual. Always examine `factor_budgets`, `factor_risk_shares` and `max_budget_error` in the diagnostics. This implementation requires full-rank centered returns and uses every component.

### Kurtosis-based factor risk parity

`kurtosis_factor_risk_parity` implements the factor attribution and objective in [Bosch and Borovkova (2024), equations 11 and 13–19](https://ssrn.com/abstract=4943995). The asset weights $w$ sum to one. For the $T \times N$ matrix $X$ of column-centered asset returns, let $p=Xw$. The per-observation risk and its normalized gradient are

$$
R(w)=\left(\frac{1}{T}\sum_t p_t^4\right)^{1/4},
\qquad g=\frac{\nabla R}{R}=\frac{X^\top p^{\circ 3}}{\sum_t p_t^4}.
$$

For an $N \times M$ loading matrix $A$ with independent columns, the factor exposures are $y=A^\top w$. With $A^+$ the Moore–Penrose inverse, the factor shares, idiosyncratic share and objective are

$$
s=y\circ(A^+g),\qquad s_{\mathrm{idio}}=1-\sum_j s_j,
\qquad \min_w\sum_{j=1}^M(s_j-b_j)^2.
$$

Each share uses **total** portfolio risk as its denominator. The residual can be negative when it offsets factor risk. For example, shares of 55% and 35% leave 10% in the residual. With equal budgets, the largest gap is 15 percentage points. For $A=I$ the formula reduces to asset-level fourth-moment parity.

Choose one source of loadings. Each asset needs positive sample volatility.

- `loadings` takes a DataFrame indexed by asset name with one column per factor. Row order is aligned to the returns.
- `factor_returns` takes a panel with exactly the same dates as the asset returns. Each asset is regressed on the factors with an intercept. Only the slopes enter $A$. Supply excess returns when the factor specification requires them. To use different data for fitting exposures and measuring risk, estimate the slopes separately and pass `loadings`.
- `n_components` selects the leading directions from the standardized-return PCA above. With no arguments the model uses all components. The retained count cannot exceed the rank of the centered panel. Risk is measured on the original asset returns. Scaling or flipping an individual loading column cancels between its exposure and marginal risk.

Supply nonnegative `budgets` summing to one by **factor name** (e.g. `PC1` and `PC2`), or omit them for $1/M$ each. A zero target asks for zero contribution. It need not exclude any particular asset.

The solver first tries an exact fourth-moment budget in portfolios formed from the columns of $(A^+)^\top$, oriented using equal-weight exposures. It accepts this solution only if it fits the budgets and asset limits. Otherwise multistart SLSQP minimizes the squared gaps in asset weights. The analytic gradient uses scenario products, avoiding an $N^2 \times N^2$ co-kurtosis matrix. The objective is nonconvex, so the fit can be approximate and solutions need not be unique.

The default portfolio is long-only. `max_weight` caps each long position. `max_short` caps the **sum** of absolute short positions, so `max_short=0.30, max_weight=1.30` permits up to 130% long and 30% short. These are limits, with no requirement to borrow.

Inspect `diagnostics` after each fit. `factor_budgets`, `factor_risk_shares`, `idiosyncratic_risk_share` and `max_budget_error` describe the fit. `loadings` and `factor_exposures` use the original factor units. `total_risk`, `factor_risk_contributions` and `idiosyncratic_risk` are amounts per observation. `risk_shares` gives asset-level fourth-moment shares. The standard `Allocation.risk_contributions` field still reports volatility shares using sample covariance.

### Hierarchical risk parity

Following [López de Prado](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=2708678), `hierarchical_risk_parity` builds a dendrogram, orders the leaves, and bisects the ordered list recursively. Distance is $\sqrt{(1-\rho_{ij})/2}$ by default. `distance="profile"` clusters Euclidean distances between rows of that distance matrix, matching the two-stage distance variant. Choose `single`, `complete`, `average`, or `ward` linkage.

Each child cluster gets an inverse-variance proxy portfolio. A left child of variance $v_L$ receives $v_R/(v_L+v_R)$ of the parent. Two zero-risk children split equally. No inverse of the entire covariance is needed. Ties in distances can change leaf order. Inspect `diagnostics["linkage"]` and `diagnostics["order"]`. HRP has no requirement to equalize individual risk shares.

## Black–Litterman

Supply market weights or an explicit prior. With market weights, reverse optimization gives annual total return prior $\pi=r_f\mathbf{1}+\delta\Sigma w_m$. Each row of the pick matrix $P$ describes one named view. Use an annual total return for a single-asset view and an annual spread for a long-short view. More general baskets are supported by `View(coefficients, expected_return)`. Input historical means do not enter the calculation unless supplied as a prior.

For $T=\tau\Sigma$ and view-error covariance $\Omega$, the update is

$$
K=TP^\top(PTP^\top+\Omega)^{-1},\qquad \mu_{BL}=\pi+K(q-P\pi).
$$

The implementation solves in view space, admits consistent redundant exact views and rejects contradictory exact views. It computes mean uncertainty in the numerically stable form $(I-KP)T(I-KP)^\top+K\Omega K^\top$. The `posterior` uses $\Sigma$ with the updated means. The `predictive` covariance also adds uncertainty about those means. With no views and an admissible market portfolio, `allocate()` uses the original covariance and reverse-optimization risk aversion, recovering the market optimum when unique.

The confidence rule is a closed-form version of the isolated-view tilt in [Idzorek's guide](https://people.duke.edu/~charvey/Teaching/BA453_2005/Idzorek_onBL.pdf). Set $\Omega_{ii}=(1-c_i)P_iTP_i^\top/c_i$. Default confidence is 50%. A zero-confidence view is omitted and a 100% view has zero error variance. A single view moves its prior projection by exactly the stated fraction of the surprise. Multiple views interact. For correlated errors supply a labeled `omega` DataFrame and omit individual confidences.

## Bayesian models

The hierarchical design draws on [Greyserman, Jones and Strawderman (2006)](https://www.sciencedirect.com/science/article/pii/S0378426605000889). The implementation uses proper, configurable priors and adds a Student-t likelihood. It does not claim to reproduce their empirical study.

Let $d$ be the asset count, $n$ the window length, $C_0$ the target **one-period** covariance, $\kappa$ the prior mean strength, $s$ the covariance strength, and $\nu_0=d+1+s$. The default $C_0$ is diagonal sample variance, $\kappa=0.1n$, and $s=3$. The first two defaults use the estimation window. Explicit prior covariance and strength avoid this data dependence.

For a Gaussian model $f=1$. For a Student-t with degrees of freedom $\nu>2$, $f=\nu/(\nu-2)$. Set $\Psi_0=s C_0/f$. Under the [SciPy inverse-Wishart scale convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.invwishart.html), the model is

$$
S\mid a\sim IW(\nu_0,a\Psi_0),\qquad
\mu\mid S,m\sim N(m\mathbf{1},S/\kappa),\qquad
r_i\mid\mu,S,u_i\sim N(\mu,S/u_i).
$$

- `niw` fixes $m$ to `prior_mean`, $a=1$, and $u_i=1$. The joint posterior can be sampled independently. This conjugate case provides an analytical test.
- `hierarchical` sets $u_i=1$ and learns $m\sim N(m_0,v_0)$ and $a\sim\mathrm{Gamma}(2,2)$, where $m_0$ is `prior_mean` and $v_0$ is the average target variance. Gamma arguments here are shape and rate.
- `student_t` learns those hyperparameters and the observation precisions $u_i\sim\mathrm{Gamma}(\nu/2,\nu/2)$. The default $\nu=6$ is fixed. Conditional return covariance after integrating out the future precision is $fS$.

### Gibbs updates and outputs

Set $h=\sum u_i$, $\bar r_u=\sum u_i r_i/h$ and $D=\sum u_i(r_i-\bar r_u)(r_i-\bar r_u)^\top$. Draw $S$ and $\mu$ as a block, integrating out $\mu$ in the first step. For $g=\bar r_u-m\mathbf{1}$,

$$
S\mid\cdot\sim IW\left(\nu_0+n, a\Psi_0+D+\frac{\kappa h}{\kappa+h}gg^\top\right),
\quad
\mu\mid S,\cdot\sim N\left(\frac{h\bar r_u+\kappa m\mathbf{1}}{h+\kappa},\frac{S}{h+\kappa}\right).
$$

The inverse-Wishart degrees of freedom use the number of observations. The mean precision uses the sum of latent precisions. Writing $H=S^{-1}$, the remaining updates are

- $m$ has variance $v=(\kappa\mathbf{1}^\top H\mathbf{1}+1/v_0)^{-1}$ and mean $v(\kappa\mathbf{1}^\top H\mu+m_0/v_0)$.
- $a$ has Gamma shape $2+d\nu_0/2$ and rate $2+\mathrm{tr}(\Psi_0 H)/2$.
- Each $u_i$ has Gamma shape $(\nu+d)/2$ and rate $(\nu+(r_i-\mu)^\top H(r_i-\mu))/2$.

`mean_draws` and `covariance_draws` are in one-period units with chain and draw as their first two axes. The latter holds $fS$. One-step predictive covariance is $E[fS]+\mathrm{Cov}(\mu)$. `predictive` annualizes that one-step covariance linearly. For a multi-period forecast sharing the same unknown parameters across all future periods, uncertainty can accumulate differently. `predictive_returns` contains one simulated future return per retained draw.

Use [rank-normalized split R-hat](https://python.arviz.org/projects/stats/en/stable/api/generated/arviz_stats.rhat.html), [bulk and tail effective sample size](https://python.arviz.org/projects/stats/en/stable/api/generated/arviz_stats.ess.html), and sensitivity to seeds and priors. Diagnostics cover means, standard deviations, pairwise correlations and learned global hyperparameters. Latent observation precisions are not stored. A high R-hat, small ESS or unstable weights warrants more investigation. Good mixing alone cannot establish forecast quality. The covariance draws require approximately $8 \times \mathrm{chains}\times \mathrm{draws}\times d^2$ bytes plus working arrays. The dense samplers are intended for moderate universes.

## Execution and metrics

`walk_forward` calls the strategy on a copy of the last `lookback` observations through decision date $t$. A positive integer frequency counts observations starting at the first complete window. Calendar frequencies select the last observed session of a month, quarter or year. `backtest` accepts an already constructed decision-date DataFrame. The caller is responsible for ensuring external targets contain no future information.

With lag $L$, a trade executes at the close of $t+L$. Its first return ends at $t+L+1$. Default $L=1$ follows the next-close convention in the CPPI notebooks. Zero lag assumes execution at the signal close. No return observed while calculating a signal is credited to its new allocation.

- `targets` is indexed by signal dates. `trades` records the change from drifted holdings on actual execution dates.
- `held_weights` and `daily` are indexed by the end of each invested interval, including for monthly data. `daily.trade_executed` flags an execution at the preceding close. The first trade starts from implicit cash. The uninvested estimation window is excluded.
- Weights drift by $w_i(1+r_i)/(1+w^\top r)$. Transaction costs use the full L1 trade amount, including the first purchase. The funding cash leg is free. Fee and return compound as $(1-\mathrm{fee})(1+r_p)-1$. Cost is attributed to the first period of the new holdings.
- `metrics` reports compounded annual growth, annualized sample volatility, arithmetic Sharpe with the specified annual risk-free rate, and drawdown relative to the running high including initial wealth one. Turnover is annualized. `sum_cost_rates` sums fee rates without compounding.

The optional `cppi_sleeve` resets its protected amount to a fraction of opening wealth each calendar year and discounts it from December 31 using a constant annual continuous rate. The risky fraction is the multiplier times positive cushion divided by wealth, capped by `cap`. It holds this fraction constant between decisions with no internal trading charges. The initial mix is immediate and subsequent decisions follow next-close timing. Gaps can breach the floor.

The simulator assumes fractional weights, aligned returns, and proportional fees. It omits taxes, spreads beyond the specified charge, borrow and financing costs, market impact, liquidity constraints, and forced liquidation at the end. A leveraged backtest requires particular care with these omissions.
