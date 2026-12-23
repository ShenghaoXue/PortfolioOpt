# Methods and conventions

[Quick start](../README.md) · [Experiment guide](workflow.md) · [Python source](../src/portfolio_opt/)

## Inputs and estimates

The data contract is one observation per row, one asset per column. Use a unique increasing index and unique string asset names. All returns are arithmetic decimals. Standalone estimators take complete numeric samples. `returns_from_prices` requires positive observed levels, leaves gaps missing and measures each move against the previous observed close. Experiments prepare missing observations and execution marks separately. Use total-return or adjusted prices when distributions matter.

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
| `ewma` | Normalized weights proportional to $2^{-\mathrm{age}/h}$. The standalone estimator pairs both moments by default. Select a different mean with `mean_method`. The covariance correction divides by $1-\sum_i a_i^2$ for normalized weights $a$. |

A fitted `Moments` object records `covariance_method` and `shrinkage_intensity`. The latter is the scalar target weight for linear shrinkage and `None` otherwise. Only `diagonal` uses the explicit `shrinkage=` argument. The `lw_*` and inverse shrinkage methods use $n-1$ for $n$ rows. See the [shrinkage guide](shrinkage.md) for assumptions, formulas, reference checks and a matched comparison.

Even with annual forecasts, `returns`, scenario losses, and Bayesian prior inputs are **per observation**. Macroeconomic views, mean-variance targets, the risk-free rate, and tracking-error limits are **annual**.

### Separate means and joint weighted PCA

Write $m$ for the vector of $N$ sample means, $T$ for observations and $C$ for the centered covariance with divisor $T$. All three quantities are in observation units. `estimate_mean` gives $Am$ or $A\sum_t a_tx_t$ with exponential weights. `james_stein` uses the positive-part grand-mean rule

$$
d=m-\bar m\mathbf 1,\quad v=\frac{1}{NT}\sum_i s_i^2,\quad
\hat\mu=A\left[\bar m\mathbf 1+\max\left(0,1-\frac{(N-3)v}{d^\top d}\right)d\right].
$$

Here $s_i^2$ is the sample variance with divisor $T-1$. This plug-in approximation to [James and Stein's quadratic-loss estimator](https://projecteuclid.org/euclid.bsmsp/1200512173) assumes common sampling variance for individual means. For $N\le3$ or identical means it returns $Am$. `equilibrium_returns` takes an annual covariance and long-only reference weights and returns $r_f\mathbf 1+\delta\Sigma w_m$ as in the Black–Litterman prior below.

`weighted_pca_moments` follows [Sun Huixia (2023), equations 2.1–2.13](https://doi.org/10.12341/jssms22769). Let $V$ contain $k$ leading orthonormal directions of $\theta C+(1-\theta)mm^\top$ and define $P=VV^\top$. The annual outputs are

$$
\hat\mu=APm,\qquad
\hat\Sigma=A\left[PCP+\operatorname{diag}\big((I-P)C(I-P)\big)\right].
$$

The diagonal operator keeps only diagonal entries. Reconstruction keeps the full retained covariance and assumes zero residual cross-covariances. The direction-selection matrix stays private. Both variance terms use divisor $T$. At $\theta=0$ at most one mean direction is identifiable. At $\theta=1$ centered data give at most $\min(T-1,N)$ directions. Intermediate values permit up to $\min(T,N)$. The decomposition diagnoses numerical rank failure or a tie crossing the retained boundary. [Independent projector tests](../tests/test_new_math.py) check the endpoints and the full basis.

```python
import portfolio_opt as po
from examples.quickstart import example_returns

x = example_returns().iloc[:252]
mu = po.estimate_mean(x, method="ewma", half_life=21)
shrunk = po.james_stein(x)
joint = po.weighted_pca_moments(x, n_components=2, theta=0.6)
market = {"A": 0.3, "B": 0.3, "C": 0.4}
prior = po.equilibrium_returns(joint.covariance, market, risk_aversion=3)
```

## Convex allocations

All tradable weights are nonnegative and sum to $1-c$, for fixed strategic cash $c$. For an asset class $G$, `class_bounds` enforces $L_G\le\sum_{i\in G}w_i\le U_G$. `max_turnover` bounds $\tfrac12\sum_i |w_i-w_i^{old}|$ over the union of current holdings and eligible names. `max_tracking_error` bounds $\sqrt{(w-b)^\top\Sigma(w-b)}$ for specified reference weights $b$. See [holdings and fees](workflow.md#holdings-limits-and-fees). A return floor includes the annual fixed cash return. A volatility ceiling applies to the risky holdings. All normalized hard limits are checked to $10^{-7}$ or tighter.

`mean_variance` implements the [Markowitz problem](https://docs.mosek.com/portfolio-cookbook/markowitz.html). Write $v=w^\top\Sigma w$, $r=\mu^\top w+c r_c$ and let $\gamma>0$ denote risk aversion.

| Objective | Criterion |
| --- | --- |
| `min_variance` | Minimize $v$ |
| `max_return` | Maximize $r$, optionally within a volatility budget |
| `utility` | Maximize $r-\gamma v/2$ |
| `max_sharpe` | Maximize $(r-r_f)/\sqrt{v}$ over portfolios with positive excess return |

The first three accept an optional penalty `l2` times the sum of squared weights. For an [ellipsoidal mean uncertainty set](https://docs.mosek.com/portfolio-cookbook/robustopt.html), pass the covariance $U$ **of the annual mean estimate** as `mean_uncertainty`. The return objective or floor then uses $r-\rho\sqrt{w^\top U w}$, with radius $\rho$. Under independent observations and an unweighted sample mean, $U=A\Sigma/n$ for annual $\Sigma$. Returned `expected_return` remains nominal. `diagnostics["worst_case_return"]` records the adjusted value.

With zero strategic cash, the maximum Sharpe solver sets $x=tw$, imposes $(\mu-r_f\mathbf{1})^\top x=1$, and minimizes $x^\top\Sigma x$. All limits apply in scaled coordinates. For numerical stability the implementation also rescales the numerator by its largest absolute coefficient and the risk by its largest eigenvalue. These positive constants leave the normalized optimizer unchanged. `maximum_diversification` uses individual volatilities as the numerator coefficients. Both ratios require a positive attainable numerator and nonzero risk. For singular covariance matrices the solver checks whether a feasible portfolio can achieve a positive numerator at zero risk and raises an error if so. `efficient_frontier` traces minimum variance under rising return floors. A constant achievable mean produces a single point. `minimum_tracking_error` minimizes annual active variance against a target, which is useful when implementing an unconstrained allocation subject to mandates.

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

Normalizing $x$ by its sum preserves fractional contributions. Zero budgets exclude their assets. The unconstrained solver preconditions by standalone volatility and checks achieved shares. An exact solution may fail to exist for a riskless positive combination. With `constraints` the log-budget program imposes limits on $(1-c)x/\sum x$ and remains long-only. Binding constraints can prevent exact parity. Inspect `diagnostics["risk_shares"]` and `diagnostics["max_budget_error"]`. See the [risk budgeting formulation](https://docs.mosek.com/portfolio-cookbook/risk_parity.html).

`scenario_risk_parity` uses the same log term with a different homogeneous loss. Downside deviation uses $E[\min(r^\top x,0)^2]/2$. The fourth-moment variant uses $E[((r-\bar r)^\top x)^4]/4$. Their normalized Euler contributions correspond to downside deviation and the fourth root of the central fourth moment. Standardized kurtosis is scale invariant. It is unsuitable for this degree-one attribution. Expect tail measures to be sensitive to the observation window.

### Paired allocation rules

`notebook_pipeline(method, pca=False)` expands a named reference configuration into components. `notebook_allocation(returns, method, pca=True)` runs one decision. The reference is the paired study in `risk_budget_backtest_pca_only_v2.ipynb`, cells 4, 6, 7 and 9. The earlier contribution-amount fit follows `cppi_PCA_v2.ipynb`, cells 4–5. These notebooks are mathematical references only. [The paired tests](../tests/test_presets.py) reconstruct all 36 combinations independently.

For a signal window of $T$ decimal observations, let $G_t=\prod_{u\le t}(1+x_u)$, $g=G_T^{A/T}-1$, $s$ be the sample standard deviation and $D=|\min_t(G_t/\max_{1\le u\le t}G_u-1)|$. The reference signal starts the peak at the first observation. The performance report includes opening wealth. Each rank rule divides ascending average ranks by their sum. A larger score gives a larger volatility budget, including for volatility and VaR. Undefined ratios score zero.

| Identifiers | Target or rule |
|---|---|
| `volatility_rank`, `upside_volatility_rank` | $s$ or the sample deviation of strictly positive returns, zero with fewer than two positive observations |
| `momentum_rank`, `sharpe_rank`, `calmar_rank`, `VaR_rank` | $G_T-1$, $g/(s\sqrt A)$, $g/D$, $-Q_{.05}(x)$ |
| `RP_STD_equal`, `RP_STD_15_80_05`, `RP_STD_07_90_03` | Volatility shares fitted to equal or class budgets |
| `RP_DSTD_equal`, `RP_DSTD_15_80_05`, `RP_DSTD_07_90_03` | Downside shares fitted to the same profiles |
| `ARP_STD` | Positive Sharpe scores projected onto the bounded risk simplex |
| `inverse_volatility`, `inverse_downside_volatility` | Reciprocal of $s$ or $\sqrt{E[\min(x,0)^2]}$ |
| `CVaR`, `MDDN` | Reciprocal of $|E[x\mid x\le Q_{.05}(x)]|$ or $D$ |
| `equal_weight` | $1/N$ in the assets on either path, scaled by the risky share |

The class profiles target 15/80/5 or 7/90/3 percent in `Mainland Equities`, `Bonds` and `Hong Kong Equities` respectively. Each class divides its budget equally among eligible members. `ClassBudget` also accepts a mapping to other class names. A positive budget for an empty class fails input preparation.

For `ARP_STD` normalize the positive parts of the Sharpe scores, using equal shares when none is positive. For raw weights $a$, minimize $\|b-a\|_2^2$ with $\sum_i b_i=1$ and $L\le b_i\le U$. The solution is $b_i=\operatorname{clip}(a_i-\lambda,L,U)$ with the scalar shift chosen by bisection. At each decision $L=\min(0.05,1/N)$ and $U=\max(0.80,1/N)$ unless overridden. At $N\ge20$ the default floors force equal budgets. `ActiveBudget(lower=0, upper=0.06)` retains a zero floor and a 6% ceiling, subject to $NL\le1\le NU$. The bounds constrain **risk shares before fitting**.

For each standalone inverse risk $r_i$, normalize $1/\max(10^{-12},r_i)$. In particular, the inverse tail rule uses each asset's own lower tail. `minimum_cvar` instead minimizes the portfolio loss over the joint scenarios. The [20-pair counterexample](../tests/test_new_math.py) yields weights $(1/3,2/3)$ and $(1/4,3/4)$ respectively.

### PCA budgets

An oriented full basis $V$ comes from standardized historical returns. Each direction's largest absolute loading is positive. Rotate **raw** returns to $F=XV$, use exposures $z=V^\top w$ and trade only $w$. Map fixed asset budgets by $(V\circ V)^\top b$ or supply direct `FactorBudget` weights. Compute ranks and active scores on the factor returns. For the asset path take $V=I$. The paired presets use 5% shrinkage to the diagonal for volatility.

With covariance $S$, portfolio return vector $p=Fz$ and $u=\min(p,0)$, the shares are

$$
s_i^{vol}=\frac{z_i(Sz)_i}{z^\top Sz},\qquad
s_i^{down}=\frac{z_i E[F_i u]}{E[u^2]},\qquad
s_i^{inv}=\frac{|z_i|r_i}{\sum_j |z_j|r_j}.
$$

The PCA inverse-risk target is equal shares. The notebook share fit minimizes $\sum_i(s_i-b_i)^2$. For PCA volatility `fit="amounts"` minimizes $\sigma\|s-b\|_2$ by minimizing its square. The minimizers can differ under constraints. Multistart SLSQP uses analytic derivatives and final feasibility checks. A nonconvex fit may be approximate. A zero denominator has no defined attribution.

```python
shares = po.risk_parity(joint, fit="shares")
downside = po.scenario_risk_parity(x, measure="downside")
fourth = po.scenario_risk_parity(x, measure="fourth_moment")
amounts = po.pca_risk_parity(x, fit="amounts", factor_budgets={"PC1": 0.5, "PC2": 0.3, "PC3": 0.2})
tail = po.inverse_risk(x, "CVaR")
active = po.notebook_allocation(x, "ARP_STD", pca=True, lower=0)
```

### Kurtosis-based factor risk parity

`kurtosis_factor_risk_parity` implements the factor attribution and objective in [Bosch and Borovkova (2024), equations 11 and 13–19](https://ssrn.com/abstract=4943995). The asset weights $w$ sum to the risky share. For the $T \times N$ matrix $X$ of column-centered asset returns, let $p=Xw$. The per-observation risk and its normalized gradient are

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

Class and turnover limits apply to the final long-only asset weights.

Inspect `diagnostics` after each fit. `factor_budgets`, `factor_risk_shares`, `idiosyncratic_risk_share` and `max_budget_error` describe the fit. `loadings` and `factor_exposures` use the original factor units. `total_risk`, `factor_risk_contributions` and `idiosyncratic_risk` are amounts per observation. `risk_shares` gives asset-level fourth-moment shares. The standard `Allocation.risk_contributions` field still reports volatility shares using sample covariance.

### Hierarchical risk parity

Following [López de Prado, slides 14–16](https://ssrn.com/abstract=2713516), `hierarchical_risk_parity` first builds $D_{ij}=\sqrt{(1-\rho_{ij})/2}$. Compute Euclidean distances between **columns of $D$**, apply single linkage, order the leaves and recursively bisect that order. Only HRP uses clustering. [The four-asset regression](../tests/test_risk.py) distinguishes this path from direct correlation distances.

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

Use [rank-normalized split R-hat](https://python.arviz.org/projects/stats/en/stable/api/generated/arviz_stats.rhat.html), [bulk and tail effective sample size](https://python.arviz.org/projects/stats/en/stable/api/generated/arviz_stats.ess.html), and sensitivity to seeds and priors. Diagnostics cover means, standard deviations, pairwise correlations and learned global hyperparameters. Latent observation precisions are not stored. A high R-hat, small ESS or unstable weights warrants more investigation. Good mixing alone cannot establish forecast quality.

`posterior_mean` is annual. `conditional_covariance`, `mean_covariance` and `predictive_covariance` are each scaled by $A$, so the first two add to the third. The annual **mean estimate** in the robust objective has covariance $A^2\operatorname{Cov}(\mu)$, hence `mean_uncertainty="posterior"` multiplies Bayesian `mean_covariance` by one additional $A$. Black–Litterman works in annual units throughout.

## Standalone checks and examples

The following examples continue with the labeled returns `x` and reference weights `market` from the [forecast example](#separate-means-and-joint-weighted-pca). A standalone optimizer returns `Allocation` with asset weights, annual expected return and volatility, volatility shares and method diagnostics. A frontier returns a list. `Moments` aligns external annual mean and covariance labels. In experiments, the [component table](workflow.md#selecting-components) lists compatible data and limits.

```python
m = po.estimate(x, method="sample")
simple = po.equal_weight(m)
inverse = po.inverse_volatility(m)
gmv = po.mean_variance(m)
high = po.mean_variance(m, "max_return")
utility = po.mean_variance(m, "utility", risk_aversion=4)
robust = po.mean_variance(m, "utility", mean_uncertainty=m.covariance * 252 / len(x))
implied = po.Moments(po.equilibrium_returns(m.covariance, market), m.covariance)
tangent = po.mean_variance(implied, "max_sharpe")
frontier = po.efficient_frontier(m, points=5)
diversified = po.maximum_diversification(m)
tracker = po.minimum_tracking_error(m, market)
cvar = po.minimum_cvar(x, confidence=0.95)
scenario = po.scenario_utility(x, risk_aversion=4)
hrp = po.hierarchical_risk_parity(m)
factor = po.kurtosis_factor_risk_parity(x, n_components=2)
updated = po.black_litterman(m, market, {"spread": po.View.relative("A", "B", 0.04, 0.7)})
for model in ("niw", "hierarchical", "student_t"):
    draws = po.sample_posterior(x, model=model, seed=42, draws=100, warmup=50, chains=2)
    print(model, draws.posterior_mean, draws.diagnostics.rhat.max())
```

The small sampling example illustrates the interface. Inspect diagnostics before using any inference.

| Numerical question | Independent evidence |
|---|---|
| Annualization, shrinkage, equilibrium and rank | [Sample and EWMA checks](../tests/test_estimation.py), [structured and spectral targets](../tests/test_shrinkage.py), [grand mean, equilibrium and weighted projection](../tests/test_new_math.py) |
| Gaussian conditioning and simulation | [Black–Litterman precision form and exact views](../tests/test_black_litterman.py), [NIW conjugate moments, Monte Carlo standard errors, reproducibility and outlier sensitivity](../tests/test_bayesian.py) |
| Portfolio optima | [Analytical optima and mandates](../tests/test_optimization.py), [100,001-point grids for eight objectives](../tests/test_new_math.py) |
| Attribution | [Euler finite differences](../tests/test_risk.py), [explicit co-kurtosis, signed residual and identity loadings](../tests/test_kfrp.py), [PCA and inverse rules](../tests/test_presets.py) |
| Accounting and replay | [Close-by-close fixtures](../tests/test_backtest.py), [validation and isolation](../tests/test_validation.py), [as-of inputs](../tests/test_forecast_workflow.py), [saved CSV reconstruction](../tests/test_workflow.py) |

The objective grids use an absolute weight tolerance of $10^{-5}$. The finite differences use a step of $10^{-6}$ with a $10^{-7}$ budget tolerance. Monte Carlo checks use sampling error and separate statistical tolerances. The [execution and performance conventions](workflow.md#results-and-replay) apply to reported returns.
