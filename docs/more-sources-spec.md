# PortfolioOpt research and development priorities

> **Archived research proposal.** The implementation references below describe the [earlier package](https://github.com/ShenghaoXue/PortfolioOpt/tree/04fcefe). See the [experiment guide](workflow.md) for the supported workflow.

**Specification · 19 December 2026 · Proposal only**

**Check factor-budget feasibility first.** A large gap between target and realized risk shares can mean the constraints rule out an exact solution. It can also mean the optimizer missed one. Those findings call for different changes.

Next, let the optimizer use the positions it already holds when deciding whether a trade is worth its cost. Add a breakdown of losses by asset in the portfolio’s worst scenarios so that a defensive allocation can be evaluated against its intended purpose.

In [the existing 18-configuration benchmark](#what-the-existing-benchmark-already-tells-us), the 25% position cap increased the largest budget miss at all 84 decisions for each factor model. The 95% historical tail contains only three months of probability mass per training window. Both findings warrant investigation before expanding the comparison.

[Evidence for all ten files](more-sources-evidence.md#file-register) · [Package inventory](more-sources-evidence.md#what-is-already-implemented) · [All ten notebooks](more-sources-evidence.md#notebook-coverage) · [Evaluation protocol](#how-to-decide-whether-a-method-earns-a-place)

## Recommended order

The IDs refer to the [source register](more-sources-evidence.md#file-register). Priority reflects evidence of a local gap, reuse of existing machinery, data availability and how easily a result can be falsified. All proposed interfaces and study settings below are design choices. No new allocator, data pipeline or simulation has been implemented or run.

| Order | Deliverable and reason | First decision point | Sources |
| --- | --- | --- | --- |
| 1 | [Per-decision records and factor diagnostics](#factor-budget-diagnostics). The current solvers return individual shares. The saved reports omit them. | Reproduce the saved summaries. Classify full-basis fits as feasible, excluded under stated assumptions or unresolved. | S1, S2, S7, S8 |
| 2 | [Trading from current holdings](#decisions-trades-and-costs). Static turnover limits work when a caller supplies prior weights. The rolling callback sees only history. | Match old accounting with fixed targets, then compare a cost term and a cap independently. [Reconcile CPPI](#reconcile-cppi-fees-at-the-instrument-level) before combining overlays. | S5, S6, S7, S9 |
| 3 | [Probability-weighted expected shortfall](#probability-weighted-expected-shortfall). Make tail losses explainable and reusable on historical or predictive scenarios. | Match current uniform results and pass tied-loss examples. Only then consider a tail budget or [path loss](#downside-targets-and-drawdown). | S2, S4, S7, S8 |
| 4 | [Forecast controls and robust risk](#forecast-error-and-concentration). Try simple controls first, then a Wasserstein risk objective. | Establish a gain over matched shrinkage and position penalties. A new tuning parameter needs an independent comparison. | S2, S3, S6, S7 |
| 5 | [Weighted PCA](#mean-and-covariance-from-weighted-pca) and [observed factor forecasts](#factor-forecasts-and-attribution). The first uses the current panel. The second needs synchronized factor histories. | Check reconstruction and forecast errors before joint style budgets or factor views. | S1, S2, S6, S7, S10 |
| 6 | [Mixed moments, clusters and tracking](#selective-extensions-to-budgeting-and-tracking). Use only when the desired risk target, grouping or benchmark warrants it. | Beat the separate endpoint or flat portfolio on the declared metric. Require benchmark observations for tracking. | S2, S5, S7, S8 |
| 7 | [Regime sizing](#a-controlled-regime-experiment). High risk of confusing timing with permanently lower exposure. | Require as-of signals, a fair static exposure control and reliable instrument cost accounting. | S9 |

**First release.** Limit it to the diagnostic report, replay with access to current holdings, one trading-cost objective and weighted expected shortfall at one confidence level. The reporting protocol starts with the first change. The tail evaluator is independent of the replay. Keep the feasibility enumeration and nested comparisons in research tooling. Leave existing strategies and benchmark settings unchanged. Subsequent sections describe separately testable options, with no commitment to ship the full list.

**Keep the existing foundations.** Reuse shrinkage covariance, ordinary Black–Litterman views, Bayesian posterior draws, asset risk parity, historical CVaR, hierarchical risk parity (HRP) and the current CPPI sleeve. Defer mixed-integer trading rules, deep learning, leveraged regime switches, full market impact and a new solver backend. Each adds a data requirement, an execution assumption or computational cost that the current comparison cannot yet evaluate.

### Shared contracts

- **Notation.** $X$ has $T$ rows of simple decimal returns and $N$ asset columns. $w$ sums to one. $A$ is observations per year. Multiply per-period arithmetic means and covariance by $A$ and volatility by $\sqrt A$ under the existing convention. A mean return floor is annual unless explicitly marked. Loss thresholds, expected shortfall (ES, also called CVaR) and drawdown are in their own stated horizons. GMV denotes global minimum variance. PCA denotes principal component analysis. CPPI means constant proportion portfolio insurance. A basis point (bp) is 0.0001.
- **Validation.** Reuse the [label and matrix checks](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/_validation.py), with explicit as-of dates. Reject silent alignments that discard rows, nonfinite values, duplicate names, missing periods required by a study, and unsupported constraints. Align asset inputs by name. Validate the supplied chronology before any resampling. Give resampled rows fresh ordered identifiers and retain their original indices separately.
- **Results.** Preserve [`Allocation`](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/result.py) and [`BacktestResult`](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/backtest.py). Keep `risk_contributions` as volatility **shares**. Put additional amounts, signed shares, denominators and units in measure-specific diagnostics. Distinguish nominal forecasts, stressed values, fitted risk contributions and realized outcomes.
- **Solvers.** Use the existing [convex constraints](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/constraints.py) and Clarabel path where applicable. No new runtime dependency for the first release. Retain tighter existing solver criteria. On returned weights require full investment and each normalized hard limit within $10^{-7}$ or tighter in the stated units. Recompute exact-budget share gaps within $10^{-7}$, and contribution add-up within $10^{-8}$ of the appropriate risk scale on well-conditioned fixtures. Use scale-aware zero tests. A failed or ill-conditioned solve never supplies proof of infeasibility. Report invalid data separately from optimization failures and attach strategy and decision date.
- **Verification.** Extend the current tests with deterministic offline fixtures and the invariants below. Check the public API and existing examples unchanged with new options off. For nonunique solutions compare independent objectives and feasible exposures, allowing multiple optimal weights. Keep historical experiments outside the unit suite. The first release requires no new market feed, external solver or notebook rewrite.

## What the existing benchmark already tells us

The [comparison](benchmark.md) uses ten US industries, 60 monthly observations per fit, decisions every three months, execution one close later and 2.5 bp per unit of full-L1 turnover (the sum of absolute instrument weight changes). There are 84 decisions per strategy and 252 invested months from January 2005 through December 2025. The figures below are summaries of the saved results. No new strategy was tested for this review.

| Existing method | Mean largest target weight | Mean largest budget miss | Worst miss | Decisions over 10 pp |
| --- | ---: | ---: | ---: | ---: |
| Asset volatility parity | 15.2% | <0.001 pp | <0.001 pp | 0/84 |
| Asset downside parity | 15.8% | <0.001 pp | <0.001 pp | 0/84 |
| Asset fourth-moment parity | 15.5% | <0.001 pp | <0.001 pp | 0/84 |
| PCA volatility budgets, ten components | 89.1% | 28.30 pp | 38.89 pp | 84/84 |
| Same PCA fit, 25% cap | 25.0% | 60.48 pp | 69.36 pp | 84/84 |
| Kurtosis-based factor risk parity (KFRP), three components | 82.8% | 17.92 pp | 33.86 pp | 74/84 |
| Same KFRP fit, 25% cap | 25.0% | 36.66 pp | 48.88 pp | 84/84 |

For each decision the miss is $100\max_j|s_j-b_j|$ percentage points (pp), where $s_j$ is the signed achieved share and $b_j$ is the target. The 10 pp count is descriptive. Pairing on decision date, **the cap increased the largest miss in all 84 decisions for each model**. The smallest increase was 21.35 pp for PCA and 2.70 pp for KFRP. In 83 of the 84 KFRP pairs the signed residual fell at the same time. In four capped fits it was negative. The two factor models use different risk measures and different numbers of targets. Compare capped and uncapped versions within each family. A nonzero fitted error alone cannot establish that a better solution was impossible.

Two further findings affect the order of work. Historical 95% CVaR trained on 60 months has just **three observations’ worth of tail mass**. More confidence levels cannot create additional data. In the same study, robust utility reduced mean top weight from 73.2% to 58.9% while annual turnover went from 1.54× to 1.58×. Robust mean estimation alone does not control trading.

The inputs to these calculations are `results/summary.csv` and `results/budget_errors.csv` from [the comparison script](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/compare.py). The budget file logs one row per budget strategy and decision, sufficient for these paired counts. It lacks the individual factor shares needed to diagnose which targets drive the miss.

A second check uses the [sibling notebook outputs](more-sources-evidence.md#what-the-notebook-outputs-change). Across the 489 qualifying CPPI cases, average combined equity exposure at target dates fell from 47.29% to 28.18%. Internal safe weight accounts for the full 19.11 pp difference. The 102 cases selected for detailed diagnostics averaged just 14.10% after protection. A fair timing comparison therefore needs a static control matched for exposure using training data alone.

## Factor budget diagnostics

### Separate attainable targets from optimizer error

Extend the existing diagnostics in [factors.py](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/factors.py) and carry them through each decision. This is a reporting change first. Keep the current allocation policy and tolerances as the reference.

- Record the labeled target, exposure, marginal risk, signed contribution, share, gap and measure for each component. Include the residual term, risk units and denominator. Preserve signed values and do not silently renormalize the modeled shares. Distinguish a budget on total portfolio risk from a budget conditional on the modeled part.
- For $k$ modeled factors with targets summing to one and residual $r=1-\sum s_j$, $\max_j|s_j-b_j|\ge |r|/k$ by the triangle inequality. Compute it **on each returned portfolio**. The mean of this lower bound is 6.78 pp for KFRP and 2.10 pp with the cap. The corresponding observed misses are 17.92 and 36.66 pp. Reducing the residual alone leaves unevenness among the factors. This bound changes with the weights.
- Log effective holdings $1/\sum_i w_i^2$ for long-only portfolios, largest and top-three weights, total short exposure, active bounds, objective, start count, successful starts, best and runner-up losses, termination reason and a first-order residual where available. The optimizer minimizes **sum of squared gaps**, while the headline statistic is the **largest absolute gap**. Report both.
- For PCA, retain standardized singular values, raw rotated covariance, shrinkage, loading rank, condition number and adjacent eigenvalue gaps. For a truncated basis also report the change in the retained subspace, measured by the Frobenius norm of the difference between successive orthogonal projectors. The full-basis projector is always the identity. Match signs and component identities for plots using only observed data. When directions nearly tie, also report their **aggregate** contribution under a fixed risk model. Individual directions can rotate. Re-estimating diagonal shrinkage in a new basis can change the model.

### A small-universe feasibility test

The following is a proposed diagnostic derived from the log-budget equations in Palomar (S7, p. 315, equation 11.5), Cajas (S2, pp. 299–305) and S8 (pp. 21–24). It has not been run. For the current full-basis PCA case, let $V$ contain all orthonormal loadings and $C_f$ be the **actual** shrunk factor covariance. Use the current mapping $b_j=\sum_i b_i^{\mathrm{asset}}V_{ij}^2$, with $b_j>0$ for this test. Equal asset targets map to equal factor targets because each column has unit norm. Check that $C_f$ is positive definite. For exposures $f=V^\top w$, exact parity requires $f_j(C_f f)_j=b_j f^\top C_f f$ for all $j$. Every exposure must be nonzero.

For each diagonal sign matrix $S$ up to a global flip, solve the strictly convex problem

$$
\min_{y>0}\ \tfrac12 y^\top S C_f S y - \sum_j b_j\log y_j.
$$

Stationarity gives $y_j(SC_fSy)_j=b_j$. Conversely, any exact exposure vector in that sign pattern can be scaled to this unique solution. Form $v=VSy$. If $\mathbf1^\top v$ is safely nonzero, normalize $w=v/(\mathbf1^\top v)$, then independently verify original risk shares, full investment and asset limits. Flipping every sign gives the same normalized portfolio. Reuse one set of candidates for all caps in that window. This takes at most $2^9=512$ sign patterns per ten-asset window, or 43,008 across the 84 decisions. Keep it offline, initially limited to ten assets.

**Most useful output.** Among the normalized, long-only exact solutions before any position cap, report $c_*=\min_w\max_i w_i$ and its weights. For a common upper bound $c$ and otherwise unchanged rules, exact parity is attainable precisely when $c\ge c_*$. If every pattern fails the long-only test with adequate numerical margin, no cap rescues exact parity in this model. A single verified portfolio certifies feasibility at its own cap. Claim a minimum only when all other candidates are resolved.

**Interpretation.** Report the verified weights, residual and binding limits if a feasible portfolio exists. Report no exact solution within the tested assumptions only after all patterns are resolved and any exclusion has a clear numerical margin. Return inconclusive on near-zero normalization, rank uncertainty, a failed solve or a boundary case without adequate precision. Zero budgets and a truncated basis require separate treatment. This procedure does not find the best approximate solution.

**Why KFRP differs.** `_factor_portfolio` already tries a sign choice in the loading span before multistart fitting. For three factors one could test four sign patterns with the fourth-moment solver in that span. With $k<N$, portfolios also have directions in the null space of the transposed loadings. A failed search inside the span says nothing conclusive about all portfolios. Report “span only” explicitly. The same caveat applies to a future factor ES budget with a pseudoinverse mapping, which can also generate excessive gross exposure.

**Acceptance.** Identity loadings recover ordinary budgets. For $V=I$ and $C_f=\operatorname{diag}(1,4)$, equal targets imply $(2/3,1/3)$. A 60% cap rules out exact long-only parity despite feasible investment. Check loading sign changes, asset permutations, tied components, a binding cap, a deliberately unresolved solve, and a truncated example with a nonzero signed residual. Preserve current outputs until an independently verified alternative is explicitly selected.

**Decision after diagnosis.** If the existing fit misses a verified solution, use it as a candidate under the same objective and limits. If the requested allocation is unattainable, compare broader factor groups, explicit residual targets and a curve of concentration versus budget error with the original target held fixed. Treat altered targets as new strategies. Compare previous feasible starts and seeded global search only on unresolved local fits at matched compute budgets. Never relax a mandate to improve a fit.

## Decisions, trades and costs

### Give the strategy access to its holdings

**Proposal.** Add an opt-in `walk_forward_stateful` alongside `walk_forward`. Share the accounting engine with `backtest`. A callback receives a private copy of the usual history and a read-only snapshot with decision label, execution lag, ordered asset labels, current invested weights or `None` for initial cash, and queued targets with their decision labels and remaining lags. It returns an `Allocation` or the same labeled weights as today. Preserve the familiar result through a `backtest` field, supplemented by decision and fill records. Keep the old signatures and the public result schemas intact.

**Timeline for a decision at close $t$ with lag $L$**

1. Earn row $t$ with the book held over that interval. Apply the fee from the previous close exactly once, then drift each weight to $w_i(1+r_i)/(1+w^\top r)$. Exclude the pre-investment period from performance.
2. Fill any older order due at close $t$ after that drift. Record the pretrade weights. The new callback can see that fill and older orders still pending. Use a fixed lag and one decision per permitted close. No cancellation, netting of different dates or access to future drift.
3. On a scheduled decision, compute the target from data through $t$ only. Queue it for $t+L$. For zero lag fill it now. Mutating a snapshot must leave simulator state unchanged, including any nested tables. Omit decisions without an earning row, as today.
4. At execution, observe pretrade weights $h_f$, trade $z_f=w-h_f$ and book cost $c_f$ to the next earning row. Its net return is $(1-c_f)(1+w^\top r_{t+L+1})-1$. Reject nonpositive wealth and retain the decision date on failures.

Use current holdings $h_d$ after drift and any fill already due as the **decision** reference. With lag, the planned turnover $\|w-h_d\|_1$ may differ from $\|z_f\|_1$. Report both and flag realized breaches. A decision cap governs only its stated reference. If a hard fill cap is requested, reject the run on violation before executing the trade. Do not clip a trade, relax another limit or report a compliant run after a breach. Re-optimization at fill changes the policy and is outside this proposal. While a previous order is pending, allow inspection and logging, but reject the initial cost-aware optimizer experiment in this situation. This prevents charging a second planned purchase against stale holdings.

Use `current=None` for the first order. Its reference is a zero vector for cost only. The current `Constraints.previous` requires a fully invested vector paired with `max_turnover`. Start the ordinary rebalance limit after funding, explicitly log the exemption, and charge the initial $1$ unit of turnover for a long-only purchase. Keep implicit funding cash free. An explicit safe instrument is an ordinary column with its own quote.

### Put forecast costs in the allocation decision

Propose `rebalance_utility(moments, current, *, forecast_bps, holding_periods, risk_aversion, constraints=None, cost_multiplier=1)`. Start with fully invested quadratic utility and existing convex limits. Validate positive integer holding horizon $H$ and use $A$ from `moments.periods_per_year`. Require positive risk aversion $\gamma$, nonnegative multiplier $\lambda$, and nonnegative per-side costs $k_i$ in basis points. Broadcast a scalar or align a labeled Series. Check any supplied `previous` equals the invested reference. A cost forecast does not require a turnover cap.

$$
\max_w \frac{H}{A}\left(\mu^\top w-\frac{\gamma}{2}w^\top\Sigma w\right)
-\lambda \sum_i \frac{k_i}{10000}|w_i-h_{d,i}|.
$$

This arithmetic horizon approximation makes a one-off cost comparable with annual forecasts. A three-month hold on monthly data uses $3/12$. Record nominal utility, forecast cost and penalized value separately. Pass realized per-side rates independently to the simulator, initially scalar or per asset. Changing $\lambda$ only changes decisions. Charge the actual fee once on actual traded amounts. With a vector of realized quotes, compute $c_f=\sum_i k_{f,i}|z_{f,i}|/10000$ in the simulator. Never expose a realized future rate to the optimizer. [Boyd et al., pp. 15–18](https://web.stanford.edu/~boyd/papers/pdf/markowitz.pdf#page=15) use half-L1 turnover. A fully invested rotation from A to B has package turnover 2 and costs 20 bp at 10 bp per side. Preserve that convention everywhere.

**Acceptance**

- Replay fixed targets through both paths. Require identical trades, held weights, earning dates, gross returns, costs, drawdowns and wealth for zero, one and overlapping lags. Future input mutations cannot move prior decisions. Cover no eligible decisions and strategy mutation.
- In [the existing drift fixture](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_backtest.py#L8), a half-and-half purchase earns 20% on A, then 10% on B. The second decision sees $6/11$ in A. The next close has $0.60/1.15$ in A. Going all into B plans $12/11$ and trades $24/23$ in full-L1 units. At 10 bp per side the second fee is $0.001(24/23)$. Test opposite drift too, including a planned cap that passes and a fill cap that fails.
- A zero multiplier reproduces the existing utility optimum. At fixed inputs and positive uniform costs, optimal planned turnover cannot increase as the multiplier rises. Under unequal costs check the **weighted** spend instead. Test a no-trade optimum, an infeasible limit and invalid labels.

**Next if warranted.** Consider per-asset trade limits, [concentration limits](#make-diversification-a-measurable-limit) and separately named soft targets with penalty $\eta(g(w)-g_*)_+$. Log each violation and cost. Never soften an existing mandate implicitly. Defer borrowing, explicit cash financing, participation limits and $|z|^{3/2}$ impact until volume, portfolio value, spreads, borrow terms and their as-of times exist. The paper's 74-stock experiment uses surviving names and synthetic forecasts built from future returns (pp. 31–35). Its headline Sharpe is unsuitable as an acceptance target.

### Reconcile CPPI fees at the instrument level

Use the sibling [notebook inventory](more-sources-evidence.md#notebook-coverage) as a separate test panel. Retain three distinct experiments. The first fits on unprotected histories and trades ordinary instruments. The second fits on protected sleeve returns and converts targets to instruments. The third fits on unprotected histories and then substitutes protected performance. Keep their selection dates, annual resets, discount conventions, internal rebalance dates and outer decision dates explicit. A prior selection made using the entire period cannot be used as an independent validation set.

For the third case, add an **accounting diagnostic** before trying a new protection rule. Let $a_j$ be the post-decision or drifted outer weight of sleeve $j$ for the next earning interval and $q_j$ its risky fraction already effective for that interval. Its underlying risky target is $a_j q_j$. Add $\sum_j a_j(1-q_j)$ to any explicit safe holding. Carry bonds unchanged, merge repeated instruments, and compare this vector to actual drifted instrument holdings at every close. Even a constant $q_j$ can require trading after relative returns change. The lag on $q_j$ is already present. Avoid applying a second delay.

For example, a portfolio holding 40% protected equity with $q=0.6$, 50% bonds and 10% safe has effective weights 24%, 50% and 26%. If $q$ alone falls to 0.4 with no price movement, the outer turnover is zero and instrument turnover is 0.16. At 10 bp per side including the safe instrument that costs 1.6 bp. Charge either the current sleeve convention or the net underlying trades in a given run. Never add both fees. Start with the same gross CPPI signal and deduct costs at the portfolio level. Letting fees feed back into the sleeve floor is a separate policy.

**Acceptance.** With zero costs, matching clocks, constant-fraction maintenance and identical starting wealth, reconstructed gross returns must match the sleeve calculation. Test shared cash, a year boundary, a gap through the floor, no change in outer targets and changes that offset after netting. Log minimum cushion, breach dates and depth for the wealth series to which each floor actually applies. Avoid inferring a whole-portfolio guarantee from a protected sleeve.

## Tail risk and path losses

### Probability-weighted expected shortfall

**Decision.** Extend `minimum_cvar` with optional `probabilities=None` and add a pure `tail_risk(returns, weights, *, confidence, probabilities=None)` evaluator. Start with a reporting-only evaluator, then enable the new optimizer argument. Both must use the same loss sign, scenario labels and lower inverse-CDF quantile. The package already counts fractional tail mass in its equal-weight scalar ES. The new work is scenario probabilities, auditable contributions and reuse outside optimization.

For one-period losses $\ell=-Xw$, confidence $a\in(0,1)$ and probabilities $p$, let $\beta=1-a$. Ogryczak and Śliwiński use the **lower return tail** at tolerance $\beta$. Our loss convention reverses their sign. Minimize

$$
q+\beta^{-1}\sum_t p_t(\ell_t-q)_+.
$$

Accept a numeric Series with exactly the scenario index labels, align by label, require finite nonnegative mass summing to one within $10^{-9}$, normalize round-off only and ignore zero mass. Keep the existing sample convention for descriptive moments in `minimum_cvar`. Use $m=X^\top p$ for the mean and divide the probability-weighted centered scatter by $1-\sum p_t^2$ for the covariance. Require a numerically positive denominator for allocations. Pass $Am$ and $A C$ to `Moments` and use those same forecasts for return floors and tracking limits. The pure evaluator can handle a single positive-probability outcome. Changing the probability split across repeated identical rows preserves ES but can change a sample correction. Document that distinction.

**Attribution.** Recompute the quantile from the returned weights as the smallest observed loss with cumulative mass at least $a$. Compare equal losses as a group and guard against round-off at cumulative mass boundaries. Keep the optimizer threshold separate because it can be nonunique. Give losses strictly above it tail weight $u_t=p_t/\beta$, those below it zero, and split the remaining unit mass among ties in proportion to their probabilities. Report $u$, VaR, ES, marginal losses $g=-X^\top u$, signed amounts $w_i g_i$ and fractional shares when the denominator is economically meaningful. Return undefined shares with a reason at zero or negative ES, preserving the loss and amounts. Publish the positive-mass row count, rows receiving tail mass, cutoff mass, largest $u_t$ and $1/\sum u_t^2$ as a concentration diagnostic. This last quantity does not measure independent information. See [Rockafellar and Uryasev on discrete distributions](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf).

**Second increment.** Offer `minimum_spectral_cvar` taking a mapping from distinct confidence levels to positive weights summing to one. Optimize a single portfolio with one threshold per level. Sum level-specific ES values and contribution **amounts** before computing shares. Never average individually optimized weights. Retain a separate probability vector over rows. A single level of weight one recovers `minimum_cvar`. Reserve the name “spectral” for this nonnegative mixture. A CVaR ceiling on a return-maximizing problem can use the same convex expression.

**Acceptance examples**

| Input | Required outcome |
| --- | --- |
| Four equally likely asset-return pairs in percent, $(8,3),(6,2),(4,1),(-12,-4)$, $a=0.75$ | A 50/50 book has ES 8% with 6 and 2 percentage points of loss. At 25/75, ES is 6% with 3 points each. These are the supplied tutorial's pp. 27 and 44. |
| Losses 1%, 4%, 4%, 10% with masses 0.5, 0.2, 0.2, 0.1 at $a=0.75$ | VaR 4%, tail weights $(0,0.3,0.3,0.4)$ and ES 6.4%. At $a=0.95$, ES is 10%. A half-and-half mixture scores 8.2% at these fixed weights. |
| Uniform masses, permuted probability labels, duplicated ties, zero-mass extreme, all gains, infeasible return floor | Preserve prior uniform results and exception behavior. A joint row permutation with fresh ordered identifiers preserves contributions. Check add-up and finite differences away from a kink. Verify objective and feasibility when optima are nonunique. |

**Large samples.** Equations (6)–(12) and (25)–(27) in the CVaR paper suggest benchmarking a dual LP for many scenarios. In loss form the adversary maximizes $u^\top\ell$ subject to $\sum u=1$ and $0\le u_t\le p_t/\beta$. Its variables are tail masses. Asset weights come from a different part of the dual solution. Compare the existing formulation and a bounded-variable LP at 60, 6,000 and 50,000 rows, including canonicalization, peak memory, solution recovery and net wall time. Start with the long-only simplex and optional floor. Keep the conic path for tracking-error constraints and any unsupported limits. Require identical feasible objectives within tolerance and a repeatable material speed or memory gain before adding a second backend. The paper's CPLEX simplex timings do not establish a Clarabel speedup.

### ES budgets as a separate experiment

Minimizing ES and equalizing its contributions answer different questions. Start with one confidence, long-only, positive-budget assets only. Check the minimum ES on their fully invested simplex. If it is nonpositive or indistinguishable from zero, refuse the log-budget fit because scaling a nonpositive-risk direction can make the problem unbounded. Otherwise solve $\min_{x>0}\operatorname{ES}_a(-Xx)-\sum_i b_i\log x_i$ and normalize once. Reuse the scenario validations and conic solver. Preserve the **unnormalized** solution and tail constraint duals for stationarity checks before the current solver helper discards scale.

At ties use a certified subgradient for the budget claim. Validate the dual tail bounds, mass, objective and $x_i g_i=b_i$, then recheck shares after normalization. Also show the evaluator's proportional tie allocation whenever it differs. With two equally likely returns $(-0.10,0),(0,-0.10)$, confidence 50% and budgets 80/20, the normalized optimum is 50/50. A valid supporting tail mixture is 80/20, while the descriptive split is 50/50. Reporting only the latter would incorrectly reject the optimum. If no certificate can be verified, return an explicit failure for exact parity. Binding limits and multiple levels belong in later experiments.

### Downside targets and drawdown

**Small extension.** For a declared per-period minimum acceptable return $\tau$, shift each asset by the same $\tau$ before the existing downside budget solve. The homogeneous downside functional is $\|[(\tau\mathbf1_T\mathbf1_N^\top-X)x]_+\|_2/\sqrt T$, with the row shift broadcast across time. For normalized weights this reduces to the root mean squared shortfall below $\tau$. Preserve original unshifted moments for reporting. Specify a separate minimum-downside objective if convex mandates matter. Test zero-hurdle equivalence, common shifts to returns and hurdle, no downside, and a feasible portfolio with no shortfalls. An exact log budget needs strictly positive risk on every admissible nonzero ray. Taking negative parts asset by asset changes the measure.

**Path objective.** Propose `minimum_cdar(returns, *, confidence, constraints=None, target_return=None, periods_per_year)` on a chronological training path. For a fixed mix rebalanced each observation set $d_0=0$, constrain $d_t\ge d_{t-1}-X_t w$ and $d_t\ge0$, then minimize the same ES expression on $d_1,\ldots,d_T$ with equal time weights. Include recovered dates at zero. Recompute the exact running path from returned weights, since auxiliary values below the tail may have slack. Report positive **additive** drawdown depths, CDaR and maximum depth. Preserve the simulator's signed, compounded, net drawdown. Do not concatenate unrelated predictive draws or shuffle dates for this objective.

For $(+10,-10,-10)\%$ versus $(-10,+10,-10)\%$, ordinary ES is identical. Additive maximum depths and CDaR at 75% are 20% and 10%, while compounded maxima in magnitude are 19% and 10%. Also check a first-period loss, monotone gains, a recovered peak and infeasible limits. Compare to minimum CVaR and GMV on identical trading schedules. A historical drawdown objective makes no promise to protect a CPPI floor. See [Palomar, chapter 10](https://portfoliooptimizationbook.com/book/10-alternative-risk-measure-portfolios.html) and Cajas, PDF pp. 183–195.

**Optional compounded limit.** If the mandate concerns a maximum historical percentage drawdown $D\in[0,1)$, a derived convex check for the same frictionless fixed mix is $z_0=0$, $z_t\ge0$, $z_t\ge z_{t-1}-\log(1+X_tw)$ and $z_t\le-\log(1-D)$. Require strictly positive gross returns. The smallest feasible $z_t$ is log peak wealth minus log current wealth. Verify the ceiling by direct compounding from one. This bound applies to that training path alone. A portfolio with drift, fees or a different rebalance schedule follows another path.

## Forecast error and concentration

### Shrink means independently

Test `shrink_mean(moments, *, target, strength)` before adopting a new forecasting model. Support an aligned annual vector or the across-asset grand mean of the input. Set $\tilde\mu=(1-\lambda)\mu+\lambda b$ for $0\le\lambda\le1$. Preserve covariance and labels exactly. Store the target, units, intensity and fitting date in the study record. Check both endpoints, equal inputs, label permutation, invalid ranges and unit rescaling. With full investment, a common target and pure quadratic utility, $\lambda=1$ recovers GMV. For $\lambda<1$ the same weights can be obtained by multiplying risk aversion by $1/(1-\lambda)$. Compare to that control. The equivalence can fail with a return floor, a nonconstant target or a fixed cost term.

Begin with fixed strengths and a training-only grid including zero. Compare to existing Ledoit–Wolf utility, the normal–inverse-Wishart (NIW) model, Black–Litterman and mean-ellipsoid utility using matched limits. Advancing to an automatic Bayes–Stein rule requires naming the covariance normalization, solving linear systems with a condition check and handling $T\le N+1$. Cajas, pp. 49–52, gives several distinct estimators. Treat the formula and example code in (3.44) and Listing 3.26 as separate conventions until reconciled.

### Box uncertainty

For a simpler robust risk alternative, offer explicit annual mean half-widths $u_i\ge0$ and a relative covariance bound $0\le\rho<1$. With $s_i=\sqrt{\Sigma_{ii}}$, constrain $|\Delta_{ij}|\le\rho s_i s_j$. [Boyd et al., equations (16)–(18)](https://web.stanford.edu/~boyd/papers/pdf/markowitz.pdf#page=23) give

$$
\mu_{\mathrm{low}}=\mu^\top w-u^\top |w|,\qquad
\sigma_{\mathrm{high}}^2=w^\top\Sigma w+\rho(s^\top|w|)^2.
$$

Start with maximum robust return under a robust volatility ceiling. Use a stacked norm, the current constraints with nominal tracking error, and separate nominal and worst-case reports. Reject simultaneous box and ellipsoid requests until a joint set is defined. Check zero radii against existing `max_return`, a signed portfolio against the attaining perturbation $\rho(s\odot\operatorname{sign}w)(s\odot\operatorname{sign}w)^\top$, and long-only risk against $\Sigma+\rho ss^\top$. Uniform mean widths merely subtract a constant on a long-only simplex. Test unequal widths before judging usefulness.

### Make diversification a measurable limit

S2 p. 268 and S6 pp. 14–15 offer two convex alternatives to a single position cap. First report both statistics. For long-only full investment, an effective count of at least $m\in[1,N]$ requires $\|w\|_2\le 1/\sqrt m$. A separate concentration mandate can cap the sum of the $k$ largest absolute weights at $c$. In the existing scaled problems with $x=sw$ and $s>0$, use $\|x\|_2\le s/\sqrt m$ and $\operatorname{sumLargest}(|x|,k)\le cs$. Revalidate after normalization. Apply only to objectives that use the common constraints. Do not imply that the current factor solvers support arbitrary convex limits.

On a long-only simplex, $m=N$ forces equal weights, $k=1$ gives a position cap and $k=N$ gives gross exposure. Equal weight minimizes the top-$k$ sum at $k/N$. A 25% name cap already implies an effective count of at least four since $\sum w_i^2\le0.25\sum w_i$. The converse fails. For example, weights $(0.40,0.15,0.15,0.15,0.15)$ have effective count four. Use these as regression cases. Report economic concentration and risk concentration separately.

### Diagnose a sensitive solution before regularizing it

Add two checks to the existing mean–variance optimization (MVO) results. S8, pp. 15–17 and 29–30, supplies a useful small test. With 20% volatilities and 0.99 correlation the covariance has condition number 199. Unrestricted normalized tangency weights change from 50/50 to about 134% and −34% as the second excess return falls from 6.0% to 5.9% and the first stays at 6.0%. Use explicit wide signed bounds for this check. Default long-only limits force a corner. Compare the weight response, risk and objective before and after a 10 bp perturbation and after a duplicate-asset stress.

For a smooth interior maximum Sharpe solution, compare risk shares with $w_i q_i/(w^\top q)$ for excess forecasts $q$. When bounds bind, retain their multipliers and check stationarity with the multipliers included. Use the solver's scaled coordinates for those checks and normalize the portfolio separately. A raw mismatch under binding constraints is insufficient evidence of solver failure.

### Wasserstein robust minimum variance

**Why add this separately.** The current ellipsoid penalizes uncertainty in an annual mean, and `l2` penalizes squared positions. [Blanchet, Chen and Zhou, Theorem 1](https://www.columbia.edu/~xz2574/download/BCZ-final.pdf#page=7) use a distribution around the empirical observations and protect both mean and dispersion. Use only squared Euclidean transport in the first version.

Propose `wasserstein_min_variance(returns, *, radius, target_return=None, constraints=None, periods_per_year)`. Set $\epsilon=\sqrt{\delta}\ge0$ in **one-period return units**. The argument is $\epsilon$ itself. Compute the raw empirical mean $m$ and centered empirical covariance $C$ with divisor $T$. With $A$ periods per year, solve

$$
\min_w \sqrt{w^\top C w}+\epsilon\|w\|_2,\qquad
m^\top w-\epsilon\|w\|_2\ge r_{\min}/A.
$$

Omit the floor when absent. Use the existing constraints with annual nominal $AC$ for tracking error. The robust variance is the **square** of that objective. Return nominal `Allocation` fields and separate worst-case annual mean $A(m^\top w-\epsilon\|w\|_2)$ and annualized worst-case volatility $\sqrt A(\sqrt{w^\top Cw}+\epsilon\|w\|_2)$. These are separate extrema. The annual numbers use the package's scaling convention, with no multi-period protection claim.

**Tests and decision.** At radius zero, match ordinary MVO on identical empirical moments and limits. Using the default sample estimator would introduce a $T/(T-1)$ covariance discrepancy. For one asset the bounds are $m-\epsilon$ and $\sigma+\epsilon$ per period. Check positive rescaling of returns, radius and target together, nondecreasing optimal worst-case risk with increasing radius, singular covariance and explicit infeasibility. Scale any nonzero tracking bound accordingly. A position L1 penalty is constant on a fully invested long-only simplex. It cannot stand in for this L2 norm, sparsity or turnover. Compare against sample and shrunk GMV, mean-only robust MVO and ridge under identical limits. Start with a declared radius or train-only grid including zero. Defer the paper's profile-based calibration, which assumes stationarity, moment and identification conditions and gives separate confidence statements for the radius and floor (pp. 5, 9–14).

### Two inexpensive controls

**Conditional covariance.** S6 p. 22 and S7 pp. 119–121 motivate separating volatility and correlation speeds before fitting regimes. Use a fixed causal residual convention, initially raw returns with zero conditional mean for the covariance update. Initialize positive scales and a correlation matrix from a declared training prefix. Standardize each new row using the preceding scales. Update the running second moment of standardized rows and the separate vector of raw return variances with decay factors $2^{-1/h_c}$ and $2^{-1/h_v}$ for positive observation half-lives. Renormalize the first matrix to a correlation $R$, then use $A\,\mathrm{diag}(\sigma)R\,\mathrm{diag}(\sigma)$ for the next forecast. Keep the mean forecast fixed. Test scale changes, a volatility shock, positive semidefiniteness, zero scales, insufficient warm-up and immunity to future rows. Compare sample, existing EWMA and Ledoit–Wolf under one GMV rule.

**Average portfolios across training samples.** S2 chapter 11 and S7 chapter 14 suggest resampling entire rows in joint blocks inside each fit, optimizing separately and averaging weights. First test a static GMV decision. Keep the universe, current holdings and convex feasible set identical for all replicates, including the risk matrix used for any tracking limit. Re-evaluate the average on the original forecast. Record seeds, block sizes, dispersion and failures. Do not quietly drop infeasible replicates. A common convex feasible set preserves feasibility under averaging. Averaging can change budget equality and support size. Compare against a single fit and covariance shrinkage. This changes a portfolio. The paired performance bootstrap in the evaluation plan leaves all decisions fixed.

## Factor forecasts and attribution

### One fitted model for several allocators

Propose `fit_factor_model(returns, factor_returns, *, periods_per_year, intercept_forecast, factor_mean=None, funding_returns=None, funding_forecast=None)` returning a `FactorFit`. Reuse the centered, scaled least-squares logic in `_factor_loadings`. All observations must line up by date without implicit drops. Accept factor returns in declared decimal units with distinct names. Record whether asset returns are total or excess and whether each factor is a traded return or a spread. When both funding inputs are present, subtract the aligned funding series from total asset returns to fit excess returns. Add the per-period funding forecast once to each asset forecast before annualization, treating it as deterministic. Require the pair together and accept factor returns already in the declared convention. Do not add a funding rate to a zero-cost factor.

For $T$ dates, $N$ assets and $k$ factors fit $X=\mathbf1\alpha^\top+FB^\top+E$, where $B$ is $N\times k$. Require full centered factor rank and $T>k+1$ so residual degrees of freedom remain. Record intercepts even when their forecast is set to zero. With per-period factor mean $m_f$, covariance $C_f$ and diagonal residual covariance $D$, the initial forecast in model units is

$$
\mu=A(\hat\alpha+B m_f),\qquad \Sigma=A(BC_fB^\top+D).
$$

Use sample centered covariances with divisor $T-1$ for both blocks in this descriptive fit. Report the residual degrees of freedom and the size of off-diagonal residual covariance discarded by the forecast. Set the forecast intercept $\hat\alpha$ to the fitted intercept or to zero explicitly. With fitted intercepts and in-sample factor means the formula reproduces the sample asset mean. Test the zero-intercept forecast independently. Return annual `Moments`, labeled loadings, factor mean and covariance, intercepts, residual variances, fit dates, rank, conditioning, per-asset fit quality and covariance convention. Preserve the full residuals for diagnostics, locally. Specific variances may be zero. Validate the resulting matrix and handle singular cases explicitly.

Existing MVO and risk budgeting consume the returned `Moments`. For a large panel, profile a separate path computing risk from stacked $C_f^{1/2}B^\top w$ and $D^{1/2}w$ before introducing a matrix-free API. Materializing dense `Moments` still costs quadratic storage.

**Tests.** Recover known coefficients with a synthetic intercept and orthogonal errors. Check permuted asset/factor columns, changed factor units, linearly dependent factors, a perfect fit, shuffled dates, $k$ near $T$, and a future shock that must not change past fits. Use synthetic factors for correctness. The pinned industry panel alone does not contain an independent observed style panel.

### Style, residual and active risk

S1 suggests a question missing from the current factor models. How much portfolio risk remains after accounting for named styles, and how much of that remainder clusters across assets?

1. Use $d=w$ for absolute analysis or $d=w-w_b$ against a labeled benchmark. Report total exposures $B^\top w$ and active exposures $B^\top d$ separately. Matching a benchmark's market loading implies zero **active** loading. It implies a raw loading of one only for a unit-loading benchmark. With correlated factors, zero regression loading on factor $j$ is different from zero covariance $(C_f B^\top d)_j=0$. Both restrictions can use the existing `Exposure`.
2. Fit PCA on the **centered residual covariance** after the observed-style regression. Keep an explicit remainder after $k_r$ residual directions. Distinguish the original paper's $X-FB^\top$ series, which retains intercepts, from centered regression residuals. Do not infer manager skill from residual variation. Begin with all styles, no ex-post alpha screening.
3. Decompose the centered portfolio series $p$ into named style components, residual PC components and a leftover series, so $\sum_j p_j=p$ on each date. Report $\operatorname{Cov}(p_j,p)/\operatorname{Var}(p)$ with signs and cross-terms intact. This is a historical attribution using the full residual structure. Keep model-implied shares from the diagonal forecast and KFRP's fourth-order decomposition separate. For tracking-error attribution in asset space use $d_i(\Sigma d)_i/(d^\top\Sigma d)$. Zero total or active risk gives undefined shares with a reason.
4. Verify reconstruction, add-up, a correlated style pair, a zero-exposure hedge, sign flips and a benchmark equal to the portfolio. Only after this passes, test joint budgeting against style-only, residual-only and fixed-weight controls. Define within-block contribution errors on each block's variance, target comparable block volatilities and report leftover risk. Require positive denominators and a declared active-risk target to avoid the trivial $w=w_b$ solution. Keep the same cap, turnover, benchmark and short limits across all trials. This modified objective is a research variant of S1. Its proprietary fund universe and selection rule are outside scope.

### Joint Black–Litterman views

S2 §5.2 suggests a modest extension after the factor fit. Condition on an annual joint vector of asset and factor means with covariance blocks $\Sigma_{aa}=BC_{ff}B^\top+D_a$, $\Sigma_{af}=BC_{ff}$ and $\Sigma_{ff}=C_{ff}$, all annual here. Supply consistent priors and use distinct labels for traded assets and factors. Reuse [the existing view-space update](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/black_litterman.py) with an explicit joint prior and named asset, factor or mixed pick rows. Return the asset block for allocation and leave factor forecasts as diagnostics. Preserve posterior mean uncertainty separately from predictive covariance. Check that asset-only conditioning agrees with ordinary Black–Litterman given the same prior block, that a zero cross-block transmits no factor surprise, and that redundant conflicting exact views fail. Defer a second factor-only Bayesian hierarchy until this simpler comparison shows a need.

### Mean and covariance from weighted PCA

**Source.** Sun Huixia, PDF pp. 4–8, equations (2.1)–(2.13) and Algorithm 1. The weighting trades off reconstruction of centered returns and the mean vector. EWMA weights observations by recency. The current PCA budgets use standardized directions for an allocation objective. These are three separate operations.

Propose `weighted_pca_moments(returns, *, n_components, theta, periods_per_year)` as a forecast returning the same factor-fit record as the observed-factor estimator. The first experiment takes fixed parameters. Select them only within training. Let $X$ contain $T$ rows of **raw per-period** returns, $m$ be the column mean and $C=(X-\mathbf1m^\top)^\top(X-\mathbf1m^\top)/T$. Use the leading $k$ orthonormal columns $V$ of

$$
H_\theta=\theta C+(1-\theta)mm^\top,\qquad 0\leq\theta\leq 1.
$$

The common $1/N$ in (2.5) drops out of the eigenvectors. Fit $F=XV$, $E=X-FV^\top$, then report $V\bar f$ and $V\operatorname{Cov}(F)V^\top+\operatorname{diag}(\operatorname{Var}(E_i))$ in annual units. Use denominator $T$ for both centered variances here and multiply each completed moment by the annualization factor exactly once. Keep the full factor covariance. $H_\theta$ chooses directions and is not the forecast covariance. Report mean reconstruction error, residual variances, retained spectrum, boundary eigengap and rank. Also report factor–residual cross-covariance size because omitting it is an assumption when $\theta<1$.

**Interpretation and tests.** Use an $N\times k$ basis, with $VV^\top$ as its projector. This resolves the dimension conflict in (2.9). Enforce a positive integer $k$ no greater than numerical rank. At $\theta=0$ the rank is at most one, and zero for a zero mean. At $\theta=1$ match unstandardized covariance PCA. Reject a split through a numerically tied eigenvalue block and report a near tie. Sign flips or an orthogonal change of coordinates within the retained subspace must leave forecasts unchanged. A full basis recovers $m,C$ under the stated denominator. Test a wide panel, a zero-mean panel and a direction with small variance but a large mean. A shift in return level should be able to change the subspace for $\theta<1$.

**Study design.** The paper's text gives 192/48 months, while Figure 1 and the numbered steps use 196/44 in a 240-month window. Its universe screen requires an observed next-month return (PDF p. 8). Use point-in-time eligibility, no future availability screen and an explicit chronological split. Use the [nested calendar](#preserve-a-reference-and-isolate-selection) for the project comparison. Start with $k=3$, compare $\theta=1$ with a fixed $0.5$, then consider a training-only grid $\{0.05,0.25,0.5,1\}$ at the same $k$. Refit on the full current training window after selection. Label a separate 192/48 sensitivity with its shorter common evaluation period. The first 240-row window on the cached panel ends in November 2019, leaving only 72 earning months with the project lag. Include Ledoit–Wolf utility, global minimum variance and equal weight. In Table 2 the monthly Sharpe difference versus equal weight is only 0.0006, with much higher reported turnover. Table 5 favors GMV on Sharpe. Require cost and concentration evidence before preferring a tuned model.

## Selective extensions to budgeting and tracking

### Joint second and fourth moments

**Value.** S5, pp. 2–5, introduces a compromise between conflicting contribution targets. The package already solves each endpoint separately. S7 chapter 9 optimizes portfolio-level moments, a different economic choice.

Start with an attribution report for every saved asset portfolio for which the training panel is available. For centered asset matrix $Z$, portfolio $r=Zw$ and order $m\in\{2,3,4\}$ use

$$
M_m=T^{-1}\sum_t r_t^m,\qquad
c_{mi}=\frac{w_i}{T}\sum_t Z_{ti}r_t^{m-1},\qquad
s_{mi}=c_{mi}/M_m.
$$

Here $c_{mi}$ divides the weight-times-gradient by the degree $m$ so the amounts sum to $M_m$. For orders two and four the shares also equal the shares of the corresponding rooted risks. This is an explicit normalization choice. The fourth moment is central and unstandardized. For a vanishing or poorly determined signed third moment, preserve amounts and suppress fractional shares. Test with symmetric returns, a single outlier, positive unit rescaling and a zero-risk hedge.

Only if the two endpoint fits differ materially, test a long-only multistart fit minimizing $(1-\lambda)\|s_2-b\|_2^2+\lambda\|s_4-b\|_2^2$ for the same positive asset budget $b$. For equal targets, each sum of squared share errors is proportional to its pairwise dispersion. Fix $\lambda=0.5$ first. For 0 and 1 reuse sample-covariance volatility parity and asset fourth-moment parity. Report both errors at every solution, local start sensitivity and net certainty equivalents at 3, 6 and 9, with one primary preference fixed beforehand. Use scenario products and verify gradients by finite differences. Defer third-moment parity and fitting preferences on the same sample used to score them. An improved training compromise alone is insufficient.

### Groups, trees and nested portfolios

**Choose the rule that matches the mandate.** S2, pp. 359–368, and S7, pp. 343–358, distinguish several rules often labeled risk parity.

- **Given group risk budgets.** For disjoint exhaustive groups with nonnegative budgets summing to one, split each group's target among its members by declared within-group proportions and call the current asset risk budget solver. Compare the sum of realized Euler shares with each group target. Equal splitting is one choice among many. It fixes additional within-group targets. Existing `Exposure.group` already handles group capital limits. Neither technique supplies arbitrary overlapping group risk targets.
- **Tree controls.** Reuse the current correlation or profile distance, linkage and leaf order. Compare the existing bisection of ordered leaves with true child splits, keeping the same inverse-variance proxy. Add a 50/50 split at every tree branch down to single assets as a cheap control. Equal branches can give unequal leaf weights. Keep rank correlation from aligned training rows as a later distance-only change. Confirm Euclidean input for Ward linkage.
- **Hierarchical equal risk contribution (HERC).** Specify the variant. Cut the linkage tree after $N-K$ merges for a fixed $K$. Within each terminal cluster $j$, form a normalized inverse-variance portfolio $u_j$ and compute $v_j=u_j^\top\Sigma_j u_j$. At each higher split allocate left the sum of $v_j$ in the right subtree divided by the sum in both subtrees. Give the rest to the right. Split equally on a double zero and flag it. Multiply along the path, then apply $u_j$. S7's equal-weight interior is a distinct comparator. Report realized asset and cluster risk shares. These heuristics have no exact parity guarantee.
- **Nested clustered optimization (NCO).** Prefer this variant when mandates bind. Put each cluster's long-only GMV weights in a zero-padded column of $U$. Solve long-only GMV over cluster weights $a$ using $U^\top\Sigma U$. Impose asset, cross-cluster, tracking and turnover limits on the actual portfolio $w=Ua$. This is our extension for fixed $U$. A 25% global cap incorrectly applied inside a singleton would discard a feasible allocation. Report infeasibility in the restricted span separately from failure of a flat optimization.

**Verification.** Fix $K$ before tuning any stopping rule. Record the tree, membership, deterministic tie rule, mass at each split and pairwise co-membership changes. Include an unbalanced tree, duplicated assets, input permutations and zero variances. With no additional constraints, NCO at $K=1$ and $K=N$ must achieve the flat GMV objective. It must also do so for a block-diagonal covariance matching the partition. For general covariance its in-sample minimum cannot beat the flat optimum with identical limits. A case for using it rests on out-of-sample risk, stability and cost.

### Track a benchmark return stream

S2, pp. 259–265, and S7, pp. 371–384, fill a gap when only the index return $y$ is observable. Keep `minimum_tracking_error` for known benchmark **weights**. Propose `track_returns(returns, benchmark_returns, *, loss, periods_per_year, constraints=None)` for a complete aligned Series of simple returns in matching currency and frequency. Fit fixed training weights with $e=Xw-y$ and minimize mean squared error or mean absolute error. Use sample asset moments for limits and reporting. Any separate weight-based tracking limit must name its own reference.

Report mean active return, annual active standard deviation, per-period root mean squared error, mean absolute error, information ratio and net compounded relative wealth. Score realized holdings after drift and costs against the actual benchmark series. Assert $\operatorname{RMSE}^2=\operatorname{Var}_{T}(e)+\bar e^2$ with divisor $T$. A constant 10 bp miss has zero tracking volatility and 10 bp RMSE. Check a replicable index, an outlier, a missing row and a future benchmark mutation. No implicit filling. Add Huber or downside losses only if an explicit tracking mandate calls for them. A plain position L1 penalty cannot induce sparsity here under long-only full investment.

## A controlled regime experiment

The supplied timing review synthesizes twelve studies. It motivates a **sizing** experiment with two states. It does not supply a validated live signal, point-in-time macro data or a reason to add a large machine learning dependency.

1. **Contract.** Accept a time series of forecasts keyed by decision time, availability time, first earning row or horizon, state definition and model vintage. At $t$ require `available_at <= t` and $p\in[0,1]$ for the specified stress event at $t+L+1$. A filtered current-state probability must be advanced to the right horizon. For a homogeneous transition matrix $P$, advance the row distribution by $P^{L+1}$ exactly once. Fit transitions, labels, scaling and any calibrator inside training. Disallow full-sample smoothing, centered filters, ex-post state paths and revised data without release histories.
2. **First study.** For a monthly control, define stress as six-month trailing realized volatility of the equal-weight basket ending on the forecast date of interest above the 80th percentile estimated from completed training windows. Fix the threshold at the forecast origin. This overlapping target rewards persistence, which makes persistence a required control. Compare its persistence forecast and the training base rate with any proposed two-state model. For a latent model identify stress by higher training volatility, resolve label flips and report state masses, durations and transitions. Score Brier loss and reliability only against a separately defined observable event the model is designed to predict. Never score against its own inferred labels.
3. **Sizing.** For a risky portfolio $w_R$ and an explicitly supplied safe return series, invest $s(p)w_R$ and allocate the balance to the safe instrument, where $s(p)=(1-p)s_{\mathrm{calm}}+p s_{\mathrm{stress}}$ and $0\le s_{\mathrm{stress}}\le s_{\mathrm{calm}}\le1$. Verify final instrument limits, aggregate shared cash and charge actual changes. The regime layer has one execution clock. A pre-lagged signal must not be delayed again. Compare constant exposure, exposure matched from training, continuous sizing, a fixed hard switch, and the existing CPPI rule with its own documented timing and floor. Without comparable safe data, limit the study to a risk-only forecast or synthetic timing tests.
4. **Separate forecast study.** Given state moments $m_j,C_j$ and probabilities $\pi_j$ at the same horizon, mix $m=\sum_j\pi_j m_j$ and $C=\sum_j\pi_j[C_j+(m_j-m)(m_j-m)^\top]$ before annualization. Shrink thin states toward pooled moments using a prespecified training rule and log the effective sample size. Compare with a single pooled model and fixed unconditional probabilities. A Black–Litterman alternative would express differences as annual views and calibrate view error separately. State probability alone is insufficient to set confidence.
5. **Tests and stopping rules.** A constant exposure restores the static mix. An identity transition preserves the distribution. Opposite deterministic returns of ±10% with equal probabilities have variance 0.01. Permuting state labels together cannot change the allocation. Reject stale horizons and future vintages. Require net downside benefit against matched exposure, acceptable turnover and evidence outside the largest crisis before extending to factor timing or multi-period control. Defer VIX rules, supervised forward labels and leverage until suitable data and controls exist.

## How to decide whether a method earns a place

### The first three studies

These are proposed, fixed comparisons on the original monthly panel. Reuse its 60-row lookback, three-row rebalance, one-close lag and 2.5 bp fee unless a row below says otherwise. Keep the research results separate from [the saved benchmark](benchmark.md). Start with the full period for descriptive replay, then apply the selection protocol below if a setting is tuned.

| Study | Fixed comparison | Deliverable and stopping condition |
| --- | --- | --- |
| Factor feasibility | Replay the original three asset budgets and four factor fits. Hold factor count, basis, shrinkage and targets fixed within each date. | Recover 588 method–date rows. For the two full PCA variants report a paired classification and the least cap consistent with exact parity where defined. For KFRP show the three signed shares and residual. Investigate lost or changed decisions before comparing policies. |
| Trading cost | Keep Ledoit–Wolf moments and utility aversion 4. Compare no penalty, a 0.25 full-L1 decision cap, forecast cost at the baseline rate with multiplier 1, and both. All four pay the same actual fees. | Decompose gross return, turnover and fees. Score paired monthly net certainty equivalent at aversion 4. Stop if the benefit depends on free trading, changing the feasible set without a matched control, or misdated fills. |
| Tail information | Compare historical 95% ES, the same rows with normalized recency weights proportional to $2^{-\mathrm{age}/24}$, and the existing Student-t posterior's equally weighted `predictive_returns`. Keep limits fixed and use no mean floor initially. | Show fitted tail concentration, contributions and sensitivity to the worst observation. Score realized net loss ES at 95% over identical dates, then inspect a fixed 90% sensitivity. Report posterior diagnostics and repeat across seeds. Simulated rows reduce numerical integration error. They do not add observed crises. |

For every strategy retain score, trial status and a paired difference from the stated control. In a separate estimation check, compare one-step per-asset mean squared forecast error and mean squared error of predicted second moments against realized outer products. Use the same horizon, units, asset set and dates. The second moment forecast is $C+mm^\top$ for per-period covariance $C$ and mean $m$. Use a common mean for a covariance study. This forecast check is separate from scoring lagged, drifted portfolios.

### Preserve a reference and isolate selection

The comparison needs three distinct uses of data. S2 chapters 14–15, S7 chapter 8 and S9 pp. 21–22 support this separation. The dates and grids here are proposed study settings.

1. **Reference replay.** Freeze the existing [18 configurations and panel fingerprint](benchmark.md#reproduce-the-study). Reproduce the 84 decisions and 252 earning months under the original fee, lag, seed and covariance conventions. Keep [the existing comparison](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/compare.py) unchanged as a control. Report explicit failures and version-related numerical differences. The 25% cap was inspected after observing concentration. This history has already informed the design.
2. **Chronological research comparison.** First run fixed-parameter alternatives. If tuning is needed, choose one objective and a small grid per family before looking at results. For the 60-month models a concrete nested protocol starts with the November 2008 decision. Validate on the prior 36 **completed** earning months through September 2008, October 2005 to September 2008 inclusive. The first inner decision is August 2005. Start each inner comparison from the same cash state and include its initial purchase. Each inner decision uses only its preceding 60 rows including that decision. Leave the incomplete October–December holding block out of the score. October and November observations are available to the November refit. Refit the chosen model through the November close, trade in December and score January–December 2009. Repeat the selection each November, keeping parameters fixed for four decisions and refitting estimates quarterly. Carry actual holdings and costs across years. This yields 204 outer earning months and 68 decisions through 2025. Give all comparators the same start, end and initial funding. Use a later common start for longer windows and show lost coverage.
3. **Confirmation.** Reserve an unexamined panel or future period only after the design is locked. Label all current-history findings exploratory. Preserve the full grid including failed fits, avoid selecting a universe using future completeness, and exclude any training target whose observation or publication extends past the decision cutoff. Allow training and test histories to share already observed inputs. Purge overlapping forward outcomes. Use a path assembled from nonchronological folds only as a stress exercise.

For a tuning tie, choose the simpler prespecified configuration, then the lower validation turnover, then a fixed identifier. Disqualify candidates with failed decisions. If none remains, report incomplete coverage and stop that comparison. An economically different fallback needs its own name and results.

### Specify a score before comparing

| Question | Primary test | Required controls and failure checks |
| --- | --- | --- |
| Is a budget attainable? | Verified exposure and contribution residuals under identical targets | Existing multistart, matched cap and risk definition. Report concentration, signed residual, runtime and unresolved windows separately. |
| Does trading discipline help? | Net certainty equivalent at a fixed risk aversion, with turnover and cost decomposition | Existing utility at the same aversion, decision cap alone, cost alone and both. Separate predicted spend from trading costs. |
| Does downside protection help? | Pooled outer-period ES at the declared confidence or maximum compounded loss, chosen in advance | Equal weight, GMV, historical CVaR, asset downside parity and matched exposure. Report CAGR, worst month, drawdown duration and recovery. Never average annual ES estimates to estimate a multi-year tail. |
| Do better forecasts help? | Out-of-sample loss for the forecast and net utility for the same allocator | Hold covariance fixed for a mean comparison and hold mean fixed for a covariance comparison. Include sample, Ledoit–Wolf, existing robust and relevant Bayesian fits. |
| Do clusters, views or regimes help? | Incremental net score against the same rule with the additional input removed | Fixed memberships, prior only, constant risk exposure or pooled state. Include the costlier case and a sensitivity excluding the largest crisis under a predetermined date rule. |

Use the existing arithmetic Sharpe and signed drawdown. Add downside deviation with declared per-period hurdle, Sortino with that same hurdle, Calmar with the window stated, and active return, realized tracking error and information ratio with an aligned benchmark. For annualized information ratio use $\sqrt A\,\bar e/s_e$ for per-period active returns $e$ and sample deviation $s_e$. Return undefined ratios with reasons when denominators vanish. For one-period net returns $r$, use the finite-sample certainty equivalent

$$
\operatorname{CE}_\gamma=-\gamma^{-1}\log\left(T^{-1}\sum_t\exp(-\gamma r_t)\right).
$$

Use a stable log-sum-exp, verify that a constant return maps to itself and that the limit at zero aversion is the arithmetic mean. Compare identical frequencies. This evaluation complements the existing `scenario_utility` optimizer and makes no assumption that an unbounded heavy-tailed population has a finite exponential moment.

### Quantify uncertainty without losing chronology

- Report paired net differences using the **same dates** and the same resampled date blocks for every strategy. For a starting sensitivity use 2,000 seeded circular moving-block replicates at 6 and 12 months, reconstruct wealth from one, and give 2.5th and 97.5th percentiles with the point estimate. Report the number of effective blocks and undefined draws. This describes sampling variation of the realized paths conditional on the selected strategies. It cannot remove selection bias or reproduce a new optimization path. Treat path-dependent drawdown intervals cautiously at artificial block boundaries.
- Separately rerun estimation on contiguous subperiods and leave-one-industry-out panels, always including matching controls. Stress common correlation, one extreme loss, duplicated or nearly collinear assets, a future-data mutation, lags of 0, 1 and 2 rows and fees of 0, 2.5, 10 and 25 bp. A zero-lag close-based decision is an optimistic timing sensitivity. For a cost-aware policy vary realized rates alone and then change the forecast as a separate experiment.
- Preserve all attempted models and tuning scores. For formal claims predeclare the family and adjust for multiplicity, for example with Holm-adjusted valid paired block-test p-values. Percentile ranges alone are descriptive. Require hard-limit compliance, no unexplained missing decisions, an economically meaningful improvement set before testing, robustness to nearby parameters and independent confirmation before changing a default. An inconclusive result leaves the existing method in place.

### Study outputs and integration points

**Records.** A run manifest records model ID, parameters, input fingerprint, as-of dates, eligibility, units, lookback, lag, horizon, seed, environment and trial count. Retain separate tables keyed by run, strategy and date for decisions, fills, instrument weights, contributions, realized performance, failures and validation scores. Distinguish training, selection and evaluation periods. Keep licensed inputs and fitted residual histories out of distributable reports. An aggregate table must be reproducible from the records. Recheck all hard limits on the final normalized weights, even when a solver reports success.

| Where the proposed work belongs | Boundary to preserve | Checks to extend |
| --- | --- | --- |
| [Factor solvers](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/factors.py) and [risk budgets](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/risk.py) | Expose diagnostics without changing the default search or silently adding limits. Run exhaustive classification offline. | [Factor](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_kfrp.py) and [risk tests](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_risk.py) for signs, scaling, exact endpoint recovery and failed solves. |
| [Trading simulator](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/backtest.py) and [CPPI](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/cppi.py) | One accounting engine with separate history-only and stateful entry points. Preserve sleeve timing. | [Backtest tests](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_backtest.py) for fixed-target equivalence, lag, queued orders, year boundaries and netting. |
| [Convex objectives](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/optimization.py), [constraints](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/constraints.py) and the proposed tail evaluator | Keep a pure loss evaluator independent of solver state. Separate unnormalized primal and dual certificates from returned weights. | [Optimization tests](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_optimization.py) for unequal probabilities, costs, ties, floors, labels and nonunique optima. |
| [Estimation](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/estimation.py), [views](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/black_litterman.py) and [Bayesian draws](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/bayesian.py) | Keep period-specific metadata. Pass annual moments to optimizers and one-period returns to tail risk. | [Estimation](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_estimation.py), [view](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_black_litterman.py) and [posterior](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/tests/test_bayesian.py) tests for units, invariances and date alignment. |
| [Study harness](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/compare.py) and [public API](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/__init__.py) | Preserve the original comparison and exports. Add a separate experiment entry point only after the numerical checks pass. | Check the pinned input fingerprint and saved aggregate statistics. Publish new names and document assumptions only for validated methods. |

**Use the first report to decide whether exact PCA parity is possible under the 25% cap.** A verified candidate would justify improving the search. Excluding all candidates under the maintained assumptions would justify revisiting the target or its interpretation. An unresolved case needs a numerical investigation before either change.
