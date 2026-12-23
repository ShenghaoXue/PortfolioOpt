# Evidence for the portfolio research specification

> **Archived research proposal.** The implementation references below describe the [earlier package](https://github.com/ShenghaoXue/PortfolioOpt/tree/04fcefe). See the [experiment guide](workflow.md) for the supported workflow.

[Return to the specification](more-sources-spec.md) · [Implementation inventory](#what-is-already-implemented) · [Notebook coverage](#notebook-coverage) · [Scope and version](#review-boundary)

The ten PDFs under the sibling `more_sources/` folder contain 1,331 pages. Page references below count **physical PDF pages from one**, including front matter. The page ranges identify the material most relevant to a decision. Each link in the last column opens the corresponding part of the specification. The chapter notes distinguish existing capabilities from experiments worth testing. Published performance numbers are not project targets.

## File register

| ID | Supplied file | Pages | Main implication and link to the proposal |
| --- | --- | ---: | --- |
| S1 | `1-s2.0-S1057521923001709-main.pdf` | 17 | [Attribute style and residual factor risk separately before trying to balance them](more-sources-spec.md#style-residual-and-active-risk). |
| S2 | `978-3-031-84304-4.pdf` | 501 | [Add carefully selected convex objectives and use explicit diagnostics for budgets, clusters and backtests](more-sources-spec.md#selective-extensions-to-budgeting-and-tracking). |
| S3 | `BCZ-final.pdf` | 48 | [Test distributionally robust minimum risk under a robust floor](more-sources-spec.md#wasserstein-robust-minimum-variance). |
| S4 | `Efficient_portfolio_optimization_with_Conditional_Value_at_Risk.pdf` | 8 | [Distinguish scenario probabilities, mixtures of tail levels and large-sample solver choices](more-sources-spec.md#probability-weighted-expected-shortfall). |
| S5 | `baitinger2017.pdf` | 13 | [Compare second- and fourth-order risk shares together and evaluate net utility](more-sources-spec.md#joint-second-and-fourth-moments). |
| S6 | `markowitz.pdf` | 53 | [Use pretrade holdings, separate forecast from actual costs and test risk uncertainty](more-sources-spec.md#decisions-trades-and-costs). |
| S7 | `portfolio-optimization-book.pdf` | 608 | [Strengthen evaluation, alternative risk objectives, tracking, risk budgeting and clustering](more-sources-spec.md#how-to-decide-whether-a-method-earns-a-place). |
| S8 | `portfolio_optimization_mvo_risk_parity copy.pdf` | 45 | [Reuse worked checks for attribution, downside thresholds, ES ties and constraint effects](more-sources-spec.md#factor-budget-diagnostics). |
| S9 | `regime_timing_literature_review copy.pdf` | 22 | [Test one bounded probabilistic sizing rule after timing and data controls are in place](more-sources-spec.md#a-controlled-regime-experiment). |
| S10 | `基于加权主成分分析的投资组合优化.pdf` | 16 | [Test a PCA moment estimator that preserves mean information](more-sources-spec.md#mean-and-covariance-from-weighted-pca). |

## Papers and supplied reviews

### S1 · Lee and Sohn on alpha-factor integrated risk parity

[Lee and Sohn (2023)](https://www.sciencedirect.com/science/article/pii/S1057521923001709), sections 3.2–3.6, pp. 3–7. Their equity fund-of-funds model estimates exposures to five Fama–French factors plus momentum, subtracts selected style effects and uses principal components of what remains. Five components explained about 44% in one example. The paper minimizes pairwise differences of volatility contribution amounts within each block, adds block volatility targets, constrains market exposure and compares long-only and long-short cases with fund limits. This differs from the package's single rotation and its fourth-moment factor objective.

The residual series retains an intercept. The reported significance screen and active market convention need explicit definitions. The market adjustment on p. 5 and unit exposure on p. 7 can otherwise be applied twice. Positive marginal contributions also depend on how PC signs are fixed. Table 13 on p. 13 motivates comparing local and basin-hopping searches. Today's solver already tries several starts. Five-year training, annual selection, a proprietary global fund panel and an alpha screen limit comparability. See pp. 8–16 for selection, regime breakdown and limitations. Treat full-sample VIX groupings as descriptive.

### S3 · Blanchet, Chen and Zhou on Wasserstein uncertainty

The supplied [July 2021 manuscript](https://www.columbia.edu/~xz2574/download/BCZ-final.pdf#page=7) gives a tractable worst-case standard deviation and mean floor in Theorem 1 and the following discussion, pp. 7–8. The squared transport radius convention matters. Pages 5 and 9–14 and the proofs on pp. 36–45 qualify calibration. The radius and return guarantee have separate arguments. The comparison on pp. 14–35 uses sampled stock panels, constituent handling and a Black–Litterman benchmark based on an implied prior. It cannot validate the package's actual view construction.

### S4 · Ogryczak and Śliwiński on efficient CVaR

Sections II–III, pp. 2–5, especially (6), (7), (12)–(16), develop the fractional lower tail, dual structure, worst-case limit and a mean absolute deviation connection. Pages 5–7 extend to Gini, tail Gini and weighted tail levels. The source uses tail tolerance, while the package exposes loss confidence. Speedups on thousands of scenarios depend on LP form and solver. The existing 60-row historical problem gives little reason to change backends. The proposal addresses scenario weights and contribution accounting first.

### S5 · Baitinger, Dragosch and Topalova on higher moments

Equations (1)–(17) on pp. 2–4 balance normalized contributions to several central moments with preferences fitted inside a further optimization. The separate second- and fourth-order endpoints are already represented in the package. Multiplying the raw gradient of a degree-$m$ moment by the weights gives a sum of $mM_m$. The specification divides by $m$ to reconcile that sum with the moment. This matters when combining orders. Equation (18), the data panels and exhibits on pp. 5–10 motivate certainty equivalents and comparisons across universes. Results vary with the panel, weight preferences, turnover cost and moment estimation. The 120-month initial expanding design and 50 bp cost sensitivity differ from the package benchmark. Simulations with non-Gaussian mixtures motivate a stress test. They do not support using estimated skewness shares near zero.

### S6 · Boyd and coauthors on practical Markowitz optimization

S6 is [Markowitz Portfolio Construction at Seventy](https://web.stanford.edu/~boyd/papers/pdf/markowitz.pdf), dated January 2024. Sections 2–4, pp. 13–30, separate positions, trades, holding costs, spread and impact, nominal and robust forecasts, and hard and soft constraints. The existing volatility ceiling, active risk, gross and turnover limits cover part of this design. New pieces include drift-aware policy input, direct trade costs, top-$k$ concentration and an explicit covariance uncertainty envelope. The numerical experiment on pp. 31–40 uses synthetic mean predictions and a surviving universe. Appendices A–B, pp. 50–53, show how to preserve a factor risk model's low-rank structure and amortize repeated solves. Profile locally before optimizing compilation.

### S8 · Supplied mathematical guide

The July 2026 guide moves from minimum variance and Sharpe through Euler allocation to risk budgeting, stress tests and exercises. Much of the mathematics already appears in the package. Pages 15–17 and 33–37 add useful condition, multiplier, sensitivity and duplicate-asset checks. Pages 18–30 distinguish risk amounts, normalized budgets and reward, tracking, downside and ES contributions. The worked ES example on pp. 27 and 44 is a regression fixture. The unconstrained interior tangency identity needs qualification when limits bind. The implementation checklist and solutions on pp. 39–44 favor independent numerical checks over relying only on solver status.

### S9 · Supplied regime synthesis

This is one secondary review dated 17 July 2026. Its twelve underlying articles are listed on p. 22. They are not twelve additional files in the folder.

| PDF pages | Designs in the review | Decision for this project |
| --- | --- | --- |
| 4–10 | Cross-study evidence and Fons et al. on feature saliency and hidden states | Start with a pooled model and the identical allocation rule without state information. |
| 10–13 | Li et al. on predictive control and the two Pomorski–Gorse frameworks | First separate position changes from forecasts. Future-labeled signals need purging. Multi-period plans would execute only the first trade. |
| 13–16 | Shu–Mulvey on active factor views, RegimeFolio on volatility states, Guido et al. on macro transitions | Compare simple persistence, observable volatility and a state model. Require genuinely available macro vintages. Keep view error separate from state probability. |
| 16–18 | Jiang et al. on probability-weighted risk aversion, Kim et al. on per-asset HMMs, Benoit–Raffinot on cycles | Compare continuous sizing with a switch, simple momentum and a static mix. Respect label availability and evaluate forecast calibration separately. |
| 19–22 | Wang et al. on leveraged rotation, Zhang–Yi–Chen on changing objectives, synthesis and references | Hold leverage, data, turnover and the allocation rule fixed before testing extra complexity. Several headline results omit costs, use short samples or follow extensive tuning. |

### S10 · Sun Huixia on weighted PCA

Sun Huixia (孙会霞), 2023, *基于加权主成分分析的投资组合优化*, [DOI 10.12341/jssms22769](https://sysmath.cjoe.ac.cn/jweb_xtkxysx/CN/10.12341/jssms22769). Pages 4–8 explain the reconstruction trade-off, dimension reduction, moments and selection procedure. The specification resolves the projector dimensions explicitly and separates the two stated validation splits. The stock screen on p. 8 uses future availability. Tables 2 and 5 (pp. 10 and 13) give different relative results across universes. Equation (3.4) on p. 9 compares successive weights without explicitly specifying drift. In Table 2 the reported turnover of 1.1303 versus 0.0787 for equal weight is a warning about trading intensity. Recompute it against drifted holdings before comparing with package turnover. The PDF’s embedded text was unreliable, so the equations and tables were checked on the rendered Chinese pages.

## S2 · Dany Cajas, Advanced Portfolio Optimization

[Cajas’s 2025 book](https://link.springer.com/book/10.1007/978-3-031-84304-4) covers more than a new allocator. The table separates useful additions from techniques that would require a new data source, solver or strategy mandate.

| Chapters and PDF pages | Overlap and decision |
| --- | --- |
| 1–2, 13–24 | History, model choice, Python and package setup. The project already separates estimation and optimization. No reason to replace its dependencies. |
| 3, 26–66 | Comoments, L-moments, EWMA, VAR families, mean and covariance shrinkage, eigenvalue cleaning and sparse precision. Add an independently controlled mean shrinker. Ledoit–Wolf, OAS and EWMA exist. A scaled-identity target differs from the existing variance-preserving diagonal target. Treat random matrix filtering, detoning, Graphical Lasso and J-LoGo as larger-panel studies, including rank checks after filtering. |
| 4–5, 67–97 | Factor regressions, key-rate exposures, principal component regression and multiple Black–Litterman variants. Reuse least squares and ordinary asset views. Add a forecast with specific variance and distinguish jointly conditioning on assets and factors from conditioning on factor means alone. Bond sensitivities require instruments and dated exposures. |
| 6, 98–119 | Spearman, Kendall, Gerber, distance correlation, information and tail dependence extend Pearson clustering. Begin with rank distance. Original Gerber estimates can be indefinite. Lower-tail dissimilarity $-\log\lambda_L$ is unbounded at zero co-exceedances. Neither is a drop-in covariance estimate. |
| 7–8, 121–242 | Coherent, distortion, ordered, deviation, lower-partial, tail, range, drawdown and higher-moment risks, Kelly and risk-adjusted objectives. Prioritize ES, a hurdle and additive CDaR. MAD, Gini, EVaR and expected log growth are distinct optional objectives. Defer relativistic, range and L-moment variants until a study needs their particular ordering of outcomes. |
| 9, 243–282 | Linear exposures subsume many group, duration and beta constraints. Return-series tracking, asymmetric trading costs, effective asset count and a CVaR cap are genuine extensions. Hard cardinality, minimum lots and fixed trade fees introduce integer decisions. |
| 10, 283–312 | Asset and factor contributions, logarithmic CVaR budgets, customized targets and constrained examples. Keep the current constrained parity qualification. Equation (10.21) restricts portfolios to factor-mimicking directions with positive factor coordinates. Its leverage and residual assumptions matter for KFRP. The return-constrained example in Fig. 10.22, p. 312, illustrates the resulting unequal factor contributions. |
| 11, 313–344 | Averaging optimized portfolios, chance constraints, box and elliptical sets, near-optimal centering. Compare a simple robust covariance bound before a large semidefinite model. Re-evaluate any averaged weights under the actual constraints. The analytic center requires a nonempty relative interior and tolerances for return and risk. |
| 12–13, 346–400 | Leaf bisection, tree-based HERC, nested optimization, network and cluster limits. Make cluster membership reusable for ordinary group exposures. Graph-centrality scores can already enter as linear exposures. No initial need for mixed-integer or semidefinite neighborhood selection. |
| 14–15, 402–467 | Moving, circular and stationary blocks, copulas, time series, simulated factors, rolling and expanding evaluation, combinatorial purged cross-validation, probabilistic and deflated Sharpe ratios. Start with joint date blocks and chronological tests. Reassembled paths can contain future training data even after purging. Trial accounting comes before selection-adjusted statistics. |
| Appendices A–C, 468–491 | Matrix identities, conic duals, perspectives and mixed-integer formulations. Reuse the current scaled convex machinery and retain duals where verification requires them. Avoid introducing a solver dependency for optional integer features. |

## S7 · Daniel P. Palomar, Portfolio Optimization

The May 2025 edition of [Portfolio Optimization: Theory and Application](https://portfoliooptimizationbook.com/book/) provides modeling alternatives and checks against overinterpreting them. Page numbers follow the supplied edition.

| Chapters and PDF pages | Overlap and decision |
| --- | --- |
| 1–2, 17–54 | Distinguish simple returns across assets from accumulation in time. Heavy tails, changing volatility and a dominant market direction motivate joint block stress tests and monitoring of small eigenvalues. Preserve simple returns for asset aggregation and actual compounding for reported wealth. |
| 3, 55–94 | Spatial median, Student-t maximum likelihood, robust scatter, shrinkage, factor structure and views. Existing Student-t inference includes posterior uncertainty. A deterministic fit would be a speed and outlier control with different uncertainty semantics. Prefer simple mean shrinkage and a low-rank-plus-diagonal risk model first. |
| 4–5, 95–156 | Kalman filtering and smoothing, ARMA, volatility dynamics, conditional correlations, sparse and time-varying graphs. A two-speed volatility and correlation estimate is a useful control for any state model. Keep estimates causal. Full-sample smoothing and jointly fitting past graphs with future data invalidate a timing test. |
| 6–7, 159–220 | Drift, costs, performance statistics, quintiles, risk-only portfolios, utility, Sharpe transformations and regularization. Capital limits and most objectives exist. Maximum decorrelation uses correlation in the quadratic objective. Maximum diversification normalizes by asset volatilities differently. A cheap comparator is possible using the existing convex solver. Exact expected log growth differs from exponential utility. |
| 8, 221–250 | Survivorship, look-ahead, storytelling, tuning, costs, outliers and shorting assumptions. Add paired runs on contiguous intervals and subsets, preserve unsuccessful trials and separate realized from simulated paths. |
| 9, 251–282 | Structured and parametric moments, L-moments, mean–variance–skewness–kurtosis optimization, tilting and iterative methods. Balancing individual moment contributions differs from optimizing aggregate moments. Keep the current scenario contractions and avoid allocating fourth-order tensors. |
| 10, 283–306 | Lower partial, tail and path objectives. Section 10.4 warns about effective tail size. Section 10.5 compares additive drawdown formulations and reports no clear win over GMV. An optimizer's training path and the simulated wealth path require separate fields. |
| 11, 307–336 | Asset, group and factor contributions, exact positive formulations, coordinate descent and normalized error under constraints. Equations (11.3)–(11.5) explain why the existing correlation-scaled Newton solve works. Sections 11.4 and 11.7 motivate the proposed feasibility check and explicit approximate fits. Signed contributions need not lie between zero and one. |
| 12, 337–362 | Direct versus profile distances, leaf bisection versus actual tree splits, hierarchical equal weight and HERC. Algorithm 12.1 clarifies the current split. Table 12.1 offers little support for adding complex graph estimators before testing simpler splits. |
| 13, 363–394 | Benchmark returns, drift approximations, cumulative and downside errors, Huber penalties, sparse replication and false discovery control. Add return-series tracking when benchmark weights are unavailable. Avoid a plain L1 sparsity penalty on a long-only simplex. |
| 14, 395–420 | Chance, worst-case and resampled portfolios. Lemma 14.3 gives a data-matrix perturbation penalty proportional to $\epsilon/\sqrt T$. Its similarity to S3's norm penalty does not transfer the radius definition or mean guarantee. Bagging weights is distinct from using a predictive covariance or resampling a performance series. |
| 15–16, 421–504 | Cointegrating spreads, time-varying hedge ratios, statistical arbitrage, neural forecasts and end-to-end allocation. These require different financing assumptions or substantially more data. Retain the lessons on rolling normalization, matching horizons and scoring a forecast through the downstream allocation. |
| Appendices A–B, 507–604 | Convex representations, duality, stationarity, fractional objectives, Newton, block updates, majorization, successive convex approximation and ADMM. Keep the current conic and Newton paths unless profiling or residual evidence identifies a concrete deficiency. |

## What is already implemented

The baseline is the source tree, including the currently available KFRP work. This inventory groups the public API by the decisions each entry point supports. Links refer to the sibling source files as reviewed. The distinction between code and the reference folders is documented in the [review boundary](#review-boundary).

| Area | Existing behavior and boundaries |
| --- | --- |
| [Inputs](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/_validation.py), [estimation](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/estimation.py) and [results](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/result.py) | Complete, increasing, uniquely labeled arithmetic returns. Positive adjusted prices via `returns_from_prices`. `Moments` carries annual mean and covariance. `estimate` offers sample, diagonal shrinkage, Ledoit–Wolf, OAS and EWMA. EWMA reweights both moments in time. `evaluate`, `equal_weight`, `inverse_volatility` and all `Allocation` results use volatility shares, with separate measure-specific diagnostics where relevant. |
| [Constraints](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/constraints.py) and [optimization](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/optimization.py) | Full investment with scalar or named bounds, signed/group exposures, gross limit, paired previous holdings and full-L1 turnover cap, paired benchmark and annual tracking-error cap. Clarabel status and residual checks. Minimum variance, maximum return, quadratic utility, maximum Sharpe, efficient frontier, maximum diversification, minimum active variance versus benchmark weights, L2 and ellipsoidal mean uncertainty where supported. There is no trading term in the objective or robust portfolio risk objective. |
| [Scenarios](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/optimization.py#L184) and [risk budgets](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/risk.py) | Historical or simulated equal-probability minimum CVaR with a return floor, loss quantile and fractional tails. Exponential scenario utility. Exact positive volatility budgeting with exclusions, a constrained log-budget variant, unconstrained long-only zero-threshold downside and central fourth-root budgets. HRP with two distance conventions and four linkages. No portfolio ES contribution budget, path objective or HERC/NCO. |
| [Factor budgets](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/factors.py) | `pca_risk_parity` fits all standardized directions, rotates raw returns, shrinks factor covariance, maps asset budgets with squared loadings and solves under a position cap. `kurtosis_factor_risk_parity` accepts truncated PCA, supplied exposures or factor regressions with intercept, and supports a short limit. Its signed residual completes total fourth-root attribution. Neither provides a reusable forecast from a low-rank factor model. |
| [Views](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/black_litterman.py) and [Bayesian inference](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/bayesian.py) | Market or supplied prior, absolute, relative and basket views, correlated errors, confidence and exact views, posterior and predictive covariance. NIW, hierarchical Gaussian and Student-t posteriors, predictive scenarios, annual mean intervals, rank R-hat and effective sample sizes. The Student-t precision accounts for individual outliers. A transition model would require a separate state process. |
| [Simulation](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/backtest.py) and [CPPI](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/cppi.py) | History-only `walk_forward` prepares all targets before `backtest`. The latter computes drift, lagged fills, full-L1 fees and compounded results. `cppi_sleeve` mixes risky and safe streams with annual floor resets, constant discount rate, immediate initial mix and delayed later changes. It holds fractions constant between decisions without charging internal fees. |
| [Examples](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/compare.py), [data](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/industry_data.py), [chart](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/chart.py) and [tests](https://github.com/ShenghaoXue/PortfolioOpt/tree/04fcefe/tests/) | Offline [simulated factors](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/examples/quickstart.py), a pinned monthly data slice, 18 comparison variants with budget and chain diagnostics, and aggregate charts. Tests include analytical solutions, singular boundaries, attribution, time ordering and CPPI. Scripts report a historical comparison. They do not supply nested tuning, paired intervals or diagnostics for every decision. |

### Notebook coverage

The following paths are relative to the sibling `cppi_strat/` folder. Cell numbers count **all** cells starting at one, including Markdown. A prototype counts as prior work even when no public package function exposes it.

| Notebook | Evidence that affects the decision |
| --- | --- |
| `cppi_debug.ipynb` | Cells 2, 5–6 compare annual floor and execution logic with an independent reconstruction and calendar masks. |
| `cppi_risk_budget_backtest_v3.ipynb` | Cells 4, 6, 8 fit strategies on protected sleeves and convert targets back to instruments, funding cash bounds from bonds. The rank, active, standard, downside and inverse-risk rules predate the new sources. |
| `cppi_risk_budget_backtest_v4.ipynb` | Cells 6 and 14 retain those strategies and add a cash-constrained comparison before CPPI. A 5–10% cash sleeve is specific to this experiment. |
| `cppi_PCA_v2.ipynb` | Cells 4–5 use expanding standardized PCA, fixed or Sharpe-rank budgets and a separate constrained asset fit with an 80% aggregate bond cap. The factor objective here uses gaps in risk amounts. |
| `risk_budget_backtest_baseline_selected.ipynb` | Cell 6 supplies an asset reference without CPPI. It includes rank budgets, bounded positive-Sharpe budgets and inverse standalone risks. |
| `risk_budget_backtest_baseline_selected_pca.ipynb` | Cell 6 rotates histories and forms factor signals while trading asset weights. |
| `risk_budget_backtest_pca_only_v2.ipynb` | Cells 4, 6–9 and 11 compare 48 universes × 18 strategies before and after full PCA. Includes downside factor contributions, class budgets, screening and a separate inverse-risk calculation. |
| `risk_budget_all_instances_pca_cppi.ipynb` | Cells 4, 6–7, 9 and 11 apply protection after target construction across 864 cases. The 252-row risk window differs from the expanding PCA fit. Effective equity equals sleeve target times the risky fraction on the first earning date. |
| `risk_budget_qualifying_instances_cppi.ipynb` | Cells 6, 8 and 10 reuse previously selected targets, construct effective weights and run the outer simulation. |
| `selected_cppi_instances_yearly_report.ipynb` | Cells 6, 8 and 10 compare selected cases, include an equal-weight reference and report calendar-year Sharpe and Calmar. These nine cases are a selected subset. |

**What can be reused.** The 18 notebook configurations include six rank signals (volatility, upside volatility, momentum, Sharpe, Calmar and VaR), standard and downside budgets under equal, 15/80/5 and 7/90/3 profiles, an active volatility budget, four inverse-risk rules and equal weight. The class splits concern domestic equities, bonds and Hong Kong equities. The notebook rule labeled `CVaR` inverts a standalone lower-tail statistic, and `MDDN` uses standalone drawdown. In factor space the inverse rules balance absolute exposure times standalone risk. None of these computes the marginal contribution to a joint portfolio tail or minimizes a portfolio drawdown path. The notebook variable `previous` often initializes SLSQP. Initialization alone imposes no turnover limit.

**Conditions for comparisons.** The all-instances notebook starts equal-weighted, includes warm-up, charges on the execution row, uses CAGR over volatility for Sharpe and computes the peak from observed wealth. The package starts from cash, excludes warm-up, assigns cost to the first earning row, uses arithmetic excess return and includes initial wealth in the peak. The all-instances notebook uses a first-year rate and prior calendar-year cash returns for later CPPI discounts. Reconcile these conventions from a common initial state before comparing histories. Record which workflow forms targets on protected returns and which replaces returns after allocation. Preserve the package's explicit error behavior when a notebook uses a fallback, and distinguish the notebook Euclidean budget error from the package maximum absolute gap.

### What the notebook outputs change

The two saved comparison tables in `cppi_strat/outputs/` expose a selection effect that matters for the proposed regime study.

| Stage | Observation from existing files | Implication |
| --- | --- | --- |
| `Risk_Budget_PCA_only/risk_budget_mean_weight_comparison.csv` | 48 universes × 18 strategies produce 864 paired cases. The 10% mean domestic stock threshold passes 52 before PCA and 437 after. All 52 pre-PCA passes also pass after. The other 385 qualify only after PCA. | Pair by strategy and universe before selecting. Counting qualifying workflow rows as independent evidence would multiply the same underlying histories. |
| `Risk_Budget_PCA_only_CPPI/cppi_mean_weight_comparison.csv` | These 52 + 437 cases give 489 workflow rows. Averaging each row once, domestic plus Hong Kong equity falls from 47.29% to 28.18% after protection. Internal safe weight averages 19.11% and bond weight is unchanged on every row. | The change in equity reconciles to the reported safe weight on every row within $10^{-12}$. These are target-date exposures. They cannot determine actual net turnover or timing value. |
| Diagnostic subset | The 102 selected rows require the after-PCA workflow and 10–20% mean effective combined equity. Mean equity on those rows moves from 23.03% to 14.10%. | The selected distribution is narrower by construction. Re-estimate any eligibility filter inside training. Compare the same underlying policy with a constant exposure determined from past data. |

The input workbooks are `asset_returns.xlsx` and `asset_returns_new.xlsx`. Keep their calendars and universes distinct. These checks use the exported comparisons and notebook definitions, without rerunning the workbooks or applying the US-industry assumptions to them.

## Review boundary

All ten supplied files were included. Both books were surveyed chapter by chapter using page-level text and figure references, with a closer reading of the sections affecting this specification. The journal papers, mathematical guide and timing review were examined against the existing workflows. The Chinese paper was read from the rendered pages. The guide and timing synthesis are secondary sources. The study choices, feasibility enumeration and acceptance cases derived here are project proposals. The original numerical studies do not validate them on the local data.

**Implementation snapshot.** The working tree of `portfolio_opt/` was reviewed on 19 December 2026, including local KFRP changes beyond revision `4b7d7be`. The comparison covered the [package exports](https://github.com/ShenghaoXue/PortfolioOpt/blob/04fcefe/src/portfolio_opt/__init__.py), implementation modules, [methods](methods.md), examples, tests, benchmark and saved result tables. The sibling `cppi_strat/` review covered ten notebook sources, including shared and divergent routines, four workflow notes and the two existing CSV comparisons. The other supplied roots under `Summer25 Intern/` contain reference materials only. `Model_Bayes Hierarchical MCMC` has 11 PDFs, `Model_RiskParity` has 21 and `Model_BlackL` has 18 plus a slide deck. These counts exclude system metadata.

**Local evidence.** SHA-256 prefixes identify the reviewed versions of `src/portfolio_opt/factors.py` (`fb0e5f980edb`), `results/summary.csv` (`49b3c618d38b`), `results/budget_errors.csv` (`8e1670c6ea24`) and `results/diagnostics.csv` (`9f7d95e1e291`). The cached panel matches the [recorded fingerprint](benchmark.md#reproduce-the-study) for 313 rows and ten industries. The report uses descriptive arithmetic on those exports and the two notebook CSVs. No notebooks, backtests or optimizer experiments were executed.
