# Covariance shrinkage for portfolio construction

[Quick start](../README.md) · [Estimator source](../src/portfolio_opt/_shrinkage.py) · [Reproduce the comparisons](../examples/shrinkage.py)

**Standalone `estimate` defaults to Ledoit–Wolf.** A pipeline selects its estimator explicitly. A minimum-variance optimizer can put too much weight on directions that happen to look safe in a short sample. Shrinkage reduces the influence of those estimation errors. The choice of target matters. In the [simulations below](#known-covariance), shrinking to a common correlation worked well for assets sharing a market factor. Rotating the same returns changed the ranking.

```python
import portfolio_opt as po
from examples.quickstart import example_returns

returns = example_returns()
lw = po.estimate(returns)
print(lw.covariance_method, lw.shrinkage_intensity)

pipeline = po.Pipeline("qis", po.MinimumVariance(), covariance=po.Shrinkage("qis"))
run = po.walk_forward(returns, pipeline, lookback=252, rebalance="monthly")
print(run.metrics())
```

Fit on the history available at each decision. By default the standalone shrinkage methods use the same arithmetic mean, preserve asset labels and annualize both moments once. Use `periods_per_year=1` for one-period estimates. [Input requirements and units](methods.md#inputs-and-estimates) apply throughout.

## Choosing a method

For $T$ return observations and $p$ assets, let $X$ be the column-centered return matrix. The divisor $d$ defines the starting covariance $S=X^\top X/d$. The linear estimators return $(1-a)S+aF$ for a target $F$ and a weight $a$ in $[0,1]$. Read $a$ from `Moments.shrinkage_intensity`. An intensity of 0.25 gives the target 25% weight.

| `method` | Divisor | Target or transformation |
| --- | --- | --- |
| `ledoit_wolf` | $T$ | A common variance $\mathrm{tr}(S)/p$ and zero covariance. General baseline. |
| `oas` | $T$ | Oracle approximating shrinkage toward the same target, motivated by Gaussian observations. |
| `oas_extended` | $T$ | Experimental OAS correction for non-Gaussian fourth moments. |
| `lw_unknown_mean` | $T-1$ | Scaled identity with an explicit correction for estimating the mean. Requires at least four observations. |
| `diagonal` | $T-1$ | Keep variances and shrink covariances toward zero by a **fixed** weight, `shrinkage=0.05` by default. |
| `lw_diagonal` | $T-1$ | Same target, with a weight estimated from the window. |
| `lw_constant_correlation` | $T-1$ | Keep variances and move every pairwise correlation toward their average. |
| `lw_constant_covariance` | $T-1$ | Pool variances toward their average and off-diagonal covariances toward their own average. |
| `lw_single_factor` | $T-1$ | Keep variances and use an equal-weight market proxy to model cross-asset covariance. |
| `qis` | $T-1$ | Quadratic inverse shrinkage. Preserves the sample trace and supports $p \ge T$. |
| `lis` | $T-1$ | Linear inverse shrinkage for Stein's loss. Requires $p < T$. |
| `gis` | $T-1$ | Geometric inverse shrinkage for symmetrized Kullback–Leibler loss. Requires $p < T$. |

Only `diagonal` uses the `shrinkage` argument. The inverse methods return `None` for the scalar intensity because each direction gets its own adjustment. `sample` and `ewma` also report `None`. The two divisors matter for volatility comparisons, especially in short windows.

If your portfolio includes a constant cash series, `lw_diagonal`, `lw_constant_correlation` and `lw_single_factor` preserve its zero variance. Pooling variances or assigning risk to the sample null space can give cash positive modeled risk. If you want full-rank estimates in a wide panel without choosing a correlation target, try `qis` and check the rank requirement below.

## Research and implementation

**Scaled identity.** [Ledoit and Wolf (2004)](https://doi.org/10.1016/S0047-259X(03)00096-4) estimate a linear blend under quadratic loss. [Chen et al. (2010)](https://doi.org/10.1109/TSP.2010.2053029) derive OAS for Gaussian samples. PortfolioOpt uses scikit-learn's [LedoitWolf](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html) and [OAS](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.OAS.html) directly. The latter omits the paper's $2/p$ terms.

Two newer alternatives make different corrections. Both clip the computed weight to $[0,1]$.

[Oriol and Miot (2025), Lemmas 4–10](https://arxiv.org/pdf/2304.07045#page=4) account for the dependence introduced by centering. Write $D=\lVert S-F\rVert_F^2$ and let $x_t$ be row $t$ of $X$. For `lw_unknown_mean` the weight before clipping simplifies to

$$
\frac{\sum_t \lVert x_t\rVert^4 - (T-2)(T+1)\lVert S\rVert_F^2/T - (T-1)\mathrm{tr}(S)^2/T}{(T-2)(T-3)D}.
$$

[Lewis (2026), equations 18–20](https://arxiv.org/html/2610.22144v1) proposes an OAS extension in a **preprint**. The fourth-cumulant correction simplifies the weight to $[(1-1/p)\sum_t\lVert x_t\rVert^4/T-D]/[(T+1-2/p)D]$. It retains the finite-dimensional OAS terms. This method assumes finite fourth moments and can be sensitive to extreme observations.

**Structured targets.** The four other `lw_*` methods estimate $a$ by clipping $(\hat\pi-\hat\rho)/[(T-1)D]$ to $[0,1]$. Here $\hat\pi$ measures noise in sample entries and $\hat\rho$ accounts for noise shared with the fitted target. The computation follows the centering and degrees of freedom of [Michael Wolf's reference estimators](https://github.com/MikeWolf007/covShrinkage/tree/e3478ca1f32bdd8fb4c4d6bb7fc1ef4bdebb63c1). When a new linear target already matches the sample, the fit returns the sample with intensity zero.

- [Ledoit and Wolf (2004), Appendix B](https://www.econ.uzh.ch/dam/jcr:8a18d37f-3238-4c14-a276-66392e82961b/jpm_2004..pdf#page=8) use $F_{ij}=\bar r\sqrt{S_{ii}S_{jj}}$ off the diagonal. The mean correlation uses only positive-variance assets. Constant assets retain zero covariance. With two active assets the only pair is already at the target.
- The [single-index model](https://doi.org/10.1016/S0927-5398(03)00007-0) uses $F_{ij}=\mathrm{cov}(x_i,m)\mathrm{cov}(x_j,m)/\mathrm{var}(m)$ off the diagonal. Here $m$ is the cross-sectional mean return. A flat market proxy with varying assets raises an error.
- The [constant variance and covariance target](https://doi.org/10.1093/jjfinec/nbaa020) has two parameters. Its implementation uses the squared distance of each observation's outer product from that two-parameter space. This is the common-target case, with no industry clustering.

**Nonlinear shrinkage.** [Ledoit and Wolf (2022), sections 3–6](https://doi.org/10.3150/20-BEJ1315) smooth the inverse sample eigenvalues. The implementation keeps the sample eigenvectors, computes the kernel in blocks and uses the paper's bandwidth (6.3). QIS rescales the estimated eigenvalues to preserve total variance. For $p>T-1$ it assigns a common positive variance to the sample null space. LIS bounds the adjusted inverse eigenvalues below by the reciprocal of the largest sample eigenvalue. GIS takes the geometric mean of LIS and QIS **before** QIS trace rescaling.

For multiple assets, the centered panel must have numerical rank $\min(p,T-1)$ for these spectral methods. Extra rank loss triggers a `ValueError`. Check for redundant or constant columns or use a linear estimator. With one asset the inverse methods return its sample variance. A variance-preserving target can leave a covariance singular, for example when the panel contains cash.

All these estimators fit one window at a time. [Raviv's 2026 review](https://doi.org/10.1002/wics.70068) covers other approaches to wide data. [De Nard and Kostovic (2026)](https://doi.org/10.1093/jjfinec/nbag002) learn shrinkage from market conditions, which requires a separate training and validation design. The methods here assume a stable covariance within the fitting window and do not model volatility dynamics.

## Known covariance

The simulation draws 48 assets with a common market factor, four sectors and independent asset-specific noise. Each estimator sees the same draws. The figure shows how each method's error differs from the default in the three short-window experiments.

![With 36 observations, constant-correlation shrinkage has the lowest error on the original Gaussian and Student-t draws. QIS has the lowest error after rotation.](shrinkage.png)

The table reports average relative squared error $\lVert\hat\Sigma-\Sigma\rVert_F^2/\lVert\Sigma\rVert_F^2$ over 200 trials with seed 6241. **Lower is better.** A dash indicates that the method requires a longer history.

| Method | Gaussian, 120 rows | Gaussian, 36 rows | Rotated Gaussian, 36 rows | Student-t, 36 rows |
| --- | ---: | ---: | ---: | ---: |
| `sample` | 0.1212 | 0.3971 | 0.3971 | 0.5545 |
| `diagonal` | 0.1112 | 0.3629 | 0.3629 | 0.5053 |
| `ledoit_wolf` | 0.1056 | 0.2743 | 0.2743 | 0.3279 |
| `oas` | 0.1056 | 0.2753 | 0.2753 | 0.3497 |
| `oas_extended` | 0.1055 | 0.2737 | 0.2737 | 0.3278 |
| `lw_unknown_mean` | 0.1057 | 0.2755 | 0.2755 | 0.3292 |
| `lw_diagonal` | 0.1063 | 0.2788 | 0.2785 | 0.3370 |
| `lw_constant_correlation` | 0.0757 | 0.1519 | 0.2787 | 0.1896 |
| `lw_constant_covariance` | 0.0846 | 0.1719 | 0.2744 | 0.2091 |
| `lw_single_factor` | 0.0973 | 0.2524 | 0.2649 | 0.3454 |
| `qis` | 0.0908 | 0.2411 | 0.2411 | 0.3410 |
| `lis` | 0.1314 | — | — | — |
| `gis` | 0.0975 | — | — | — |

The constant-correlation target had the smallest error in the market-and-sector model. To check its dependence on that structure, we added a rotation after seeing the initial results. The rotation preserves population and sample eigenvalues while changing the pairwise correlations. QIS retained the same error and ranked first in this sensitivity check.

The Student-t case scales each Gaussian row by $\sqrt{8/\chi^2_{10}}$ with an independent draw per row, keeping the original population covariance. The error difference between experimental OAS and Ledoit–Wolf was about 0.00004, smaller than its paired Monte Carlo standard error of 0.00040. The simulation CSV reports paired differences and standard errors against Ledoit–Wolf for every case.

## Reproduce the simulation

```sh
python -m examples.shrinkage
python -m examples.shrinkage_chart
```

The first command runs offline and writes `results/shrinkage_simulation.csv`. The second uses the reporting extra to render `results/shrinkage.png`. The [regression tests](../tests/test_shrinkage.py) check linear and nonlinear targets, OAS corrections, equivariance, rank and annualization. The [historical comparison](benchmark.md) used the earlier accounting engine.
